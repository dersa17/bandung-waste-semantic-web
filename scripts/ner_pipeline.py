"""
Tahap 2 (Bagian 2) - Modul Pipeline NER Hybrid (spaCy + IndoBERT Transformer + Custom Domain NER).

Arsitektur pipeline pada spaCy (`spacy.blank("id")`):
  1. Tokenizer + Sentencizer   : pemecahan kalimat dan token Bahasa Indonesia.
  2. Komponen `indobert_ner`   : model Transformer Bahasa Indonesia
                                 (`cahya/bert-base-indonesian-NER`) untuk deteksi
                                 entitas kontekstual (ORG, GPE, LOC, PRD, dll.)
                                 beserta skor kepercayaan.
  3. Komponen `domain_ner`     : pengenalan entitas khusus domain daur ulang plastik
                                 menggunakan:
                                 - Gazetteer dinamis dari `data_abox_structured.ttl` (RDFLib)
                                 - Kamus standar polimer/proses/benda (`resources/domain_lexicon.json`)
                                 - Pola gramatikal/kontekstual (spaCy `Matcher`)
                                 - Pemetaan & penyaringan kandidat dari IndoBERT
  4. Penggabungan hasil:
     - `doc._.bert_raw_ents`   : output mentah IndoBERT (untuk komparasi baseline di BAB III).
     - `doc.spans["domain"]`   : seluruh entitas domain (mendukung entitas bersarang/nested,
                                 mis. "botol PET" [BENDA_PLASTIK] & "PET" [JENIS_PLASTIK]).
     - `doc._.domain_ents_meta`: metadata sumber & skor tiap entitas di `doc.spans["domain"]`.
     - `doc.ents`              : entitas primer non-overlapping (standar API spaCy).
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import spacy
from rdflib import Graph, Namespace
from rdflib.namespace import RDF
from spacy.language import Language
from spacy.matcher import Matcher, PhraseMatcher
from spacy.tokens import Doc, Span
from spacy.util import filter_spans
from transformers import pipeline as hf_pipeline

ROOT = Path(__file__).resolve().parents[1]
ABOX_STRUCTURED_PATH = ROOT / "data_abox_structured.ttl"
LEXICON_PATH = ROOT / "resources" / "domain_lexicon.json"

EX = Namespace("https://example.org/daurulang#")
SCHEMA = Namespace("https://schema.org/")

MODEL_BERT_ID = "cahya/bert-base-indonesian-NER"

# Skema label entitas domain (selaras dengan kelas/properti di ontology_tbox.ttl)
DOMAIN_LABELS = (
    "BANK_SAMPAH",       # -> ex:BankSampah
    "KECAMATAN",         # -> ex:Kecamatan
    "KOTA",              # -> ex:Kota
    "JENIS_PLASTIK",     # -> ex:JenisPlastik (PET..Other)
    "KODE_RESIN",        # -> ex:kodeResin (1..7, di-resolve ke JenisPlastik pada ER)
    "PROSES_DAUR_ULANG", # -> ex:ProsesDaurUlang
    "BENDA_PLASTIK",     # -> ex:ContohSampahPlastik / ex:ProdukDaurUlang (dipisah pada RE)
    "ORGANISASI",        # -> entitas lembaga non-bank-sampah (konteks sumber, mis. BPOM)
)

# Registrasi atribut ekstensi spaCy Doc (idempoten)
if not Doc.has_extension("bert_raw_ents"):
    Doc.set_extension("bert_raw_ents", default=[])
if not Doc.has_extension("domain_ents_meta"):
    Doc.set_extension("domain_ents_meta", default=[])


def muat_gazetteer_abox(abox_path: Path = ABOX_STRUCTURED_PATH) -> dict[str, set[str]]:
    """
    Muat daftar nama entitas terstruktur secara dinamis dari `data_abox_structured.ttl`
    menggunakan RDFLib agar kamus NER selalu sinkron dengan A-Box terstruktur.
    """
    g = Graph().parse(abox_path, format="turtle")
    hasil: dict[str, set[str]] = {
        "KOTA": set(),
        "KECAMATAN": set(),
        "BANK_SAMPAH": set(),
        "JENIS_PLASTIK": set(),
        "BENDA_PLASTIK": set(),
    }

    # 1. Daftar kota (diberi awalan 'Kota ' agar sesuai penyebutan dalam berita/artikel)
    for s in g.subjects(RDF.type, EX.Kota):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip()
            if t:
                hasil["KOTA"].add(f"Kota {t}")

    # 2. Daftar 29 kecamatan Bandung (beserta varian tanpa spasi untuk penulisan berita)
    for s in g.subjects(RDF.type, EX.Kecamatan):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip()
            if t:
                hasil["KECAMATAN"].add(f"Kecamatan {t}")
                # Varian gabungan tanpa spasi untuk penulisan berita/artikel
                # (mis. "Buah Batu" di PDF direktori vs "Buahbatu" di portal Open Data)
                if " " in t:
                    tanpa_spasi = t[0].upper() + t[1:].replace(" ", "").lower()
                    hasil["KECAMATAN"].add(f"Kecamatan {tanpa_spasi}")

    # 3. Daftar bank sampah resmi yang memiliki nama spesifik (bukan sekadar 'Bank Sampah')
    for s in g.subjects(RDF.type, EX.BankSampah):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip().strip('"')
            # Hanya masukkan nama spesifik yang jelas memuat "bank sampah"
            if len(t) > 13 and "bank sampah" in t.lower():
                hasil["BANK_SAMPAH"].add(t)

    # 4. Istilah jenis plastik dari search_terms, schema:name, dan alternateName
    for prop in (EX.search_terms, SCHEMA.name, SCHEMA.alternateName):
        for s, o in g.subject_objects(prop):
            if (s, EX.kodeResin, None) in g:
                t = str(o).strip()
                if t and t != "-":
                    hasil["JENIS_PLASTIK"].add(t)

    # 5. Daftar 18 produk daur ulang dari katalog plastik
    for s in g.subjects(RDF.type, EX.ProdukDaurUlang):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip()
            if t and t != "-":
                hasil["BENDA_PLASTIK"].add(t)

    return hasil


def _muat_lexicon(lexicon_path: Path = LEXICON_PATH) -> dict[str, Any]:
    """Muat kamus domain standar (polimer SPI/IUPAC, proses daur ulang, benda, organisasi)."""
    return json.loads(lexicon_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Komponen 1: IndoBERT Transformer NER
# ---------------------------------------------------------------------------
@Language.factory("indobert_ner", default_config={"model_name": MODEL_BERT_ID})
def buat_indobert_ner(nlp: Language, name: str, model_name: str):
    """Factory spaCy untuk mendaftarkan komponen `indobert_ner` ke dalam pipeline."""
    return IndoBertNerComponent(model_name=model_name)


class IndoBertNerComponent:
    """Membungkus model HuggingFace BERT NER Bahasa Indonesia ke dalam pipeline spaCy."""

    def __init__(self, model_name: str = MODEL_BERT_ID) -> None:
        self.model_name = model_name
        # aggregation_strategy="simple" menggabungkan token B-*/I-* yang berurutan menjadi satu entitas
        self.hf_ner = hf_pipeline(
            "token-classification",
            model=model_name,
            aggregation_strategy="simple",
        )

    def __call__(self, doc: Doc) -> Doc:
        """Jalankan inferensi IndoBERT dan simpan hasil mentahnya di `doc._.bert_raw_ents`."""
        if not doc.text.strip():
            doc._.bert_raw_ents = []
            return doc

        raw = self.hf_ner(doc.text)
        cleaned: list[dict[str, Any]] = []
        for e in raw:
            start, end = int(e["start"]), int(e["end"])
            cleaned.append(
                {
                    "text": doc.text[start:end],
                    "word": e["word"],
                    "label": e["entity_group"],
                    "score": round(float(e["score"]), 4),
                    "start": start,
                    "end": end,
                }
            )
        doc._.bert_raw_ents = cleaned
        return doc


# ---------------------------------------------------------------------------
# Komponen 2: Custom Domain NER (Gazetteer A-Box + Lexicon + Matcher + BERT Fusion)
# ---------------------------------------------------------------------------
@Language.factory("domain_ner")
def buat_domain_ner(nlp: Language, name: str):
    """Factory spaCy untuk mendaftarkan komponen `domain_ner` ke dalam pipeline."""
    return DomainNerComponent(nlp)


class DomainNerComponent:
    """Menggabungkan sinyal IndoBERT Transformer dengan aturan & kamus domain."""

    # Kata umum yang tidak boleh ikut tertangkap sebagai bagian dari nama proper Bank Sampah
    _STOP_NAMA_BANK = {
        "di", "yang", "tersebut", "ini", "itu", "dikelola", "menerima",
        "kota", "kecamatan", "kelurahan", "di", "dan", "atau", "dalam",
    }

    def __init__(self, nlp: Language) -> None:
        self.nlp = nlp
        self.gazetteer = muat_gazetteer_abox()
        self.lexicon = _muat_lexicon()
        self.morfo_polimer: list[str] = self.lexicon["kata_kunci_polimer_morfo"]

        # PhraseMatcher case-insensitive (istilah panjang / multi-kata)
        self.pm_lower = PhraseMatcher(nlp.vocab, attr="LOWER")
        # PhraseMatcher case-sensitive (singkatan pendek agar tidak ambigu)
        self.pm_exact = PhraseMatcher(nlp.vocab, attr="ORTH")
        # Token Matcher (pola struktural & kontekstual)
        self.matcher = Matcher(nlp.vocab)

        self._daftar_pola_phrase()
        self._daftar_pola_token()

    def _tambah_frasa(self, label: str, istilah: set[str] | list[str]) -> None:
        """Daftarkan daftar frasa ke PhraseMatcher (exact-case untuk akronim pendek, lowercase untuk frasa panjang)."""
        exact_docs = []
        lower_docs = []
        for t in sorted(set(istilah)):
            t = t.strip()
            if not t:
                continue
            # Singkatan pendek <= 4 huruf atau "Other"/"OTHER" dicocokkan exact-case
            if (len(t) <= 4 and t.replace("-", "").isalpha()) or t.lower() == "other":
                exact_docs.append(self.nlp.make_doc(t))
            else:
                lower_docs.append(self.nlp.make_doc(t))
        if exact_docs:
            self.pm_exact.add(label, exact_docs)
        if lower_docs:
            self.pm_lower.add(label, lower_docs)

    def _daftar_pola_phrase(self) -> None:
        """Gabungkan istilah dari gazetteer A-Box dan domain_lexicon.json ke PhraseMatcher."""
        # 1. Wilayah & bank sampah dari A-Box terstruktur
        self._tambah_frasa("KOTA", self.gazetteer["KOTA"])
        self._tambah_frasa("KECAMATAN", self.gazetteer["KECAMATAN"])
        self._tambah_frasa("BANK_SAMPAH", self.gazetteer["BANK_SAMPAH"])

        # 2. Jenis plastik: gabungan A-Box + standar SPI/BPOM/IUPAC
        semua_plastik = self.gazetteer["JENIS_PLASTIK"] | set(self.lexicon["jenis_plastik_standar"])
        # "Other / bahan lain-lain" bukan istilah tunggal dalam artikel; pisahkan hanya "Other"
        semua_plastik = {p for p in semua_plastik if "/" not in p}
        self._tambah_frasa("JENIS_PLASTIK", semua_plastik)

        # 3. Proses daur ulang dari kamus teknik polimer
        self._tambah_frasa("PROSES_DAUR_ULANG", self.lexicon["proses_daur_ulang"])

        # 4. Benda plastik: gabungan produk A-Box + kamus benda umum
        semua_benda = self.gazetteer["BENDA_PLASTIK"] | set(self.lexicon["benda_plastik_umum"])
        self._tambah_frasa("BENDA_PLASTIK", semua_benda)

        # 5. Organisasi domain (mengatasi pemecahan subword BERT seperti BP + ##om)
        self._tambah_frasa("ORGANISASI", self.lexicon["organisasi_domain"])

    def _daftar_pola_token(self) -> None:
        # Pola 1: KODE_RESIN -> "Kode 7", "Kode resin 5", "kode 6"
        self.matcher.add(
            "KODE_RESIN",
            [
                [
                    {"LOWER": "kode"},
                    {"LOWER": "resin", "OP": "?"},
                    {"TEXT": {"REGEX": "^[1-7]$"}},
                ]
            ],
        )

        # Pola 2: Varian simbol tunggal "V" untuk PVC hanya dalam konteks eksplisit
        self.matcher.add(
            "JENIS_PLASTIK_V_KONTEKSTUAL",
            [
                [
                    {"LOWER": {"IN": ["ditulis", "kode", "simbol", "berkode"]}},
                    {"TEXT": "V"},
                ]
            ],
        )

        # Pola 3: Proses daur ulang dengan preposisi opsional ("daur ulang dengan mekanis")
        self.matcher.add(
            "PROSES_DAUR_ULANG",
            [
                [
                    {"LOWER": "daur"},
                    {"LOWER": "ulang"},
                    {"LOWER": "dengan", "OP": "?"},
                    {"LOWER": {"IN": ["mekanis", "kimia", "termal"]}},
                ]
            ],
        )

        # Pola 4: Nama bank sampah berpola "Bank Sampah <Nama Kapital 1-3 kata>"
        self.matcher.add(
            "BANK_SAMPAH",
            [
                [
                    {"TEXT": {"IN": ["Bank", "BANK"]}},
                    {"TEXT": {"IN": ["Sampah", "SAMPAH"]}},
                    {
                        "IS_TITLE": True,
                        "LOWER": {"NOT_IN": sorted(self._STOP_NAMA_BANK)},
                        "OP": "+",
                    },
                ]
            ],
        )

        # Pola 5: Benda plastik komposisional -> "(botol|granulat|...) + <singkatan resin>"
        singkatan_resin = ["PET", "PETE", "HDPE", "PVC", "LDPE", "PP", "PS"]
        self.matcher.add(
            "BENDA_PLASTIK",
            [
                [
                    {"LOWER": {"IN": self.lexicon["awalan_benda_komposisional"]}},
                    {"TEXT": {"IN": singkatan_resin}},
                ]
            ],
        )

    def _petakan_kandidat_bert(self, doc: Doc) -> list[tuple[Span, str, str, float]]:
        """Petakan kandidat mentah IndoBERT yang relevan ke skema label domain."""
        kandidat: list[tuple[Span, str, str, float]] = []
        for ent in doc._.bert_raw_ents:
            if ent["word"].startswith("##"):
                continue  # abaikan fragmen subword WordPiece yang terputus
            span = doc.char_span(ent["start"], ent["end"], alignment_mode="expand")
            if span is None:
                continue

            teks = span.text.strip()
            teks_low = teks.lower()
            lbl_bert = ent["label"]
            skor = ent["score"]

            if lbl_bert in ("GPE", "LOC"):
                if teks_low.startswith("kota ") and len(span) >= 2:
                    kandidat.append((span, "KOTA", f"BERT({lbl_bert})", skor))
                elif teks_low.startswith("kecamatan ") and len(span) >= 2:
                    kandidat.append((span, "KECAMATAN", f"BERT({lbl_bert})", skor))

            elif lbl_bert == "ORG":
                # Nama bank sampah spesifik (minimal 3 token, mis. "Bank Sampah Resik")
                if teks_low.startswith("bank sampah ") and len(span) >= 3:
                    kandidat.append((span, "BANK_SAMPAH", "BERT(ORG)", skor))
                elif "bank sampah" not in teks_low and skor >= 0.75 and len(teks) >= 3:
                    kandidat.append((span, "ORGANISASI", "BERT(ORG)", skor))

            elif lbl_bert == "PRD" and skor >= 0.70:
                # Tangkap variasi/typo nama polimer yang terdeteksi konteks BERT
                # (mis. "High Density Polythylene" pada kutipan ART008)
                if any(akar in teks_low for akar in self.morfo_polimer):
                    # Jangan menimpa frasa benda (mis. "poliester staple fiber" atau "botol PET")
                    if not any(
                        teks_low.startswith(aw + " ")
                        for aw in self.lexicon["awalan_benda_komposisional"] + ["plastik", "sampah", "resin"]
                    ):
                        kandidat.append((span, "JENIS_PLASTIK", "BERT(PRD)+MORFO", skor))

        return kandidat

    def _sumber_frasa(self, label: str, teks: str) -> str:
        """Tandai asal kecocokan frasa (dari A-Box terstruktur atau kamus domain) untuk log audit."""
        t_low = teks.lower()
        if label in self.gazetteer and any(g.lower() == t_low for g in self.gazetteer[label]):
            return "GAZETTEER_ABOX"
        return "LEXICON_DOMAIN"

    def __call__(self, doc: Doc) -> Doc:
        """Gabungkan kandidat dari IndoBERT, PhraseMatcher, dan Token Matcher ke doc.spans & doc.ents."""
        # Kumpulkan semua kandidat: (start_tok, end_tok, label) -> info sumber & skor
        kandidat_map: dict[tuple[int, int, str], dict[str, Any]] = {}

        def tambah(span: Span, label: str, sumber: str, skor: float | None = None) -> None:
            # Jika entitas sama terdeteksi lebih dari satu komponen, catat koroborasi sumbernya
            kunci = (span.start, span.end, label)
            if kunci not in kandidat_map:
                kandidat_map[kunci] = {
                    "span": Span(doc, span.start, span.end, label=label),
                    "sources": [sumber],
                    "bert_score": skor,
                }
            else:
                if sumber not in kandidat_map[kunci]["sources"]:
                    kandidat_map[kunci]["sources"].append(sumber)
                if skor is not None:
                    prev = kandidat_map[kunci]["bert_score"]
                    kandidat_map[kunci]["bert_score"] = max(prev, skor) if prev is not None else skor

        # 1. Kandidat dari IndoBERT Transformer
        for span, label, sumber, skor in self._petakan_kandidat_bert(doc):
            tambah(span, label, sumber, skor)

        # 2. Kandidat dari PhraseMatcher (A-Box Gazetteer + Domain Lexicon)
        for pm in (self.pm_exact, self.pm_lower):
            for match_id, start, end in pm(doc):
                label = self.nlp.vocab.strings[match_id]
                span = doc[start:end]
                tambah(span, label, self._sumber_frasa(label, span.text))

        # 3. Kandidat dari Token Matcher (pola gramatikal/kontekstual)
        for match_id, start, end in self.matcher(doc):
            nama_pola = self.nlp.vocab.strings[match_id]
            if nama_pola == "JENIS_PLASTIK_V_KONTEKSTUAL":
                # Ambil hanya token "V" (token terakhir)
                span = doc[end - 1 : end]
                tambah(span, "JENIS_PLASTIK", "PATTERN_RULE")
            else:
                span = doc[start:end]
                tambah(span, nama_pola, "PATTERN_RULE")

        # 4. Resolusi tumpang tindih PER-LABEL (simpan span terpanjang untuk label yang sama,
        #    tetapi pertahankan entitas bersarang lintas-label seperti "botol PET" + "PET")
        per_label: dict[str, list[Span]] = {}
        for (_, _, lbl), info in kandidat_map.items():
            per_label.setdefault(lbl, []).append(info["span"])

        final_spans: list[Span] = []
        for lbl, spans in per_label.items():
            final_spans.extend(filter_spans(spans))

        # Urutkan sesuai posisi kemunculan (start naik, lalu span lebih panjang dulu)
        final_spans.sort(key=lambda sp: (sp.start, -sp.end, sp.label_))

        # Simpan ke doc.spans["domain"] (mendukung nested entities)
        doc.spans["domain"] = final_spans

        # Simpan metadata lengkap untuk log BAB III & tahap ER/RE
        meta: list[dict[str, Any]] = []
        for sp in final_spans:
            info = kandidat_map[(sp.start, sp.end, sp.label_)]
            meta.append(
                {
                    "text": sp.text,
                    "label": sp.label_,
                    "start_char": sp.start_char,
                    "end_char": sp.end_char,
                    "start_tok": sp.start,
                    "end_tok": sp.end,
                    "sources": info["sources"],
                    "bert_score": info["bert_score"],
                }
            )
        doc._.domain_ents_meta = meta

        # Simpan versi non-overlapping ke doc.ents (kompatibel standar spaCy)
        doc.ents = filter_spans(final_spans)
        return doc


def buat_pipeline_ner(pakai_bert: bool = True) -> Language:
    """Bangun pipeline spaCy Bahasa Indonesia: sentencizer + indobert_ner + domain_ner."""
    nlp = spacy.blank("id")
    nlp.add_pipe("sentencizer")
    if pakai_bert:
        nlp.add_pipe("indobert_ner", config={"model_name": MODEL_BERT_ID})
    nlp.add_pipe("domain_ner")
    return nlp
