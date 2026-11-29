"""
===============================================================================
TAHAP 2 (BAGIAN 2) — MODUL PIPELINE NER
(spaCy + IndoBERT Transformer + Kamus & Pola Domain)
===============================================================================

Tujuan Modul:
  Mengekstrak entitas domain daur ulang plastik dan bank sampah dari teks
  mentah berbahasa Indonesia agar dapat dipetakan ke URI A-Box pada tahap
  Entity Resolution (ER) dan diekstrak relasinya pada tahap Relation
  Extraction (RE).

Alur Eksekusi Pipeline di dalam `spacy.blank("id")`:
  Teks Mentah (str)
      │
      ▼
  [0] Tokenizer + Sentencizer (bawaan spaCy Bahasa Indonesia)
      │  Memecah paragraf menjadi token kata dan segmen kalimat.
      │  (Catatan: spaCy 3.8 tidak memiliki model dependency parser resmi
      │   Bahasa Indonesia; analisis hubungan antar-entitas ditangani pada
      │   tahap RE memakai segmentasi kalimat + SBERT Serialization terhadap
      │   Object Property T-Box sesuai materi perkuliahan.)
      ▼
  [1] Komponen `indobert_ner` (IndoBertNerComponent)
      │  Menjalankan model Transformer `cahya/bert-base-indonesian-NER`
      │  untuk deteksi entitas kontekstual (ORG, GPE, LOC, PRD, dll.) beserta
      │  skor kepercayaannya, lalu menyimpannya di `doc._.bert_raw_ents`.
      ▼
  [2] Komponen `domain_ner` (DomainNerComponent)
      │  Melengkapi dan menyelaraskan hasil IndoBERT ke skema label ontologi
      │  menggunakan:
      │    (a) Gazetteer dinamis dari `data_abox_structured.ttl` (via RDFLib)
      │    (b) Kamus domain standar (`resources/domain_lexicon.json`)
      │    (c) Pola token kontekstual spaCy (`Matcher`)
      ▼
  [3] Output pada Objek `doc` spaCy:
      - `doc._.bert_raw_ents`   : prediksi mentah IndoBERT (untuk log NER).
      - `doc.spans["domain"]`   : seluruh entitas domain, mendukung entitas
                                  bersarang (nested), mis. "botol PET"
                                  [BENDA_PLASTIK] & "PET" [JENIS_PLASTIK].
      - `doc._.domain_ents_meta`: metadata lengkap tiap entitas (teks, label,
                                  offset, sumber deteksi, dan skor IndoBERT).
      - `doc.ents`              : versi non-overlapping (standar API spaCy).
"""

from __future__ import annotations

import json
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

# ---------------------------------------------------------------------------
# Konfigurasi Path, Namespace RDF, Model IndoBERT, dan Skema Label Domain
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
ABOX_STRUCTURED_PATH = ROOT / "data_abox_structured.ttl"
LEXICON_PATH = ROOT / "resources" / "domain_lexicon.json"

EX = Namespace("https://example.org/daurulang#")
SCHEMA = Namespace("https://schema.org/")

MODEL_BERT_ID = "cahya/bert-base-indonesian-NER"

# Skema 8 label entitas domain (selaras dengan kelas & properti di ontology_tbox.ttl)
DOMAIN_LABELS = (
    "BANK_SAMPAH",       # -> ex:BankSampah
    "KECAMATAN",         # -> ex:Kecamatan
    "KOTA",              # -> ex:Kota
    "JENIS_PLASTIK",     # -> subkelas ex:JenisPlastik (PET, HDPE, PVC, LDPE, PP, PS, Other)
    "KODE_RESIN",        # -> ex:kodeResin (1..7; ditautkan ke JenisPlastik pada ER)
    "PROSES_DAUR_ULANG", # -> ex:ProsesDaurUlang
    "BENDA_PLASTIK",     # -> dipisah saat RE menjadi ex:ContohSampahPlastik vs ex:ProdukDaurUlang
    "ORGANISASI",        # -> lembaga non-bank-sampah (mis. BPOM; mencegah salah kelas BankSampah)
)

# Registrasi atribut ekstensi kustom pada spaCy `Doc` (idempoten agar aman di-import ulang)
if not Doc.has_extension("bert_raw_ents"):
    Doc.set_extension("bert_raw_ents", default=[])
if not Doc.has_extension("domain_ents_meta"):
    Doc.set_extension("domain_ents_meta", default=[])


# ---------------------------------------------------------------------------
# Utilitas Pemuatan Pengetahuan Domain (Gazetteer A-Box & Domain Lexicon)
# ---------------------------------------------------------------------------
def muat_gazetteer_abox(abox_path: Path = ABOX_STRUCTURED_PATH) -> dict[str, set[str]]:
    """
    Muat daftar nama entitas secara dinamis dari `data_abox_structured.ttl` via RDFLib
    agar kamus NER selalu sinkron dengan A-Box terstruktur (tanpa hardcode nama bank/kecamatan).
    """
    g = Graph().parse(abox_path, format="turtle")
    hasil: dict[str, set[str]] = {
        "KOTA": set(),
        "KECAMATAN": set(),
        "BANK_SAMPAH": set(),
        "JENIS_PLASTIK": set(),
        "BENDA_PLASTIK": set(),
    }

    # 1. Kota (diberi awalan "Kota " agar sesuai penyebutan di artikel, mis. "Kota Bandung")
    for s in g.subjects(RDF.type, EX.Kota):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip()
            if t:
                hasil["KOTA"].add(f"Kota {t}")

    # 2. Kecamatan (29 kecamatan Bandung + varian tanpa spasi, mis. "Buah Batu" -> "Buahbatu")
    for s in g.subjects(RDF.type, EX.Kecamatan):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip()
            if t:
                hasil["KECAMATAN"].add(f"Kecamatan {t}")
                if " " in t:
                    tanpa_spasi = t[0].upper() + t[1:].replace(" ", "").lower()
                    hasil["KECAMATAN"].add(f"Kecamatan {tanpa_spasi}")

    # 3. Bank Sampah resmi yang memiliki nama spesifik (bukan sekadar "Bank Sampah" generik)
    for s in g.subjects(RDF.type, EX.BankSampah):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip().strip('"')
            if len(t) > 13 and "bank sampah" in t.lower():
                hasil["BANK_SAMPAH"].add(t)

    # 4. Istilah jenis plastik dari `ex:search_terms`, `schema:name`, dan `schema:alternateName`.
    #    Dicek melalui `ex:kodeResin` karena individu plastik bertipe subkelas spesifik (`ex:PET`..`ex:Other`).
    for prop in (EX.search_terms, SCHEMA.name, SCHEMA.alternateName):
        for s, o in g.subject_objects(prop):
            if (s, EX.kodeResin, None) in g:
                t = str(o).strip()
                if t and t != "-":
                    hasil["JENIS_PLASTIK"].add(t)

    # 5. Produk daur ulang dari katalog plastik (`ex:ProdukDaurUlang`)
    for s in g.subjects(RDF.type, EX.ProdukDaurUlang):
        for nama in g.objects(s, SCHEMA.name):
            t = str(nama).strip()
            if t and t != "-":
                hasil["BENDA_PLASTIK"].add(t)

    return hasil


def _muat_lexicon(lexicon_path: Path = LEXICON_PATH) -> dict[str, Any]:
    """Muat kamus domain standar (`resources/domain_lexicon.json`)."""
    return json.loads(lexicon_path.read_text(encoding="utf-8"))


# ---------------------------------------------------------------------------
# Komponen 1: IndoBERT Transformer NER
# ---------------------------------------------------------------------------
@Language.factory("indobert_ner", default_config={"model_name": MODEL_BERT_ID})
def buat_indobert_ner(nlp: Language, name: str, model_name: str):
    """Factory spaCy untuk mendaftarkan komponen `indobert_ner` ke dalam pipeline."""
    return IndoBertNerComponent(model_name=model_name)


class IndoBertNerComponent:
    """Membungkus model HuggingFace IndoBERT NER (`cahya/bert-base-indonesian-NER`) ke spaCy."""

    def __init__(self, model_name: str = MODEL_BERT_ID) -> None:
        self.model_name = model_name
        # `aggregation_strategy="simple"` menggabungkan token B-*/I-* berurutan menjadi satu entitas utuh
        self.hf_ner = hf_pipeline(
            "token-classification",
            model=model_name,
            aggregation_strategy="simple",
        )

    def __call__(self, doc: Doc) -> Doc:
        """Jalankan inferensi IndoBERT pada teks dan simpan hasil mentahnya di `doc._.bert_raw_ents`."""
        if not doc.text.strip():
            doc._.bert_raw_ents = []
            return doc

        raw = self.hf_ner(doc.text)
        cleaned: list[dict[str, Any]] = []
        for e in raw:
            start, end = int(e["start"]), int(e["end"])
            cleaned.append(
                {
                    # Slicing langsung dari `doc.text` agar kapitalisasi & ejaan sesuai teks asli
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
# Komponen 2: Custom Domain NER (Penyelarasan IndoBERT + Kamus + Pola Token)
# ---------------------------------------------------------------------------
@Language.factory("domain_ner")
def buat_domain_ner(nlp: Language, name: str):
    """Factory spaCy untuk mendaftarkan komponen `domain_ner` ke dalam pipeline."""
    return DomainNerComponent(nlp)


class DomainNerComponent:
    """Menggabungkan sinyal IndoBERT Transformer dengan gazetteer A-Box, kamus domain, dan pola spaCy."""

    # Kata umum yang tidak boleh terseret sebagai bagian dari nama proper Bank Sampah
    _STOP_NAMA_BANK = {
        "di", "yang", "tersebut", "ini", "itu", "dikelola", "menerima",
        "kota", "kecamatan", "kelurahan", "dan", "atau", "dalam",
    }

    def __init__(self, nlp: Language) -> None:
        self.nlp = nlp
        self.gazetteer = muat_gazetteer_abox()
        self.lexicon = _muat_lexicon()
        self.morfo_polimer: list[str] = self.lexicon["kata_kunci_polimer_morfo"]

        # 3 pencocok spaCy:
        # - `pm_lower` : case-insensitive untuk frasa panjang/multi-kata
        # - `pm_exact` : case-sensitive untuk singkatan pendek (PET, PP, PS, PVC, BPOM, Other)
        # - `matcher`  : pola berbasis atribut token untuk pola dinamis (kode resin, nama bank baru, dll.)
        self.pm_lower = PhraseMatcher(nlp.vocab, attr="LOWER")
        self.pm_exact = PhraseMatcher(nlp.vocab, attr="ORTH")
        self.matcher = Matcher(nlp.vocab)

        self._daftar_pola_phrase()
        self._daftar_pola_token()

    def _tambah_frasa(self, label: str, istilah: set[str] | list[str]) -> None:
        """Pilah frasa ke `pm_exact` (akronim pendek) atau `pm_lower` (frasa panjang)."""
        exact_docs = []
        lower_docs = []
        for t in sorted(set(istilah)):
            t = t.strip()
            if not t:
                continue
            if (len(t) <= 4 and t.replace("-", "").isalpha()) or t.lower() == "other":
                exact_docs.append(self.nlp.make_doc(t))
            else:
                lower_docs.append(self.nlp.make_doc(t))
        if exact_docs:
            self.pm_exact.add(label, exact_docs)
        if lower_docs:
            self.pm_lower.add(label, lower_docs)

    def _daftar_pola_phrase(self) -> None:
        """Daftarkan istilah dari Gazetteer A-Box dan `domain_lexicon.json` ke PhraseMatcher."""
        self._tambah_frasa("KOTA", self.gazetteer["KOTA"])
        self._tambah_frasa("KECAMATAN", self.gazetteer["KECAMATAN"])
        self._tambah_frasa("BANK_SAMPAH", self.gazetteer["BANK_SAMPAH"])

        semua_plastik = self.gazetteer["JENIS_PLASTIK"] | set(self.lexicon["jenis_plastik_standar"])
        semua_plastik = {p for p in semua_plastik if "/" not in p}
        self._tambah_frasa("JENIS_PLASTIK", semua_plastik)

        self._tambah_frasa("PROSES_DAUR_ULANG", self.lexicon["proses_daur_ulang"])

        semua_benda = self.gazetteer["BENDA_PLASTIK"] | set(self.lexicon["benda_plastik_umum"])
        self._tambah_frasa("BENDA_PLASTIK", semua_benda)

        self._tambah_frasa("ORGANISASI", self.lexicon["organisasi_domain"])

    def _daftar_pola_token(self) -> None:
        """Daftarkan 5 pola gramatikal & kontekstual pada spaCy `Matcher`."""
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

        # Pola 2: Simbol tunggal "V" (PVC) hanya dalam konteks eksplisit ("ditulis V", "kode V")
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

        # Pola 4: Nama bank sampah baru berpola "Bank Sampah <Nama Kapital>"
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

        # Pola 5: Benda plastik komposisional -> "<awalan benda> + <singkatan resin>" (mis. "botol PET")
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
        """Petakan kandidat mentah IndoBERT (GPE, LOC, ORG, PRD) yang relevan ke skema label domain."""
        kandidat: list[tuple[Span, str, str, float]] = []
        for ent in doc._.bert_raw_ents:
            if ent["word"].startswith("##"):
                continue  # abaikan potongan subword WordPiece yang tidak utuh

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
                if teks_low.startswith("bank sampah ") and len(span) >= 3:
                    kandidat.append((span, "BANK_SAMPAH", "BERT(ORG)", skor))
                elif "bank sampah" not in teks_low and skor >= 0.75 and len(teks) >= 3:
                    kandidat.append((span, "ORGANISASI", "BERT(ORG)", skor))

            elif lbl_bert == "PRD" and skor >= 0.70:
                # Tangkap variasi/typo nama polimer dari konteks IndoBERT (mis. "High Density Polythylene")
                if any(akar in teks_low for akar in self.morfo_polimer):
                    if not any(
                        teks_low.startswith(aw + " ")
                        for aw in self.lexicon["awalan_benda_komposisional"] + ["plastik", "sampah", "resin"]
                    ):
                        kandidat.append((span, "JENIS_PLASTIK", "BERT(PRD)+MORFO", skor))

        return kandidat

    def _sumber_frasa(self, label: str, teks: str) -> str:
        """Tandai asal kecocokan frasa (`GAZETTEER_ABOX` atau `LEXICON_DOMAIN`) untuk keterlacakan log."""
        t_low = teks.lower()
        if label in self.gazetteer and any(g.lower() == t_low for g in self.gazetteer[label]):
            return "GAZETTEER_ABOX"
        return "LEXICON_DOMAIN"

    def __call__(self, doc: Doc) -> Doc:
        """Gabungkan kandidat dari IndoBERT, PhraseMatcher, dan Token Matcher ke `doc.spans` & `doc.ents`."""
        kandidat_map: dict[tuple[int, int, str], dict[str, Any]] = {}

        def tambah(span: Span, label: str, sumber: str, skor: float | None = None) -> None:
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

        # 2. Kandidat dari PhraseMatcher (Gazetteer A-Box + Kamus Domain)
        for pm in (self.pm_exact, self.pm_lower):
            for match_id, start, end in pm(doc):
                label = self.nlp.vocab.strings[match_id]
                span = doc[start:end]
                tambah(span, label, self._sumber_frasa(label, span.text))

        # 3. Kandidat dari Token Matcher (pola gramatikal/kontekstual)
        for match_id, start, end in self.matcher(doc):
            nama_pola = self.nlp.vocab.strings[match_id]
            if nama_pola == "JENIS_PLASTIK_V_KONTEKSTUAL":
                span = doc[end - 1 : end]  # ambil hanya token "V"
                tambah(span, "JENIS_PLASTIK", "PATTERN_RULE")
            else:
                span = doc[start:end]
                tambah(span, nama_pola, "PATTERN_RULE")

        # 4. Resolusi tumpang tindih per-label:
        #    - Overlap dalam label sama -> ambil span terpanjang (`filter_spans`).
        #    - Entitas bersarang lintas-label (mis. "botol PET" [BENDA_PLASTIK] + "PET" [JENIS_PLASTIK])
        #      tetap dipertahankan pada `doc.spans["domain"]` untuk kebutuhan RE.
        per_label: dict[str, list[Span]] = {}
        for (_, _, lbl), info in kandidat_map.items():
            per_label.setdefault(lbl, []).append(info["span"])

        final_spans: list[Span] = []
        for spans in per_label.values():
            final_spans.extend(filter_spans(spans))

        final_spans.sort(key=lambda sp: (sp.start, -sp.end, sp.label_))
        doc.spans["domain"] = final_spans

        # Simpan metadata lengkap untuk log NER serta input tahap ER & RE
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

        # Versi non-overlapping agar tetap kompatibel dengan standar API `doc.ents` spaCy
        doc.ents = filter_spans(final_spans)
        return doc


# ---------------------------------------------------------------------------
# Builder Utama Pipeline NER
# ---------------------------------------------------------------------------
def buat_pipeline_ner() -> Language:
    """Bangun pipeline spaCy Bahasa Indonesia: sentencizer -> indobert_ner -> domain_ner."""
    nlp = spacy.blank("id")
    nlp.add_pipe("sentencizer")
    nlp.add_pipe("indobert_ner", config={"model_name": MODEL_BERT_ID})
    nlp.add_pipe("domain_ner")
    return nlp
