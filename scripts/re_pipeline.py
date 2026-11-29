"""
===============================================================================
TAHAP 2 (BAGIAN 4) — MODUL RELATION EXTRACTION (RE)
(SBERT Serialization & Cosine Similarity + Validasi T-Box & ER Gate)
===============================================================================

Tujuan Modul:
  Menentukan hubungan semantik (Object Property) antarentitas hasil NER & ER
  dengan mengacu pada skema `ontology_tbox.ttl` (`rdfs:domain`, `rdfs:range`,
  `rdfs:label`), menggunakan metode **SBERT Serialization & Cosine Similarity**
  sesuai materi perkuliahan:
    Kalimat sumber dibandingkan dengan serialisasi `<Subjek> <label predikat> <Objek>.`

Mekanisme Pengaman Kualitas Fakta:
  1. Validasi `rdfs:domain` & `rdfs:range` langsung terhadap `ontology_tbox.ttl` (RDFLib),
     mengecualikan `ex:beradaDiWilayah` & `ex:beradaDiKota` eksplisit (diserahkan ke Tahap 4).
  2. ER Verification Gate: memblokir entitas yang masih ambigu/belum terverifikasi
     (`CANDIDATE_REVIEW`, `UNRESOLVED_AMBIGUOUS`, `UNRESOLVED_SUBTYPE`) dan mencatatnya
     secara transparan pada `blocked_relations`.
  3. Klasifikasi Peran `BENDA_PLASTIK` berbasis klausa kalimat menjadi
     `ex:ContohSampahPlastik` (`ex:Sampah_*`, input) vs `ex:ProdukDaurUlang` (`ex:Produk_*`, output),
     beserta guardrail negasi dan resolusi anafora lintas-kalimat eksplisit.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from rdflib import Graph, Namespace
from rdflib.namespace import OWL, RDF, RDFS
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
TBOX_PATH = ROOT / "ontology_tbox.ttl"
EX = Namespace("https://example.org/daurulang#")

SBERT_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Status ER yang diizinkan membentuk triple fakta tervalidasi
ALLOWED_ER_STATUSES = {
    "RESOLVED_ABOX_EXACT",
    "RESOLVED_SBERT",
    "RESOLVED_SBERT_BLOCKED",
    "RESOLVED_CONTEXT_SYNONYM",
    "NEW_ENTITY_DISCOVERED",
    "NEW_ENTITY_DEDUPLICATED",
}

# Status ER yang diblokir dari fakta tervalidasi (dicatat di `blocked_relations` untuk audit)
BLOCKED_ER_STATUSES = {
    "CANDIDATE_REVIEW",
    "UNRESOLVED_AMBIGUOUS",
    "UNRESOLVED_SUBTYPE",
    "UNRESOLVED",
    "NEW_ENTITY_BANK_SAMPAH",
}

# Predikat yang sengaja diserahkan ke mesin penalaran (Reasoning) Tahap 4
REASONER_ONLY_PROPERTIES = {"ex:beradaDiWilayah", "ex:beradaDiKota"}

# Ambang batas skor Cosine Similarity SBERT Serialization terhadap kalimat sumber
THRESH_RE_SBERT = 0.45

# Pola kontekstual ringan untuk membedakan peran input/output BENDA_PLASTIK, pemicu relasi, negasi, & anafora
_RE_OUTPUT_BEFORE = re.compile(
    r"(?:menjadi\s+(?:produk\s+)?|menghasilkan\s+|untuk\s+(?:membuat|pembuatan|dijadikan)\s+|"
    r"pembuatan\s+|bahan\s+tambahan\s+|diolah\s+menjadi\s+|dijadikan\s+)$",
    re.IGNORECASE,
)
_RE_INPUT_BEFORE = re.compile(
    r"(?:sampah\s+|limbah\s+|sisa\s+|dari\s+(?:limbah\s+|sampah\s+)?|"
    r"menerima\s+|mengumpulkan\s+|menyetor\s+|pengolahan\s+|"
    r"pada\s+sampah\s+[^.;:]*)$",
    re.IGNORECASE,
)
_RE_TERBUAT_BETWEEN = re.compile(
    r"^\s*(?:yang\s+)?(?:terbuat\s+dari|berbahan|berjenis|dari)\s+(?:plastik\s+|sampah\s+|limbah\s+)?$",
    re.IGNORECASE,
)
_RE_RESIN_TO_INPUT_BETWEEN = re.compile(
    r"^\s*(?:dari|menonjol\s+pada\s+sampah)\s+",
    re.IGNORECASE,
)
_RE_NEGASI_BEFORE = re.compile(r"\b(?:tidak|bukan|menolak|belum)\s+\w*\s*$", re.IGNORECASE)
_RE_MENERIMA_TRIGGER = re.compile(r"\b(?:menerima|menampung|mengumpulkan|menyetor|terima)\b", re.IGNORECASE)
_RE_PROSES_TRIGGER = re.compile(
    r"\b(?:menggunakan|dengan|melalui|lewat|teknologi|metode|proses|diolah|pengolahan|menghasilkan)\b",
    re.IGNORECASE,
)
_RE_PRODUK_TRIGGER = re.compile(
    r"\b(?:menghasilkan|membuat|pembuatan|menjadi|bahan\s+tambahan|dijadikan)\b",
    re.IGNORECASE,
)
_RE_ANAFORA_PLASTIK = re.compile(r"\b(?:plastik|bahan|limbah|polimer)\s+tersebut\b", re.IGNORECASE)
_RE_ANAFORA_PRODUK = re.compile(
    r"\b(?:produk\s+dalam\s+penelitian\s+tersebut|campurannya|produk\s+tersebut)\b",
    re.IGNORECASE,
)


def _slug_dari_uri(uri: str) -> str:
    """Ambil slug tanpa prefix kelas ('ex:Benda_BotolPET' -> 'BotolPET')."""
    lokal = uri.split(":")[-1]
    for pref in ("Benda_", "Sampah_", "Produk_"):
        if lokal.startswith(pref):
            return lokal[len(pref) :]
    return lokal


def _uri_sesuai_peran(uri_er: str, peran_kelas: str) -> str:
    """Konversi URI generik `ex:Benda_*` menjadi `ex:Sampah_*` atau `ex:Produk_*` sesuai kelas T-Box."""
    if uri_er.startswith("ex:Produk_") and peran_kelas == "ex:ProdukDaurUlang":
        return uri_er
    slug = _slug_dari_uri(uri_er)
    if peran_kelas == "ex:ContohSampahPlastik":
        return f"ex:Sampah_{slug}"
    if peran_kelas == "ex:ProdukDaurUlang":
        return f"ex:Produk_{slug}"
    return uri_er


def _pecah_kalimat_offset(teks: str, sentences: list[str]) -> list[dict[str, Any]]:
    """Hitung offset karakter `(start, end)` untuk setiap kalimat hasil segmentasi spaCy."""
    hasil = []
    pos = 0
    for idx, sent in enumerate(sentences):
        found = teks.find(sent, pos)
        if found == -1:
            found = pos
        end = found + len(sent)
        hasil.append({"idx": idx, "text": sent, "start": found, "end": end})
        pos = end
    return hasil


class TBoxSchema:
    """Membaca definisi Object Property, domain, range, label, dan hierarki kelas dari `ontology_tbox.ttl`."""

    def __init__(self, tbox_path: Path = TBOX_PATH) -> None:
        self.g = Graph().parse(tbox_path, format="turtle")
        self.properties: dict[str, dict[str, str]] = {}

        for p in sorted(self.g.subjects(RDF.type, OWL.ObjectProperty), key=str):
            if not str(p).startswith(str(EX)):
                continue
            qname = "ex:" + str(p).split("#")[-1]
            dom = self.g.value(p, RDFS.domain)
            rng = self.g.value(p, RDFS.range)
            lbl = self.g.value(p, RDFS.label)
            self.properties[qname] = {
                "uri": str(p),
                "domain": ("ex:" + str(dom).split("#")[-1]) if dom else "",
                "range": ("ex:" + str(rng).split("#")[-1]) if rng else "",
                "label": str(lbl) if lbl else qname.split(":")[-1],
            }

    def superclasses(self, kelas_qname: str) -> set[str]:
        """Kembalikan seluruh kelas induk (transitif via `rdfs:subClassOf`) termasuk kelas itu sendiri."""
        if not kelas_qname.startswith("ex:"):
            return {kelas_qname}
        u = EX[kelas_qname.split(":")[-1]]
        return {
            ("ex:" + str(o).split("#")[-1])
            for o in self.g.transitive_objects(u, RDFS.subClassOf)
            if str(o).startswith(str(EX))
        } | {kelas_qname}

    def cek_domain_range(self, pred: str, subj_class: str, obj_class: str) -> bool:
        """Pastikan subjek mematuhi `rdfs:domain` dan objek mematuhi `rdfs:range` pada T-Box."""
        if pred not in self.properties:
            return False
        dom = self.properties[pred]["domain"]
        rng = self.properties[pred]["range"]
        return (dom in self.superclasses(subj_class)) and (rng in self.superclasses(obj_class))


class RelationExtractor:
    """Ekstraksi Relasi (RE) berbasis SBERT Serialization, validasi T-Box, dan ER Verification Gate."""

    def __init__(
        self,
        model_name: str = SBERT_MODEL_ID,
        tbox_path: Path = TBOX_PATH,
        model: SentenceTransformer | None = None,
    ) -> None:
        self.model_name = model_name
        # Bisa berbagi instance SBERT dari EntityResolver agar hemat memori & lebih cepat saat demo
        self.model = model if model is not None else SentenceTransformer(model_name)
        self.tbox = TBoxSchema(tbox_path=tbox_path)

    def _skor_serialisasi(
        self, konteks_teks: str, subj_text: str, obj_text: str, pred_kandidat: list[str]
    ) -> tuple[str, float, list[dict[str, Any]]]:
        """
        Metode SBERT Serialization:
          Bentuk kalimat hipotesis `<Subjek> <rdfs:label predikat> <Objek>.` untuk setiap
          predikat kandidat, lalu hitung Cosine Similarity-nya terhadap kalimat sumber.
        """
        hyps = []
        for p in pred_kandidat:
            lbl = self.tbox.properties[p]["label"]
            hyps.append((p, f"{subj_text} {lbl} {obj_text}."))

        emb = self.model.encode(
            [konteks_teks] + [h[1] for h in hyps], normalize_embeddings=True, show_progress_bar=False
        )
        emb_ctx = emb[0]
        ranking = []
        for i, (p, txt) in enumerate(hyps):
            sc = round(float(emb[i + 1] @ emb_ctx), 4)
            ranking.append({"predicate": p, "serialization": txt, "score": sc})
        ranking.sort(key=lambda x: -x["score"])
        return ranking[0]["predicate"], ranking[0]["score"], ranking

    def _klasifikasi_peran_benda(
        self, ent: dict[str, Any], sent_text: str, sent_start: int, resin_in_sent: list[dict[str, Any]]
    ) -> str | None:
        """
        Bedakan peran kontekstual `BENDA_PLASTIK` di dalam kalimat:
          - `ex:ProdukDaurUlang`     (produk output hasil pengolahan)
          - `ex:ContohSampahPlastik` (sampah/benda input berbahan plastik)
          - `None`                   (penyebutan deskriptif non-relasional)
        """
        rel_start = max(0, ent["start_char"] - sent_start)
        rel_end = max(0, ent["end_char"] - sent_start)
        sebelum = sent_text[:rel_start]
        sesudah = sent_text[rel_end:]

        # 1. Penanda produk output tepat sebelum benda
        if _RE_OUTPUT_BEFORE.search(sebelum):
            return "ex:ProdukDaurUlang"

        # 2. Penyebutan deskriptif/evaluasi umum (bukan klaim komposisi/produk baru)
        if re.search(r"(?:cacat\s+produk|penggunaan\s+material|menelaah\s+[^.,;]*)\s*$", sebelum, re.IGNORECASE):
            return None

        # 3. Benda bersarang dengan resin (mis. "botol PET") pada posisi input
        for r in resin_in_sent:
            if ent["start_char"] <= r["start_char"] and r["end_char"] <= ent["end_char"]:
                return "ex:ContohSampahPlastik"

        # 4. Konstruksi eksplisit "<BENDA> terbuat dari / berbahan <RESIN>" atau "<RESIN> (<BENDA>)"
        for r in resin_in_sent:
            if r["start_char"] >= ent["end_char"]:
                antara = sent_text[rel_end : r["start_char"] - sent_start]
                if _RE_TERBUAT_BETWEEN.match(antara):
                    return "ex:ContohSampahPlastik"
            if ent["start_char"] >= r["end_char"]:
                antara_rev = sent_text[r["end_char"] - sent_start : rel_start]
                if re.match(r"^\s*\(\s*$", antara_rev):
                    return "ex:ContohSampahPlastik"

        # 5. Didahului kata kunci input (sampah/limbah/sisa/mengumpulkan/pengolahan)
        if _RE_INPUT_BEFORE.search(sebelum):
            return "ex:ContohSampahPlastik"

        if re.search(r"^\s*(?:yang\s+)?(?:terbuat|berbahan)", sesudah, re.IGNORECASE):
            return "ex:ContohSampahPlastik"

        return None

    def _cek_er_gate(self, ent: dict[str, Any]) -> tuple[bool, str | None]:
        """ER Verification Gate: hanya entitas berstatus terverifikasi yang boleh membentuk fakta."""
        er = ent["er"]
        st = er["status"]
        if st in ALLOWED_ER_STATUSES and er.get("uri"):
            return True, None
        if st in BLOCKED_ER_STATUSES:
            return False, f"Entitas '{ent['text']}' berstatus ER '{st}' (belum terverifikasi/ambigu)"
        return False, f"Entitas '{ent['text']}' berstatus ER '{st}' (di luar relasi operasional T-Box)"

    def _buat_rekaman_relasi(
        self,
        konteks_teks: str,
        subj_ent: dict[str, Any],
        subj_class: str,
        pred: str,
        obj_ent: dict[str, Any],
        obj_class: str,
        evidence: str,
        pred_pembanding: list[str] | None = None,
    ) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
        """Validasi satu kandidat triple terhadap T-Box, SBERT Serialization, dan ER Gate."""
        # 1. Validasi Domain & Range T-Box
        if pred in REASONER_ONLY_PROPERTIES or not self.tbox.cek_domain_range(pred, subj_class, obj_class):
            return None, {
                "subject_text": subj_ent["text"],
                "predicate": pred,
                "object_text": obj_ent["text"],
                "reason": f"Melanggar domain/range T-Box ({subj_class} -> {obj_class})",
            }

        # 2. Hitung skor SBERT Serialization (dibandingkan juga dengan predikat T-Box lain untuk log)
        cands_for_log = list(dict.fromkeys([pred] + (pred_pembanding or [])))
        _, _, ranking = self._skor_serialisasi(konteks_teks, subj_ent["text"], obj_ent["text"], cands_for_log)
        skor_terpilih = next(x["score"] for x in ranking if x["predicate"] == pred)
        serialisasi_terpilih = next(x["serialization"] for x in ranking if x["predicate"] == pred)

        # 3. ER Verification Gate (mencegah triple dari entitas ambigu/belum terverifikasi)
        ok_s, alasan_s = self._cek_er_gate(subj_ent)
        ok_o, alasan_o = self._cek_er_gate(obj_ent)
        if not ok_s or not ok_o:
            alasan = "; ".join(a for a in (alasan_s, alasan_o) if a)
            return None, {
                "subject_text": subj_ent["text"],
                "subject_uri_candidate": subj_ent["er"].get("uri"),
                "subject_er_status": subj_ent["er"]["status"],
                "predicate": pred,
                "object_text": obj_ent["text"],
                "object_uri_candidate": obj_ent["er"].get("uri"),
                "object_er_status": obj_ent["er"]["status"],
                "sbert_score": skor_terpilih,
                "serialization": serialisasi_terpilih,
                "evidence": evidence,
                "reason": f"DIBLOKIR oleh ER Verification Gate: {alasan}",
            }

        # 4. Validasi ambang skor Cosine Similarity SBERT
        if skor_terpilih < THRESH_RE_SBERT:
            return None, {
                "subject_text": subj_ent["text"],
                "predicate": pred,
                "object_text": obj_ent["text"],
                "sbert_score": skor_terpilih,
                "serialization": serialisasi_terpilih,
                "reason": f"Skor SBERT Serialization ({skor_terpilih}) di bawah ambang ({THRESH_RE_SBERT})",
            }

        s_uri = (
            _uri_sesuai_peran(subj_ent["er"]["uri"], subj_class)
            if subj_ent["label"] == "BENDA_PLASTIK"
            else subj_ent["er"]["uri"]
        )
        o_uri = (
            _uri_sesuai_peran(obj_ent["er"]["uri"], obj_class)
            if obj_ent["label"] == "BENDA_PLASTIK"
            else obj_ent["er"]["uri"]
        )

        return {
            "subject": s_uri,
            "subject_class": subj_class,
            "subject_text": subj_ent["text"],
            "predicate": pred,
            "object": o_uri,
            "object_class": obj_class,
            "object_text": obj_ent["text"],
            "sbert_score": skor_terpilih,
            "serialization": serialisasi_terpilih,
            "sbert_ranking": ranking,
            "evidence": evidence,
            "tbox_valid": True,
        }, None

    def extract_relations(
        self, segmen_text: str, sentences: list[str], entities_resolved: list[dict[str, Any]]
    ) -> dict[str, Any]:
        """Jalankan Relation Extraction pada satu segmen teks berbasis kalimat, T-Box, dan SBERT."""
        sent_objs = _pecah_kalimat_offset(segmen_text, sentences)
        valid_rels: list[dict[str, Any]] = []
        blocked_rels: list[dict[str, Any]] = []
        seen_valid: set[tuple[str, str, str]] = set()
        seen_blocked: set[tuple[str, str, str]] = set()

        def catat(rel, blk):
            if rel:
                k = (rel["subject"], rel["predicate"], rel["object"])
                if k not in seen_valid:
                    seen_valid.add(k)
                    valid_rels.append(rel)
            if blk:
                k = (blk.get("subject_text", ""), blk["predicate"], blk.get("object_text", ""))
                if k not in seen_blocked:
                    seen_blocked.add(k)
                    blocked_rels.append(blk)

        # Memori kalimat sebelumnya untuk resolusi anafora eksplisit ("Plastik tersebut", dll.)
        prev_resins: list[dict[str, Any]] = []
        prev_products: list[dict[str, Any]] = []

        for s_info in sent_objs:
            stxt = s_info["text"]
            s_start, s_end = s_info["start"], s_info["end"]
            s_ents = [e for e in entities_resolved if e["start_char"] >= s_start and e["end_char"] <= s_end]

            banks = [e for e in s_ents if e["label"] == "BANK_SAMPAH"]
            kecs = [e for e in s_ents if e["label"] == "KECAMATAN"]
            kotas = [e for e in s_ents if e["label"] == "KOTA"]
            resins = [e for e in s_ents if e["label"] in ("JENIS_PLASTIK", "KODE_RESIN")]
            proses = [e for e in s_ents if e["label"] == "PROSES_DAUR_ULANG"]
            bendas = [e for e in s_ents if e["label"] == "BENDA_PLASTIK"]

            # Klasifikasi peran setiap BENDA_PLASTIK dalam kalimat ini (input sampah vs output produk)
            inputs: list[dict[str, Any]] = []
            outputs: list[dict[str, Any]] = []
            for b in bendas:
                peran = self._klasifikasi_peran_benda(b, stxt, s_start, resins)
                if peran == "ex:ContohSampahPlastik":
                    inputs.append(b)
                elif peran == "ex:ProdukDaurUlang":
                    outputs.append(b)

            # 1. BankSampah --ex:beradaDiKecamatan--> Kecamatan
            for bs in banks:
                for kc in kecs:
                    catat(
                        *self._buat_rekaman_relasi(
                            stxt, bs, "ex:BankSampah", "ex:beradaDiKecamatan", kc, "ex:Kecamatan",
                            "Co-occurrence BankSampah & Kecamatan dalam kalimat",
                            ["ex:beradaDiKecamatan", "ex:menerimaJenisPlastik", "ex:dapatDiolahDengan"],
                        )
                    )

            # 2. Kecamatan --ex:bagianDariKota--> Kota
            for kc in kecs:
                for kt in kotas:
                    catat(
                        *self._buat_rekaman_relasi(
                            stxt, kc, "ex:Kecamatan", "ex:bagianDariKota", kt, "ex:Kota",
                            "Co-occurrence Kecamatan & Kota dalam kalimat",
                            ["ex:bagianDariKota", "ex:beradaDiKecamatan"],
                        )
                    )

            # 3. BankSampah --ex:menerimaJenisPlastik--> JenisPlastik (dengan Guardrail Negasi)
            if banks and resins and _RE_MENERIMA_TRIGGER.search(stxt):
                for bs in banks:
                    for rs in resins:
                        rel_pos = max(0, rs["start_char"] - s_start)
                        potongan = stxt[max(0, rel_pos - 35) : rel_pos]
                        if _RE_NEGASI_BEFORE.search(potongan):
                            catat(
                                None,
                                {
                                    "subject_text": bs["text"],
                                    "predicate": "ex:menerimaJenisPlastik",
                                    "object_text": rs["text"],
                                    "reason": "DIBLOKIR oleh Guardrail Negasi dalam klausa",
                                },
                            )
                            continue
                        catat(
                            *self._buat_rekaman_relasi(
                                stxt, bs, "ex:BankSampah", "ex:menerimaJenisPlastik", rs, "ex:JenisPlastik",
                                "Pemicu penerimaan bank sampah + JenisPlastik",
                                ["ex:menerimaJenisPlastik", "ex:beradaDiKecamatan", "ex:memilikiContohProduk"],
                            )
                        )

            # 4. ContohSampahPlastik --ex:terbuatDari--> JenisPlastik
            for inp in inputs:
                nested_r = [r for r in resins if inp["start_char"] <= r["start_char"] and r["end_char"] <= inp["end_char"]]
                if nested_r:
                    target_resins = nested_r
                    ev = "Entitas bersarang (BENDA_PLASTIK memuat JENIS_PLASTIK)"
                else:
                    target_resins = []
                    ev = ""
                    for r in resins:
                        if r["start_char"] >= inp["end_char"]:
                            antara = stxt[inp["end_char"] - s_start : r["start_char"] - s_start]
                            if _RE_TERBUAT_BETWEEN.match(antara):
                                target_resins = [r]
                                ev = f"Pola komposisi eksplisit ('{antara.strip()}')"
                                break
                    if not target_resins:
                        for r in reversed(resins):
                            if inp["start_char"] >= r["end_char"]:
                                antara = stxt[r["end_char"] - s_start : inp["start_char"] - s_start]
                                if re.match(r"^\s*\(\s*$", antara):
                                    target_resins = [r]
                                    ev = "Pola apositif kurung '<RESIN> (<BENDA>)'"
                                    break
                    if not target_resins:
                        kandidat_sebelum = [r for r in resins if r["end_char"] <= inp["start_char"]]
                        if kandidat_sebelum:
                            r_terdekat = kandidat_sebelum[-1]
                            antara = stxt[r_terdekat["end_char"] - s_start : inp["start_char"] - s_start]
                            if _RE_RESIN_TO_INPUT_BETWEEN.match(antara) and not _RE_PRODUK_TRIGGER.search(antara):
                                target_resins = [r_terdekat]
                                ev = "Klausa input terdekat antara JENIS_PLASTIK dan ContohSampahPlastik"

                for r in target_resins:
                    catat(
                        *self._buat_rekaman_relasi(
                            stxt, inp, "ex:ContohSampahPlastik", "ex:terbuatDari", r, "ex:JenisPlastik",
                            ev, ["ex:terbuatDari", "ex:memilikiContohProduk"],
                        )
                    )

            # 5. JenisPlastik --ex:dapatDiolahDengan--> ProsesDaurUlang
            if proses and _RE_PROSES_TRIGGER.search(stxt):
                target_resins = resins
                ev_proc = "Pemicu proses pengolahan dalam kalimat"
                if not target_resins and prev_resins and (_RE_ANAFORA_PLASTIK.search(stxt) or _RE_ANAFORA_PRODUK.search(stxt)):
                    target_resins = prev_resins
                    ev_proc = "Resolusi anafora lintas-kalimat ke JenisPlastik kalimat sebelumnya"
                for r in target_resins:
                    for pr in proses:
                        catat(
                            *self._buat_rekaman_relasi(
                                stxt, r, "ex:JenisPlastik", "ex:dapatDiolahDengan", pr, "ex:ProsesDaurUlang",
                                ev_proc, ["ex:dapatDiolahDengan", "ex:menghasilkanProduk", "ex:terbuatDari"],
                            )
                        )

            # 6. ProsesDaurUlang --ex:menghasilkanProduk--> ProdukDaurUlang
            if proses:
                target_outputs = outputs
                ev_out = "Proses menghasilkan/membentuk produk dalam kalimat"
                if not target_outputs and prev_products and (_RE_ANAFORA_PRODUK.search(stxt) or _RE_ANAFORA_PLASTIK.search(stxt)):
                    target_outputs = prev_products
                    ev_out = "Resolusi anafora lintas-kalimat ke ProdukDaurUlang kalimat sebelumnya"
                for pr in proses:
                    for out_b in target_outputs:
                        catat(
                            *self._buat_rekaman_relasi(
                                stxt, pr, "ex:ProsesDaurUlang", "ex:menghasilkanProduk", out_b, "ex:ProdukDaurUlang",
                                ev_out, ["ex:menghasilkanProduk", "ex:dapatDiolahDengan"],
                            )
                        )

            # 7. JenisPlastik --ex:memilikiContohProduk--> ProdukDaurUlang
            if outputs and resins and _RE_PRODUK_TRIGGER.search(stxt):
                for r in resins:
                    for out_b in outputs:
                        catat(
                            *self._buat_rekaman_relasi(
                                stxt, r, "ex:JenisPlastik", "ex:memilikiContohProduk", out_b, "ex:ProdukDaurUlang",
                                "Pemicu pembuatan/hasil produk daur ulang dari JenisPlastik",
                                ["ex:memilikiContohProduk", "ex:terbuatDari"],
                            )
                        )

            if resins:
                prev_resins = resins
            if outputs:
                prev_products = outputs

        return {
            "validated_relations": valid_rels,
            "blocked_relations": blocked_rels,
        }
