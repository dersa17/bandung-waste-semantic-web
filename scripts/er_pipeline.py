"""
Tahap 2 (Bagian 3) - Modul Entity Resolution (ER) berbasis SBERT & Cosine Similarity.

Memetakan entitas hasil NER (`outputs/ner_results.json`) ke URI standar pada A-Box
terstruktur (`data_abox_structured.ttl`, mengacu pada individu & `ex:search_terms`),
sekaligus melakukan Hybrid Discovery + deduplikasi entitas baru secara konsisten.

Menyediakan dua mode untuk evaluasi komparatif di BAB III (Bagian 3.2):
  1. `baseline_pure_sbert` : pencocokan langsung mention mentah -> A-Box via Cosine Similarity.
  2. `hybrid_er`           : SBERT Cosine Similarity + normalisasi ortografi/nama distingtif
                             + location blocking + resolusi definisional kontekstual
                             + ambiguitas/dual-signal guardrails.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import numpy as np
from rdflib import Graph, Namespace
from rdflib.namespace import RDF
from sentence_transformers import SentenceTransformer

ROOT = Path(__file__).resolve().parents[1]
ABOX_STRUCTURED_PATH = ROOT / "data_abox_structured.ttl"

EX = Namespace("https://example.org/daurulang#")
SCHEMA = Namespace("https://schema.org/")

SBERT_MODEL_ID = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"

# Ambang batas terkalibrasi (didokumentasikan di docs/tahap2_er.md)
THRESH_PLASTIK = 0.80
MARGIN_PLASTIK = 0.03
THRESH_WILAYAH = 0.85
MARGIN_WILAYAH = 0.05
THRESH_BANK_BLOCKED = 0.85
MARGIN_BANK_BLOCKED = 0.10
THRESH_BANK_UNBLOCKED = 0.90
THRESH_DUAL_SBERT = 0.85
THRESH_DUAL_LEXICAL = 0.60

# Stopword ringan untuk perhitungan token overlap pada Dual-Signal Verification
_STOPWORDS_ID = {"dengan", "dan", "atau", "dari", "di", "ke", "yang", "untuk", "pada", "dalam", "jenis"}

# Aturan normalisasi ortografi kimia serapan Indonesia -> standar Inggris (untuk SBERT)
_ORTOGRAFI_KIMIA = (
    (r"^poli", "poly"),
    (r"vinil", "vinyl"),
    (r"klorida$", "chloride"),
    (r"propilen(a)?$", "propylene"),
    (r"etilen(a)?$", "ethylene"),
    (r"st(i|e)r(i|e)na$", "styrene"),
    (r"karbonat$", "carbonate"),
    (r"^nilon$", "nylon"),
)


def slug_uri(teks: str) -> str:
    """Ubah frasa teks menjadi local name URI PascalCase aman (mis. 'daur ulang' -> 'DaurUlang')."""
    kata = re.findall(r"[A-Za-z0-9]+", teks)
    return "".join(k[:1].upper() + k[1:] for k in kata)


def normalisasi_ortografi_kimia(teks: str) -> str:
    """Normalisasi serapan kimia Indonesia -> Inggris agar skor SBERT konsisten."""
    s = teks.strip().lower()
    for pola, ganti in _ORTOGRAFI_KIMIA:
        s = re.sub(pola, ganti, s)
    # Pisahkan kata majemuk seperti 'polyvinylchloride' -> 'polyvinyl chloride'
    s = re.sub(r"vinylchloride$", "vinyl chloride", s)
    return s


def normalisasi_nama_bank(nama: str, kec_nama: str = "") -> str:
    """Hapus prefiks generik ('Bank Sampah', 'Induk', nama kecamatan) untuk mengatasi prefix dominance."""
    s = nama.lower()
    s = re.sub(r'["\']', " ", s)
    s = re.sub(r"\bbank\s+sampah\b", " ", s)
    s = re.sub(r"\b(induk|unit|bsu|bsi)\b", " ", s)
    s = re.sub(r"\bkecamatan\s+[a-z0-9\s]+$", " ", s)
    if kec_nama:
        s = re.sub(re.escape(kec_nama.lower()), " ", s)
        s = re.sub(re.escape(kec_nama.lower().replace(" ", "")), " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s or nama.lower().strip()


def token_overlap(a: str, b: str) -> float:
    """Jaccard overlap token (tanpa stopword) sebagai guardrail terhadap short-word anisotropy SBERT."""
    ta = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if w not in _STOPWORDS_ID}
    tb = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if w not in _STOPWORDS_ID}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class ABoxIndex:
    """Memuat seluruh individu & `ex:search_terms` dari data_abox_structured.ttl beserta embedding SBERT."""

    def __init__(self, model: SentenceTransformer, abox_path: Path = ABOX_STRUCTURED_PATH) -> None:
        self.model = model
        self.g = Graph().parse(abox_path, format="turtle")

        # 1. JenisPlastik: URI -> {kode_resin, name, search_terms}
        self.plastik_by_kode: dict[int, str] = {}
        self.plastik_exact: dict[str, str] = {}
        self.plastik_terms: list[tuple[str, str]] = []  # (uri_qname, term)
        for s in sorted(self.g.subjects(EX.kodeResin, None), key=str):
            qname = "ex:" + str(s).split("#")[-1]
            kode = int(self.g.value(s, EX.kodeResin))
            self.plastik_by_kode[kode] = qname

            istilah_set: set[str] = set()
            for p in (EX.search_terms, SCHEMA.name, SCHEMA.alternateName):
                for o in self.g.objects(s, p):
                    t = str(o).strip()
                    if t and t != "-":
                        istilah_set.add(t)
                        self.plastik_exact[t.lower()] = qname
            # Untuk embedding, kecualikan frasa gabungan "/" (sudah dipecah ke search_terms)
            for t in sorted(istilah_set):
                if "/" not in t:
                    self.plastik_terms.append((qname, t))
            self.plastik_terms.append((qname, f"kode resin {kode}"))

        # 2. Kota
        self.kota_cands: list[tuple[str, str]] = []
        for s in sorted(self.g.subjects(RDF.type, EX.Kota), key=str):
            qname = "ex:" + str(s).split("#")[-1]
            nama = str(self.g.value(s, SCHEMA.name)).strip()
            self.kota_cands.append((qname, f"Kota {nama}"))

        # 3. Kecamatan
        self.kec_cands: list[tuple[str, str, str]] = []  # (qname, "Kecamatan X", "X")
        for s in sorted(self.g.subjects(RDF.type, EX.Kecamatan), key=str):
            qname = "ex:" + str(s).split("#")[-1]
            nama = str(self.g.value(s, SCHEMA.name)).strip()
            self.kec_cands.append((qname, f"Kecamatan {nama}", nama))

        # 4. BankSampah
        self.bank_cands: list[dict[str, str]] = []
        for s in sorted(self.g.subjects(RDF.type, EX.BankSampah), key=str):
            qname = "ex:" + str(s).split("#")[-1]
            nama = str(self.g.value(s, SCHEMA.name)).strip()
            kec_uri = self.g.value(s, EX.beradaDiKecamatan)
            kec_qname = ("ex:" + str(kec_uri).split("#")[-1]) if kec_uri else ""
            kec_nama = str(self.g.value(kec_uri, SCHEMA.name)).strip() if kec_uri else ""
            self.bank_cands.append(
                {
                    "uri": qname,
                    "raw_name": nama,
                    "norm_name": normalisasi_nama_bank(nama, kec_nama),
                    "kec_uri": kec_qname,
                    "kec_name": kec_nama,
                }
            )

        # 5. ProdukDaurUlang
        self.produk_cands: list[tuple[str, str]] = []
        for s in sorted(self.g.subjects(RDF.type, EX.ProdukDaurUlang), key=str):
            qname = "ex:" + str(s).split("#")[-1]
            nama = str(self.g.value(s, SCHEMA.name)).strip()
            self.produk_cands.append((qname, nama))

        # Precompute embeddings (L2-normalized -> dot product == Cosine Similarity)
        self.emb_plastik = self._encode([t for _, t in self.plastik_terms])
        self.emb_kota = self._encode([t for _, t in self.kota_cands])
        self.emb_kec = self._encode([t for _, t, _ in self.kec_cands])
        self.emb_bank_raw = self._encode([b["raw_name"] for b in self.bank_cands])
        self.emb_bank_norm = self._encode([b["norm_name"] for b in self.bank_cands])
        self.emb_produk = self._encode([t.lower() for _, t in self.produk_cands])

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Hitung vektor embedding SBERT ternormalisasi L2 (sehingga dot product == Cosine Similarity)."""
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        return self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False)

    def _top_k_per_uri(
        self, query_text: str, cands: list[tuple[str, str]], emb_cands: np.ndarray, k: int = 3
    ) -> list[dict[str, Any]]:
        """Cari top-k URI kandidat berdasarkan skor Cosine Similarity tertinggi dari semua search_terms-nya."""
        emb_q = self._encode([query_text])[0]
        sims = emb_cands @ emb_q
        best_per_uri: dict[str, tuple[float, str]] = {}
        for idx, sc in enumerate(sims):
            uri, term = cands[idx]
            fsc = float(sc)
            if uri not in best_per_uri or fsc > best_per_uri[uri][0]:
                best_per_uri[uri] = (fsc, term)
        urut = sorted(best_per_uri.items(), key=lambda x: -x[1][0])[:k]
        return [{"uri": u, "score": round(v[0], 4), "matched_term": v[1]} for u, v in urut]

    def rank_plastik(self, text: str, k: int = 3) -> list[dict[str, Any]]:
        """Peringkatkan 7 individu JenisPlastik A-Box terhadap mention teks via SBERT."""
        return self._top_k_per_uri(text, self.plastik_terms, self.emb_plastik, k=k)

    def rank_kota(self, text: str, k: int = 3) -> list[dict[str, Any]]:
        """Peringkatkan individu Kota A-Box terhadap mention teks via SBERT."""
        return self._top_k_per_uri(text, self.kota_cands, self.emb_kota, k=k)

    def rank_kecamatan(self, text: str, k: int = 3) -> list[dict[str, Any]]:
        """Peringkatkan 29 individu Kecamatan A-Box terhadap mention teks via SBERT."""
        return self._top_k_per_uri(text, [(u, t) for u, t, _ in self.kec_cands], self.emb_kec, k=k)

    def rank_produk(self, text: str, k: int = 3) -> list[dict[str, Any]]:
        """Peringkatkan 18 individu ProdukDaurUlang A-Box (case-insensitive) via SBERT."""
        return self._top_k_per_uri(text.lower(), self.produk_cands, self.emb_produk, k=k)

    def rank_bank(
        self, text: str, pakai_norm: bool = True, kec_uri_filter: str | None = None, k: int = 4
    ) -> list[dict[str, Any]]:
        """
        Peringkatkan individu BankSampah A-Box via SBERT.
        Jika `kec_uri_filter` diisi, ruang pencarian dipersempit hanya ke kecamatan tersebut (Location Blocking).
        Jika `pakai_norm=True`, prefiks generik 'Bank Sampah' dihapus agar tidak mendominasi vektor.
        """
        if kec_uri_filter:
            indices = [i for i, b in enumerate(self.bank_cands) if b["kec_uri"] == kec_uri_filter]
        else:
            indices = list(range(len(self.bank_cands)))
        if not indices:
            return []

        kec_nama = ""
        if kec_uri_filter:
            kec_nama = next((kn for u, _, kn in self.kec_cands if u == kec_uri_filter), "")
        q = normalisasi_nama_bank(text, kec_nama) if pakai_norm else text
        emb_q = self._encode([q])[0]
        mat = self.emb_bank_norm[indices] if pakai_norm else self.emb_bank_raw[indices]
        sims = mat @ emb_q

        urut = np.argsort(-sims)[:k]
        hasil = []
        for pos in urut:
            b = self.bank_cands[indices[int(pos)]]
            hasil.append(
                {
                    "uri": b["uri"],
                    "score": round(float(sims[int(pos)]), 4),
                    "matched_term": b["raw_name"],
                    "norm_term": b["norm_name"],
                    "kec_uri": b["kec_uri"],
                    "kec_name": b["kec_name"],
                }
            )
        return hasil


class EntityResolver:
    """Menjalankan Entity Resolution Baseline (Pure SBERT) dan Hybrid ER."""

    def __init__(self, model_name: str = SBERT_MODEL_ID, abox_path: Path = ABOX_STRUCTURED_PATH) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = ABoxIndex(self.model, abox_path=abox_path)

        # Registri Hybrid Discovery untuk deduplikasi lintas-artikel (PROSES & BENDA baru)
        self._discovered: dict[str, list[dict[str, Any]]] = {
            "PROSES_DAUR_ULANG": [],
            "BENDA_PLASTIK": [],
        }

    def reset_discovery(self) -> None:
        """Kosongkan registri Hybrid Discovery (dipanggil sebelum pengujian independen seperti unseen holdout)."""
        self._discovered = {"PROSES_DAUR_ULANG": [], "BENDA_PLASTIK": []}

    # ------------------------------------------------------------------
    # Mode 1: Baseline Pure SBERT (tanpa blocking / guardrails / konteks)
    # ------------------------------------------------------------------
    def resolve_baseline_pure_sbert(self, text: str, label: str) -> dict[str, Any]:
        """Pembanding baseline: mencocokkan mention mentah langsung ke A-Box memakai Cosine Similarity murni."""
        if label in ("JENIS_PLASTIK", "KODE_RESIN"):
            top = self.index.rank_plastik(text, k=3)
            best = top[0]
            if best["score"] >= THRESH_PLASTIK:
                return {"uri": best["uri"], "status": "RESOLVED_SBERT", "score": best["score"], "top_candidates": top}
            return {"uri": None, "status": "UNRESOLVED", "score": best["score"], "top_candidates": top}

        if label == "KOTA":
            top = self.index.rank_kota(text, k=2)
            best = top[0]
            status = "RESOLVED_SBERT" if best["score"] >= THRESH_WILAYAH else "UNRESOLVED"
            return {"uri": best["uri"] if status != "UNRESOLVED" else None, "status": status, "score": best["score"], "top_candidates": top}

        if label == "KECAMATAN":
            top = self.index.rank_kecamatan(text, k=3)
            best = top[0]
            status = "RESOLVED_SBERT" if best["score"] >= THRESH_WILAYAH else "UNRESOLVED"
            return {"uri": best["uri"] if status != "UNRESOLVED" else None, "status": status, "score": best["score"], "top_candidates": top}

        if label == "BANK_SAMPAH":
            top = self.index.rank_bank(text, pakai_norm=False, kec_uri_filter=None, k=4)
            best = top[0]
            status = "RESOLVED_SBERT" if best["score"] >= THRESH_BANK_BLOCKED else "UNRESOLVED"
            return {"uri": best["uri"] if status != "UNRESOLVED" else None, "status": status, "score": best["score"], "top_candidates": top}

        if label == "BENDA_PLASTIK":
            top = self.index.rank_produk(text, k=3)
            best = top[0]
            if best["score"] >= THRESH_DUAL_SBERT:
                return {"uri": best["uri"], "status": "RESOLVED_SBERT", "score": best["score"], "top_candidates": top}
            return {"uri": f"ex:Benda_{slug_uri(text)}", "status": "NEW_ENTITY", "score": best["score"], "top_candidates": top}

        if label == "PROSES_DAUR_ULANG":
            return {"uri": f"ex:Proses_{slug_uri(text)}", "status": "NEW_ENTITY", "score": 0.0, "top_candidates": []}

        return {"uri": None, "status": "OUT_OF_ONTOLOGY_SCOPE", "score": 0.0, "top_candidates": []}

    # ------------------------------------------------------------------
    # Mode 2: Hybrid ER (SBERT + Normalisasi + Blocking + Konteks + Guardrails)
    # ------------------------------------------------------------------
    def _ekstrak_konteks_definisional(
        self, segmen_text: str, entitas_segmen: list[dict[str, Any]], resolved_awal: dict[int, dict[str, Any]]
    ) -> dict[int, tuple[str, str, str]]:
        """
        Deteksi hubungan definisional/sinonim & keanggotaan kategori eksplisit di dalam teks,
        mis.:
          - 'HDPE memiliki sebutan PE-HD', 'PVC dapat ditulis V', 'LDPE disebut pula PE-LD'
          - 'Kode 7 untuk OTHER. ... kategori ini, yaitu SAN, ABS, PC, dan nylon'
          - 'Kategori Other mencakup antara lain PC, SAN, ABS, dan nilon'
        Mengembalikan map: index_entitas -> (target_uri, status, alasan).
        """
        hasil: dict[int, tuple[str, str, str]] = {}
        plastik_idx = [
            i for i, e in enumerate(entitas_segmen) if e["label"] in ("JENIS_PLASTIK", "KODE_RESIN")
        ]

        # 1. Pola sinonim langsung bersebelahan: <A> (memiliki sebutan|dapat ditulis|disebut pula|juga dikenal sebagai) <B>
        pola_sinonim = re.compile(
            r"^\s*(?:memiliki\s+sebutan|dapat\s+ditulis|disebut\s+pula|juga\s+dikenal\s+sebagai|atau)\s*$",
            re.IGNORECASE,
        )
        for pos in range(len(plastik_idx) - 1):
            i1, i2 = plastik_idx[pos], plastik_idx[pos + 1]
            e1, e2 = entitas_segmen[i1], entitas_segmen[i2]
            antara = segmen_text[e1["end_char"] : e2["start_char"]]
            if pola_sinonim.match(antara):
                r1 = resolved_awal.get(i1, {})
                r2 = resolved_awal.get(i2, {})
                if r1.get("uri") and not r2.get("uri"):
                    hasil[i2] = (
                        r1["uri"],
                        "RESOLVED_CONTEXT_SYNONYM",
                        f"Sinonim definisional dari '{e1['text']}' ({antara.strip()})",
                    )
                elif r2.get("uri") and not r1.get("uri"):
                    hasil[i1] = (
                        r2["uri"],
                        "RESOLVED_CONTEXT_SYNONYM",
                        f"Sinonim definisional dari '{e2['text']}' ({antara.strip()})",
                    )

        # 2. Pola enumerasi anggota kategori (mis. Kode 7 / Other mencakup PC, SAN, ABS, nilon)
        pola_kat = re.search(
            r"(?:kategori\s+(?:ini|other)\s*,?\s*(?:yaitu|mencakup)|termasuk\s+dalam\s+kategori\s+ini\s*,?\s*yaitu)",
            segmen_text,
            re.IGNORECASE,
        )
        if pola_kat:
            # Cari URI kategori induk (Other) yang muncul sebelum atau di dalam frasa pola_kat
            uri_induk = None
            for i in plastik_idx:
                if entitas_segmen[i]["start_char"] <= pola_kat.end():
                    r = resolved_awal.get(i, {})
                    if r.get("uri") == "ex:JenisPlastik_Other":
                        uri_induk = r["uri"]
            if uri_induk:
                for i in plastik_idx:
                    e = entitas_segmen[i]
                    if e["start_char"] >= pola_kat.end() and not resolved_awal.get(i, {}).get("uri"):
                        hasil[i] = (
                            uri_induk,
                            "RESOLVED_CATEGORY_MEMBER",
                            f"Anggota sub-polimer kategori {uri_induk} berdasarkan enumerasi eksplisit di teks",
                        )
        return hasil

    def _dedup_or_discover(self, text: str, label: str) -> dict[str, Any]:
        """Hybrid Discovery + Cross-Mention Deduplication berbasis Dual-Signal (SBERT + lexical)."""
        daftar = self._discovered[label]
        emb_q = self.model.encode([text], normalize_embeddings=True, show_progress_bar=False)[0]

        best_match = None
        best_score = -1.0
        best_lex = 0.0
        for item in daftar:
            sc = float(emb_q @ item["embedding"])
            lex = token_overlap(text, item["canonical_text"])
            if sc > best_score:
                best_score = sc
                best_lex = lex
                best_match = item

        if best_match is not None and best_score >= THRESH_DUAL_SBERT and best_lex >= THRESH_DUAL_LEXICAL:
            return {
                "uri": best_match["uri"],
                "status": "NEW_ENTITY_DEDUPLICATED",
                "method": "SBERT+LEXICAL_DEDUP",
                "sbert_score": round(best_score, 4),
                "lexical_overlap": round(best_lex, 4),
                "matched_term": best_match["canonical_text"],
                "note": f"Disederhanakan ke entitas baru kanonik '{best_match['canonical_text']}'",
            }

        prefix = "ex:Proses_" if label == "PROSES_DAUR_ULANG" else "ex:Benda_"
        teks_slug = re.sub(r"\bdengan\b", " ", text, flags=re.IGNORECASE) if label == "PROSES_DAUR_ULANG" else text
        uri_baru = f"{prefix}{slug_uri(teks_slug)}"
        daftar.append({"uri": uri_baru, "canonical_text": text, "embedding": emb_q})
        return {
            "uri": uri_baru,
            "status": "NEW_ENTITY_DISCOVERED",
            "method": "HYBRID_DISCOVERY",
            "sbert_score": round(best_score, 4) if best_match is not None else 0.0,
            "lexical_overlap": round(best_lex, 4) if best_match is not None else 0.0,
            "matched_term": None,
            "note": "Entitas baru di luar A-Box terstruktur (kandidat A-Box teks)",
        }

    def resolve_segment_hybrid(
        self, segmen_text: str, entitas_segmen: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Jalankan Hybrid ER pada satu segmen teks dengan memanfaatkan konteks antar-entitas."""
        hasil_per_idx: dict[int, dict[str, Any]] = {}

        # Tahap 1: Resolve KOTA & KECAMATAN terlebih dahulu agar bisa menjadi Location Block bagi BANK_SAMPAH
        kec_terdeteksi: list[str] = []
        for idx, ent in enumerate(entitas_segmen):
            teks, lbl = ent["text"], ent["label"]
            if lbl == "KOTA":
                top = self.index.rank_kota(teks, k=2)
                best = top[0]
                exact = best["score"] >= 0.9999
                hasil_per_idx[idx] = {
                    "uri": best["uri"] if best["score"] >= THRESH_WILAYAH else None,
                    "status": "RESOLVED_ABOX_EXACT" if exact else ("RESOLVED_SBERT" if best["score"] >= THRESH_WILAYAH else "UNRESOLVED"),
                    "method": "EXACT_ABOX" if exact else "SBERT_COSINE",
                    "sbert_score": best["score"],
                    "matched_term": best["matched_term"],
                    "top_candidates": top,
                }
            elif lbl == "KECAMATAN":
                top = self.index.rank_kecamatan(teks, k=3)
                best = top[0]
                margin = best["score"] - (top[1]["score"] if len(top) > 1 else 0.0)
                if best["score"] >= THRESH_WILAYAH and margin >= MARGIN_WILAYAH:
                    exact = best["score"] >= 0.9999
                    hasil_per_idx[idx] = {
                        "uri": best["uri"],
                        "status": "RESOLVED_ABOX_EXACT" if exact else "RESOLVED_SBERT",
                        "method": "EXACT_ABOX" if exact else "SBERT_COSINE",
                        "sbert_score": best["score"],
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top,
                    }
                    kec_terdeteksi.append(best["uri"])
                else:
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "UNRESOLVED_AMBIGUOUS",
                        "method": "SBERT_COSINE",
                        "sbert_score": best["score"],
                        "margin": round(margin, 4),
                        "top_candidates": top,
                    }

        kec_block = kec_terdeteksi[0] if len(set(kec_terdeteksi)) == 1 else None

        # Tahap 2: Resolve KODE_RESIN & JENIS_PLASTIK (exact + SBERT + ortografi kimia)
        for idx, ent in enumerate(entitas_segmen):
            teks, lbl = ent["text"], ent["label"]
            if lbl == "KODE_RESIN":
                m = re.search(r"([1-7])", teks)
                top_sbert = self.index.rank_plastik(teks, k=3)
                if m and int(m.group(1)) in self.index.plastik_by_kode:
                    kode = int(m.group(1))
                    uri = self.index.plastik_by_kode[kode]
                    hasil_per_idx[idx] = {
                        "uri": uri,
                        "status": "RESOLVED_ABOX_EXACT",
                        "method": "KODE_RESIN_LOOKUP",
                        "sbert_score": top_sbert[0]["score"],
                        "matched_term": f"ex:kodeResin {kode}",
                        "top_candidates": top_sbert,
                        "note": "Dicocokkan eksak ke properti ex:kodeResin (menghindari kekeliruan digit SBERT)",
                    }
                else:
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "UNRESOLVED",
                        "method": "KODE_RESIN_LOOKUP",
                        "sbert_score": top_sbert[0]["score"],
                        "top_candidates": top_sbert,
                    }

            elif lbl == "JENIS_PLASTIK":
                # 2a. Exact lookup di ex:search_terms / schema:name / alternateName A-Box
                if teks.lower() in self.index.plastik_exact:
                    uri = self.index.plastik_exact[teks.lower()]
                    top = self.index.rank_plastik(teks, k=3)
                    hasil_per_idx[idx] = {
                        "uri": uri,
                        "status": "RESOLVED_ABOX_EXACT",
                        "method": "EXACT_SEARCH_TERMS",
                        "sbert_score": 1.0,
                        "matched_term": teks,
                        "top_candidates": top,
                    }
                    continue

                # 2b. SBERT Cosine Similarity (mentah & normalisasi ortografi kimia Indonesia -> Inggris)
                top_raw = self.index.rank_plastik(teks, k=3)
                norm_kimia = normalisasi_ortografi_kimia(teks)
                pakai_norm = norm_kimia != teks.lower()
                top_use = self.index.rank_plastik(norm_kimia, k=3) if pakai_norm else top_raw

                best = top_use[0]
                second = top_use[1] if len(top_use) > 1 else {"score": 0.0}
                margin = best["score"] - second["score"]

                if best["score"] >= THRESH_PLASTIK and margin >= MARGIN_PLASTIK:
                    hasil_per_idx[idx] = {
                        "uri": best["uri"],
                        "status": "RESOLVED_SBERT",
                        "method": "SBERT_ORTOGRAFI_KIMIA" if pakai_norm else "SBERT_COSINE",
                        "sbert_score": best["score"],
                        "raw_sbert_score": top_raw[0]["score"],
                        "normalized_query": norm_kimia if pakai_norm else None,
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top_use,
                    }
                elif best["score"] >= THRESH_PLASTIK and margin < MARGIN_PLASTIK:
                    # Guardrail ambiguitas! Contoh nyata: 'polietilen' -> 'polyethylene'
                    # memiliki skor hampir identik ke HDPE dan LDPE!
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "UNRESOLVED_AMBIGUOUS",
                        "method": "SBERT_AMBIGUITY_GUARDRAIL",
                        "sbert_score": best["score"],
                        "raw_sbert_score": top_raw[0]["score"],
                        "normalized_query": norm_kimia if pakai_norm else None,
                        "margin": round(margin, 4),
                        "matched_term": None,
                        "top_candidates": top_use,
                        "note": (
                            f"Ambigu (margin={margin:.4f} < {MARGIN_PLASTIK}): "
                            f"{top_use[0]['uri']} ({top_use[0]['score']}) vs "
                            f"{top_use[1]['uri']} ({top_use[1]['score']}); tidak dipetakan paksa tanpa konteks."
                        ),
                    }
                else:
                    # Belum terpecahkan oleh SBERT -> akan dicek di Tahap 3 (konteks definisional)
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "UNRESOLVED_PENDING_CONTEXT",
                        "method": "SBERT_BELOW_THRESHOLD",
                        "sbert_score": best["score"],
                        "raw_sbert_score": top_raw[0]["score"],
                        "margin": round(margin, 4),
                        "matched_term": None,
                        "top_candidates": top_use,
                    }

        # Tahap 3: Resolusi kontekstual definisional untuk JENIS_PLASTIK yang masih pending
        konteks_map = self._ekstrak_konteks_definisional(segmen_text, entitas_segmen, hasil_per_idx)
        for idx, (uri_ctx, status_ctx, alasan_ctx) in konteks_map.items():
            prev = hasil_per_idx[idx]
            prev["uri"] = uri_ctx
            prev["status"] = status_ctx
            prev["method"] = "CONTEXT_DEFINITIONAL"
            prev["note"] = alasan_ctx

        # Finalisasi sisa JENIS_PLASTIK yang tidak ter-resolve (mis. 'styrofoam' -> sub-jenis, bukan seluruh PS)
        for idx, ent in enumerate(entitas_segmen):
            if ent["label"] == "JENIS_PLASTIK" and hasil_per_idx[idx]["status"] == "UNRESOLVED_PENDING_CONTEXT":
                hasil_per_idx[idx]["status"] = "UNRESOLVED_SUBTYPE"
                hasil_per_idx[idx]["note"] = (
                    "Skor SBERT di bawah ambang dan bukan sinonim penuh 7 resin utama "
                    "(mis. sub-jenis/produk polimer seperti styrofoam tidak disamakan penuh dengan seluruh kelas PS)."
                )

        # Tahap 4: Resolve BANK_SAMPAH (Location Blocking + Prefix Stripping + Verifikasi Ambiguitas)
        for idx, ent in enumerate(entitas_segmen):
            if ent["label"] != "BANK_SAMPAH":
                continue
            teks = ent["text"]
            top = self.index.rank_bank(teks, pakai_norm=True, kec_uri_filter=kec_block, k=4)
            top_raw = self.index.rank_bank(teks, pakai_norm=False, kec_uri_filter=None, k=3)
            best = top[0]
            second = top[1] if len(top) > 1 else {"score": 0.0}
            margin = best["score"] - second["score"]

            if kec_block:
                exact_unik = best["score"] >= 0.9999 and second["score"] < 0.9999
                if exact_unik or (best["score"] >= THRESH_BANK_BLOCKED and margin >= MARGIN_BANK_BLOCKED):
                    hasil_per_idx[idx] = {
                        "uri": best["uri"],
                        "status": "RESOLVED_SBERT_BLOCKED",
                        "method": f"LOCATION_BLOCK({kec_block})+PREFIX_NORM+SBERT",
                        "sbert_score": best["score"],
                        "raw_sbert_score": top_raw[0]["score"],
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top,
                        "note": f"Cocok dalam blok lokasi {kec_block} (raw A-Box: '{best['matched_term']}')",
                    }
                else:
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "NEW_ENTITY_BANK_SAMPAH",
                        "method": f"LOCATION_BLOCK({kec_block})+SBERT",
                        "sbert_score": best["score"],
                        "margin": round(margin, 4),
                        "top_candidates": top,
                    }
            else:
                # Tidak ada kecamatan di teks: cek apakah ada >1 bank sampah se-kota mengandung kata distingtif
                norm_q = normalisasi_nama_bank(teks)
                kandidat_leksikal = [
                    b for b in self.index.bank_cands if norm_q and norm_q in b["raw_name"].lower()
                ]
                if best["score"] >= THRESH_BANK_UNBLOCKED and len(kandidat_leksikal) > 1:
                    hasil_per_idx[idx] = {
                        "uri": best["uri"],
                        "status": "CANDIDATE_REVIEW",
                        "method": "PREFIX_NORM+SBERT+CITY_AMBIGUITY_CHECK",
                        "sbert_score": best["score"],
                        "raw_sbert_score": top_raw[0]["score"],
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top,
                        "lexical_matches_in_city": [
                            {"uri": b["uri"], "name": b["raw_name"], "kecamatan": b["kec_name"]}
                            for b in kandidat_leksikal
                        ],
                        "note": (
                            f"Kandidat teratas {best['uri']} ('{best['matched_term']}'), namun teks tidak menyebut "
                            f"kecamatan dan ditemukan {len(kandidat_leksikal)} bank sampah memuat '{norm_q}' di Kota Bandung; "
                            "ditandai perlu verifikasi identitas."
                        ),
                    }
                elif best["score"] >= THRESH_BANK_UNBLOCKED and margin >= MARGIN_BANK_BLOCKED:
                    hasil_per_idx[idx] = {
                        "uri": best["uri"],
                        "status": "RESOLVED_SBERT",
                        "method": "PREFIX_NORM+SBERT",
                        "sbert_score": best["score"],
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top,
                    }
                else:
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "NEW_ENTITY_BANK_SAMPAH",
                        "method": "PREFIX_NORM+SBERT",
                        "sbert_score": best["score"],
                        "margin": round(margin, 4),
                        "top_candidates": top,
                    }

        # Tahap 5: PROSES_DAUR_ULANG, BENDA_PLASTIK, ORGANISASI
        for idx, ent in enumerate(entitas_segmen):
            teks, lbl = ent["text"], ent["label"]
            if lbl == "PROSES_DAUR_ULANG":
                hasil_per_idx[idx] = self._dedup_or_discover(teks, "PROSES_DAUR_ULANG")

            elif lbl == "BENDA_PLASTIK":
                # Cek dulu ke 18 ex:ProdukDaurUlang A-Box dengan Dual-Signal Verification
                top_p = self.index.rank_produk(teks, k=2)
                best_p = top_p[0]
                lex_p = token_overlap(teks, best_p["matched_term"])
                if best_p["score"] >= THRESH_DUAL_SBERT and lex_p >= THRESH_DUAL_LEXICAL:
                    hasil_per_idx[idx] = {
                        "uri": best_p["uri"],
                        "status": "RESOLVED_SBERT",
                        "method": "SBERT+LEXICAL_ABOX_PRODUK",
                        "sbert_score": best_p["score"],
                        "lexical_overlap": round(lex_p, 4),
                        "matched_term": best_p["matched_term"],
                        "top_candidates": top_p,
                    }
                else:
                    disc = self._dedup_or_discover(teks, "BENDA_PLASTIK")
                    disc["abox_produk_top"] = top_p
                    disc["abox_produk_lexical"] = round(lex_p, 4)
                    hasil_per_idx[idx] = disc

            elif lbl == "ORGANISASI":
                hasil_per_idx[idx] = {
                    "uri": None,
                    "status": "OUT_OF_ONTOLOGY_SCOPE",
                    "method": "SCOPE_FILTER",
                    "sbert_score": 0.0,
                    "note": "Lembaga/organisasi non-bank-sampah (konteks sumber, tidak dipetakan ke ex:BankSampah).",
                }

        # Susun output berurutan
        keluaran: list[dict[str, Any]] = []
        for idx, ent in enumerate(entitas_segmen):
            keluaran.append(
                {
                    "text": ent["text"],
                    "label": ent["label"],
                    "start_char": ent["start_char"],
                    "end_char": ent["end_char"],
                    "ner_sources": ent["sources"],
                    "baseline_pure_sbert": self.resolve_baseline_pure_sbert(ent["text"], ent["label"]),
                    "hybrid_er": hasil_per_idx[idx],
                }
            )
        return keluaran
