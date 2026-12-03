"""
===============================================================================
TAHAP 2 (BAGIAN 3) — MODUL ENTITY RESOLUTION (ER)
(Sentence-BERT & Cosine Similarity + Guardrails Anti-Salah-Pemetaan)
===============================================================================

Tujuan Modul:
  Memetakan variasi istilah, singkatan, dan sinonim hasil NER ke satu URI
  standar pada A-Box terstruktur (`data_abox_structured.ttl`, mengacu pada
  individu & `ex:search_terms`), serta melakukan deduplikasi entitas baru
  (Hybrid Discovery) agar tidak terbentuk triples kotor.

Mekanisme Utama:
  1. Indeks embedding SBERT (`paraphrase-multilingual-MiniLM-L12-v2`) yang
     dibangun dinamis dari `data_abox_structured.ttl` via RDFLib.
  2. Pencocokan semantik dengan Cosine Similarity (dot product vektor L2).
  3. Mekanisme pengaman yang diperlukan untuk mencegah kesalahan pemetaan:
     - Lookup eksak `ex:kodeResin` untuk angka resin 1–7 (mencegah kekeliruan digit SBERT).
     - Normalisasi ortografi kimia Indonesia -> Inggris (`polipropilen` -> `polypropylene`)
       serta margin ambiguitas (menolak pemetaan paksa pada istilah payung `polietilen`).
     - Resolusi konteks definisional di dalam kalimat (`PE-HD`, `V`, `PE-LD`, kategori `Other`).
     - Location Blocking + penghapusan prefiks generik `"Bank Sampah"` + deteksi ambiguitas
       nama bank sampah lintas kecamatan (`CANDIDATE_REVIEW` untuk `Bank Sampah Resik`).
     - Dual-Signal Verification (SBERT + token overlap) untuk mencegah *false merge*
       pada benda/proses plastik pendek sambil tetap mendeduplikasi variasi frasa yang sama.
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

# Ambang batas Cosine Similarity & margin pembeda kandidat teratas vs kedua
THRESH_PLASTIK = 0.80
MARGIN_PLASTIK = 0.03
THRESH_WILAYAH = 0.85
MARGIN_WILAYAH = 0.05
THRESH_BANK_BLOCKED = 0.85
MARGIN_BANK_BLOCKED = 0.10
THRESH_BANK_UNBLOCKED = 0.90
THRESH_DUAL_SBERT = 0.85
THRESH_DUAL_LEXICAL = 0.60

# Stopword ringan untuk perhitungan token overlap pada benda & proses baru
_STOPWORDS_ID = {"dengan", "dan", "atau", "dari", "di", "ke", "yang", "untuk", "pada", "dalam", "jenis"}

# Aturan normalisasi ortografi kimia serapan Indonesia -> Inggris agar embedding SBERT konsisten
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
    """Normalisasi serapan kimia Indonesia -> Inggris (mis. 'polisterina' -> 'polystyrene')."""
    s = teks.strip().lower()
    for pola, ganti in _ORTOGRAFI_KIMIA:
        s = re.sub(pola, ganti, s)
    s = re.sub(r"vinylchloride$", "vinyl chloride", s)
    return s


def normalisasi_nama_bank(nama: str, kec_nama: str = "") -> str:
    """Hapus prefiks generik ('Bank Sampah', 'Induk', nama kecamatan) agar tidak mendominasi vektor."""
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
    """Jaccard overlap token (tanpa stopword) sebagai pengaman terhadap kemiripan palsu kata pendek."""
    ta = {w for w in re.findall(r"[a-z0-9]+", a.lower()) if w not in _STOPWORDS_ID}
    tb = {w for w in re.findall(r"[a-z0-9]+", b.lower()) if w not in _STOPWORDS_ID}
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


class ABoxIndex:
    """Memuat seluruh individu & `ex:search_terms` dari `data_abox_structured.ttl` beserta vektor SBERT."""

    def __init__(self, model: SentenceTransformer, abox_path: Path = ABOX_STRUCTURED_PATH) -> None:
        self.model = model
        self.g = Graph().parse(abox_path, format="turtle")

        # 1. JenisPlastik (7 resin) beserta seluruh `ex:search_terms`, `schema:name`, `schema:alternateName`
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

        # 3. Kecamatan (29 kecamatan Bandung)
        self.kec_cands: list[tuple[str, str, str]] = []  # (qname, "Kecamatan X", "X")
        for s in sorted(self.g.subjects(RDF.type, EX.Kecamatan), key=str):
            qname = "ex:" + str(s).split("#")[-1]
            nama = str(self.g.value(s, SCHEMA.name)).strip()
            self.kec_cands.append((qname, f"Kecamatan {nama}", nama))

        # 4. BankSampah (435 bank sampah + lokasi kecamatan untuk Location Blocking)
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

        # 5. ProdukDaurUlang (18 produk dari katalog plastik)
        self.produk_cands: list[tuple[str, str]] = []
        for s in sorted(self.g.subjects(RDF.type, EX.ProdukDaurUlang), key=str):
            qname = "ex:" + str(s).split("#")[-1]
            nama = str(self.g.value(s, SCHEMA.name)).strip()
            self.produk_cands.append((qname, nama))

        # Hitung seluruh vektor embedding L2-normalized di awal (dot product == Cosine Similarity)
        self.emb_plastik = self._encode([t for _, t in self.plastik_terms])
        self.emb_kota = self._encode([t for _, t in self.kota_cands])
        self.emb_kec = self._encode([t for _, t, _ in self.kec_cands])
        self.emb_bank_norm = self._encode([b["norm_name"] for b in self.bank_cands])
        self.emb_produk = self._encode([t.lower() for _, t in self.produk_cands])

    def _encode(self, texts: list[str]) -> np.ndarray:
        """Encode daftar teks menjadi vektor SBERT ternormalisasi L2."""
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

    def rank_kota(self, text: str, k: int = 2) -> list[dict[str, Any]]:
        """Peringkatkan individu Kota A-Box terhadap mention teks via SBERT."""
        return self._top_k_per_uri(text, self.kota_cands, self.emb_kota, k=k)

    def rank_kecamatan(self, text: str, k: int = 3) -> list[dict[str, Any]]:
        """Peringkatkan 29 individu Kecamatan A-Box terhadap mention teks via SBERT."""
        return self._top_k_per_uri(text, [(u, t) for u, t, _ in self.kec_cands], self.emb_kec, k=k)

    def rank_produk(self, text: str, k: int = 3) -> list[dict[str, Any]]:
        """Peringkatkan 18 individu ProdukDaurUlang A-Box (case-insensitive) via SBERT."""
        return self._top_k_per_uri(text.lower(), self.produk_cands, self.emb_produk, k=k)

    def rank_bank(
        self, text: str, kec_uri_filter: str | None = None, k: int = 4
    ) -> list[dict[str, Any]]:
        """
        Peringkatkan individu BankSampah A-Box via SBERT dengan normalisasi nama distingtif
        dan Location Blocking (jika kecamatan disebut di dalam segmen yang sama).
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
        q = normalisasi_nama_bank(text, kec_nama)
        emb_q = self._encode([q])[0]
        sims = self.emb_bank_norm[indices] @ emb_q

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
    """Menjalankan Entity Resolution berbasis SBERT & Cosine Similarity terhadap A-Box terstruktur."""

    def __init__(self, model_name: str = SBERT_MODEL_ID, abox_path: Path = ABOX_STRUCTURED_PATH) -> None:
        self.model_name = model_name
        self.model = SentenceTransformer(model_name)
        self.index = ABoxIndex(self.model, abox_path=abox_path)

        # Registri entitas baru lintas-segmen agar variasi frasa yang sama mendapat satu URI unik
        self._discovered: dict[str, list[dict[str, Any]]] = {
            "PROSES_DAUR_ULANG": [],
            "BENDA_PLASTIK": [],
        }

    def reset_discovery(self) -> None:
        """Kosongkan registri entitas baru (berguna saat menjalankan demo teks independen)."""
        self._discovered = {"PROSES_DAUR_ULANG": [], "BENDA_PLASTIK": []}

    def hitung_kemiripan_pasangan(self, teks_a: str, teks_b: str) -> float:
        """Hitung skor Cosine Similarity SBERT langsung antara dua istilah teks."""
        emb = self.model.encode([teks_a, teks_b], normalize_embeddings=True, show_progress_bar=False)
        return round(float(emb[0] @ emb[1]), 4)

    def _ekstrak_konteks_definisional(
        self, segmen_text: str, entitas_segmen: list[dict[str, Any]], resolved_awal: dict[int, dict[str, Any]]
    ) -> dict[int, tuple[str, str, str]]:
        """
        Deteksi hubungan definisional/sinonim & anggota kategori eksplisit di dalam kalimat, mis.:
          - 'HDPE memiliki sebutan PE-HD', 'PVC dapat ditulis V', 'LDPE disebut pula PE-LD'
          - 'Kode 7 untuk OTHER. ... kategori ini, yaitu SAN, ABS, PC, dan nylon'
        """
        hasil: dict[int, tuple[str, str, str]] = {}
        plastik_idx = [
            i for i, e in enumerate(entitas_segmen) if e["label"] in ("JENIS_PLASTIK", "KODE_RESIN")
        ]

        # 1. Pola sinonim langsung bersebelahan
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
        """Hybrid Discovery + deduplikasi entitas baru berbasis Dual-Signal (SBERT + lexical overlap)."""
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
                "note": f"Disatukan ke entitas baru kanonik '{best_match['canonical_text']}'",
            }

        prefix = "ex:Proses_" if label == "PROSES_DAUR_ULANG" else "ex:Benda_"
        teks_slug = re.sub(r"\bdengan\b", " ", text, flags=re.IGNORECASE) if label == "PROSES_DAUR_ULANG" else text
        uri_baru = f"{prefix}{slug_uri(teks_slug)}"
        daftar.append({"uri": uri_baru, "canonical_text": text, "embedding": emb_q})
        return {
            "uri": uri_baru,
            "status": "NEW_ENTITY_DISCOVERED",
            "method": "NEW_ENTITY_DISCOVERY",
            "sbert_score": round(best_score, 4) if best_match is not None else 0.0,
            "lexical_overlap": round(best_lex, 4) if best_match is not None else 0.0,
            "matched_term": None,
            "note": "Entitas baru di luar A-Box terstruktur (kandidat A-Box teks)",
        }

    def resolve_segment(
        self, segmen_text: str, entitas_segmen: list[dict[str, Any]]
    ) -> list[dict[str, Any]]:
        """Jalankan Entity Resolution pada satu segmen teks beserta konteks antar-entitasnya."""
        hasil_per_idx: dict[int, dict[str, Any]] = {}

        # Tahap 1: Resolve KOTA & KECAMATAN lebih dulu untuk Location Blocking BANK_SAMPAH
        kec_terdeteksi: list[tuple[int, int, str]] = []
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
                    kec_terdeteksi.append((ent["start_char"], ent["end_char"], best["uri"]))
                else:
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "UNRESOLVED_AMBIGUOUS",
                        "method": "SBERT_COSINE",
                        "sbert_score": best["score"],
                        "margin": round(margin, 4),
                        "top_candidates": top,
                    }

        kec_unik_segmen = {u for _, _, u in kec_terdeteksi}
        kec_block_segmen = next(iter(kec_unik_segmen)) if len(kec_unik_segmen) == 1 else None

        # Batas rentang kalimat untuk Location Blocking per kalimat (mendukung paragraf multi-kecamatan)
        rentang_kalimat: list[tuple[int, int]] = []
        pos_awal = 0
        for m_end in re.finditer(r"[.!?]+(?:\s+|$)", segmen_text):
            rentang_kalimat.append((pos_awal, m_end.end()))
            pos_awal = m_end.end()
        if pos_awal < len(segmen_text):
            rentang_kalimat.append((pos_awal, len(segmen_text)))

        def _kec_untuk_posisi(char_pos: int) -> str | None:
            for s_start, s_end in rentang_kalimat:
                if s_start <= char_pos < s_end:
                    kec_kal = {u for ks, _, u in kec_terdeteksi if s_start <= ks < s_end}
                    if len(kec_kal) == 1:
                        return next(iter(kec_kal))
                    break
            return kec_block_segmen

        # Tahap 2: Resolve KODE_RESIN & JENIS_PLASTIK (exact search_terms + SBERT + ortografi kimia)
        for idx, ent in enumerate(entitas_segmen):
            teks, lbl = ent["text"], ent["label"]
            if lbl == "KODE_RESIN":
                m = re.search(r"([1-7])", teks)
                top_sbert = self.index.rank_plastik(teks, k=3)
                if m and int(m.group(1)) in self.index.plastik_by_kode:
                    kode = int(m.group(1))
                    hasil_per_idx[idx] = {
                        "uri": self.index.plastik_by_kode[kode],
                        "status": "RESOLVED_ABOX_EXACT",
                        "method": "KODE_RESIN_LOOKUP",
                        "sbert_score": top_sbert[0]["score"],
                        "matched_term": f"ex:kodeResin {kode}",
                        "top_candidates": top_sbert,
                        "note": "Dicocokkan eksak ke properti ex:kodeResin (mencegah kekeliruan digit SBERT)",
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
                # 2a. Exact lookup pada ex:search_terms / schema:name / schema:alternateName A-Box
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

                # 2b. SBERT Cosine Similarity (beserta normalisasi ortografi kimia Indonesia -> Inggris)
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
                        "normalized_query": norm_kimia if pakai_norm else None,
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top_use,
                    }
                elif best["score"] >= THRESH_PLASTIK and margin < MARGIN_PLASTIK:
                    # Guardrail ambiguitas (mis. 'polietilen' memiliki skor hampir sama ke HDPE, PET, LDPE)
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "UNRESOLVED_AMBIGUOUS",
                        "method": "SBERT_AMBIGUITY_GUARDRAIL",
                        "sbert_score": best["score"],
                        "normalized_query": norm_kimia if pakai_norm else None,
                        "margin": round(margin, 4),
                        "matched_term": None,
                        "top_candidates": top_use,
                        "note": (
                            f"Ambigu (margin={margin:.4f} < {MARGIN_PLASTIK}): "
                            f"{top_use[0]['uri']} ({top_use[0]['score']}) vs "
                            f"{top_use[1]['uri']} ({top_use[1]['score']}); tidak dipetakan paksa."
                        ),
                    }
                else:
                    hasil_per_idx[idx] = {
                        "uri": None,
                        "status": "UNRESOLVED_PENDING_CONTEXT",
                        "method": "SBERT_BELOW_THRESHOLD",
                        "sbert_score": best["score"],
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

        # Finalisasi sisa JENIS_PLASTIK di bawah ambang (mis. 'styrofoam' tidak disamakan penuh dengan PS)
        for idx, ent in enumerate(entitas_segmen):
            if ent["label"] == "JENIS_PLASTIK" and hasil_per_idx[idx]["status"] == "UNRESOLVED_PENDING_CONTEXT":
                hasil_per_idx[idx]["status"] = "UNRESOLVED_SUBTYPE"
                hasil_per_idx[idx]["note"] = (
                    "Skor SBERT di bawah ambang dan bukan sinonim penuh 7 resin utama "
                    "(mis. sub-jenis seperti styrofoam tidak disamakan penuh dengan seluruh kelas PS)."
                )

        # Tahap 4: Resolve BANK_SAMPAH (Location Blocking + Prefix Stripping + Cek Ambiguitas Kota)
        for idx, ent in enumerate(entitas_segmen):
            if ent["label"] != "BANK_SAMPAH":
                continue
            teks = ent["text"]
            kec_block = _kec_untuk_posisi(ent["start_char"])
            top = self.index.rank_bank(teks, kec_uri_filter=kec_block, k=4)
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
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top,
                        "note": f"Cocok dalam blok lokasi {kec_block} (A-Box: '{best['matched_term']}')",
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
                        "margin": round(margin, 4),
                        "matched_term": best["matched_term"],
                        "top_candidates": top,
                        "lexical_matches_in_city": [
                            {"uri": b["uri"], "name": b["raw_name"], "kecamatan": b["kec_name"]}
                            for b in kandidat_leksikal
                        ],
                        "note": (
                            f"Kandidat teratas {best['uri']} ('{best['matched_term']}'), namun teks tidak "
                            f"menyebut kecamatan dan ada {len(kandidat_leksikal)} bank sampah memuat '{norm_q}' "
                            "di Kota Bandung; ditandai perlu verifikasi."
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
                # Cek kecocokan ke 18 ProdukDaurUlang A-Box dengan Dual-Signal Verification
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
                    "note": "Lembaga/organisasi non-bank-sampah (tidak dipetakan ke ex:BankSampah).",
                }

        # Susun luaran per entitas secara berurutan
        keluaran: list[dict[str, Any]] = []
        for idx, ent in enumerate(entitas_segmen):
            keluaran.append(
                {
                    "text": ent["text"],
                    "label": ent["label"],
                    "start_char": ent["start_char"],
                    "end_char": ent["end_char"],
                    "ner_sources": ent["sources"],
                    "er": hasil_per_idx[idx],
                }
            )
        return keluaran
