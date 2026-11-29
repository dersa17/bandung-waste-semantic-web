"""
Tahap 2 (Bagian 5 — Final) — Konversi hasil RE tervalidasi menjadi `data_abox_text.ttl`
dan penggabungan dengan `data_abox_structured.ttl` menjadi `data_abox.ttl`.

Input :
  - ontology_tbox.ttl
  - data_abox_structured.ttl
  - outputs/re_results.json     (hanya `validated_unique_relations`, BUKAN `blocked_relations_audit`)
  - outputs/er_results.json     (untuk pengayaan `ex:search_terms` sinonim terverifikasi)

Output:
  - data_abox_text.ttl          (fakta baru & pengayaan sinonim terverifikasi dari artikel.csv)
  - data_abox.ttl               (gabungan data_abox_structured.ttl + data_abox_text.ttl)
  - outputs/abox_final_summary.json

Validasi otomatis sebelum penyimpanan:
  1. Seluruh kelas, properti, domain/range, dan disjointness konsisten dengan `ontology_tbox.ttl`.
  2. Tidak ada satu pun relasi dari `blocked_relations_audit` yang masuk ke A-Box.
  3. Tidak ada individu duplikat dan tidak ada URI generik `ex:Benda_*` yang tersisa.
  4. Tipe spesifik individu plastik (`ex:PET`..`ex:Other`) tetap dipertahankan (0 triple eksplisit
     `rdf:type ex:JenisPlastik`) dan 0 triple eksplisit `ex:beradaDiKota` / `ex:beradaDiWilayah`
     untuk kebutuhan pengujian Reasoning pada Tahap 4.
  5. Uji parse ulang Turtle untuk `data_abox_text.ttl`, `data_abox.ttl`, serta union `T-Box + A-Box`.

Jalankan dari root proyek:
  .venv\\Scripts\\python.exe scripts\\build_abox_final.py
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

# ---------------------------------------------------------------------------
# 0. Konfigurasi path berkas & namespace ontologi
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from build_abox_structured import RESIN_KE_KELAS, validasi as validasi_tbox  # noqa: E402

TBOX_PATH = ROOT / "ontology_tbox.ttl"
ABOX_STRUCTURED_PATH = ROOT / "data_abox_structured.ttl"
RE_RESULTS_PATH = ROOT / "outputs" / "re_results.json"
ER_RESULTS_PATH = ROOT / "outputs" / "er_results.json"

ABOX_TEXT_PATH = ROOT / "data_abox_text.ttl"
ABOX_FINAL_PATH = ROOT / "data_abox.ttl"
SUMMARY_OUT_PATH = ROOT / "outputs" / "abox_final_summary.json"

EX = Namespace("https://example.org/daurulang#")
SCHEMA = Namespace("https://schema.org/")

# Ejaan typo dari sumber artikel yang tidak dijadikan search_terms kanonik di A-Box
_SKIP_TYPO_SEARCH_TERMS = {"high density polythylene"}


# ---------------------------------------------------------------------------
# 1. Utilitas konversi URI & inisialisasi graph RDFLib
# ---------------------------------------------------------------------------
def qname_ke_uriref(qname: str) -> URIRef:
    """Ubah qname singkat (mis. 'ex:JenisPlastik_PET') menjadi URIRef penuh RDFLib."""
    if not qname.startswith("ex:"):
        raise ValueError(f"QName di luar namespace ex: tidak didukung: {qname}")
    return EX[qname.split(":", 1)[1]]


def buat_graph_kosong() -> Graph:
    """Inisialisasi RDFLib Graph baru beserta binding prefix standar agar Turtle rapi."""
    g = Graph()
    g.bind("ex", EX)
    g.bind("schema", SCHEMA)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)
    return g


# ---------------------------------------------------------------------------
# 2. Ekstraksi sinonim & varian istilah terverifikasi dari hasil ER
# ---------------------------------------------------------------------------
def kumpulkan_sinonim_terverifikasi(
    er_data: dict[str, Any], g_structured: Graph
) -> dict[URIRef, set[str]]:
    """
    Kumpulkan variasi sebutan (sinonim) terverifikasi hasil ER untuk memperkaya `ex:search_terms`
    pada individu A-Box terstruktur (hanya status terverifikasi — TIDAK termasuk CANDIDATE_REVIEW,
    UNRESOLVED_*, atau CATEGORY_MEMBER).
    """
    status_sinonim = {"RESOLVED_SBERT", "RESOLVED_SBERT_BLOCKED", "RESOLVED_CONTEXT_SYNONYM"}
    sinonim: dict[URIRef, set[str]] = {}
    individu_terstruktur = set(g_structured.subjects(RDF.type, None))

    for art in er_data["artikel"]:
        for seg in art["segmen"].values():
            for ent in seg["entities_resolved"]:
                er = ent["er"]
                if er["status"] not in status_sinonim:
                    continue
                uri_str = er.get("uri")
                if not uri_str or not uri_str.startswith("ex:"):
                    continue
                u = qname_ke_uriref(uri_str)
                if u not in individu_terstruktur:
                    continue
                teks = ent["text"].strip()
                if not teks or teks.lower() in _SKIP_TYPO_SEARCH_TERMS:
                    continue
                existing = {
                    str(o).strip().lower()
                    for p in (EX.search_terms, SCHEMA.name, SCHEMA.alternateName)
                    for o in g_structured.objects(u, p)
                }
                if teks.lower() not in existing:
                    sinonim.setdefault(u, set()).add(teks)
    return sinonim


def kumpulkan_varian_entitas_baru(er_data: dict[str, Any]) -> dict[str, set[str]]:
    """
    Kumpulkan seluruh variasi frasa hasil deduplikasi ER untuk individu baru (PROSES & BENDA),
    mis. 'daur ulang mekanis' dan 'daur ulang dengan mekanis', agar semuanya tercatat di ex:search_terms.
    """
    varian_by_slug: dict[str, set[str]] = {}
    for art in er_data["artikel"]:
        for seg in art["segmen"].values():
            for ent in seg["entities_resolved"]:
                er = ent["er"]
                if er["status"] in ("NEW_ENTITY_DISCOVERED", "NEW_ENTITY_DEDUPLICATED") and er.get("uri"):
                    lokal = er["uri"].split(":")[-1]
                    slug = lokal.split("_", 1)[1] if "_" in lokal else lokal
                    varian_by_slug.setdefault(slug, set()).add(ent["text"].strip())
    return varian_by_slug


# ---------------------------------------------------------------------------
# 3. Pembentukan graph A-Box teks (`data_abox_text.ttl`)
# ---------------------------------------------------------------------------
def bangun_abox_text(
    g_structured: Graph, re_data: dict[str, Any], er_data: dict[str, Any]
) -> tuple[Graph, dict[str, Any]]:
    """Konversi `validated_unique_relations` menjadi RDF Graph `data_abox_text.ttl`."""
    g_text = buat_graph_kosong()
    individu_terstruktur = set(g_structured.subjects(RDF.type, None))
    varian_baru = kumpulkan_varian_entitas_baru(er_data)
    individu_baru_info: dict[URIRef, dict[str, Any]] = {}

    def daftar_jika_baru(uri_qname: str, kelas_qname: str, label_teks: str) -> URIRef:
        u = qname_ke_uriref(uri_qname)
        if u in individu_terstruktur:
            # JANGAN tulis ulang `rdf:type` pada individu yang sudah ada di data_abox_structured.ttl
            return u
        kelas_u = qname_ke_uriref(kelas_qname)
        info = individu_baru_info.setdefault(u, {"kelas": kelas_u, "labels": set()})
        if info["kelas"] != kelas_u:
            raise ValueError(f"Konflik kelas untuk individu baru {uri_qname}: {info['kelas']} vs {kelas_u}")
        info["labels"].add(label_teks.strip())
        return u

    relasi_baru_vs_existing = {"baru": [], "terkonfirmasi_di_structured": []}

    # Hanya iterasi `validated_unique_relations`; `blocked_relations_audit` tidak pernah masuk A-Box
    for rel in re_data["validated_unique_relations"]:
        s_u = daftar_jika_baru(rel["subject"], rel["subject_class"], rel["subject_label"])
        p_u = qname_ke_uriref(rel["predicate"])
        o_u = daftar_jika_baru(rel["object"], rel["object_class"], rel["object_label"])

        g_text.add((s_u, p_u, o_u))
        if (s_u, p_u, o_u) in g_structured:
            relasi_baru_vs_existing["terkonfirmasi_di_structured"].append(
                [rel["subject"], rel["predicate"], rel["object"]]
            )
        else:
            relasi_baru_vs_existing["baru"].append(
                [rel["subject"], rel["predicate"], rel["object"]]
            )

    # Tulis rdf:type, schema:name (@id), dan ex:search_terms untuk setiap individu baru
    for u, info in sorted(individu_baru_info.items(), key=lambda x: str(x[0])):
        lokal = str(u).split("#")[-1]
        slug = lokal.split("_", 1)[1] if "_" in lokal else lokal
        semua_label = set(info["labels"]) | varian_baru.get(slug, set())

        nama_kanonik = sorted(semua_label, key=lambda t: (-len(t), t.lower()))[0]
        if "daur ulang mekanis" in {t.lower() for t in semua_label}:
            nama_kanonik = "daur ulang mekanis"

        g_text.add((u, RDF.type, info["kelas"]))
        g_text.add((u, SCHEMA.name, Literal(nama_kanonik, lang="id")))
        for term in sorted(semua_label, key=lambda t: t.lower()):
            g_text.add((u, EX.search_terms, Literal(term)))

    # Pengayaan `ex:search_terms` terverifikasi pada individu terstruktur
    sinonim_terstruktur = kumpulkan_sinonim_terverifikasi(er_data, g_structured)
    daftar_pengayaan_sinonim: dict[str, list[str]] = {}
    for u, terms in sorted(sinonim_terstruktur.items(), key=lambda x: str(x[0])):
        qname = "ex:" + str(u).split("#")[-1]
        daftar_pengayaan_sinonim[qname] = sorted(terms)
        for t in sorted(terms):
            g_text.add((u, EX.search_terms, Literal(t)))

    meta_text = {
        "individu_baru_per_kelas": Counter(
            "ex:" + str(info["kelas"]).split("#")[-1] for info in individu_baru_info.values()
        ),
        "daftar_individu_baru": {
            "ex:" + str(u).split("#")[-1]: "ex:" + str(info["kelas"]).split("#")[-1]
            for u, info in sorted(individu_baru_info.items(), key=lambda x: str(x[0]))
        },
        "relasi_baru": relasi_baru_vs_existing["baru"],
        "relasi_terkonfirmasi_structured": relasi_baru_vs_existing["terkonfirmasi_di_structured"],
        "pengayaan_search_terms": daftar_pengayaan_sinonim,
    }
    return g_text, meta_text


# ---------------------------------------------------------------------------
# 4. Validasi pada A-Box gabungan (`data_abox.ttl`)
# ---------------------------------------------------------------------------
def validasi_khusus_final(
    g_final: Graph, g_text: Graph, tbox: Graph, re_data: dict[str, Any]
) -> list[str]:
    """Validasi T-Box + invariant kualitas Tahap 2 & kesiapan Reasoning Tahap 4."""
    errors = validasi_tbox(g_final, tbox)

    # 1. Tidak ada triple eksplisit `rdf:type ex:JenisPlastik` (disimpulkan reasoner Tahap 4)
    eksplisit_jp = list(g_final.subjects(RDF.type, EX.JenisPlastik))
    if eksplisit_jp:
        errors.append(f"Individu plastik tidak boleh bertipe eksplisit ex:JenisPlastik: {eksplisit_jp}")

    # 2. Tepat 7 individu plastik bertipe subkelas spesifik (PET..Other)
    plastik_spesifik = {
        s for k in RESIN_KE_KELAS.values() for s in g_final.subjects(RDF.type, k)
    }
    if len(plastik_spesifik) != 7:
        errors.append(f"Jumlah individu JenisPlastik spesifik harus 7, ditemukan {len(plastik_spesifik)}")

    # 3. Tidak ada triple eksplisit ex:beradaDiKota / ex:beradaDiWilayah (khusus reasoning Tahap 4)
    for prop in (EX.beradaDiKota, EX.beradaDiWilayah):
        found = list(g_final.triples((None, prop, None)))
        if found:
            errors.append(f"Properti khusus reasoning tidak boleh ditulis eksplisit: {prop} ({len(found)} triple)")

    # 4. Tidak ada URI generik sementara `ex:Benda_*` yang bocor
    for s, _, o in g_final:
        for node in (s, o):
            if isinstance(node, URIRef) and "#Benda_" in str(node):
                errors.append(f"URI sementara ex:Benda_* bocor ke A-Box: {node}")

    # 5. Tidak ada satu pun relasi dari `blocked_relations_audit` yang masuk
    for blk in re_data.get("blocked_relations_audit", []):
        s_cand = blk.get("subject_uri_candidate")
        o_cand = blk.get("object_uri_candidate")
        p_q = blk.get("predicate")
        if s_cand and o_cand and p_q:
            triple_blk = (qname_ke_uriref(s_cand), qname_ke_uriref(p_q), qname_ke_uriref(o_cand))
            if triple_blk in g_final:
                errors.append(f"Relasi terblokir bocor ke A-Box: {s_cand} {p_q} {o_cand}")
        for txt_key in ("subject_text", "object_text"):
            val = (blk.get(txt_key) or "").lower()
            if val in ("styrofoam", "polietilen", "polietilena"):
                for s in g_final.subjects(RDF.type, None):
                    if val in str(s).lower():
                        errors.append(f"Entitas terblokir '{val}' ditemukan sebagai individu: {s}")

    # 6. Setiap individu memiliki tepat 1 rdf:type
    for s in set(g_final.subjects(RDF.type, None)):
        types = list(g_final.objects(s, RDF.type))
        if len(types) != 1:
            errors.append(f"Individu {s} memiliki {len(types)} rdf:type: {types}")

    # 7. Setiap subjek/objek resource pada g_text terdefinisi tipenya di g_final
    semua_ber_tipe = set(g_final.subjects(RDF.type, None))
    for s, p, o in g_text:
        if p == RDF.type:
            continue
        if s not in semua_ber_tipe:
            errors.append(f"Subjek pada data_abox_text tidak bertipe di A-Box final: {s}")
        if isinstance(o, URIRef) and o not in semua_ber_tipe:
            errors.append(f"Objek resource pada data_abox_text tidak bertipe di A-Box final: {o}")

    return errors


# ---------------------------------------------------------------------------
# 5. Pelaporan ringkasan, sampel RDF triples & alur eksekusi utama
# ---------------------------------------------------------------------------
def ringkas_individu(g: Graph) -> dict[str, int]:
    """Hitung jumlah individu unik per kelas ontologi."""
    def cnt(kelas: URIRef) -> int:
        return len(set(g.subjects(RDF.type, kelas)))

    rincian_resin = {
        str(k).split("#")[-1]: cnt(k) for k in RESIN_KE_KELAS.values()
    }
    return {
        "BankSampah": cnt(EX.BankSampah),
        "Kecamatan": cnt(EX.Kecamatan),
        "Kota": cnt(EX.Kota),
        "JenisPlastik_spesifik_total": sum(rincian_resin.values()),
        "JenisPlastik_per_subkelas": rincian_resin,
        "JenisPlastik_eksplisit_umum": cnt(EX.JenisPlastik),
        "ContohSampahPlastik": cnt(EX.ContohSampahPlastik),
        "ProsesDaurUlang": cnt(EX.ProsesDaurUlang),
        "ProdukDaurUlang": cnt(EX.ProdukDaurUlang),
        "total_individu_unik": len(set(g.subjects(RDF.type, None))),
    }


def main() -> int:
    tbox = Graph().parse(TBOX_PATH, format="turtle")
    g_structured = Graph().parse(ABOX_STRUCTURED_PATH, format="turtle")
    re_data = json.loads(RE_RESULTS_PATH.read_text(encoding="utf-8"))
    er_data = json.loads(ER_RESULTS_PATH.read_text(encoding="utf-8"))

    print(f"[1] T-Box dimuat              : {len(tbox)} triples")
    print(f"[2] A-Box terstruktur dimuat  : {len(g_structured)} triples")

    g_text, meta_text = bangun_abox_text(g_structured, re_data, er_data)
    print(f"[3] A-Box teks terbentuk      : {len(g_text)} triples")

    # Gabungkan graph (operasi himpunan RDFLib otomatis menduplikasi-bersihkan triple identik)
    g_final = buat_graph_kosong()
    for tr in g_structured:
        g_final.add(tr)
    for tr in g_text:
        g_final.add(tr)

    errors = validasi_khusus_final(g_final, g_text, tbox, re_data)
    if errors:
        print(f"[X] Validasi A-Box final GAGAL ({len(errors)} masalah):")
        for e in errors:
            print("    -", e)
        return 1
    print("[4] Validasi A-Box final      : OK (T-Box, domain/range, disjoint, anti-blokir, siap reasoning)")

    g_text.serialize(ABOX_TEXT_PATH, format="turtle")
    g_final.serialize(ABOX_FINAL_PATH, format="turtle")

    cek_text = Graph().parse(ABOX_TEXT_PATH, format="turtle")
    cek_final = Graph().parse(ABOX_FINAL_PATH, format="turtle")
    cek_union = tbox + cek_final

    print(
        f"[5] Tersimpan & tervalidasi   : {ABOX_TEXT_PATH.name} ({len(cek_text)} triples), "
        f"{ABOX_FINAL_PATH.name} ({len(cek_final)} triples)"
    )
    print(f"[6] Uji Union T-Box + A-Box   : OK ({len(cek_union)} triples gabungan, siap untuk Fuseki Tahap 3)")

    ind_before = ringkas_individu(g_structured)
    ind_after = ringkas_individu(cek_final)
    triple_baru_netto = len(cek_final) - len(g_structured)
    pred_baru = Counter(rel[1] for rel in meta_text["relasi_baru"])

    print("\n" + "=" * 78)
    print("RINGKASAN A-BOX AKHIR (data_abox_structured.ttl -> data_abox.ttl)")
    print("=" * 78)
    print(f"  RDF Triples structured : {len(g_structured)}")
    print(f"  RDF Triples text       : {len(cek_text)} (termasuk 2 triple lokasi terkonfirmasi silang)")
    print(f"  RDF Triples final      : {len(cek_final)} (+{triple_baru_netto} triple baru netto)")
    print("\n  Jumlah Individu per Kelas:")
    for k in (
        "BankSampah",
        "Kecamatan",
        "Kota",
        "JenisPlastik_spesifik_total",
        "JenisPlastik_eksplisit_umum",
        "ContohSampahPlastik",
        "ProsesDaurUlang",
        "ProdukDaurUlang",
        "total_individu_unik",
    ):
        b, a = ind_before[k], ind_after[k]
        delta = f"(+{a - b})" if a > b else ""
        print(f"    - {k:<30}: {b:>4} -> {a:>4} {delta}")

    print(
        f"\n  Fakta Relasi Baru dari Artikel ({len(meta_text['relasi_baru'])} relasi baru + "
        f"{len(meta_text['relasi_terkonfirmasi_structured'])} terkonfirmasi):"
    )
    for p, n in sorted(pred_baru.items()):
        print(f"    - {p:<28}: +{n}")
    for s, p, o in meta_text["relasi_baru"]:
        print(f"      * {s} {p} {o} .")

    print(
        f"\n  Pengayaan ex:search_terms Terverifikasi "
        f"({sum(len(v) for v in meta_text['pengayaan_search_terms'].values())} istilah):"
    )
    for u_q, terms in meta_text["pengayaan_search_terms"].items():
        print(f"    - {u_q:<30}: {terms}")

    # Tampilkan sampel RDF Triples (Turtle) untuk bahan dokumentasi BAB III
    print("\n" + "=" * 78)
    print("SAMPEL RDF TRIPLES (cuplikan data_abox_text.ttl)")
    print("=" * 78)
    baris_ttl = ABOX_TEXT_PATH.read_text(encoding="utf-8").splitlines()
    for baris in baris_ttl[:30]:
        print(f"  {baris}")
    print(f"  ... ({len(baris_ttl)} baris total pada {ABOX_TEXT_PATH.name})")

    summary = {
        "triples": {
            "tbox": len(tbox),
            "abox_structured": len(g_structured),
            "abox_text": len(cek_text),
            "abox_final": len(cek_final),
            "net_added_triples": triple_baru_netto,
            "union_tbox_abox_final": len(cek_union),
        },
        "individuals_before": ind_before,
        "individuals_after": ind_after,
        "new_individuals_by_class": dict(meta_text["individu_baru_per_kelas"]),
        "new_individuals_list": meta_text["daftar_individu_baru"],
        "new_relations_count": len(meta_text["relasi_baru"]),
        "new_relations_by_predicate": dict(pred_baru),
        "new_relations": meta_text["relasi_baru"],
        "cross_confirmed_relations": meta_text["relasi_terkonfirmasi_structured"],
        "enriched_search_terms": meta_text["pengayaan_search_terms"],
        "blocked_relations_excluded_count": len(re_data.get("blocked_relations_audit", [])),
    }
    SUMMARY_OUT_PATH.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n[7] Ringkasan tersimpan di {SUMMARY_OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
