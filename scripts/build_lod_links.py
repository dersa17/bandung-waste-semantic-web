"""
===============================================================================
TAHAP 3 (SUB-TAHAP 3.1) — PEMBANGUNAN & VERIFIKASI TAUTAN LINKED OPEN DATA
(Pemetaan Individu Lokal ke Wikidata & DBpedia via owl:sameAs)
===============================================================================

Input:
  - ontology_tbox.ttl   (T-Box, dipakai untuk uji penggabungan/union graf)
  - data_abox.ttl       (A-Box lokal, dipakai memverifikasi keberadaan URI lokal)
Output:
  - data_lod_links.ttl              (triple owl:sameAs terverifikasi, modular)
  - outputs/lod_mapping_summary.json (ringkasan & metadata verifikasi untuk BAB 3.4)

Prinsip:
  1. Penautan owl:sameAs hanya dilakukan pada tingkat INDIVIDU yang memiliki
     padanan 1-ke-1 eksak di Wikidata (wd:Q-ID) dan/atau DBpedia (dbr:Resource).
     - ex:JenisPlastik_Other (kategori campuran) & ex:Proses_DaurUlangMekanis
       (lebih sempit dari 'plastic recycling') sengaja TIDAK dipaksakan owl:sameAs.
     - Kecamatan di Kota Bandung hanya memiliki artikel di Wikipedia Indonesia
       (tidak memiliki artikel mandiri di DBpedia Inggris; dbr:Cibiru hanya redirect
       ke daftar kecamatan Jawa Barat), sehingga ke-29 kecamatan konsisten ditautkan
       ke Wikidata (multibahasa, lengkap dengan koordinat wdt:P625).
  2. Setiap URI eksternal diverifikasi langsung (live SPARQL) ke endpoint publik
     Wikidata & DBpedia menggunakan User-Agent resmi (bukan Q-ID tebakan).
  3. Disimpan terpisah di data_lod_links.ttl agar data_abox.ttl (Tahap 2) tetap
     utuh dan modular saat diunggah bersama ke Apache Jena Fuseki (Sub-Tahap 3.2).

Jalankan dari root proyek:
  .\\.venv\\Scripts\\python.exe scripts\\build_lod_links.py
  .\\.venv\\Scripts\\python.exe scripts\\build_lod_links.py --offline
"""

from __future__ import annotations

# Pustaka standar Python untuk argumen CLI, simpan JSON, status keluar, & path file
import argparse
import json
import sys
from pathlib import Path
from typing import Any

# Pustaka pihak ketiga:
# - requests : mengirim kueri SPARQL lewat HTTP GET ke server publik Wikidata & DBpedia
# - rdflib   : membaca, memvalidasi, dan menggabungkan (union) graf RDF/Turtle lokal
import requests
from rdflib import Graph, Namespace, URIRef
from rdflib.namespace import OWL, RDF

# ---------------------------------------------------------------------------
# 1. Konfigurasi Path Berkas Proyek
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]         # Folder akar repositori proyek
TBOX_PATH = ROOT / "ontology_tbox.ttl"             # Skema ontologi lokal (T-Box)
ABOX_PATH = ROOT / "data_abox.ttl"                 # Fakta/individu lokal hasil Tahap 2 (A-Box)
OUT_TTL = ROOT / "data_lod_links.ttl"              # Output berkas Turtle jembatan owl:sameAs
OUT_JSON = ROOT / "outputs" / "lod_mapping_summary.json"  # Output ringkasan tabel verifikasi

# ---------------------------------------------------------------------------
# 2. Definisi Namespace RDF (Lokal vs Global Linked Open Data)
# ---------------------------------------------------------------------------
EX = Namespace("https://example.org/daurulang#")       # Namespace buatan lokal proyek kita
SCHEMA = Namespace("https://schema.org/")              # Kosakata standar global Schema.org
WD = Namespace("http://www.wikidata.org/entity/")      # Namespace item entitas Wikidata (Q-ID)
DBR = Namespace("http://dbpedia.org/resource/")        # Namespace resource artikel DBpedia

# ---------------------------------------------------------------------------
# 3. Alamat Endpoint SPARQL Publik & Header HTTP Resmi
# ---------------------------------------------------------------------------
WD_SPARQL = "https://query.wikidata.org/sparql"        # Endpoint SPARQL publik Wikidata (real-time)
DBP_SPARQL = "https://dbpedia.org/sparql"              # Endpoint SPARQL publik DBpedia (snapshot Wikipedia EN)

# Wikidata mewajibkan header User-Agent yang jelas agar permintaan tidak diblokir (HTTP 403/429).
# Header Accept meminta jawaban dalam format JSON standar SPARQL Results.
HEADERS = {
    "User-Agent": "BandungWasteSemanticWeb/1.0 (Capstone Project IN264 Universitas Kristen Maranatha)",
    "Accept": "application/sparql-results+json",
}

# ---------------------------------------------------------------------------
# 4. Daftar Pemetaan Terkurasi & Terverifikasi (40 individu lokal)
# ---------------------------------------------------------------------------
# Setiap baris berbentuk tuple 5 elemen:
#   1) local_name : nama lokal setelah `ex:` di data_abox.ttl (mis. "Kota_Bandung")
#   2) kategori   : kelompok entitas untuk pengelompokan komentar & statistik
#   3) qid        : kode Q-ID unik item tersebut di Wikidata (jadi `wd:<qid>`)
#   4) dbr_slug   : nama resource di DBpedia Inggris (jadi `dbr:<slug>`), atau None jika tidak ada
#   5) catatan    : keterangan singkat manusiawi (tidak ditulis ke Turtle; hanya masuk JSON ringkasan)
#                   Catatan "(wdt:P131 wd:Q10389)" berarti kecamatan tersebut di Wikidata berada di
#                   dalam wilayah administratif (P131) Kota Bandung (Q10389).
LOD_MAPPINGS: list[tuple[str, str, str, str | None, str]] = [
    # 1. Kota (1 individu) -> tersedia lengkap di Wikidata & DBpedia
    ("Kota_Bandung", "Kota", "Q10389", "Bandung", "Ibu kota Provinsi Jawa Barat"),
    # 2. Kecamatan di Kota Bandung (29 individu yang terdapat pada dataset bank sampah)
    #    Semua 29 memiliki Q-ID & koordinat (wdt:P625) di Wikidata; tidak ada artikel mandiri di DBpedia Inggris.
    ("Kecamatan_Andir", "Kecamatan", "Q1727508", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Antapani", "Kecamatan", "Q1727541", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Arcamanik", "Kecamatan", "Q1727562", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_AstanaAnyar", "Kecamatan", "Q1727576", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_BabakanCiparay", "Kecamatan", "Q1727588", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_BandungKidul", "Kecamatan", "Q1727602", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_BandungKulon", "Kecamatan", "Q1727617", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_BandungWetan", "Kecamatan", "Q1727632", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Batununggal", "Kecamatan", "Q1727640", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_BojongloaKaler", "Kecamatan", "Q1727658", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_BojongloaKidul", "Kecamatan", "Q1727669", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_BuahBatu", "Kecamatan", "Q1727683", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_CibeunyingKaler", "Kecamatan", "Q1727698", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_CibeunyingKidul", "Kecamatan", "Q1727712", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Cibiru", "Kecamatan", "Q1727725", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Cicendo", "Kecamatan", "Q1727734", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Cinambo", "Kecamatan", "Q1727764", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Coblong", "Kecamatan", "Q1727781", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Gedebage", "Kecamatan", "Q1727790", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Kiaracondong", "Kecamatan", "Q1727807", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Lengkong", "Kecamatan", "Q1727820", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Mandalajati", "Kecamatan", "Q1727831", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Panyileukan", "Kecamatan", "Q1727839", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Rancasari", "Kecamatan", "Q1727852", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Regol", "Kecamatan", "Q1727865", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Sukajadi", "Kecamatan", "Q1727877", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_Sukasari", "Kecamatan", "Q1727891", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_SumurBandung", "Kecamatan", "Q1727901", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    ("Kecamatan_UjungBerung", "Kecamatan", "Q1727915", None, "Kecamatan di Kota Bandung (wdt:P131 wd:Q10389)"),
    # 3. Jenis Plastik (6 polimer spesifik kode resin 1–6; Other kode 7 tidak ditautkan)
    ("JenisPlastik_PET", "JenisPlastik", "Q145863", "Polyethylene_terephthalate", "Kode resin 1 (PET / PETE)"),
    ("JenisPlastik_HDPE", "JenisPlastik", "Q2641430", "High-density_polyethylene", "Kode resin 2 (HDPE)"),
    ("JenisPlastik_PVC", "JenisPlastik", "Q146368", "Polyvinyl_chloride", "Kode resin 3 (PVC)"),
    ("JenisPlastik_LDPE", "JenisPlastik", "Q2033818", "Low-density_polyethylene", "Kode resin 4 (LDPE)"),
    ("JenisPlastik_PP", "JenisPlastik", "Q146174", "Polypropylene", "Kode resin 5 (PP)"),
    ("JenisPlastik_PS", "JenisPlastik", "Q146243", "Polystyrene", "Kode resin 6 (PS)"),
    # 4. Proses Daur Ulang Standar (4 proses industri dengan padanan 1-ke-1 eksak di Wikidata & DBpedia)
    #    Perhatikan ejaan British 'Injection_moulding' di DBpedia hasil verifikasi langsung.
    ("Proses_Ekstrusi", "ProsesDaurUlang", "Q2738101", "Plastic_extrusion", "Proses ekstrusi polimer plastik"),
    ("Proses_CompressionMolding", "ProsesDaurUlang", "Q940262", "Compression_molding", "Proses pencetakan tekan polimer"),
    ("Proses_InjectionMolding", "ProsesDaurUlang", "Q260606", "Injection_moulding", "Proses pencetakan injeksi polimer"),
    ("Proses_Pirolisis", "ProsesDaurUlang", "Q176848", "Pyrolysis", "Dekomposisi termal plastik tanpa oksigen"),
]

# Daftar entitas yang SENGAJA tidak ditautkan dengan owl:sameAs (untuk transparansi di laporan BAB 3.4)
EXCLUDED_ENTITIES = [
    {
        "local_uri": "ex:JenisPlastik_Other",
        "reason": "Kategori campuran kode resin 7 (mencakup ABS, PC, nilon, SAN, dll.), bukan satu entitas polimer tunggal.",
    },
    {
        "local_uri": "ex:Proses_DaurUlangMekanis",
        "reason": "Di Wikidata/DBpedia hanya tersedia konsep yang lebih luas (wd:Q1194111 / dbr:Plastic_recycling), bukan padanan identik khusus daur ulang mekanis.",
    },
    {
        "local_uri": "ex:Proses_MetodeKering / Pencucian / PengecilanUkuran / PengondisianSerpihan",
        "reason": "Tahapan teknis spesifik dari korpus artikel lokal yang tidak memiliki padanan item ensiklopedia 1-ke-1 yang eksak.",
    },
    {
        "local_uri": "Seluruh 29 Kecamatan pada DBpedia Inggris",
        "reason": "DBpedia Inggris diekstrak dari Wikipedia berbahasa Inggris; 28 kecamatan tidak ada dan dbr:Cibiru hanya halaman redirect ke List_of_districts_of_West_Java tanpa abstrak. Seluruh 29 kecamatan tertaut penuh ke Wikidata (multibahasa + koordinat wdt:P625).",
    },
]


# ---------------------------------------------------------------------------
# 5. Fungsi Bantu: Eksekusi Kueri SPARQL ke Endpoint Publik
# ---------------------------------------------------------------------------
def _sparql_query(endpoint: str, query: str) -> list[dict[str, Any]]:
    """Kirim kueri SPARQL ke endpoint publik via HTTP GET dan kembalikan daftar baris hasil (bindings)."""
    resp = requests.get(
        endpoint,
        params={"query": query, "format": "json"},
        headers=HEADERS,
        timeout=35,  # Batas waktu tunggu respons server (35 detik) agar tidak hang
    )
    resp.raise_for_status()  # Lempar error jika server mengembalikan kode gagal (mis. 400/403/429/500)
    return resp.json()["results"]["bindings"]


def verifikasi_wikidata_live(qids: list[str]) -> dict[str, dict[str, str]]:
    """
    Verifikasi seluruh Q-ID secara serentak (1 batch query) langsung ke server Wikidata.
    Mengambil label bahasa Indonesia/Inggris, deskripsi, koordinat (wdt:P625), dan tautan Wikipedia.
    """
    # Gabungkan daftar Q-ID menjadi klausa VALUES: "wd:Q10389 wd:Q1727508 ..."
    values = " ".join(f"wd:{q}" for q in qids)
    # Catatan: endpoint query.wikidata.org sudah memiliki prefix bawaan (wd:, wdt:, rdfs:, schema:)
    query = f"""
    SELECT ?item ?labelId ?labelEn ?descId ?descEn ?coord ?enwiki ?idwiki WHERE {{
      VALUES ?item {{ {values} }}
      OPTIONAL {{ ?item rdfs:label ?labelId . FILTER(LANG(?labelId) = "id") }}
      OPTIONAL {{ ?item rdfs:label ?labelEn . FILTER(LANG(?labelEn) = "en") }}
      OPTIONAL {{ ?item schema:description ?descId . FILTER(LANG(?descId) = "id") }}
      OPTIONAL {{ ?item schema:description ?descEn . FILTER(LANG(?descEn) = "en") }}
      OPTIONAL {{ ?item wdt:P625 ?coord . }}
      OPTIONAL {{ ?enwiki schema:about ?item ; schema:isPartOf <https://en.wikipedia.org/> . }}
      OPTIONAL {{ ?idwiki schema:about ?item ; schema:isPartOf <https://id.wikipedia.org/> . }}
    }}
    """
    rows = _sparql_query(WD_SPARQL, query)
    hasil: dict[str, dict[str, str]] = {}
    for r in rows:
        # Ambil bagian akhir URI (mis. "http://www.wikidata.org/entity/Q10389" -> "Q10389")
        qid = r["item"]["value"].split("/")[-1]
        entri = hasil.setdefault(qid, {})
        # Simpan nilai pertama yang tersedia untuk tiap kolom metadata
        for k in ("labelId", "labelEn", "descId", "descEn", "coord", "enwiki", "idwiki"):
            if k in r and k not in entri:
                entri[k] = r[k]["value"]
    return hasil


def verifikasi_dbpedia_live(slugs: list[str]) -> dict[str, dict[str, Any]]:
    """
    Verifikasi seluruh resource DBpedia secara serentak (1 batch query) langsung ke server DBpedia.
    Memastikan resource benar-benar memiliki triple di DBpedia serta menghitung jumlah triplenya.
    """
    # Gabungkan daftar slug menjadi URI lengkap DBpedia untuk klausa VALUES
    values = " ".join(f"<{DBR}{s}>" for s in slugs)
    query = f"""
    PREFIX rdfs: <http://www.w3.org/2000/01/rdf-schema#>
    SELECT ?res (SAMPLE(?lblEn) AS ?labelEn) (COUNT(?p) AS ?nTriples) WHERE {{
      VALUES ?res {{ {values} }}
      ?res ?p ?o .
      OPTIONAL {{ ?res rdfs:label ?lblEn . FILTER(LANG(?lblEn) = "en") }}
    }}
    GROUP BY ?res
    """
    rows = _sparql_query(DBP_SPARQL, query)
    hasil: dict[str, dict[str, Any]] = {}
    for r in rows:
        # Ambil bagian slug setelah "/resource/" (mis. ".../resource/Bandung" -> "Bandung")
        slug = r["res"]["value"].split("/resource/", 1)[1]
        hasil[slug] = {
            "uri": r["res"]["value"],
            "label_en": r.get("labelEn", {}).get("value", ""),
            "triples": int(r["nTriples"]["value"]),  # Bukti kekayaan fakta resource di DBpedia
        }
    return hasil


# ---------------------------------------------------------------------------
# 6. Penulisan Berkas Turtle `data_lod_links.ttl`
# ---------------------------------------------------------------------------
def tulis_turtle_rapi(path: Path) -> None:
    """
    Tulis seluruh triple `owl:sameAs` ke `data_lod_links.ttl` dalam format Turtle (.ttl)
    yang mudah dibaca manusia dan terkelompok per kategori entitas.
    """
    # Header deklarasi prefix Turtle yang digunakan pada berkas ini
    lines = [
        "@prefix ex: <https://example.org/daurulang#> .",
        "@prefix owl: <http://www.w3.org/2002/07/owl#> .",
        "@prefix wd: <http://www.wikidata.org/entity/> .",
        "@prefix dbr: <http://dbpedia.org/resource/> .",
        "",
        "# =============================================================================",
        "# Linked Open Data (LOD) Links — owl:sameAs Terverifikasi (Tahap 3.1)",
        "# Menautkan individu lokal pada data_abox.ttl ke Wikidata & DBpedia.",
        "# =============================================================================",
    ]
    judul_kat = {
        "Kota": "1. Kota (1 individu)",
        "Kecamatan": "2. Kecamatan di Kota Bandung (29 individu)",
        "JenisPlastik": "3. Jenis Plastik / Polimer Kode Resin 1-6 (6 individu)",
        "ProsesDaurUlang": "4. Proses Daur Ulang Standar (4 individu)",
    }

    kat_aktif = None
    for local_name, kat, qid, dbr_slug, _ in LOD_MAPPINGS:
        # Sisipkan sub-komentar setiap kali kategori berpindah agar file Turtle rapi
        if kat != kat_aktif:
            lines.append("")
            lines.append(f"# --- {judul_kat[kat]} ---")
            kat_aktif = kat
        # Jika tersedia di Wikidata DAN DBpedia, gunakan koma (,) untuk dua objek sekaligus
        if dbr_slug:
            lines.append(f"ex:{local_name} owl:sameAs wd:{qid}, dbr:{dbr_slug} .")
        else:
            # Jika hanya tersedia di Wikidata (mis. 28 kecamatan), tulis satu objek wd: saja
            lines.append(f"ex:{local_name} owl:sameAs wd:{qid} .")
    lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------------
# 7. Alur Utama Eksekusi & Validasi
# ---------------------------------------------------------------------------
def main() -> int:
    # Baca argumen baris perintah (opsi --offline berguna jika dijalankan tanpa koneksi internet)
    parser = argparse.ArgumentParser(description="Bangun & verifikasi data_lod_links.ttl (owl:sameAs).")
    parser.add_argument("--offline", action="store_true", help="Lewati verifikasi HTTP live ke Wikidata/DBpedia.")
    args = parser.parse_args()

    # Langkah 1: Muat T-Box dan A-Box lokal memakai RDFLib
    tbox = Graph().parse(TBOX_PATH, format="turtle")
    abox = Graph().parse(ABOX_PATH, format="turtle")
    print(f"[1] T-Box ({len(tbox)} triples) & A-Box ({len(abox)} triples) dimuat.")

    # Langkah 2: Cek bahwa seluruh 40 individu lokal pada LOD_MAPPINGS benar-benar eksis di data_abox.ttl
    #            (mengambil semua subjek yang punya rdf:type di A-Box)
    individu_abox = set(abox.subjects(RDF.type, None))
    missing_local = [f"ex:{nm}" for nm, *_ in LOD_MAPPINGS if EX[nm] not in individu_abox]
    if missing_local:
        print(f"[X] Individu lokal tidak ditemukan di data_abox.ttl: {missing_local}")
        return 1
    print(f"[2] Verifikasi eksistensi individu lokal di A-Box: OK ({len(LOD_MAPPINGS)}/40 ditemukan).")

    # Langkah 3: Verifikasi live ke endpoint SPARQL Wikidata & DBpedia (kecuali mode --offline)
    wd_meta: dict[str, dict[str, str]] = {}
    dbp_meta: dict[str, dict[str, Any]] = {}
    live_verified = False

    if not args.offline:
        qids = [qid for _, _, qid, _, _ in LOD_MAPPINGS]
        dbr_slugs = [slug for _, _, _, slug, _ in LOD_MAPPINGS if slug]
        print(f"[3] Verifikasi live ke Wikidata ({len(qids)} Q-ID) & DBpedia ({len(dbr_slugs)} resource)...")
        wd_meta = verifikasi_wikidata_live(qids)
        dbp_meta = verifikasi_dbpedia_live(dbr_slugs)

        # Pastikan tidak ada satu pun Q-ID atau resource DBpedia yang gagal ditemukan
        wd_miss = [q for q in qids if q not in wd_meta]
        dbp_miss = [s for s in dbr_slugs if s not in dbp_meta]
        if wd_miss or dbp_miss:
            print(f"[X] Gagal verifikasi live! Wikidata hilang={wd_miss}, DBpedia hilang={dbp_miss}")
            return 1
        live_verified = True
        print(f"    -> Wikidata OK ({len(wd_meta)}/{len(qids)}), DBpedia OK ({len(dbp_meta)}/{len(dbr_slugs)}).")
    else:
        print("[3] Mode offline: verifikasi HTTP live dilewati.")

    # Langkah 4: Tulis data_lod_links.ttl lalu parse ulang untuk memastikan sintaks Turtle 100% valid
    tulis_turtle_rapi(OUT_TTL)
    lod_g = Graph().parse(OUT_TTL, format="turtle")

    # Langkah 5: Validasi ketat struktur setiap triple pada data_lod_links.ttl
    errors: list[str] = []
    for s, p, o in lod_g:
        # Aturan 5a: Semua predikat di file ini wajib owl:sameAs
        if p != OWL.sameAs:
            errors.append(f"Predikat bukan owl:sameAs: {p}")
        # Aturan 5b: Subjek wajib berupa individu yang sah di data_abox.ttl
        if s not in individu_abox:
            errors.append(f"Subjek bukan individu A-Box: {s}")
        # Aturan 5c: Objek wajib berupa URI global Wikidata atau DBpedia (bukan literal string)
        if not isinstance(o, URIRef) or not (
            str(o).startswith(str(WD)) or str(o).startswith(str(DBR))
        ):
            errors.append(f"Objek bukan URI Wikidata/DBpedia: {o}")
    if errors:
        print(f"[X] Validasi data_lod_links.ttl GAGAL: {errors}")
        return 1

    # Langkah 6: Uji penggabungan (graph union) T-Box + A-Box + LOD sebagai simulasi dataset Fuseki
    union_g = tbox + abox + lod_g
    print(f"[4] Tersimpan & tervalidasi: {OUT_TTL.name} ({len(lod_g)} triples owl:sameAs).")
    print(f"[5] Uji Union T-Box + A-Box + LOD: OK ({len(union_g)} triples total, siap untuk Fuseki).")

    # Langkah 7: Susun ringkasan JSON terstruktur (statistik + metadata verifikasi) untuk BAB 3.4 laporan
    per_kat: dict[str, dict[str, int]] = {}
    records: list[dict[str, Any]] = []
    for local_name, kat, qid, dbr_slug, catatan in LOD_MAPPINGS:
        # Hitung statistik jumlah entitas, tautan Wikidata, dan tautan DBpedia per kategori
        stat = per_kat.setdefault(kat, {"entitas": 0, "wikidata": 0, "dbpedia": 0})
        stat["entitas"] += 1
        stat["wikidata"] += 1
        if dbr_slug:
            stat["dbpedia"] += 1

        # Gabungkan nama lokal dari A-Box dengan metadata hasil verifikasi live Wikidata & DBpedia
        wm = wd_meta.get(qid, {})
        dm = dbp_meta.get(dbr_slug, {}) if dbr_slug else {}
        local_label = str(abox.value(EX[local_name], SCHEMA.name) or local_name)
        records.append(
            {
                "local_uri": f"ex:{local_name}",
                "local_name": local_label,
                "category": kat,
                "wikidata_qname": f"wd:{qid}",
                "wikidata_uri": f"{WD}{qid}",
                "wikidata_label_id": wm.get("labelId", ""),
                "wikidata_label_en": wm.get("labelEn", ""),
                "wikidata_desc_en": wm.get("descEn", ""),
                "has_coordinates": bool(wm.get("coord")),
                "dbpedia_qname": f"dbr:{dbr_slug}" if dbr_slug else None,
                "dbpedia_uri": f"{DBR}{dbr_slug}" if dbr_slug else None,
                "dbpedia_triples": dm.get("triples"),
                "note": catatan,
            }
        )

    # Bungkus seluruh statistik, daftar pengecualian, dan rincian pemetaan ke dalam 1 objek JSON
    summary = {
        "live_verified": live_verified,
        "counts": {
            "total_linked_individuals": len(LOD_MAPPINGS),
            "wikidata_links": sum(1 for *_, q, _, _ in LOD_MAPPINGS if q),
            "dbpedia_links": sum(1 for *_, d, _ in LOD_MAPPINGS if d),
            "total_lod_triples": len(lod_g),
            "tbox_triples": len(tbox),
            "abox_triples": len(abox),
            "union_tbox_abox_lod_triples": len(union_g),
            "by_category": per_kat,
        },
        "excluded_entities": EXCLUDED_ENTITIES,
        "mappings": records,
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[6] Ringkasan pemetaan tersimpan di: {OUT_JSON.relative_to(ROOT)}")

    # Cetak ringkasan akhir per kategori di terminal
    print("\n=== RINGKASAN PEMETAAN LINKED OPEN DATA ===")
    for kat, st in per_kat.items():
        print(f"  - {kat:16s}: {st['entitas']:2d} entitas | Wikidata={st['wikidata']:2d} | DBpedia={st['dbpedia']:2d}")
    print(f"  TOTAL            : {len(LOD_MAPPINGS):2d} entitas | {len(lod_g)} triples owl:sameAs")
    return 0


if __name__ == "__main__":
    sys.exit(main())
