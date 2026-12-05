"""
===============================================================================
TAHAP 3 (SUB-TAHAP 3.2) — UNGGAH DATASET KE APACHE JENA FUSEKI & VERIFIKASI
===============================================================================

Tujuan:
  Mengunggah gabungan 3 berkas RDF Turtle proyek:
    1. ontology_tbox.ttl   (124 triples — skema kelas, properti, disjointness)
    2. data_abox.ttl       (2.953 triples — 520 individu lokal + relasi)
    3. data_lod_links.ttl  (51 triples — jembatan owl:sameAs ke Wikidata & DBpedia)
  ke server lokal Apache Jena Fuseki (http://localhost:3030/bandung_waste)
  melalui Graph Store Protocol (HTTP PUT ke /data), lalu memverifikasi jumlah
  triple dan menjalankan beberapa kueri SPARQL lokal untuk memastikan data aktif.

Prasyarat:
  Server Fuseki harus sudah berjalan (jalankan di terminal lain):
    .\\scripts\\start_fuseki.ps1

Jalankan dari root proyek:
  .\\.venv\\Scripts\\python.exe scripts\\load_fuseki.py
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import requests
from rdflib import Graph

# ---------------------------------------------------------------------------
# 1. Konfigurasi Path & Endpoint Lokal Fuseki
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
RDF_FILES = [
    ROOT / "ontology_tbox.ttl",
    ROOT / "data_abox.ttl",
    ROOT / "data_lod_links.ttl",
]

DEFAULT_FUSEKI = "http://localhost:3030"
DEFAULT_DATASET = "bandung_waste"


# ---------------------------------------------------------------------------
# 2. Fungsi Bantu Komunikasi dengan Fuseki (Ping, Upload, Query)
# ---------------------------------------------------------------------------
def cek_server_aktif(base_url: str) -> str:
    """Pastikan server Fuseki merespons pada endpoint $/ping."""
    r = requests.get(f"{base_url}/$/ping", timeout=5)
    r.raise_for_status()
    return r.text.strip()


def gabung_berkas_ttl(paths: list[Path]) -> tuple[bytes, int]:
    """Gabungkan T-Box + A-Box + LOD Links memakai RDFLib menjadi 1 payload Turtle bersih."""
    g = Graph()
    for p in paths:
        if not p.exists():
            raise FileNotFoundError(f"Berkas RDF tidak ditemukan: {p}")
        sub = Graph().parse(p, format="turtle")
        print(f"    - Memuat {p.name:22s}: {len(sub):5d} triples")
        g += sub
    # Serialisasikan ke bytes UTF-8 agar siap dikirim via HTTP PUT
    payload = g.serialize(format="turtle").encode("utf-8")
    return payload, len(g)


def unggah_ke_fuseki(base_url: str, dataset: str, ttl_bytes: bytes) -> int:
    """
    Unggah seluruh triple ke Default Graph Fuseki via Graph Store Protocol (HTTP PUT).
    PUT digunakan agar idempoten: mengganti isi Default Graph dengan versi terbaru
    sehingga tidak terjadi duplikasi bila skrip dijalankan ulang.
    """
    data_url = f"{base_url}/{dataset}/data?default"
    r = requests.put(
        data_url,
        data=ttl_bytes,
        headers={"Content-Type": "text/turtle; charset=utf-8"},
        timeout=30,
    )
    r.raise_for_status()
    return r.status_code


def jalankan_sparql(base_url: str, dataset: str, query: str) -> list[dict]:
    """Jalankan kueri SPARQL SELECT ke endpoint lokal Fuseki dan kembalikan bindings."""
    r = requests.post(
        f"{base_url}/{dataset}/query",
        data={"query": query},
        headers={"Accept": "application/sparql-results+json"},
        timeout=15,
    )
    r.raise_for_status()
    return r.json()["results"]["bindings"]


# ---------------------------------------------------------------------------
# 3. Alur Utama Upload & Verifikasi
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Unggah T-Box + A-Box + LOD ke Apache Jena Fuseki.")
    parser.add_argument("--url", default=DEFAULT_FUSEKI, help="URL dasar Fuseki (default: http://localhost:3030)")
    parser.add_argument("--dataset", default=DEFAULT_DATASET, help="Nama dataset Fuseki (default: bandung_waste)")
    args = parser.parse_args()

    # Langkah 1: Pastikan server Fuseki sudah menyala
    try:
        ping_ts = cek_server_aktif(args.url)
        print(f"[1] Server Fuseki aktif ({args.url}) -> ping: {ping_ts}")
    except Exception as exc:
        print(f"[X] Tidak dapat terhubung ke Fuseki di {args.url}: {exc}")
        print("    Jalankan terlebih dahulu: .\\scripts\\start_fuseki.ps1")
        return 1

    # Langkah 2: Gabungkan 3 berkas RDF proyek (T-Box + A-Box + LOD Links)
    print("[2] Membaca & menggabungkan berkas RDF lokal:")
    ttl_bytes, expected_triples = gabung_berkas_ttl(RDF_FILES)
    print(f"    -> Total gabungan lokal    : {expected_triples:5d} triples")

    # Langkah 3: Unggah ke Default Graph Fuseki melalui Graph Store Protocol
    status = unggah_ke_fuseki(args.url, args.dataset, ttl_bytes)
    print(f"[3] Unggah ke {args.url}/{args.dataset}/data?default : HTTP {status} OK")

    # Langkah 4: Verifikasi jumlah triple yang tersimpan di Fuseki lewat SPARQL COUNT
    q_count = "SELECT (COUNT(*) AS ?total) WHERE { ?s ?p ?o }"
    total_fuseki = int(jalankan_sparql(args.url, args.dataset, q_count)[0]["total"]["value"])
    print(f"[4] Verifikasi COUNT(*) Fuseki : {total_fuseki} triples (harapan: {expected_triples})")
    if total_fuseki != expected_triples:
        print(f"[X] Jumlah triple tidak cocok! Fuseki={total_fuseki} vs Lokal={expected_triples}")
        return 1

    # Langkah 5: Uji beberapa kueri SPARQL lokal (ringkasan entitas & jembatan owl:sameAs)
    q_stats = """
    PREFIX ex:  <https://example.org/daurulang#>
    PREFIX owl: <http://www.w3.org/2002/07/owl#>
    SELECT
      (COUNT(DISTINCT ?bank) AS ?nBank)
      (COUNT(DISTINCT ?kec)  AS ?nKec)
      (COUNT(DISTINCT ?proc) AS ?nProses)
      (COUNT(DISTINCT ?lod)  AS ?nLodTriple)
    WHERE {
      { ?bank a ex:BankSampah }
      UNION { ?kec a ex:Kecamatan }
      UNION { ?proc a ex:ProsesDaurUlang }
      UNION { ?s owl:sameAs ?lod }
    }
    """
    st = jalankan_sparql(args.url, args.dataset, q_stats)[0]
    print("[5] Uji kueri SPARQL lokal     : OK")
    print(f"    - BankSampah               : {st['nBank']['value']}")
    print(f"    - Kecamatan                : {st['nKec']['value']}")
    print(f"    - ProsesDaurUlang          : {st['nProses']['value']}")
    print(f"    - Target LOD (owl:sameAs)  : {st['nLodTriple']['value']} URI global")

    # Cek khusus jumlah triple owl:sameAs
    q_sameas = "PREFIX owl: <http://www.w3.org/2002/07/owl#> SELECT (COUNT(*) AS ?n) WHERE { ?s owl:sameAs ?o }"
    n_sameas = int(jalankan_sparql(args.url, args.dataset, q_sameas)[0]["n"]["value"])
    print(f"    - Total triple owl:sameAs  : {n_sameas}")
    print(f"\n[OK] Dataset /{args.dataset} siap diuji di {args.url}/dataset.html")
    return 0


if __name__ == "__main__":
    sys.exit(main())
