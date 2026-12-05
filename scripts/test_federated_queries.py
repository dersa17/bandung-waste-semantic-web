"""
===============================================================================
TAHAP 3 (SUB-TAHAP 3.3) — PENGUJIAN LIVE FEDERATED QUERY (SPARQL SERVICE)
(Apache Jena Fuseki Lokal + Wikidata + DBpedia via SPARQLWrapper)
===============================================================================

Tujuan:
  Menguji secara otomatis berkas kueri SPARQL pada folder `queries/` terhadap
  server lokal Apache Jena Fuseki (http://localhost:3030/bandung_waste/query)
  menggunakan pustaka `SPARQLWrapper` (sesuai Slide 31 Global Knowledge Platform):
    1. queries/01_lokal_bank_per_kecamatan.rq          (Kueri lokal Fuseki)
    2. queries/02_federated_kota_wikidata.rq           (Federated SERVICE -> Wikidata: Kota Bandung)
    3. queries/03_federated_kecamatan_wikidata.rq      (Federated SERVICE -> Wikidata: 29 Kecamatan + Koordinat)
    4. queries/04_federated_plastik_proses_wikidata.rq (Federated SERVICE -> Wikidata: 6 Plastik + 4 Proses)
    5. queries/05_federated_dbpedia_pet.rq             (Opsional via --include-dbpedia: DBpedia PET)

  Seluruh bukti eksekusi (waktu respon, jumlah baris, dan data hasil) disimpan
  ke `outputs/federated_query_results.json` untuk dokumentasi BAB III.4 & Lampiran C.

Prasyarat:
  Server Fuseki harus berjalan dengan `arq:serviceAllowed "true"` (`.\\scripts\\start_fuseki.ps1`).

Jalankan dari root proyek:
  .\\.venv\\Scripts\\python.exe scripts\\test_federated_queries.py
  .\\.venv\\Scripts\\python.exe scripts\\test_federated_queries.py --include-dbpedia
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

from SPARQLWrapper import JSON, SPARQLWrapper

# ---------------------------------------------------------------------------
# 1. Konfigurasi Endpoint & User-Agent Resmi
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
QUERIES_DIR = ROOT / "queries"
OUT_JSON = ROOT / "outputs" / "federated_query_results.json"

DEFAULT_ENDPOINT = "http://localhost:3030/bandung_waste/query"
USER_AGENT = "BandungWasteSemanticWeb/1.0 (Capstone Project IN264 Universitas Kristen Maranatha)"

# Daftar skenario kueri inti (wajib lolos) & opsional (DBpedia)
CORE_QUERIES: list[dict[str, Any]] = [
    {
        "id": "Q01_LOKAL_KECAMATAN",
        "file": "01_lokal_bank_per_kecamatan.rq",
        "title": "Kueri Lokal: Top 10 Kecamatan berdasarkan Jumlah Bank Sampah",
        "mode": "LOCAL_FUSEKI",
        "min_rows": 10,
        "required": True,
    },
    {
        "id": "Q02_FED_WIKIDATA_KOTA",
        "file": "02_federated_kota_wikidata.rq",
        "title": "Federated Query (Wikidata): Profil Kota Bandung + Total 29 Kecamatan & 437 Bank Sampah",
        "mode": "FEDERATED_WIKIDATA",
        "min_rows": 1,
        "required": True,
    },
    {
        "id": "Q03_FED_WIKIDATA_KECAMATAN",
        "file": "03_federated_kecamatan_wikidata.rq",
        "title": "Federated Query (Wikidata): 29 Kecamatan + Jumlah Bank Sampah + Koordinat Peta (wdt:P625)",
        "mode": "FEDERATED_WIKIDATA",
        "min_rows": 29,
        "required": True,
    },
    {
        "id": "Q04_FED_WIKIDATA_KATALOG",
        "file": "04_federated_plastik_proses_wikidata.rq",
        "title": "Federated Query (Wikidata): 6 Jenis Plastik & 4 Proses Daur Ulang + Deskripsi & Wikipedia",
        "mode": "FEDERATED_WIKIDATA",
        "min_rows": 10,
        "required": True,
    },
]

OPTIONAL_DBPEDIA_QUERY: dict[str, Any] = {
    "id": "Q05_FED_DBPEDIA_PET",
    "file": "05_federated_dbpedia_pet.rq",
    "title": "Federated Query Opsional (DBpedia): Abstrak Ensiklopedia Jenis Plastik PET",
    "mode": "FEDERATED_DBPEDIA",
    "min_rows": 1,
    "required": False,
}


# ---------------------------------------------------------------------------
# 2. Eksekusi Kueri Melalui SPARQLWrapper (Sesuai Pola Slide 31)
# ---------------------------------------------------------------------------
def run_query(endpoint_url: str, query_text: str, timeout: int = 35) -> tuple[list[str], list[dict[str, str]], float]:
    """Kirim kueri SPARQL ke Fuseki menggunakan SPARQLWrapper dan ukur waktu eksekusinya (ms)."""
    sparql = SPARQLWrapper(endpoint_url, agent=USER_AGENT)
    sparql.setQuery(query_text)
    sparql.setReturnFormat(JSON)
    sparql.setTimeout(timeout)

    t0 = time.perf_counter()
    raw = sparql.query().convert()
    elapsed_ms = round((time.perf_counter() - t0) * 1000, 1)

    vars_list: list[str] = raw.get("head", {}).get("vars", [])
    rows: list[dict[str, str]] = []
    for b in raw.get("results", {}).get("bindings", []):
        rows.append({v: b[v]["value"] for v in vars_list if v in b})
    return vars_list, rows, elapsed_ms


def _ringkas(val: str, max_len: int = 80) -> str:
    """Potong teks panjang agar tampilan log terminal tetap ringkas dan mudah dibaca."""
    val = " ".join(val.split())
    return val if len(val) <= max_len else val[: max_len - 3] + "..."


# ---------------------------------------------------------------------------
# 3. Alur Utama Pengujian
# ---------------------------------------------------------------------------
def main() -> int:
    parser = argparse.ArgumentParser(description="Uji live Federated Query SPARQL pada Fuseki lokal.")
    parser.add_argument("--endpoint", default=DEFAULT_ENDPOINT, help=f"Endpoint SPARQL Fuseki (default: {DEFAULT_ENDPOINT})")
    parser.add_argument("--include-dbpedia", action="store_true", help="Sertakan uji opsional SERVICE ke DBpedia (Q05).")
    args = parser.parse_args()

    specs = list(CORE_QUERIES)
    if args.include_dbpedia:
        specs.append(OPTIONAL_DBPEDIA_QUERY)

    print("==============================================================================")
    print(" UJI LIVE FEDERATED QUERY (SPARQL SERVICE) — APACHE JENA FUSEKI + LOD")
    print("==============================================================================")
    print(f"Endpoint Fuseki : {args.endpoint}")
    print(f"User-Agent      : {USER_AGENT}\n")

    all_required_ok = True
    results_report: list[dict[str, Any]] = []

    for idx_spec, spec in enumerate(specs):
        # Jeda sopan 2 detik antarkueri federasi untuk menghormati kebijakan rate-limit Wikidata (1 RPS)
        if idx_spec > 0 and spec["mode"].startswith("FEDERATED"):
            time.sleep(2.0)
        q_path = QUERIES_DIR / spec["file"]
        q_text = q_path.read_text(encoding="utf-8")
        print(f"--- [{spec['id']}] {spec['title']} ---")
        print(f"    Berkas : queries/{spec['file']} ({spec['mode']})")

        try:
            timeout = 20 if not spec["required"] else 35
            vars_list, rows, elapsed_ms = run_query(args.endpoint, q_text, timeout=timeout)
            ok = len(rows) >= spec["min_rows"]
            status = "OK" if ok else f"KURANG (dapat {len(rows)}, minimal {spec['min_rows']})"
            if not ok and spec["required"]:
                all_required_ok = False
            print(f"    Status : {status} | Baris: {len(rows)} | Waktu: {elapsed_ms} ms")

            # Cetak maksimal 5 baris sampel hasil agar mudah dibaca & diverifikasi
            for idx, r in enumerate(rows[:5], start=1):
                pairs = " | ".join(f"{k}={_ringkas(v)}" for k, v in r.items())
                print(f"      {idx}. {pairs}")
            if len(rows) > 5:
                print(f"      ... (+{len(rows) - 5} baris lainnya)")

            results_report.append(
                {
                    "id": spec["id"],
                    "file": f"queries/{spec['file']}",
                    "title": spec["title"],
                    "mode": spec["mode"],
                    "required": spec["required"],
                    "status": "OK" if ok else "PARTIAL",
                    "row_count": len(rows),
                    "elapsed_ms": elapsed_ms,
                    "variables": vars_list,
                    "rows": rows,
                }
            )
        except Exception as exc:
            if spec["required"]:
                all_required_ok = False
                tag = "GAGAL"
            else:
                tag = "OPSIONAL TIMEOUT/UNAVAILABLE"
            print(f"    Status : {tag} -> {exc}")
            results_report.append(
                {
                    "id": spec["id"],
                    "file": f"queries/{spec['file']}",
                    "title": spec["title"],
                    "mode": spec["mode"],
                    "required": spec["required"],
                    "status": "ERROR" if spec["required"] else "SKIPPED_EXTERNAL_TIMEOUT",
                    "error": str(exc),
                }
            )
        print()

    # Simpan seluruh bukti hasil eksekusi ke JSON
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(
        json.dumps(
            {
                "endpoint": args.endpoint,
                "all_core_passed": all_required_ok,
                "queries": results_report,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[INFO] Hasil lengkap tersimpan di: {OUT_JSON.relative_to(ROOT)}")
    if all_required_ok:
        print("[OK] Seluruh 4 skenario kueri inti (Lokal + Federated Wikidata) LOLOS 100%!")
        return 0
    print("[X] Terdapat kueri inti yang gagal — periksa log di atas.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
