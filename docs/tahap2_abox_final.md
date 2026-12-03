# Tahap 2 (Bagian 5 — Final) — Pembentukan `data_abox.ttl` & Skrip Live Demo

Dokumen ini merangkum konversi hasil ekstraksi pengetahuan (`outputs/re_results.json` & sinonim terverifikasi `outputs/er_results.json`) menjadi `data_abox_text.ttl`, penggabungannya dengan `data_abox_structured.ttl` menjadi **`data_abox.ttl`**, serta penggunaan skrip **Live Demo** otomatis dari teks mentah ke RDF triples.

---

## 1. Alur Pembentukan & Penggabungan (`scripts/build_abox_final.py`)

```mermaid
flowchart LR
    T["ontology_tbox.ttl<br/>(124 triples)"] --> V
    S["data_abox_structured.ttl<br/>(2.812 triples)"] --> U["RDFLib Graph Union<br/>(g_structured + g_text)"]
    RE["outputs/re_results.json<br/>(51 relasi tervalidasi)"] --> B["bangun_abox_text()"]
    ER["outputs/er_results.json<br/>(10 sinonim terverifikasi)"] --> B
    B --> TX["data_abox_text.ttl<br/>(147 triples)"]
    TX --> U
    U --> V["validasi_khusus_final()<br/>(Validasi T-Box & Kualitas)"]
    V -->|LOLOS| F["data_abox.ttl<br/>(2.953 triples)"]
```

Jalankan:
```powershell
.\.venv\Scripts\python.exe scripts\build_abox_final.py
```

---

## 2. Ringkasan Kuantitatif A-Box Akhir

| Berkas / Tahap | Jumlah Triples | Keterangan |
|---|---:|---|
| `ontology_tbox.ttl` | 124 | Skema kelas, properti, domain/range, disjointness |
| `data_abox_structured.ttl` | 2.812 | Dari direktori bank sampah 2023 (435) + 2 Bank Sampah Induk resmi DLH Bandung (437 `schema:hasMap`) & katalog plastik (7) |
| `data_abox_text.ttl` | 147 | Dari ekstraksi `artikel.csv` (17 artikel; termasuk 6 triple lokasi terkonfirmasi & 6 `ex:menerimaJenisPlastik`) |
| **`data_abox.ttl` (Final)** | **2.953** | **+141 triple baru netto** (6 triple identik otomatis dideduplikasi union) |
| Union `T-Box + A-Box Final` | **3.077** | Siap diunggah ke Apache Jena Fuseki (Tahap 3) |

| Kelas Ontologi | Sebelum (`structured`) | Setelah (`data_abox.ttl`) | Perubahan |
|---|---:|---:|---:|
| `ex:BankSampah` | 437 | 437 | 0 |
| `ex:Kecamatan` | 29 | 29 | 0 |
| `ex:Kota` | 1 | 1 | 0 |
| `ex:JenisPlastik` *(via subkelas `ex:PET`..`ex:Other`)* | 7 | 7 | 0 |
| `ex:JenisPlastik` *(tipe eksplisit umum)* | 0 | 0 | 0 *(untuk Reasoning Tahap 4)* |
| `ex:ContohSampahPlastik` | 0 | **11** | **+11** |
| `ex:ProsesDaurUlang` | 0 | **9** | **+9** |
| `ex:ProdukDaurUlang` | 18 | **26** | **+8** |
| **Total Individu Unik** | **492** | **520** | **+28 individu baru** |

Seluruh validasi otomatis lolos (**0 error**): kepatuhan T-Box (`rdf:type`, `domain`/`range`, `AllDisjointClasses`, `disjointWith`), 0 relasi terblokir masuk A-Box, 0 URI generik `ex:Benda_*`, 0 triple eksplisit `ex:beradaDiKota`/`ex:beradaDiWilayah`, dan uji parse ulang gabungan `T-Box + A-Box`.

---

## 3. Sampel RDF Triples (`data_abox_text.ttl` & `data_abox.ttl`)

```turtle
@prefix ex: <https://example.org/daurulang#> .
@prefix schema: <https://schema.org/> .

ex:BankSampah_BANDUNG23-0143 ex:beradaDiKecamatan ex:Kecamatan_BuahBatu ;
    ex:search_terms "Bank Sampah Pinter" .

ex:Sampah_BotolPET a ex:ContohSampahPlastik ;
    ex:search_terms "botol PET" ;
    ex:terbuatDari ex:JenisPlastik_PET ;
    schema:name "botol PET"@id .

ex:Proses_Ekstrusi a ex:ProsesDaurUlang ;
    ex:menghasilkanProduk ex:Produk_GranulatPET ;
    ex:search_terms "ekstrusi" ;
    schema:name "ekstrusi"@id .

ex:JenisPlastik_PET ex:dapatDiolahDengan ex:Proses_DaurUlangMekanis,
        ex:Proses_Ekstrusi ;
    ex:memilikiContohProduk ex:Produk_GranulatPET,
        ex:Produk_PoliesterStapleFiber .
```

---

## 4. Demonstrasi Live Demo Otomatis (`scripts/demo_text_to_rdf.py`)

Untuk presentasi Milestone 2 (*mengubah paragraf teks mentah menjadi RDF triples bersih secara otomatis* tanpa menimpa `data_abox.ttl`):

```powershell
# Preset 1: End-to-end lengkap (lokasi, sampah, proses, produk)
.\.venv\Scripts\python.exe scripts\demo_text_to_rdf.py --preset 1

# Preset 2: Penyatuan sinonim & variasi istilah via SBERT Cosine Similarity
.\.venv\Scripts\python.exe scripts\demo_text_to_rdf.py --preset 2

# Preset 3: Guardrail anti-halusinasi (entitas ambigu, sub-jenis, & negasi)
.\.venv\Scripts\python.exe scripts\demo_text_to_rdf.py --preset 3

# Input paragraf bebas dari CLI atau mode interaktif
.\.venv\Scripts\python.exe scripts\demo_text_to_rdf.py --text "Bank Sampah Pinter di Kecamatan Buahbatu..."
.\.venv\Scripts\python.exe scripts\demo_text_to_rdf.py --interactive
```
