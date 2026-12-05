# Tahap 3 (Milestone 3) — Manajemen Triplestore Apache Jena Fuseki & Integrasi Linked Open Data (LOD)

Dokumen ini mendokumentasikan implementasi **Tahap 3** pada *Sistem Katalog Daur Ulang Plastik & Pemetaan Bank Sampah Berbasis Semantic Web di Kota Bandung*, yang mencakup penautan individu lokal ke **Wikidata & DBpedia** (`owl:sameAs`), konfigurasi server **Apache Jena Fuseki 2.4.1** berbasis penyimpanan persisten **TDB**, serta pengujian *live* **Federated Query (`SPARQL SERVICE`)**.

---

## 1. Arsitektur Integrasi Triplestore & Linked Open Data

```mermaid
flowchart LR
    T["ontology_tbox.ttl<br/>(124 triples)"] --> L["scripts/load_fuseki.py<br/>(HTTP PUT /data?default)"]
    A["data_abox.ttl<br/>(2.953 triples)"] --> L
    D["data_lod_links.ttl<br/>(51 triples owl:sameAs)"] --> L
    L --> F["Apache Jena Fuseki 2.4.1<br/>http://localhost:3030/bandung_waste<br/>(TDB Persistent + arq:serviceAllowed=true)"]
    F <-->|"SPARQL SERVICE (real-time)"| WD["Wikidata SPARQL Endpoint<br/>https://query.wikidata.org/sparql"]
    F <-.->|"SPARQL SERVICE (opsional)"| DBP["DBpedia SPARQL Endpoint<br/>https://dbpedia.org/sparql"]
    U["Fuseki UI / Postman /<br/>Python SPARQLWrapper"] <--> F
```

---

## 2. Sub-Tahap 3.1 — Penautan Entitas Lokal ke LOD (`data_lod_links.ttl`)

Skrip [`scripts/build_lod_links.py`](../scripts/build_lod_links.py) memverifikasi eksistensi setiap individu lokal pada `data_abox.ttl` sekaligus mengueri langsung (*live SPARQL*) endpoint publik **Wikidata** dan **DBpedia** (dengan header `User-Agent` resmi) untuk menghasilkan:
- **`data_lod_links.ttl`** (`51` triple `owl:sameAs`, modular terpisah dari `data_abox.ttl`)
- **`outputs/lod_mapping_summary.json`** (metadata label, koordinat, dan jumlah triple DBpedia)

### Ringkasan Cakupan Pemetaan (`40` Individu Lokal → `51` Triple `owl:sameAs`)

| Kategori Entitas | Jumlah Individu | Wikidata (`wd:Q-ID`) | DBpedia (`dbr:Resource`) | Contoh Pemetaan |
| :--- | :---: | :---: | :---: | :--- |
| **Kota** | 1 | 1 | 1 | `ex:Kota_Bandung` → `wd:Q10389`, `dbr:Bandung` |
| **Kecamatan** | 29 | **29** *(seluruhnya punya `wdt:P625`)* | 0 | `ex:Kecamatan_Coblong` → `wd:Q1727781` |
| **Jenis Plastik (1–6)** | 6 | 6 | 6 | `ex:JenisPlastik_PET` → `wd:Q145863`, `dbr:Polyethylene_terephthalate` |
| **Proses Daur Ulang** | 4 | 4 | 4 | `ex:Proses_InjectionMolding` → `wd:Q260606`, `dbr:Injection_moulding` |
| **Total** | **40** | **40** | **11** | **51 triple `owl:sameAs`** *(Union T-Box + A-Box + LOD = **3.128 triples**)* |

### Daftar Pemetaan Entitas Utama (Kota, 6 Jenis Plastik, & 4 Proses Daur Ulang)

| URI Lokal (`ex:`) | Wikidata (`wd:`) | DBpedia (`dbr:`) | Catatan Verifikasi Live |
| :--- | :--- | :--- | :--- |
| `ex:Kota_Bandung` | `wd:Q10389` | `dbr:Bandung` | Populasi, situs resmi, koordinat; DBpedia `885` triples |
| `ex:JenisPlastik_PET` | `wd:Q145863` | `dbr:Polyethylene_terephthalate` | Kode resin 1; DBpedia `355` triples |
| `ex:JenisPlastik_HDPE` | `wd:Q2641430` | `dbr:High-density_polyethylene` | Kode resin 2; DBpedia `195` triples |
| `ex:JenisPlastik_PVC` | `wd:Q146368` | `dbr:Polyvinyl_chloride` | Kode resin 3; DBpedia `385` triples |
| `ex:JenisPlastik_LDPE` | `wd:Q2033818` | `dbr:Low-density_polyethylene` | Kode resin 4; DBpedia `166` triples |
| `ex:JenisPlastik_PP` | `wd:Q146174` | `dbr:Polypropylene` | Kode resin 5; DBpedia `340` triples |
| `ex:JenisPlastik_PS` | `wd:Q146243` | `dbr:Polystyrene` | Kode resin 6; DBpedia `432` triples |
| `ex:Proses_Ekstrusi` | `wd:Q2738101` | `dbr:Plastic_extrusion` | Ekstrusi plastik; DBpedia `103` triples |
| `ex:Proses_CompressionMolding` | `wd:Q940262` | `dbr:Compression_molding` | Pencetakan tekan; DBpedia `63` triples |
| `ex:Proses_InjectionMolding` | `wd:Q260606` | `dbr:Injection_moulding` | Ejaan British terverifikasi; DBpedia `256` triples |
| `ex:Proses_Pirolisis` | `wd:Q176848` | `dbr:Pyrolysis` | Dekomposisi termal; DBpedia `377` triples |

*Seluruh 29 kecamatan (`ex:Kecamatan_Andir` `wd:Q1727508` s.d. `ex:Kecamatan_UjungBerung` `wd:Q1727915`) terverifikasi berada di bawah `wdt:P131 wd:Q10389` pada Wikidata dengan koordinat `wdt:P625` lengkap. Lihat daftar lengkap 29 kecamatan pada [`data_lod_links.ttl`](../data_lod_links.ttl) dan [`outputs/lod_mapping_summary.json`](../outputs/lod_mapping_summary.json).*

### Catatan Kejujuran Semantik (Entitas yang Sengaja Tidak Diberi `owl:sameAs`)
1. **`ex:JenisPlastik_Other` (kode resin 7):** Kategori campuran berbagai polimer (ABS, PC, nilon, SAN), bukan satu entitas polimer tunggal.
2. **`ex:Proses_DaurUlangMekanis`:** Di Wikidata/DBpedia hanya tersedia konsep yang lebih luas (`wd:Q1194111` / `dbr:Plastic_recycling`), bukan padanan 1-ke-1 khusus daur ulang mekanis.
3. **4 proses teknis lokal (`MetodeKering`, `Pencucian`, `PengecilanUkuran`, `PengondisianSerpihan`):** Tahapan operasional spesifik dari artikel penelitian tanpa item ensiklopedia 1-ke-1 eksak.
4. **29 Kecamatan pada DBpedia Inggris:** Hasil 3 pengecekan langsung ke `dbpedia.org/sparql` (via Q-ID `owl:sameAs`, sitelink Wikipedia Inggris, dan pencarian langsung nama `dbr:<Kecamatan>`) membuktikan 28 kecamatan tidak ada di DBpedia Inggris dan `dbr:Cibiru` hanya halaman *redirect* ke `List_of_districts_of_West_Java` tanpa abstrak. Karena itu, seluruh 29 kecamatan konsisten ditautkan ke **Wikidata** yang multibahasa.

---

## 3. Sub-Tahap 3.2 — Konfigurasi Apache Jena Fuseki Persisten (`fuseki/config.ttl`)

Konfigurasi server disimpan di [`fuseki/config.ttl`](../fuseki/config.ttl) untuk **Apache Jena Fuseki 2.4.1**:
- **Federated Query aktif:** `ja:context [ ja:cxtName "arq:serviceAllowed" ; ja:cxtValue "true" ]`
- **Batas waktu kueri:** `ja:context [ ja:cxtName "arq:queryTimeout" ; ja:cxtValue "30000" ]`
- **Penyimpanan persisten TDB:** `tdb:DatasetTDB` pada `fuseki/databases/bandung_waste` (di-ignore dari Git di `.gitignore`).
- **Endpoint `/bandung_waste`:** `/query`, `/sparql`, `/update`, `/upload`, `/data`, `/get`.

### Cara Menyalakan Server & Mengunggah Dataset
```powershell
# Terminal 1: Nyalakan Apache Jena Fuseki 2.4.1 (http://localhost:3030)
.\scripts\start_fuseki.ps1

# Terminal 2: Unggah T-Box (124) + A-Box (2.953) + LOD Links (51) = 3.128 triples & verifikasi
.\.venv\Scripts\python.exe scripts\load_fuseki.py
```

**Hasil verifikasi persistensi TDB:**
- Upload via `HTTP PUT /bandung_waste/data?default` (idempoten): `HTTP 200 OK`
- Verifikasi `SELECT (COUNT(*) AS ?total) WHERE { ?s ?p ?o }`: **`3.128` triples** (`437` Bank Sampah, `29` Kecamatan, `9` Proses Daur Ulang, `51` triple `owl:sameAs`)
- Uji *restart* server tanpa upload ulang: `COUNT(*)` tetap **`3.128` triples** (persistensi disk terbukti).

---

## 4. Sub-Tahap 3.3 — Pengujian Live Federated Query (`SPARQL SERVICE`)

Seluruh kueri disimpan di folder [`queries/`](../queries/) dan diuji otomatis melalui [`scripts/test_federated_queries.py`](../scripts/test_federated_queries.py) menggunakan `SPARQLWrapper` + `User-Agent` resmi ke `http://localhost:3030/bandung_waste/query`:

```powershell
.\.venv\Scripts\python.exe scripts\test_federated_queries.py
```

### Tabel Hasil Pengujian Live (Tersimpan di [`outputs/federated_query_results.json`](../outputs/federated_query_results.json))

| ID | Berkas Kueri | Mode | Baris | Waktu | Ringkasan Hasil Nyata |
| :--- | :--- | :--- | :---: | ---: | :--- |
| **Q01** | `queries/01_lokal_bank_per_kecamatan.rq` | Lokal Fuseki | 10 | `57,3 ms` | Top 10 kecamatan (`Rancasari = 59`, `Cibeunying Kidul = 37`, `Astana Anyar = 27`, `Cicendo = 27`, `Coblong = 24`, dst.) |
| **Q02** | `queries/02_federated_kota_wikidata.rq` | Federated `SERVICE` (Wikidata) | 1 | `131,5 ms` | `Kota Bandung` (`wd:Q10389`): populasi `2.875.673`, `http://bandung.go.id`, `Point(107.606944444 -6.921944444)` + lokal `29` kec, `437` bank |
| **Q03** | `queries/03_federated_kecamatan_wikidata.rq` | Federated `SERVICE` (Wikidata) | 29 | `1.086,1 ms` | Seluruh 29 kecamatan terurut dari bank sampah terbanyak lengkap dengan koordinat `wdt:P625` siap peta web |
| **Q04** | `queries/04_federated_plastik_proses_wikidata.rq` | Federated `SERVICE` (Wikidata) | 10 | `493,3 ms` | 6 jenis plastik (kode 1–6) & 4 proses daur ulang lokal diperkaya label global, deskripsi, dan URL artikel Wikipedia |
| **Q05** | `queries/05_federated_dbpedia_pet.rq` | Federated `SERVICE` (DBpedia — opsional) | *(opsional)* | — | Contoh kueri `dbo:abstract` ke DBpedia (`--include-dbpedia`); endpoint publik DBpedia Virtuoso kerap mengalami *timeout* global |

> **Optimasi Anti Rate-Limit Wikidata:** Pada `Q03` dan `Q04`, blok `SERVICE` mengeksekusi **1 permintaan batch HTTP** (memanfaatkan `wdt:P131 wd:Q10389` untuk seluruh kecamatan dan `VALUES` untuk 10 entitas katalog) sebelum di-*join* lokal di Fuseki lewat `owl:sameAs`. Pendekatan ini memangkas 39 permintaan sekuensial menjadi hanya 2 permintaan sehingga eksekusi selesai dalam `< 1,8 detik` total tanpa memicu *rate-limit* `1 RPS` (HTTP 429) Wikidata.

---

## 5. Panduan Live Demo Milestone 3 (7 Menit)

1. **Tunjukkan server Fuseki & dataset persisten (1 menit):**
   - Jalankan `.\scripts\start_fuseki.ps1`, buka http://localhost:3030/ → tunjukkan dataset **`/bandung_waste`** berisi `3.128` triples serta tunjukkan baris `arq:serviceAllowed "true"` di `fuseki/config.ttl`.
2. **Tunjukkan jembatan `owl:sameAs` (1 menit):**
   - Buka `data_lod_links.ttl` (40 entitas lokal → 51 triple `owl:sameAs`).
3. **Eksekusi langsung Federated Query di Fuseki UI / Postman (3 menit):**
   - *Via Fuseki UI:* buka tab **query** pada `/bandung_waste`, jalankan `queries/02_federated_kota_wikidata.rq`, `03_federated_kecamatan_wikidata.rq`, dan `04_federated_plastik_proses_wikidata.rq`.
   - *Via Postman:* `POST http://localhost:3030/bandung_waste/query`, Header `Content-Type: application/sparql-query`, Body `raw` berisi isi file `.rq`.
4. **Eksekusi otomatis via Python `SPARQLWrapper` (2 menit):**
   - Jalankan `.\.venv\Scripts\python.exe scripts\test_federated_queries.py` untuk memperlihatkan seluruh 4 skenario lolos 100% secara *real-time*.
