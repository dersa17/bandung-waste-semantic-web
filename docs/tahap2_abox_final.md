# Tahap 2 (Bagian 5 — Final) — Pembentukan `data_abox_text.ttl` dan Penggabungan Menjadi `data_abox.ttl`

Dokumen ini merangkum konversi hasil ekstraksi pengetahuan tervalidasi (`outputs/re_results.json` dan sinonim terverifikasi `outputs/er_results.json`) menjadi `data_abox_text.ttl`, penggabungannya dengan `data_abox_structured.ttl` menjadi luaran resmi Tahap 2 **`data_abox.ttl`**, serta hasil validasi menyeluruh terhadap `ontology_tbox.ttl`.

---

## 1. Alur Pembentukan & Penggabungan (`scripts/build_abox_final.py`)

```mermaid
flowchart LR
    T["ontology_tbox.ttl<br/>(124 triples)"] --> V
    S["data_abox_structured.ttl<br/>(2.365 triples)"] --> U["RDFLib Graph Union<br/>(g_structured + g_text)"]
    RE["outputs/re_results.json<br/>(27 relasi tervalidasi saja)"] --> B["bangun_abox_text()"]
    ER["outputs/er_results.json<br/>(9 sinonim terverifikasi)"] --> B
    B --> TX["data_abox_text.ttl<br/>(98 triples)"]
    TX --> U
    U --> V["validasi_khusus_final()<br/>(7 cek kualitas + T-Box)"]
    V -->|LOLOS| F["data_abox.ttl<br/>(2.461 triples)"]
```

Jalankan:
```powershell
.\.venv\Scripts\python.exe scripts\build_abox_final.py
```

---

## 2. Daftar Validasi yang Dijalankan pada A-Box Akhir

Seluruh 7 pemeriksaan berikut **LOLOS (0 error)** sebelum file ditulis:

1. **Konsistensi T-Box penuh (`validasi_tbox`):** setiap kelas (`rdf:type`) dan predikat terdaftar pada `ontology_tbox.ttl`, seluruh *ObjectProperty* bernilai resource dan *DatatypeProperty* bernilai literal, seluruh `rdfs:domain` & `rdfs:range` terpenuhi, serta aturan `owl:AllDisjointClasses` (`ex:PET`..`ex:Other`) dan `owl:disjointWith` (`ex:Kota` vs `ex:Kecamatan`) tidak dilanggar.
2. **Tipe spesifik individu plastik dipertahankan (siap Reasoning Tahap 4):** terdapat tepat **7 individu** plastik bertipe subkelas spesifik (`ex:PET`..`ex:Other`) dan **0 triple eksplisit** `rdf:type ex:JenisPlastik`.
3. **Properti khusus reasoning tidak ditulis eksplisit:** **0 triple** `ex:beradaDiKota` dan **0 triple** `ex:beradaDiWilayah`.
4. **Bebas relasi terblokir:** tidak satu pun dari 5 kandidat pada `blocked_relations_audit` (termasuk `Bank Sampah Resik` `CANDIDATE_REVIEW`, `styrofoam` `UNRESOLVED_SUBTYPE`, dan `polietilen` `UNRESOLVED_AMBIGUOUS`) masuk ke `data_abox_text.ttl` maupun `data_abox.ttl`.
5. **Bebas individu duplikat & URI sementara:** tidak ada `ex:Benda_*` tersisa; setiap individu pada `data_abox.ttl` memiliki tepat 1 `rdf:type`; 2 triple lokasi `ART003` yang sudah ada di `data_abox_structured.ttl` otomatis dideduplikasi oleh operasi union RDFLib.
6. **Integritas referensi lintas-file:** seluruh subjek dan objek resource di `data_abox_text.ttl` terdefinisi tipenya di `data_abox.ttl`.
7. **Uji parse ulang & kesiapan Fuseki (Tahap 3):** `data_abox_text.ttl`, `data_abox.ttl`, serta gabungan `ontology_tbox.ttl + data_abox.ttl` (**2.585 triples**) berhasil di-*parse* ulang tanpa error.

---

## 3. Ringkasan Kuantitatif A-Box Akhir

### 3.1 Jumlah RDF Triples

| Berkas / Tahap | Jumlah Triples | Keterangan |
|---|---:|---|
| `ontology_tbox.ttl` | 124 | Skema kelas, properti, domain/range, disjointness |
| `data_abox_structured.ttl` | 2.365 | Dari direktori bank sampah (435) & katalog plastik (7) |
| `data_abox_text.ttl` | 98 | Dari ekstraksi `artikel.csv` (termasuk 2 triple lokasi terkonfirmasi silang) |
| **`data_abox.ttl` (Final)** | **2.461** | **+96 triple baru netto** (2 triple terkonfirmasi otomatis dideduplikasi union) |
| Union `T-Box + A-Box Final` | **2.585** | Siap diunggah ke Apache Jena Fuseki (Tahap 3) |

### 3.2 Jumlah Individu per Kelas

| Kelas Ontologi (`ontology_tbox.ttl`) | Sebelum (`structured`) | Setelah (`data_abox.ttl`) | Perubahan |
|---|---:|---:|---:|
| `ex:BankSampah` | 435 | 435 | 0 |
| `ex:Kecamatan` | 29 | 29 | 0 |
| `ex:Kota` | 1 | 1 | 0 |
| `ex:JenisPlastik` *(via subkelas `ex:PET`..`ex:Other`)* | 7 | 7 | 0 |
| `ex:JenisPlastik` *(tipe eksplisit umum)* | 0 | 0 | 0 *(dipertahankan untuk Tahap 4)* |
| `ex:ContohSampahPlastik` | 0 | **7** | **+7** |
| `ex:ProsesDaurUlang` | 0 | **7** | **+7** |
| `ex:ProdukDaurUlang` | 18 | **24** | **+6** |
| **Total Individu Unik** | **490** | **510** | **+20 individu baru** |

---

## 4. Rincian Fakta Baru dari Ekstraksi `artikel.csv`

### 4.1 20 Individu Baru
- **`ex:ContohSampahPlastik` (7):** `ex:Sampah_BotolPET`, `ex:Sampah_BotolPlastik`, `ex:Sampah_KemasanAirMineral`, `ex:Sampah_PeralatanMakan`, `ex:Sampah_PeralatanRumahTangga`, `ex:Sampah_Pipa`, `ex:Sampah_TutupBotol`.
- **`ex:ProsesDaurUlang` (7):** `ex:Proses_CompressionMolding`, `ex:Proses_DaurUlangMekanis`, `ex:Proses_Ekstrusi`, `ex:Proses_MetodeKering`, `ex:Proses_Pencucian`, `ex:Proses_PengecilanUkuran`, `ex:Proses_PengondisianSerpihan`.
- **`ex:ProdukDaurUlang` (6):** `ex:Produk_CampuranAspalACWC`, `ex:Produk_GranulatPET`, `ex:Produk_KlemPemegangPipaParalon`, `ex:Produk_PavingBlock`, `ex:Produk_PavingBlokBeton`, `ex:Produk_PoliesterStapleFiber`.

### 4.2 25 Fakta Relasi Baru (+ 2 Terkonfirmasi Silang)
- **`ex:dapatDiolahDengan` (+8):**
  - `ex:JenisPlastik_PET` → `CompressionMolding`, `DaurUlangMekanis`, `Ekstrusi`, `Pencucian`, `PengecilanUkuran`, `PengondisianSerpihan`
  - `ex:JenisPlastik_PP` → `CompressionMolding`
  - `ex:JenisPlastik_PVC` → `MetodeKering`
- **`ex:memilikiContohProduk` (+7):**
  - `ex:JenisPlastik_PET` → `GranulatPET`, `KlemPemegangPipaParalon`, `PoliesterStapleFiber`
  - `ex:JenisPlastik_HDPE` → `PavingBlock`
  - `ex:JenisPlastik_LDPE` → `PavingBlokBeton`
  - `ex:JenisPlastik_PP` → `KlemPemegangPipaParalon`
  - `ex:JenisPlastik_PVC` → `CampuranAspalACWC`
- **`ex:menghasilkanProduk` (+3):**
  - `ex:Proses_CompressionMolding` → `ex:Produk_KlemPemegangPipaParalon`
  - `ex:Proses_Ekstrusi` → `ex:Produk_GranulatPET`
  - `ex:Proses_MetodeKering` → `ex:Produk_CampuranAspalACWC`
- **`ex:terbuatDari` (+7):**
  - `ex:Sampah_BotolPET`, `ex:Sampah_BotolPlastik`, `ex:Sampah_KemasanAirMineral` → `ex:JenisPlastik_PET`
  - `ex:Sampah_PeralatanMakan`, `ex:Sampah_PeralatanRumahTangga`, `ex:Sampah_TutupBotol` → `ex:JenisPlastik_PP`
  - `ex:Sampah_Pipa` → `ex:JenisPlastik_PVC`
- **Terkonfirmasi silang dengan `data_abox_structured.ttl` (2, tidak menduplikasi triple):**
  - `ex:BankSampah_BANDUNG23-0143 ex:beradaDiKecamatan ex:Kecamatan_BuahBatu`
  - `ex:Kecamatan_BuahBatu ex:bagianDariKota ex:Kota_Bandung`

### 4.3 Pengayaan 9 `ex:search_terms` Terverifikasi pada Individu Lama
- `ex:BankSampah_BANDUNG23-0143`: `"Bank Sampah Pinter"`
- `ex:Kecamatan_BuahBatu`: `"Kecamatan Buahbatu"`
- `ex:JenisPlastik_HDPE`: `"PE-HD"` *(typo `High Density Polythylene` tidak dimasukkan)*
- `ex:JenisPlastik_LDPE`: `"PE-LD"`, `"low-density polyethylene"`
- `ex:JenisPlastik_PVC`: `"V"`, `"polivinilklorida"`
- `ex:JenisPlastik_PP`: `"polipropilen"`
- `ex:JenisPlastik_PS`: `"polisterina"`

---

## 5. Kesiapan Menuju Tahap 3

Seluruh luaran **Tahap 2 (Milestone 2)** kini lengkap: pipeline NER, ER, RE, log pengujian & evaluasi komparatif (in-domain & unseen), `data_abox_structured.ttl`, `data_abox_text.ttl`, dan **`data_abox.ttl`**. Langkah berikutnya adalah **Tahap 3**: konfigurasi server **Apache Jena Fuseki** (`config.ttl` + `arq:serviceAllowed`), unggah gabungan `ontology_tbox.ttl + data_abox.ttl`, penautan **Linked Open Data (LOD)** ke Wikidata/DBpedia (`owl:sameAs`), serta uji **Federated Query (`SERVICE`)**.
