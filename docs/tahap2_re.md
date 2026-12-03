# Tahap 2 (Bagian 4) — Implementasi Relation Extraction (RE) dengan SBERT & T-Box

Dokumen ini menjelaskan implementasi **Relation Extraction (RE)** menggunakan metode **SBERT Serialization & Cosine Similarity** dengan mengacu pada *Object Property*, `rdfs:domain`, `rdfs:range`, dan `rdfs:label` di `ontology_tbox.ttl`.

---

## 1. Acuan *Object Property* pada `ontology_tbox.ttl`

Seluruh definisi properti relasi dibaca secara dinamis dari `ontology_tbox.ttl` melalui `TBoxSchema` (`scripts/re_pipeline.py`):

| Object Property T-Box | `rdfs:domain` | `rdfs:range` | `rdfs:label` (Serialisasi SBERT) | Status pada RE |
|---|---|---|---|---|
| `ex:beradaDiKecamatan` | `ex:BankSampah` | `ex:Kecamatan` | `"berada di kecamatan"` | Aktif |
| `ex:bagianDariKota` | `ex:Kecamatan` | `ex:Kota` | `"bagian dari kota"` | Aktif |
| `ex:menerimaJenisPlastik` | `ex:BankSampah` | `ex:JenisPlastik` | `"menerima jenis plastik"` | Aktif *(wajib lolos ER Gate)* |
| `ex:terbuatDari` | `ex:ContohSampahPlastik` | `ex:JenisPlastik` | `"terbuat dari"` | Aktif |
| `ex:dapatDiolahDengan` | `ex:JenisPlastik` | `ex:ProsesDaurUlang` | `"dapat diolah dengan"` | Aktif |
| `ex:menghasilkanProduk` | `ex:ProsesDaurUlang` | `ex:ProdukDaurUlang` | `"menghasilkan produk"` | Aktif |
| `ex:memilikiContohProduk` | `ex:JenisPlastik` | `ex:ProdukDaurUlang` | `"memiliki contoh produk daur ulang"` | Aktif |
| `ex:beradaDiWilayah` | `ex:BankSampah` | `ex:WilayahAdministratif` | `"berada di wilayah"` | *Diserahkan ke Reasoning Tahap 4* |
| `ex:beradaDiKota` | `ex:BankSampah` | `ex:Kota` | `"berada di kota"` | *Diserahkan ke Reasoning Tahap 4* |

---

## 2. Alur Kerja RE (`scripts/re_pipeline.py`)

```mermaid
flowchart TD
    IN["outputs/er_results.json<br/>(Entitas + URI + Status ER)"] --> S["Segmentasi per Kalimat<br/>+ Anafora Eksplisit"]
    S --> R["1. Pemisahan Peran BENDA_PLASTIK<br/>Input → ex:ContohSampahPlastik (ex:Sampah_*)<br/>Output → ex:ProdukDaurUlang (ex:Produk_*)"]
    R --> P["2. Pembentukan Pasangan Kontekstual<br/>(Klausa Lokal + Guardrail Negasi)"]
    P --> T["3. Validasi Domain & Range T-Box<br/>(ontology_tbox.ttl via RDFLib)"]
    T --> SB["4. SBERT Serialization Scoring<br/>CosSim(kalimat_sumber, '<S> <label_P> <O>.')"]
    SB --> G{"5. ER Verification Gate<br/>& Ambang SBERT (>= 0.45)"}
    G -->|Terverifikasi & >= 0.45| OK["validated_relations<br/>(Masuk ke data_abox_text.ttl)"]
    G -->|CANDIDATE_REVIEW / UNRESOLVED_* / Negasi / < 0.45| BLK["blocked_relations_audit<br/>(Dicatat, TIDAK masuk A-Box)"]
```

- **SBERT Serialization:** Setiap kandidat relasi diserialisasikan menjadi kalimat `"<Subjek> <rdfs:label predikat> <Objek>."` lalu dihitung skor Cosine Similarity-nya terhadap kalimat sumber (ambang `>= 0.45`).
- **ER Verification Gate:** Menolak pembentukan fakta dari entitas berstatus `CANDIDATE_REVIEW` (`Bank Sampah Resik`), `UNRESOLVED_AMBIGUOUS` (`polietilen`), maupun `UNRESOLVED_SUBTYPE` (`styrofoam`).
- **Guardrail Negasi:** Menolak relasi positif jika terdapat kata negasi (`tidak`, `bukan`, `menolak`, `belum`) sebelum objek penerimaan.

---

## 3. Sampel Hasil RE (`artikel.csv`)

| Artikel | Triple (`S --P--> O`) | Kalimat Serialisasi SBERT | Skor SBERT | Status |
|---|---|---|---:|---|
| ART003 | `ex:BankSampah_BANDUNG23-0143` — `ex:beradaDiKecamatan` → `ex:Kecamatan_BuahBatu` | `Bank Sampah Pinter berada di kecamatan Kecamatan Buahbatu.` | **0.8346** | Valid |
| ART003 | `ex:Kecamatan_BuahBatu` — `ex:bagianDariKota` → `ex:Kota_Bandung` | `Kecamatan Buahbatu bagian dari kota Kota Bandung.` | **0.7291** | Valid |
| ART004 | `ex:Sampah_BotolPET` — `ex:terbuatDari` → `ex:JenisPlastik_PET` | `botol PET terbuat dari PET.` | **0.7580** | Valid |
| ART004 | *(`Bank Sampah Resik` — `ex:menerimaJenisPlastik` → `PET`)* | `Bank Sampah Resik menerima jenis plastik PET.` | 0.7832 | **DIBLOKIR** (`CANDIDATE_REVIEW`) |
| ART005 | `ex:JenisPlastik_PET` — `ex:dapatDiolahDengan` → `ex:Proses_DaurUlangMekanis` | `PET dapat diolah dengan daur ulang mekanis.` | **0.8316** | Valid |
| ART005 | `ex:Proses_Ekstrusi` — `ex:menghasilkanProduk` → `ex:Produk_GranulatPET` | `ekstrusi menghasilkan produk granulat PET.` | **0.9453** | Valid |
| ART006 | `ex:Sampah_KemasanAirMineral` — `ex:terbuatDari` → `ex:JenisPlastik_PET` | `kemasan air mineral terbuat dari PET.` | **0.8071** | Valid |
| ART007 | `ex:Sampah_Pipa` — `ex:terbuatDari` → `ex:JenisPlastik_PVC` | `pipa terbuat dari PVC.` | **0.8758** | Valid |
| ART008 | `ex:JenisPlastik_HDPE` — `ex:memilikiContohProduk` → `ex:Produk_PavingBlock` | `HDPE memiliki contoh produk daur ulang paving block.` | **0.8647** | Valid |
| ART009 | `ex:JenisPlastik_LDPE` — `ex:memilikiContohProduk` → `ex:Produk_PavingBlokBeton` | `LDPE memiliki contoh produk daur ulang paving blok beton.` | **0.8869** | Valid |
| ART010 | *(`styrofoam` — `ex:dapatDiolahDengan` → `ekstrusi`)* | `styrofoam dapat diolah dengan ekstrusi.` | 0.6742 | **DIBLOKIR** (`UNRESOLVED_SUBTYPE`) |
| ART011 | `ex:JenisPlastik_PET` — `ex:memilikiContohProduk` → `ex:Produk_PoliesterStapleFiber` | `PET memiliki contoh produk daur ulang poliester staple fiber.` | **0.9243** | Valid |
| ART013 | `ex:JenisPlastik_HDPE` — `ex:dapatDiolahDengan` → `ex:Proses_Ekstrusi` | `HDPE dapat diolah dengan ekstrusi.` | **0.7483** | Valid |
| ART014 | `ex:JenisPlastik_HDPE` — `ex:dapatDiolahDengan` → `ex:Proses_InjectionMolding` | `HDPE dapat diolah dengan injection molding.` | **0.6379** | Valid |
| ART015 | `ex:JenisPlastik_LDPE` — `ex:dapatDiolahDengan` → `ex:Proses_Pirolisis` | `LDPE dapat diolah dengan pirolisis.` | **0.6441** | Valid |
| ART016 | `ex:Proses_Pirolisis` — `ex:menghasilkanProduk` → `ex:Produk_MinyakPirolisis` | `pirolisis menghasilkan produk minyak pirolisis.` | **0.9170** | Valid |
| ART017 | `ex:BankSampah_BSI-BDG-01` — `ex:menerimaJenisPlastik` → `ex:JenisPlastik_PET` | `Bank Sampah Induk Babakan Sari menerima jenis plastik PET.` | **0.8201** | Valid |

---

## 4. Eksekusi & Pengujian Fungsional

Jalankan dari root proyek:
```powershell
.\.venv\Scripts\python.exe scripts\run_re.py
```

Skrip mengekstrak **51 relasi unik tervalidasi** (45 baru + 6 terkonfirmasi dari A-Box terstruktur, termasuk 6 relasi `ex:menerimaJenisPlastik` pada Bank Sampah Induk resmi DLH Kota Bandung), mencatat **5 kandidat terblokir** secara transparan, memverifikasi kepatuhan domain/range T-Box dan anti-kebocoran, serta menyimpan luaran ke `outputs/re_results.json`.
