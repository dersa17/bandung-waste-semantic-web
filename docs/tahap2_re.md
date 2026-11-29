# Tahap 2 (Bagian 4) — Implementasi Relation Extraction (RE) dengan SBERT & Cosine Similarity

Dokumen ini menjelaskan perancangan, implementasi bertahap, dan evaluasi **Relation Extraction (RE)** menggunakan **SBERT Serialization & Cosine Similarity** berdasarkan hasil NER (`outputs/ner_results.json`), ER (`outputs/er_results.json`), serta *Object Property* pada `ontology_tbox.ttl` — sebelum melanjutkan ke pembentukan `data_abox_text.ttl` dan penggabungan `data_abox.ttl`.

---

## 1. Acuan *Object Property* pada `ontology_tbox.ttl`

Seluruh skema relasi dibaca **secara dinamis** dari `ontology_tbox.ttl` via RDFLib (`TBoxSchema` di `scripts/re_pipeline.py`):

| Object Property T-Box | `rdfs:domain` | `rdfs:range` | `rdfs:label` (dipakai untuk Serialisasi SBERT) | Status pada RE |
|---|---|---|---|---|
| `ex:beradaDiKecamatan` | `ex:BankSampah` | `ex:Kecamatan` | `"berada di kecamatan"` | Aktif |
| `ex:bagianDariKota` | `ex:Kecamatan` | `ex:Kota` | `"bagian dari kota"` | Aktif |
| `ex:menerimaJenisPlastik` | `ex:BankSampah` | `ex:JenisPlastik` | `"menerima jenis plastik"` | Aktif *(wajib lolos ER Gate)* |
| `ex:terbuatDari` | `ex:ContohSampahPlastik` | `ex:JenisPlastik` | `"terbuat dari"` | Aktif |
| `ex:dapatDiolahDengan` | `ex:JenisPlastik` | `ex:ProsesDaurUlang` | `"dapat diolah dengan"` | Aktif |
| `ex:menghasilkanProduk` | `ex:ProsesDaurUlang` | `ex:ProdukDaurUlang` | `"menghasilkan produk"` | Aktif |
| `ex:memilikiContohProduk` | `ex:JenisPlastik` | `ex:ProdukDaurUlang` | `"memiliki contoh produk daur ulang"` | Aktif |
| `ex:beradaDiWilayah` | `ex:BankSampah` | `ex:WilayahAdministratif` | `"berada di wilayah"` | *Diserahkan ke reasoner Tahap 4* (`subPropertyOf`) |
| `ex:beradaDiKota` | `ex:BankSampah` | `ex:Kota` | `"berada di kota"` | *Diserahkan ke reasoner Tahap 4* (keputusan desain) |

---

## 2. Arsitektur Hybrid RE (`scripts/re_pipeline.py`)

Mengikuti metode **Serialization SBERT** (membandingkan kalimat sumber dengan serialisasi `"<Subjek> <rdfs:label predikat> <Objek>."` menggunakan Cosine Similarity dari `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`), pipeline menambahkan 4 lapisan kendali agar relasi yang dihasilkan bebas dari *triples kotor*, pelanggaran skema, maupun fakta tak terverifikasi:

```mermaid
flowchart TD
    IN["outputs/er_results.json<br/>(Entitas + URI + Status ER)"] --> S["Segmentasi per Kalimat<br/>+ Memori Anafora Eksplisit"]
    S --> R["1. Klasifikasi Peran BENDA_PLASTIK<br/>Input → ex:ContohSampahPlastik (ex:Sampah_*)<br/>Output → ex:ProdukDaurUlang (ex:Produk_*)"]
    R --> P["2. Pembentukan Pasangan Kontekstual<br/>(Klausa lokal + Guardrail Negasi)"]
    P --> T["3. Validasi Domain & Range T-Box<br/>(ontology_tbox.ttl via RDFLib)"]
    T --> SB["4. SBERT Serialization Scoring<br/>CosSim(kalimat_sumber, '<S> <label_P> <O>.')"]
    SB --> G{"5. ER Verification Gate<br/>& Ambang SBERT (>= 0.45)"}
    G -->|Entitas terverifikasi & skor >= 0.45| OK["validated_relations<br/>(Siap ke data_abox_text.ttl)"]
    G -->|CANDIDATE_REVIEW / UNRESOLVED_* / Negasi / < 0.45| BLK["blocked_relations_audit<br/>(Dicatat, TIDAK masuk A-Box)"]
```

### Prinsip Pengamanan Kunci

1. **ER Verification Gate (Tidak Menghasilkan Fakta dari Entitas Ambigu / Belum Terverifikasi):**
   - Hanya entitas berstatus terverifikasi (`RESOLVED_ABOX_EXACT`, `RESOLVED_SBERT`, `RESOLVED_SBERT_BLOCKED`, `RESOLVED_CONTEXT_SYNONYM`, `NEW_ENTITY_DISCOVERED`, `NEW_ENTITY_DEDUPLICATED`) yang diizinkan membentuk relasi tervalidasi.
   - Entitas berstatus `CANDIDATE_REVIEW` (mis. `Bank Sampah Resik` di ART004), `UNRESOLVED_AMBIGUOUS` (mis. `polietilen` di ART012), dan `UNRESOLVED_SUBTYPE` (mis. `styrofoam` di ART010) **diblokir secara otomatis** dan dicatat terpisah pada `blocked_relations_audit`.
2. **Pemisahan Peran `BENDA_PLASTIK` (Konsisten dengan Keputusan Tahap NER):**
   - Konteks input (`limbah <RESIN> dari <BENDA>`, `<BENDA> terbuat dari/berbahan <RESIN>`, entitas bersarang `botol PET` di klausa input) dipetakan ke kelas **`ex:ContohSampahPlastik`** dengan URI `ex:Sampah_*`.
   - Konteks output (`menjadi produk`, `menghasilkan`, `untuk membuat`, `pembuatan`, `bahan tambahan`) dipetakan ke kelas **`ex:ProdukDaurUlang`** dengan URI `ex:Produk_*` (mempertahankan URI A-Box bila sudah ter-resolve di ER, mis. `ex:Produk_Palet`).
   - Penyebutan deskriptif/non-relasional (mis. `cacat produk serat` di ART011, `penggunaan material kemasan pangan` di ART012) tidak dipaksa membentuk triple.
3. **Anafora Lintas-Kalimat yang Terukur:** Kalimat yang memuat anafora eksplisit seperti `"Plastik tersebut"` (ART007) atau `"produk dalam penelitian tersebut"` (ART006) dikaitkan dengan resin/produk kalimat sebelumnya, sedangkan kalimat tanpa anafora (ART002 kalimat 2, ART012 kalimat 2) tidak digabungkan secara paksa.
4. **Guardrail Negasi:** Klausa negasi (`tidak`, `bukan`, `menolak`, `belum`) tepat sebelum objek penerimaan memblokir pembentukan triple positif palsu (teruji pada `RE_U04`).

---

## 3. Contoh Hasil Serialisasi & Skor SBERT (`artikel.csv`)

| Artikel | Triple Tervalidasi (`S --P--> O`) | Kalimat Serialisasi SBERT | Skor SBERT | Status |
|---|---|---|---:|---|
| ART003 | `ex:BankSampah_BANDUNG23-0143` — `ex:beradaDiKecamatan` → `ex:Kecamatan_BuahBatu` | `Bank Sampah Pinter berada di kecamatan Kecamatan Buahbatu.` | **0.8346** | Valid |
| ART003 | `ex:Kecamatan_BuahBatu` — `ex:bagianDariKota` → `ex:Kota_Bandung` | `Kecamatan Buahbatu bagian dari kota Kota Bandung.` | **0.7291** | Valid |
| ART004 | `ex:Sampah_BotolPET` — `ex:terbuatDari` → `ex:JenisPlastik_PET` | `botol PET terbuat dari PET.` | **0.7580** | Valid |
| ART004 | *(`Bank Sampah Resik` — `ex:menerimaJenisPlastik` → `PET`)* | `Bank Sampah Resik menerima jenis plastik PET.` | 0.7832 | **DIBLOKIR** (`CANDIDATE_REVIEW`) |
| ART005 | `ex:JenisPlastik_PET` — `ex:dapatDiolahDengan` → `ex:Proses_DaurUlangMekanis` | `PET dapat diolah dengan daur ulang mekanis.` | **0.8316** | Valid |
| ART005 | `ex:Proses_Ekstrusi` — `ex:menghasilkanProduk` → `ex:Produk_GranulatPET` | `ekstrusi menghasilkan produk granulat PET.` | **0.9453** | Valid |
| ART006 | `ex:Sampah_KemasanAirMineral` — `ex:terbuatDari` → `ex:JenisPlastik_PET` | `kemasan air mineral terbuat dari PET.` | **0.8071** | Valid |
| ART006 | `ex:JenisPlastik_PET` — `ex:memilikiContohProduk` → `ex:Produk_KlemPemegangPipaParalon` | `PET memiliki contoh produk daur ulang klem pipa paralon.` | **0.8098** | Valid |
| ART007 | `ex:Sampah_Pipa` — `ex:terbuatDari` → `ex:JenisPlastik_PVC` | `pipa terbuat dari PVC.` | **0.8758** | Valid |
| ART007 | `ex:JenisPlastik_PVC` — `ex:memilikiContohProduk` → `ex:Produk_CampuranAspalACWC` | `PVC memiliki contoh produk daur ulang campuran aspal AC-WC.` | **0.8205** | Valid |
| ART008 | `ex:JenisPlastik_HDPE` — `ex:memilikiContohProduk` → `ex:Produk_PavingBlock` | `HDPE memiliki contoh produk daur ulang paving block.` | **0.8647** | Valid |
| ART009 | `ex:JenisPlastik_LDPE` — `ex:memilikiContohProduk` → `ex:Produk_PavingBlokBeton` | `LDPE memiliki contoh produk daur ulang paving blok beton.` | **0.8869** | Valid |
| ART010 | *(`styrofoam` — `ex:dapatDiolahDengan` → `ekstrusi`)* | `styrofoam dapat diolah dengan ekstrusi.` | 0.6742 | **DIBLOKIR** (`UNRESOLVED_SUBTYPE`) |
| ART011 | `ex:JenisPlastik_PET` — `ex:memilikiContohProduk` → `ex:Produk_PoliesterStapleFiber` | `PET memiliki contoh produk daur ulang poliester staple fiber.` | **0.9243** | Valid |

---

## 4. Evaluasi Kuantitatif (In-Domain & Unseen Holdout End-to-End)

Jalankan:
```powershell
.\.venv\Scripts\python.exe scripts\run_re.py
```

### 4.1 Evaluasi In-Domain (`datasets/artikel.csv`, 24 segmen / 35 relasi gold vs `resources/re_gold.json`)

> **Catatan Metodologis:** Skor berikut adalah performa *in-domain* pada 12 artikel rujukan (`artikel.csv`), bukan jaminan generalisasi. Generalisasi end-to-end (`NER → ER → RE`) diukur terpisah pada Bagian 4.2.

| Mode RE | TP | FP | FN | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| **1. Baseline Pure SBERT Serialization** | 14 | 17 | 21 | 0.4516 | 0.4000 | **0.4242** |
| **2. Hybrid RE (`ER Gate + T-Box + SBERT`)** | **33** | **0** | **2** | **1.0000** | **0.9429** | **0.9706** |

- **Ringkasan hasil tervalidasi unik dari `artikel.csv`:** **27 triple relasi unik** (`ex:dapatDiolahDengan`: 8, `ex:memilikiContohProduk`: 7, `ex:terbuatDari`: 7, `ex:menghasilkanProduk`: 3, `ex:beradaDiKecamatan`: 1, `ex:bagianDariKota`: 1) + **5 kandidat diblokir** pada log audit.
- **Presisi 1.0000 (0 *False Positives*):** Seluruh fakta yang lolos konsisten dengan teks, valid secara `rdfs:domain`/`rdfs:range` T-Box, dan bebas dari entitas ambigu/belum terverifikasi.
- **Analisis 2 *False Negatives* (`ART002|teks_parafrasa`):** Pada kalimat enumerasi panjang (*"Kajian literatur tentang bank sampah di Kota Bandung menemukan bahwa kategori PP menonjol pada sampah peralatan makan, furnitur, ember dan tutup botol."*), serialisasi pendek `'furnitur terbuat dari PP.'` (`0.3282`) dan `'ember terbuat dari PP.'` (`0.3753`) berada di bawah ambang `0.45` akibat *sentence-length dilution* (vektor kalimat sumber didominasi frasa pembuka yang panjang). Ambang `0.45` tetap dipertahankan demi menjaga presisi tinggi pada Knowledge Graph.

### 4.2 Evaluasi Generalisasi *End-to-End* (`NER → ER → RE`, `resources/re_unseen_test.json`, 5 teks baru / 14 relasi gold)

| Mode RE (*Unseen Holdout End-to-End*) | TP | FP | FN | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| **1. Baseline Pure SBERT Serialization** | 3 | 4 | 11 | 0.4286 | 0.2143 | **0.2857** |
| **2. Hybrid RE (`ER Gate + T-Box + SBERT`)** | **13** | **0** | **1** | **1.0000** | **0.9286** | **0.9630** |

**Temuan Pengujian *Unseen Holdout*:**
- `RE_U01` (*bank sampah terverifikasi*): mengekstrak `ex:beradaDiKecamatan` (`0.6041`) dan `ex:menerimaJenisPlastik` (`0.8181`) untuk `Bank Sampah Maleber Juara` di `Kecamatan Andir`. Satu FN muncul pada `ex:bagianDariKota` (`0.4009 < 0.45`, kembali menunjukkan efek *length dilution* saat satu kalimat memuat banyak klausa).
- `RE_U02` (*bank sampah belum terverifikasi*): `Bank Sampah Anggrek` tanpa kecamatan (`CANDIDATE_REVIEW`) diblokir dari `ex:menerimaJenisPlastik`, sementara `ex:Sampah_BotolPET ex:terbuatDari ex:JenisPlastik_PET` (`0.7902`) tetap tervalidasi.
- `RE_U03` (*rantai lengkap*): 4/4 relasi (`BotolHDPE → HDPE → Pirolisis → Palet`) terekstrak sempurna.
- `RE_U04` (*negasi*): `"menerima PET tetapi tidak menerima PVC"` → `PET` lolos (`0.6036`), `PVC` diblokir oleh guardrail negasi.
- `RE_U05` (*kalimat kompleks + entitas ambigu*): 4/4 relasi `PP` (`polipropilena`) terekstrak akurat; 2 kandidat relasi dari `polietilena` (`UNRESOLVED_AMBIGUOUS`) diblokir oleh ER Verification Gate.

---

## 5. Kesiapan Menuju Tahap Pembentukan A-Box Teks & Penggabungan

File `outputs/re_results.json` telah menyimpan **27 relasi unik tervalidasi** beserta kelas subjek/objek T-Box dan skor SBERT masing-masing, serta `blocked_relations_audit` terpisah. Langkah berikutnya adalah mengonversi relasi tervalidasi ini menjadi `data_abox_text.ttl` (RDFLib), memvalidasinya terhadap `ontology_tbox.ttl`, lalu menggabungkannya dengan `data_abox_structured.ttl` menjadi **`data_abox.ttl`**.
