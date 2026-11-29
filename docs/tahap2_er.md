# Tahap 2 (Bagian 3) — Implementasi Entity Resolution (ER) dengan SBERT & Cosine Similarity

Dokumen ini menjelaskan perancangan, implementasi, dan evaluasi **Entity Resolution (ER)** yang memetakan entitas hasil NER (`outputs/ner_results.json`) ke URI kanonik pada A-Box terstruktur (`data_abox_structured.ttl`) menggunakan **Sentence-BERT (SBERT)** dan **Cosine Similarity**, sebelum melangkah ke **Relation Extraction (RE)**.

---

## 1. Tujuan & Indeks Referensi dari A-Box Terstruktur

Tahap ER bertujuan mencegah terbentuknya *triples kotor* (entitas duplikat akibat variasi penulisan/sinonim seperti `PETE`, `polyethylene terephthalate`, `High Density Polythylene`, `Kecamatan Buahbatu`, atau `daur ulang dengan mekanis`).

Seluruh target referensi dimuat **secara dinamis** dari `data_abox_structured.ttl` menggunakan RDFLib (`ABoxIndex` di `scripts/er_pipeline.py`) **tanpa mengubah maupun menambahkan fakta baru ke A-Box terstruktur**:

| Kelas di A-Box Terstruktur | Jumlah Individu | Properti Referensi yang Diindeks |
|---|---:|---|
| `ex:JenisPlastik` (`ex:PET`..`ex:Other`) | 7 | `ex:search_terms`, `schema:name`, `schema:alternateName`, `ex:kodeResin` (23 istilah) |
| `ex:Kota` | 1 | `schema:name` (`Kota Bandung`) |
| `ex:Kecamatan` | 29 | `schema:name` (`Kecamatan <nama>`) |
| `ex:BankSampah` | 435 | `schema:name`, `ex:beradaDiKecamatan` |
| `ex:ProdukDaurUlang` | 18 | `schema:name` |

---

## 2. Pemilihan Model SBERT & Temuan Empiris Baseline

**Model SBERT:** `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (vektor 384 dimensi, mendukung lintas-bahasa Indonesia ↔ Inggris untuk istilah polimer dan nama wilayah Bandung, *L2-normalized* sehingga dot product = Cosine Similarity eksak).

Sebelum menetapkan arsitektur final, dilakukan uji **Baseline Pure SBERT** (mencocokkan mention mentah langsung ke `ex:search_terms` / `schema:name` A-Box). Hasil uji memperlihatkan keberhasilan SBERT pada variasi frasa/typo, sekaligus **5 keterbatasan nyata embedding murni**:

1. ***Prefix Dominance* pada `BankSampah`:** Kata umum `"Bank Sampah"` mendominasi bobot vektor, sehingga `"Bank Sampah Pinter"` justru memperoleh skor `0.9249` ke `"Bank Sampah Iktiar"` dan gagal menemukan `"PINTER" KECAMATAN BUAHBATU` (`BANDUNG23-0143`).
2. **Ketidakpekaan terhadap digit pada `KODE_RESIN`:** `"Kode resin 5"` mendapat skor `0.7533` ke `"kode resin 6"` (lebih tinggi daripada `"kode resin 5"` = `0.7466`).
3. ***Short-word Anisotropy* pada `BENDA_PLASTIK`:** Kata benda pendek Indonesia yang tidak berhubungan berkumpul pada skor tinggi di ruang vektor: `"kresek"` ↔ `"karpet"` (`0.8697`), `"serat"` ↔ `"baki"` (`0.8857`), `"Botol plastik"` ↔ `"Botol minuman"` (`0.8824`).
4. **Simbol sangat pendek & sub-polimer Kode 7:** Simbol 1 huruf `"V"` (PVC) atau singkatan sub-polimer (`SAN`, `ABS`, `PC`, `nilon`) memiliki skor rendah/keliru terhadap `ex:search_terms` dasar karena definisinya berada pada konteks kalimat artikel.
5. **Risiko *over-merging* istilah ambigu/sub-jenis:** Tanpa *margin guardrail*, istilah payung `"polietilen"` (bisa HDPE atau LDPE) rawan dipetakan paksa ke satu resin tunggal, melanggar `catatan_validasi` ART012.

---

## 3. Arsitektur Hybrid ER (`scripts/er_pipeline.py`)

Untuk mengatasi 5 keterbatasan tersebut sambil tetap menjadikan **SBERT Cosine Similarity** sebagai mesin pemetaan semantik utama, dirancang **Hybrid ER** dengan komponen berikut:

```mermaid
flowchart TD
    IN["Entitas Hasil NER (outputs/ner_results.json)"] --> L{"Label Entitas"}
    L -->|KOTA / KECAMATAN| W["SBERT Cosine Similarity vs schema:name A-Box<br/>(score >= 0.85, margin >= 0.05)"]
    L -->|KODE_RESIN| KR["Exact Lookup ex:kodeResin (1–7)<br/>+ log skor SBERT pembanding"]
    L -->|JENIS_PLASTIK| JP1["1. Exact ex:search_terms A-Box<br/>2. SBERT (mentah & normalisasi ortografi kimia ID→EN)<br/>   score >= 0.80 & margin >= 0.03<br/>3. Konteks definisional kalimat ('dapat ditulis', 'kategori Other mencakup')"]
    JP1 -->|margin < 0.03| AMB["UNRESOLVED_AMBIGUOUS<br/>(mis. polietilen)"]
    JP1 -->|below threshold| SUB["UNRESOLVED_SUBTYPE<br/>(mis. styrofoam)"]
    W -->|kecamatan ter-resolve| BLK["Location Block"]
    L -->|BANK_SAMPAH| BS["Location Blocking + Prefix Normalization + SBERT<br/>(tanpa kecamatan & >1 kandidat kota → CANDIDATE_REVIEW)"]
    BLK --> BS
    L -->|PROSES / BENDA| DS["Dual-Signal Verification:<br/>SBERT >= 0.85 DAN Token Overlap >= 0.60<br/>(link A-Box Produk / Hybrid Discovery + Dedup)"]
    L -->|ORGANISASI| OOS["OUT_OF_ONTOLOGY_SCOPE"]
```

### Bukti Perbandingan Skor Cosine Similarity SBERT (Contoh Kunci untuk BAB III Bagian 3.2)

| Mention Mentah (NER) | Label | Baseline Pure SBERT | Hybrid ER (Target URI & Status) | Skor SBERT | Keterangan |
|---|---|---|---|---:|---|
| `PETE` | `JENIS_PLASTIK` | `ex:JenisPlastik_PET` (1.0000) | `ex:JenisPlastik_PET` (`RESOLVED_ABOX_EXACT`) | 1.0000 | Cocok langsung `ex:search_terms` |
| `High Density Polythylene` *(typo)* | `JENIS_PLASTIK` | `ex:JenisPlastik_HDPE` (0.9883) | `ex:JenisPlastik_HDPE` (`RESOLVED_SBERT`) | 0.9883 | SBERT mengatasi *typo* sumber (margin `+0.0585`) |
| `low-density polyethylene` | `JENIS_PLASTIK` | `ex:JenisPlastik_LDPE` (0.9793) | `ex:JenisPlastik_LDPE` (`RESOLVED_SBERT`) | 0.9793 | Variasi tanda hubung & kapitalisasi |
| `polivinilklorida` | `JENIS_PLASTIK` | `ex:JenisPlastik_PVC` (0.8250) | `ex:JenisPlastik_PVC` (`RESOLVED_SBERT`) | 0.8976 | Normalisasi ortografi kimia ID→EN |
| `polipropilen` | `JENIS_PLASTIK` | `ex:JenisPlastik_PP` (0.8167) | `ex:JenisPlastik_PP` (`RESOLVED_SBERT`) | 0.9986 | Normalisasi ortografi kimia ID→EN |
| `polisterina` | `JENIS_PLASTIK` | `None` *(salah arah ke PP: 0.5380)* | `ex:JenisPlastik_PS` (`RESOLVED_SBERT`) | 0.9885 | Normalisasi `polisterina`→`polystyrene` + SBERT |
| `polietilen` | `JENIS_PLASTIK` | `None` (0.7650) | **`None` (`UNRESOLVED_AMBIGUOUS`)** | 0.8689 | **Guardrail:** HDPE (0.8689) vs PET (0.8565) vs LDPE (0.8413), margin `0.0124 < 0.03` |
| `styrofoam` | `JENIS_PLASTIK` | `None` (0.3573) | **`None` (`UNRESOLVED_SUBTYPE`)** | 0.3573 | Tidak disamakan penuh dengan seluruh kelas PS |
| `Kode resin 5` | `KODE_RESIN` | `None` *(salah arah ke kode 6: 0.7533)* | `ex:JenisPlastik_PP` (`RESOLVED_ABOX_EXACT`) | 0.7533 | Lookup eksak `ex:kodeResin 5` |
| `PE-HD`, `V`, `PE-LD` | `JENIS_PLASTIK` | `None` (0.62–0.76) | `HDPE`, `PVC`, `LDPE` (`RESOLVED_CONTEXT_SYNONYM`) | 0.62–0.76 | Co-reference definisional dalam kalimat ART001 |
| `PC`, `SAN`, `ABS`, `nilon`, dll. | `JENIS_PLASTIK` | `None` (0.25–0.76) | `ex:JenisPlastik_Other` (`RESOLVED_CATEGORY_MEMBER`) | 0.25–0.76 | Anggota sub-polimer kategori Kode 7 (bukan sinonim identik) |
| `Kecamatan Buahbatu` | `KECAMATAN` | `ex:Kecamatan_BuahBatu` (0.9714) | `ex:Kecamatan_BuahBatu` (`RESOLVED_SBERT`) | 0.9714 | Menyatukan `"Buahbatu"` ↔ `"Buah Batu"` |
| `Bank Sampah Pinter` *(ART003)* | `BANK_SAMPAH` | **SALAH:** `BANDUNG23-0304` (0.9249) | **`ex:BankSampah_BANDUNG23-0143`** (`RESOLVED_SBERT_BLOCKED`) | 1.0000 | Location Block `Kecamatan_BuahBatu` + prefix norm (margin `+0.4755`) |
| `Bank Sampah Resik` *(ART004)* | `BANK_SAMPAH` | Auto-link `BANDUNG23-0059` (0.9180) | **`ex:BankSampah_BANDUNG23-0059` (`CANDIDATE_REVIEW`)** | 1.0000 | Tanpa kecamatan; ada 5 bank sampah memuat `"resik"` di Bandung → perlu verifikasi |
| `daur ulang dengan mekanis` ↔ `daur ulang mekanis` | `PROSES_DAUR_ULANG` | 2 URI terpisah *(kotor)* | **`ex:Proses_DaurUlangMekanis`** (`NEW_ENTITY_DEDUPLICATED`) | 0.9638 | Dual-Signal dedup (SBERT 0.9638, overlap 1.00) |
| `klem pemegang pipa paralon` ↔ `klem pipa paralon` | `BENDA_PLASTIK` | 2 URI terpisah *(kotor)* | **`ex:Benda_KlemPemegangPipaParalon`** (`NEW_ENTITY_DEDUPLICATED`) | 0.8698 | Dual-Signal dedup (SBERT 0.8698, overlap 0.75) |
| `kresek`, `serat`, `Botol plastik` | `BENDA_PLASTIK` | **SALAH MERGE** ke `Karpet`, `Baki`, `BotolMinuman` | Entitas baru terpisah (`NEW_ENTITY_DISCOVERED`) | 0.86–0.88 | Dual-Signal menolak *false merge* (overlap 0.00–0.33) |

---

## 4. Evaluasi Kuantitatif (In-Domain & Unseen Holdout)

Jalankan skrip:
```powershell
.\.venv\Scripts\python.exe scripts\run_er.py
```

### 4.1 Evaluasi In-Domain (`outputs/ner_results.json` — 102 mention vs `resources/er_gold.json`)

> **Catatan Metodologis:** Akurasi **100% (102/102)** berikut adalah **performa *in-domain*** pada 12 artikel rujukan (`datasets/artikel.csv`), bukan jaminan generalisasi. Generalisasi diukur terpisah pada Bagian 4.2.

| Mode ER | Benar / Total | Akurasi | Jumlah Error | Ringkasan Error Utama |
|---|---:|---:|---:|---|
| **Baseline Pure SBERT** | 75 / 102 | **0.7353** (73,53%) | 27 | `BANK_SAMPAH` 0/4 (salah link & tanpa review), `KODE_RESIN` 1/3, `JENIS_PLASTIK` 38/54, `BENDA_PLASTIK` 21/25 (*false merge* `kresek`→`karpet`, `serat`→`baki`, `Botol plastik`→`BotolMinuman`), `PROSES` 9/10 |
| **Hybrid ER** | **102 / 102** | **1.0000** *(in-domain)* | **0** | Seluruh kasus tautan, kategori, review kandidat, ambiguitas, dan deduplikasi ditangani konsisten |

### 4.2 Evaluasi Generalisasi (*Unseen Holdout*: `resources/er_unseen_test.json`, 4 teks / 14 mention baru)

| Mode ER (Unseen Holdout: 14 mention baru) | Benar / Total | Akurasi | Jumlah Error |
|---|---:|---:|---:|
| **Baseline Pure SBERT** | 9 / 14 | **0.6429** (64,29%) | 5 |
| **Hybrid ER** | **12 / 14** | **0.8571** (85,71%) | 2 |

**Analisis Generalisasi & Keterbatasan Nyata:**
- **Berhasil menggeneralisasi (12/14):** `Kecamatan Ujungberung` → `ex:Kecamatan_UjungBerung` (`0.9007`), `polypropylen` → `ex:JenisPlastik_PP` (`0.9909`), `polistirena` → `ex:JenisPlastik_PS` (`0.9885`), `polietilena densitas tinggi` → `ex:JenisPlastik_HDPE` (`0.8778`, lintas-bahasa ID→EN!), `polietilena` → `UNRESOLVED_AMBIGUOUS` (`0.8689`), `Bank Sampah Maleber Juara` di blok `Kecamatan Andir` → `ex:BankSampah_BANDUNG23-0002` (`1.0000`), `Bank Sampah Anggrek` tanpa kecamatan → `CANDIDATE_REVIEW` (3 bank sampah memuat `"Anggrek"` di Bandung), serta `botol deterjen` (`ex:Produk_BotolDeterjen`) dan `pipa drainase` (`ex:Produk_PipaDrainase`).
- **Keterbatasan nyata (2 error *cascading* pada `ER_U01`):** Penulisan gabungan tanpa spasi `"Kecamatan Astanaanyar"` hanya memperoleh skor SBERT `0.7726` (< ambang `0.85`) terhadap `"Kecamatan Astana Anyar"` karena pemecahan token SentencePiece berbeda. Akibatnya *location block* tidak terbentuk dan `"Bank Sampah Anggrek"` pada kalimat yang sama turun status menjadi `CANDIDATE_REVIEW` (alih-alih terkunci ke `BANDUNG23-0024` di Astana Anyar). Ini menjadi temuan evaluasi yang relevan untuk perbaikan normalisasi nama wilayah Indonesia pada pengembangan lanjutan.

---

## 5. Kesiapan Menuju Tahap Relation Extraction (RE)

File `outputs/er_results.json` kini memuat seluruh 102 mention hasil NER beserta URI ter-resolve, skor SBERT, status (`RESOLVED_*`, `CANDIDATE_REVIEW`, `NEW_ENTITY_*`, `UNRESOLVED_*`), dan catatan kehati-hatian. Tahap berikutnya adalah **Relation Extraction (RE)** menggunakan SBERT untuk memetakan hubungan antar-entitas ter-resolve ke *Object Property* T-Box (`ex:beradaDiKecamatan`, `ex:menerimaJenisPlastik`, `ex:terbuatDari`, `ex:dapatDiolahDengan`, `ex:menghasilkanProduk`, `ex:memilikiContohProduk`), lalu menghasilkan `data_abox_text.ttl` dan menggabungkannya dengan `data_abox_structured.ttl` menjadi **`data_abox.ttl`**.
