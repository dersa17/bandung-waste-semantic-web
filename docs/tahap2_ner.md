# Tahap 2 (Bagian 2) — Implementasi Named Entity Recognition (NER) pada `artikel.csv`

Dokumen ini menjelaskan pendekatan, pemilihan model, skema label entitas, pedoman anotasi, implementasi bertahap, serta hasil evaluasi pengujian pipeline NER pada `datasets/artikel.csv` sebelum melangkah ke **Entity Resolution (ER)** dan **Relation Extraction (RE)**.

---

## 1. Pendekatan: Mengapa Hybrid NER (`spaCy + IndoBERT Transformer + Custom Domain NER`)?

Dataset `datasets/artikel.csv` terdiri dari **12 artikel** (24 segmen teks: `teks_kutipan` dan `teks_parafrasa`) berbahasa Indonesia dari berita, portal Open Data Bandung, BPOM, dan abstrak jurnal ilmiah. Karakteristik ini menimbulkan dua tantangan yang tidak bisa dijawab oleh satu pendekatan saja:

1. **Model BERT NER *pre-trained* saja tidak cukup:** Model Transformer umum (OntoNotes-style) memang kuat mendeteksi entitas umum seperti organisasi (`Bank Sampah Resik`), wilayah (`Kota Bandung`, `Kecamatan Buahbatu`), dan istilah produk (`PET`, `HDPE`, `polietilen`), tetapi:
   - Menggabungkan polimer (`PET`), sampah (`botol plastik`), dan produk daur ulang (`paving blok beton`) ke satu label kasar **`PRD`**, padahal T-Box memisahkan `ex:JenisPlastik` dari objek/produk.
   - Tidak memiliki label untuk proses pengolahan (`daur ulang mekanis`, `compression molding`, `ekstrusi`).
   - Rentan memotong subword WordPiece (mis. `paving block` → `pav` + `block`; `BPOM` → `BP` + `##om`; `kresek` → `kres`).
   - Ikut melabeli kata non-domain (`dus`, `kertas`, `botol kaca`, `semen`, `2021`).
2. **Melatih ulang (*fine-tuning*) model neural dari nol pada 12 artikel tidak valid secara ilmiah:** Korpus 24 segmen terlalu kecil untuk melatih model neural *custom NER* (`spacy.blank` training loop); jika dilatih dan diuji pada 12 artikel yang sama, model hanya menghafal (*overfitting*).

**Solusi:** Membangun **Pipeline Hybrid di dalam spaCy** yang menggabungkan:
- **IndoBERT Transformer (`cahya/bert-base-indonesian-NER`)** sebagai detektor kontekstual dua arah (menangkap nama organisasi, wilayah, serta kandidat polimer termasuk yang memiliki *typo* sumber seperti `"High Density Polythylene"`).
- **Custom Domain NER di spaCy** berbasis tiga sumber transparan:
  1. **Gazetteer dinamis dari `data_abox_structured.ttl`** (dimuat via RDFLib: 1 kota, 29 kecamatan + varian spasi, bank sampah, `ex:search_terms` 7 resin, dan 18 produk daur ulang).
  2. **Kamus standar domain (`resources/domain_lexicon.json`)** berisi nomenklatur polimer SPI/BPOM/IUPAC, teknik daur ulang polimer, objek plastik umum, dan lembaga terkait.
  3. **Pola kontekstual (`spacy.matcher.Matcher`)** untuk pola gramatikal seperti kode resin (`Kode resin 5`), simbol `"V"` dalam konteks PVC, variasi preposisi proses (`daur ulang dengan mekanis`), pola nama `Bank Sampah <Nama>`, dan frasa benda komposisional (`botol PET`, `granulat PET`).

---

## 2. Pemilihan Model

| Kandidat Model | Arsitektur | Bahasa | Keputusan & Alasan |
|---|---|---|---|
| `en_core_web_trf` | RoBERTa (spaCy) | Inggris | **Ditolak** — seluruh teks `artikel.csv` berbahasa Indonesia. |
| `id_core_news_sm` | Statistik CNN (tidak resmi, spaCy 3.7) | Indonesia | **Ditolak** — bukan Transformer, sering muncul peringatan kompatibilitas pada spaCy 3.8, dan akurasi entitas teknis lemah. |
| `cahya/bert-base-indonesian-NER` | **IndoBERT Transformer** (19 label OntoNotes Indonesia) | **Indonesia** | **Dipilih** — arsitektur BERT *bidirectional*, ringan di CPU (~420 MB), stabil, dan sudah diuji langsung menghasilkan akurasi baik pada `GPE`, `ORG`, dan `PRD`. |
| `cahya/xlm-roberta-base-indonesian-NER` | XLM-RoBERTa (~1,1 GB) | Multibahasa | Cadangan — ukuran 2,5× lebih besar tanpa keunggulan signifikan pada korpus Indonesia murni. |

Model IndoBERT diintegrasikan ke pipeline spaCy `spacy.blank("id")` melalui komponen pabrik kustom `@Language.factory("indobert_ner")` sehingga seluruh proses tokenisasi, segmentasi kalimat, deteksi Transformer, dan pengayaan domain berjalan dalam **satu pipeline spaCy terpadu**.

---

## 3. Skema Label Entitas & Pemetaannya ke `ontology_tbox.ttl`

| Label NER | Padanan pada `ontology_tbox.ttl` | Contoh di `artikel.csv` | Catatan Desain |
|---|---|---|---|
| `BANK_SAMPAH` | `ex:BankSampah` | `Bank Sampah Pinter`, `Bank Sampah Resik` | Hanya nama spesifik (bukan kata generik `"bank sampah"`). |
| `KECAMATAN` | `ex:Kecamatan` | `Kecamatan Buahbatu` | Akan di-resolve ke `ex:Kecamatan_BuahBatu` pada tahap ER. |
| `KOTA` | `ex:Kota` | `Kota Bandung` | Di-resolve ke `ex:Kota_Bandung`. |
| `JENIS_PLASTIK` | `ex:JenisPlastik` (`ex:PET`..`ex:Other`) | `PET`, `PETE`, `PE-HD`, `V`, `polietilen`, `styrofoam`, `High Density Polythylene` | Mencakup singkatan, nama kimia, istilah Indonesia, dan sub-polimer kode 7 (`SAN`, `ABS`, `PC`, `nilon`). |
| `KODE_RESIN` | `ex:kodeResin` (1–7) | `Kode 7`, `Kode resin 5`, `kode 6` | Di tahap ER dipetakan ke individu `ex:JenisPlastik_*` terkait. |
| `PROSES_DAUR_ULANG` | `ex:ProsesDaurUlang` | `daur ulang mekanis`, `compression molding`, `ekstrusi`, `metode kering` | Meliputi metode utama & tahapan pra-pengolahan/pencetakan. |
| `BENDA_PLASTIK` | `ex:ContohSampahPlastik` **atau** `ex:ProdukDaurUlang` | `botol PET`, `pipa`, `paving blok beton`, `granulat PET`, `klem pipa paralon` | **Lihat pedoman di bawah:** peran input (sampah) vs output (produk) ditentukan pada tahap **RE** berdasarkan kata kerja/konteks kalimat. |
| `ORGANISASI` | *(Konteks sumber — tidak dipaksa ke `BankSampah`)* | `BPOM` | Mencegah lembaga non-bank-sampah salah masuk ke kelas `ex:BankSampah`. |

### Pedoman Anotasi (`resources/ner_gold.json`)

1. **Pemisahan `BENDA_PLASTIK` dilakukan di RE, bukan NER:** Benda seperti `botol PET` atau `pipa` bisa berupa sampah input (`ex:ContohSampahPlastik`) maupun produk daur ulang (`ex:ProdukDaurUlang`) tergantung konteks kalimat. Menyatukannya sebagai `BENDA_PLASTIK` pada level NER menjaga konsistensi anotasi dan menghindari asumsi prematur.
2. **Entitas bersarang (*nested entities*) dipertahankan di `doc.spans["domain"]`:** Frasa seperti `"botol PET"` membawa dua fakta sekaligus (`botol PET` sebagai `BENDA_PLASTIK` dan `PET` sebagai `JENIS_PLASTIK`). Karena `doc.ents` bawaan spaCy tidak mengizinkan span tumpang tindih, pipeline menyimpan:
   - `doc.spans["domain"]`: seluruh entitas termasuk *nested* (dipakai untuk evaluasi, ER, dan RE).
   - `doc.ents`: entitas primer non-overlapping (`filter_spans`), tetap kompatibel dengan standar API spaCy.
3. **Fokus domain plastik (tanpa noise):** Sampah non-plastik (`dus`, `kertas`, `logam`, `botol kaca`, `arsip`) dan istilah generik (`plastik`, `bank sampah` tanpa nama) **tidak** diberi label.
4. **Menjaga batas klaim (`catatan_validasi`):** Pada level NER, `styrofoam` dan `polietilen` tetap diekstrak sebagai `JENIS_PLASTIK`, tetapi **tidak** otomatis disamakan dengan `PS` atau `HDPE/LDPE` — penanganan kehati-hatian ini diteruskan ke tahap ER.

---

## 4. Arsitektur & Langkah Implementasi

```mermaid
flowchart LR
    T["Teks Mentah (artikel.csv)"] --> S["spacy.blank('id') + sentencizer<br/>(Tokenisasi & Kalimat)"]
    S --> B["Komponen 1: indobert_ner<br/>(cahya/bert-base-indonesian-NER)"]
    B -->|doc._.bert_raw_ents| M["Komponen 2: domain_ner"]
    A["data_abox_structured.ttl<br/>(RDFLib Gazetteer)"] --> M
    L["resources/domain_lexicon.json<br/>(Kamus SPI/Proses/Benda)"] --> M
    R["spacy Matcher<br/>(Pola Kontekstual)"] --> M
    M --> O1["doc.spans['domain']<br/>(Lengkap + Nested + Sumber/Skor)"]
    M --> O2["doc.ents<br/>(Non-overlapping Standar spaCy)"]
    O1 --> J["outputs/ner_results.json<br/>(Input ER & RE)"]
```

### Langkah Pengerjaan Bertahap

1. **Instalasi dependensi NLP:**
   ```powershell
   .\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cpu
   .\.venv\Scripts\python.exe -m pip install spacy transformers
   ```
   Seluruh versi paket tercatat di `requirements.txt`.
2. **Penyusunan gold standard & kamus domain:**
   - `resources/ner_gold.json`: anotasi manual 102 entitas pada 24 segmen teks `artikel.csv`.
   - `resources/domain_lexicon.json`: kamus standar polimer, akar morfologi polimer (`thyl`, `etilen`, `propilen`, dll.), proses daur ulang, benda plastik, dan lembaga.
3. **Implementasi modul pipeline (`scripts/ner_pipeline.py`):**
   - `muat_gazetteer_abox()` memuat nama entitas dari `data_abox_structured.ttl` via RDFLib (termasuk varian spasi kecamatan seperti `Buah Batu` → `Kecamatan Buahbatu`).
   - `IndoBertNerComponent` membungkus HuggingFace `token-classification` pipeline ke dalam spaCy dan menyimpan skor kepercayaan mentah di `doc._.bert_raw_ents`.
   - `DomainNerComponent` menggabungkan kandidat BERT (termasuk deteksi polimer bermorfologi/typo seperti `"High Density Polythylene"`), `PhraseMatcher` (exact-case untuk singkatan pendek ≤ 4 huruf dan case-insensitive untuk frasa panjang), dan `Matcher` pola kontekstual (seperti simbol `"V"` hanya setelah kata `ditulis`/`kode`/`simbol`).
   - Resolusi tumpang tindih dilakukan **per-label** (`filter_spans` per kelas) sehingga span terpanjang menang pada label yang sama (mis. `klem pemegang pipa paralon` mengalahkan `pipa`), sementara entitas bersarang lintas-label (`botol PET` + `PET`) tetap utuh di `doc.spans["domain"]`.
4. **Eksekusi & evaluasi (`scripts/run_ner.py`):**
   ```powershell
   .\.venv\Scripts\python.exe scripts\run_ner.py
   ```
   Menghasilkan `outputs/ner_results.json` dan `outputs/ner_evaluation.json`.

---

## 5. Hasil Pengujian & Studi Ablasi (Untuk BAB III Bagian 3.1)

Pengujian dilakukan pada **dua set data terpisah** dengan membandingkan **3 arsitektur** (studi ablasi):
1. **Baseline IndoBERT (tanpa Domain NER)** — menguji performa model Transformer generik murni.
2. **Rule-based NER (tanpa IndoBERT, `pakai_bert=False`)** — menguji performa Gazetteer A-Box + Lexicon + Matcher tanpa bantuan Transformer.
3. **Hybrid NER (`spaCy + IndoBERT + Domain NER`)** — arsitektur lengkap.

### 5.1 Evaluasi In-Domain (`datasets/artikel.csv`, 24 segmen / 102 entitas gold)

> **Catatan Metodologis Penting:** Nilai **F1-Score 1.0000 (100%)** pada tabel berikut merupakan **performa *in-domain*** pada 12 artikel rujukan (`datasets/artikel.csv`) yang turut menjadi acuan penyusunan skema dan kamus domain. Angka ini **bukan** jaminan generalisasi model pada teks baru; kemampuan generalisasi diukur terpisah pada Bagian 5.2.

| Mode Pipeline | TP | FP | FN | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| **1. Baseline IndoBERT (span-only, abaikan label)** | 63 | 37 | 39 | 0.6300 | 0.6176 | 0.6238 |
| **2. Baseline IndoBERT (pemetaan label sederhana)** | 52 | 48 | 50 | 0.5200 | 0.5098 | 0.5149 |
| **3. Rule-based NER (tanpa IndoBERT)** | 101 | 0 | 1 | 1.0000 | 0.9902 | 0.9951 |
| **4. Hybrid NER (`spaCy + IndoBERT + Domain NER`)** | **102** | **0** | **0** | **1.0000** | **1.0000** | **1.0000** *(in-domain)* |

- **Distribusi 102 entitas per label:** `JENIS_PLASTIK` (54), `BENDA_PLASTIK` (25), `PROSES_DAUR_ULANG` (10), `BANK_SAMPAH` (4), `KODE_RESIN` (3), `KOTA` (3), `KECAMATAN` (2), `ORGANISASI` (1).
- **Perbedaan Rule-based vs Hybrid (*in-domain*):** Rule-based tanpa IndoBERT gagal mendeteksi 1 entitas (`High Density Polythylene` pada kutipan ART008 karena salah eja di sumber asli). Pada Hybrid NER, entitas tersebut tertangkap oleh **IndoBERT + akar morfologi polimer** (skor BERT `0.93`) tanpa melakukan *hardcode* typo. Selain itu, 23 entitas terkonfirmasi bersama (*corroborated*) oleh IndoBERT dan aturan/gazetteer.

### 5.2 Evaluasi Generalisasi (*Unseen Holdout*: 6 Artikel Baru di Luar Kamus & Aturan)

Untuk mengukur generalisasi secara objektif, disusun set uji holdout terpisah pada `resources/ner_unseen_test.json` (6 teks baru, 37 entitas gold) yang **tidak digunakan sama sekali** saat menyusun `domain_lexicon.json` maupun aturan `ner_pipeline.py`. Set uji ini mencakup bank sampah & lembaga baru, kecamatan/produk A-Box lain, variasi ejaan polimer baru, istilah proses/benda di luar kamus, serta 1 teks uji negatif penuh (`UNSEEN06`).

| Mode Pipeline (Unseen Holdout: 37 entitas gold) | TP | FP | FN | Precision | Recall | F1-Score |
|---|---:|---:|---:|---:|---:|---:|
| **1. Baseline IndoBERT (span-only)** | 22 | 13 | 15 | 0.6286 | 0.5946 | 0.6111 |
| **2. Baseline IndoBERT (pemetaan label sederhana)** | 15 | 20 | 22 | 0.4286 | 0.4054 | 0.4167 |
| **3. Rule-based NER (tanpa IndoBERT)** | 27 | 0 | 10 | 1.0000 | 0.7297 | 0.8437 |
| **4. Hybrid NER (`spaCy + IndoBERT + Domain NER`)** | **30** | **0** | **7** | **1.0000** | **0.8108** | **0.8955** |

**Analisis Ablasi & Keterbatasan Generalisasi:**
1. **Keunggulan Hybrid atas Rule-based (+8,11% Recall, F1 naik `0.8437 → 0.8955`):** IndoBERT berhasil menangkap 3 entitas di luar kamus yang luput dari Rule-based pada `UNSEEN02`, yaitu `Institut Teknologi Bandung` (`BERT(ORG)`), `high density polythylene` (`BERT(PRD)+MORFO`), dan `polypropylen` (`BERT(PRD)+MORFO`).
2. **Keunggulan Hybrid atas Baseline IndoBERT (+47,88% F1 mapped):** Komponen domain menjaga **Precision = 1.0000** (0 *false positive* pada seluruh teks termasuk uji negatif `UNSEEN06`: `"lampiran V"`, `"bank sampah"` generik, `"other"`, `"botol kaca"`, `"kardus"`, `"kaleng aluminium"`) serta mendeteksi proses daur ulang (`pirolisis`, `pencacahan`, `injection molding`, `daur ulang kimia`, `ekstrusi`) dan kode resin (`kode resin 2`).
3. **Keterbatasan nyata (7 *False Negatives* pada Hybrid NER):**
   - Benda plastik & proses baru di luar kamus (`pencetakan tiup`, `jerigen`, `galon air`, `kantong belanja`, `sedotan plastik`).
   - Variasi morfologi pola kode resin (`berkode 4`, sedangkan pola saat ini hanya mencocokkan `kode (resin)? [1-7]`).
   - Lembaga panjang yang tidak diklasifikasikan sebagai `ORG` oleh IndoBERT di konteks tersebut (`Kementerian Lingkungan Hidup`).
   - Temuan ini menjadi bahan evaluasi jujur di BAB III dan saran pengembangan lanjut (perluasan korpus anotasi & *fine-tuning* model Transformer domain) di BAB V.

---

## 6. Kesiapan Menuju Sub-Tahap Berikutnya (ER & RE)

File `outputs/ner_results.json` kini menyimpan daftar entitas bersih per kalimat/segmen lengkap dengan label, posisi karakter/token, sumber deteksi, dan skor BERT. Kasus-kasus kunci yang sudah tertangkap oleh NER dan siap diselesaikan pada tahap **Entity Resolution (ER) dengan SBERT** meliputi:
- Variasi nama polimer: `PETE`, `polyethylene terephthalate`, `PE-HD`, `High Density Polythylene` (typo), `PE-LD`, `V`, `polipropilen`, `polivinilklorida`, `polisterina`, `Kode resin 5`, `kode 6`, `Kode 7` + `SAN`/`ABS`/`PC`/`nilon`.
- Kasus kehati-hatian (bukan auto-merge): `polietilen` (bisa HDPE atau LDPE), `styrofoam` (sub-jenis PS, bukan seluruh PS).
- Variasi lokasi & bank sampah: `Kecamatan Buahbatu` ↔ `ex:Kecamatan_BuahBatu`, `Bank Sampah Pinter` ↔ `BANDUNG23-0143` (`"PINTER" KECAMATAN BUAHBATU`), `Bank Sampah Resik` ↔ kandidat `BANDUNG23-0059`.
