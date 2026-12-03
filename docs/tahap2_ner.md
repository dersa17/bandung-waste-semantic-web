# Tahap 2 (Bagian 2) — Implementasi Named Entity Recognition (NER)

Dokumen ini menjelaskan implementasi pipeline **Named Entity Recognition (NER)** berbasis **spaCy + IndoBERT Transformer + Kamus & Pola Domain** untuk mengekstrak entitas dari `datasets/artikel.csv` (17 artikel / 34 segmen teks).

---

## 1. Arsitektur Pipeline (`scripts/ner_pipeline.py`)

Pipeline dibangun di atas `spacy.blank("id")` dengan tiga komponen berurutan:

```mermaid
flowchart LR
    T["Teks Mentah"] --> S["spacy.blank('id') + sentencizer<br/>(Tokenisasi & Segmentasi Kalimat)"]
    S --> B["indobert_ner<br/>(cahya/bert-base-indonesian-NER)"]
    B -->|doc._.bert_raw_ents| M["domain_ner"]
    A["data_abox_structured.ttl<br/>(RDFLib Gazetteer)"] --> M
    L["resources/domain_lexicon.json<br/>(Kamus Polimer/Proses/Benda)"] --> M
    R["spacy Matcher<br/>(5 Pola Kontekstual)"] --> M
    M --> O1["doc.spans['domain']<br/>(Entitas Domain + Nested)"]
    M --> O2["doc.ents<br/>(Non-overlapping Standar spaCy)"]
    O1 --> J["outputs/ner_results.json"]
```

1. **Tokenizer & Sentencizer (`spacy.blank("id")`)**: Memecah paragraf berbahasa Indonesia menjadi token kata dan segmen kalimat.
2. **Komponen `indobert_ner` (`cahya/bert-base-indonesian-NER`)**: Model Transformer *bidirectional* Bahasa Indonesia yang mendeteksi entitas umum secara kontekstual (`GPE`, `LOC`, `ORG`, `PRD`, dll.), termasuk menangkap variasi ejaan/typo seperti `"High Density Polythylene"` (ART008).
3. **Komponen `domain_ner`**: Menyelaraskan kandidat IndoBERT ke skema 8 label ontologi menggunakan:
   - **Gazetteer dinamis** dari `data_abox_structured.ttl` (via RDFLib: kota, 29 kecamatan + varian spasi, bank sampah, `ex:search_terms` 7 resin, dan 18 produk daur ulang).
   - **Kamus domain standar** (`resources/domain_lexicon.json`) berisi nomenklatur polimer SPI/BPOM/IUPAC, proses daur ulang, benda plastik umum, dan organisasi domain (`BPOM`, `KLHK`, `DLH`).
   - **5 pola token spaCy (`Matcher`)** untuk kode resin (`Kode resin 5`), simbol `"V"` kontekstual, variasi preposisi proses (`daur ulang dengan mekanis`), pola nama `Bank Sampah <Nama>`, dan benda komposisional (`botol PET`, `granulat PET`).

---

## 2. Catatan Kesesuaian *Dependency Parsing* dengan Materi Perkuliahan

- Pada materi perkuliahan (*Ekstraksi Pengetahuan* & *Semantic Search 4 Semantic Web*), *dependency parsing* dikenalkan sebagai mekanisme sintaksis bawaan spaCy (tersedia resmi pada model Bahasa Inggris seperti `en_core_web_sm` / `en_core_web_trf`) untuk membaca struktur `Subjek – Kata Kerja – Objek`. Namun materi juga menekankan bahwa ekstraksi langsung dari *dependency parsing* sering menghasilkan *triples kotor*, sehingga diatasi melalui **Entity Resolution (SBERT)** dan **Relation Extraction (SBERT Serialization)** terhadap T-Box.
- Pada **spaCy 3.8 untuk Bahasa Indonesia**, tidak tersedia model *dependency parser* statistik resmi bawaan spaCy (`spacy.blank("id")` menyediakan tokenisasi dan segmentasi kalimat via `sentencizer`).
- Oleh karena itu, pipeline ini **tidak memaksakan *dependency parser* eksternal yang tidak resmi/tidak stabil**, melainkan memakai **tokenisasi + segmentasi kalimat (`sentencizer`) + analisis klausa ringan + SBERT Serialization terhadap `rdfs:domain`/`rdfs:range`/`rdfs:label` di `ontology_tbox.ttl`**, yang tetap sepenuhnya selaras dengan materi SBERT RE dan tidak menambah dependensi berat yang tidak diperlukan.

---

## 3. Skema 8 Label Entitas Domain

| Label NER | Padanan pada `ontology_tbox.ttl` | Contoh di `artikel.csv` |
|---|---|---|
| `BANK_SAMPAH` | `ex:BankSampah` | `Bank Sampah Pinter`, `Bank Sampah Resik` |
| `KECAMATAN` | `ex:Kecamatan` | `Kecamatan Buahbatu` |
| `KOTA` | `ex:Kota` | `Kota Bandung` |
| `JENIS_PLASTIK` | Subkelas `ex:JenisPlastik` (`ex:PET`..`ex:Other`) | `PET`, `PETE`, `PE-HD`, `V`, `polipropilen`, `High Density Polythylene` |
| `KODE_RESIN` | `ex:kodeResin` (1–7) | `Kode 7`, `Kode resin 5`, `kode 6` |
| `PROSES_DAUR_ULANG` | `ex:ProsesDaurUlang` | `daur ulang mekanis`, `compression molding`, `injection molding`, `ekstrusi`, `pirolisis`, `metode kering` |
| `BENDA_PLASTIK` | `ex:ContohSampahPlastik` / `ex:ProdukDaurUlang` *(dipisah pada RE)* | `botol PET`, `botol HDPE`, `kantong plastik`, `pipa`, `granulat PET`, `pellet HDPE`, `minyak pirolisis` |
| `ORGANISASI` | *(Konteks sumber, bukan `ex:BankSampah`)* | `BPOM` |

Entitas bersarang (*nested*), seperti `"botol PET"` (`BENDA_PLASTIK`) yang memuat `"PET"` (`JENIS_PLASTIK`), dipertahankan pada `doc.spans["domain"]`, sementara `doc.ents` menyimpan versi non-overlapping agar tetap kompatibel dengan standar API spaCy.

---

## 4. Eksekusi & Pengujian Fungsional

Jalankan dari root proyek:
```powershell
.\.venv\Scripts\python.exe scripts\run_ner.py
```

Skrip memproses 17 artikel (34 segmen, 154 entitas), menampilkan log pengujian NER per segmen (jumlah token, jumlah kalimat, daftar entitas, label, sumber deteksi, dan skor IndoBERT), menjalankan **11 verifikasi fungsional kunci**, serta menyimpan hasil ke `outputs/ner_results.json`.
