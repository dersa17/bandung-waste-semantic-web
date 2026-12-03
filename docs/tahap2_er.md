# Tahap 2 (Bagian 3) — Implementasi Entity Resolution (ER) dengan SBERT & Cosine Similarity

Dokumen ini menjelaskan implementasi **Entity Resolution (ER)** menggunakan **Sentence-BERT (`paraphrase-multilingual-MiniLM-L12-v2`)** dan **Cosine Similarity** untuk memetakan variasi istilah hasil NER (`outputs/ner_results.json`) ke URI standar pada `data_abox_structured.ttl`.

---

## 1. Indeks Referensi A-Box Terstruktur (`ABoxIndex`)

Seluruh individu referensi dimuat secara dinamis dari `data_abox_structured.ttl` via RDFLib lalu diubah menjadi vektor embedding L2-normalized (sehingga *dot product* = Cosine Similarity):

| Kelas di A-Box Terstruktur | Jumlah Individu | Properti yang Diindeks |
|---|---:|---|
| `ex:JenisPlastik` (`ex:PET`..`ex:Other`) | 7 | `ex:search_terms`, `schema:name`, `schema:alternateName`, `ex:kodeResin` |
| `ex:Kota` | 1 | `schema:name` (`Kota Bandung`) |
| `ex:Kecamatan` | 29 | `schema:name` (`Kecamatan <nama>`) |
| `ex:BankSampah` | 437 | `schema:name`, `ex:beradaDiKecamatan` |
| `ex:ProdukDaurUlang` | 18 | `schema:name` |

---

## 2. Mekanisme Pengaman Anti-Salah-Pemetaan (`scripts/er_pipeline.py`)

Selain pencocokan utama dengan **SBERT Cosine Similarity**, dipertahankan 5 mekanisme pengaman yang memang diperlukan agar tidak terjadi kesalahan pemetaan atau *triples kotor*:

1. **Lookup eksak `ex:kodeResin` (1–7):** Mencegah kekeliruan digit pada embedding teks (mis. `"Kode resin 5"` sempat mendapat skor SBERT lebih dekat ke `"kode resin 6"`).
2. **Normalisasi ortografi kimia Indonesia → Inggris + Margin Ambiguitas (`margin >= 0.03`):** Memetakan serapan Indonesia (`polipropilen`, `polivinilklorida`, `polisterina`) ke URI standar dengan skor SBERT `0.89–0.99`, sekaligus menahan istilah payung **`polietilen`** sebagai `UNRESOLVED_AMBIGUOUS` (skor HDPE `0.8689` vs PET `0.8565` vs LDPE `0.8413`, margin `0.0124 < 0.03`).
3. **Resolusi konteks definisional kalimat & perlindungan sub-jenis:** Menautkan sinonim eksplisit dalam kalimat (`PE-HD` → HDPE, `V` → PVC, `PE-LD` → LDPE) dan anggota kategori Kode 7 (`SAN`, `ABS`, `PC`, `nilon` → `RESOLVED_CATEGORY_MEMBER`), sementara **`styrofoam`** ditahan sebagai `UNRESOLVED_SUBTYPE` agar tidak disamakan penuh dengan seluruh kelas `ex:PS`.
4. **Location Blocking + Normalisasi Nama Bank + Cek Ambiguitas Kota:** Menghapus prefiks generik `"Bank Sampah"` dan mempersempit pencarian ke kecamatan yang disebut di teks (`Bank Sampah Pinter` di `Kecamatan Buahbatu` → `ex:BankSampah_BANDUNG23-0143`, skor `1.0000`). Jika kecamatan tidak disebut dan ada lebih dari satu bank sampah bernama mirip di Kota Bandung (`Bank Sampah Resik`, 5 kandidat), statusnya ditandai **`CANDIDATE_REVIEW`**.
5. **Dual-Signal Verification (`SBERT >= 0.85` & `token_overlap >= 0.60`):** Mendeduplikasi variasi frasa entitas baru yang sama (`"daur ulang dengan mekanis"` ↔ `"daur ulang mekanis"`, skor `0.9638`; `"klem pemegang pipa paralon"` ↔ `"klem pipa paralon"`, skor `0.8698`), sekaligus mencegah *false merge* kata pendek (`"kresek"` vs `"karpet"`, `"serat"` vs `"baki"`).

---

## 3. Bukti Perbandingan Skor Cosine Similarity Antaristilah

| Mention Mentah (NER) | Label | Target URI & Status ER | Skor SBERT | Keterangan |
|---|---|---|---:|---|
| `PETE` | `JENIS_PLASTIK` | `ex:JenisPlastik_PET` (`RESOLVED_ABOX_EXACT`) | 1.0000 | Cocok langsung `ex:search_terms` |
| `High Density Polythylene` *(typo)* | `JENIS_PLASTIK` | `ex:JenisPlastik_HDPE` (`RESOLVED_SBERT`) | 0.9883 | SBERT mengatasi *typo* sumber |
| `low-density polyethylene` | `JENIS_PLASTIK` | `ex:JenisPlastik_LDPE` (`RESOLVED_SBERT`) | 0.9793 | Variasi tanda hubung & kapitalisasi |
| `polipropilen` | `JENIS_PLASTIK` | `ex:JenisPlastik_PP` (`RESOLVED_SBERT`) | 0.9986 | Normalisasi ortografi kimia + SBERT |
| `polivinilklorida` | `JENIS_PLASTIK` | `ex:JenisPlastik_PVC` (`RESOLVED_SBERT`) | 0.8976 | Normalisasi ortografi kimia + SBERT |
| `polisterina` | `JENIS_PLASTIK` | `ex:JenisPlastik_PS` (`RESOLVED_SBERT`) | 0.9885 | Normalisasi ortografi kimia + SBERT |
| `polietilen` | `JENIS_PLASTIK` | **`None` (`UNRESOLVED_AMBIGUOUS`)** | 0.8689 | Margin tipis `0.0124 < 0.03` (HDPE vs PET vs LDPE) |
| `styrofoam` | `JENIS_PLASTIK` | **`None` (`UNRESOLVED_SUBTYPE`)** | 0.3573 | Sub-jenis, tidak disamakan penuh dengan PS |
| `Kecamatan Buahbatu` | `KECAMATAN` | `ex:Kecamatan_BuahBatu` (`RESOLVED_SBERT`) | 0.9714 | Menyatukan `"Buahbatu"` ↔ `"Buah Batu"` |
| `Bank Sampah Pinter` *(ART003)* | `BANK_SAMPAH` | `ex:BankSampah_BANDUNG23-0143` (`RESOLVED_SBERT_BLOCKED`) | 1.0000 | Location Block `Kecamatan_BuahBatu` |
| `Bank Sampah Resik` *(ART004)* | `BANK_SAMPAH` | `ex:BankSampah_BANDUNG23-0059` (`CANDIDATE_REVIEW`) | 1.0000 | Tanpa kecamatan; 5 bank sampah memuat `"resik"` di Bandung |
| `daur ulang dengan mekanis` ↔ `daur ulang mekanis` | `PROSES_DAUR_ULANG` | `ex:Proses_DaurUlangMekanis` (`NEW_ENTITY_DEDUPLICATED`) | 0.9638 | Disatukan ke 1 URI unik |
| `klem pemegang pipa paralon` ↔ `klem pipa paralon` | `BENDA_PLASTIK` | `ex:Benda_KlemPemegangPipaParalon` (`NEW_ENTITY_DEDUPLICATED`) | 0.8698 | Disatukan ke 1 URI unik |

---

## 4. Eksekusi & Pengujian Fungsional

Jalankan dari root proyek:
```powershell
.\.venv\Scripts\python.exe scripts\run_er.py
```

Skrip menjalankan ER pada seluruh 17 artikel (154 mention), mencetak tabel perbandingan skor Cosine Similarity antaristilah, menjalankan **16 verifikasi fungsional pemetaan & guardrail**, serta menyimpan luaran ke `outputs/er_results.json`.
