# Tahap 2 (Bagian 1) — Konversi Dataset Terstruktur menjadi A-Box

Dokumen ini menjelaskan langkah demi langkah konversi `direktori_bank_sampah_bandung_2023.csv` dan `katalog_jenis_plastik.csv` menjadi `data_abox_structured.ttl` menggunakan Python + RDFLib, sesuai `ontology_tbox.ttl`.

---

## Langkah 0 — Menyiapkan Environment

```powershell
cd "d:\Kuliah\Semester7\Web Semantik\bandung-waste-semantic-web"
python -m venv .venv                       # virtual environment terisolasi
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

| Paket | Fungsi |
|---|---|
| `rdflib` | Membuat graph, triple, namespace, serialisasi Turtle, parsing T-Box |
| `pandas` | Membaca CSV dengan aman (sel kosong, tanda kutip, koma di dalam teks) |

`.venv/` sudah dimasukkan ke `.gitignore` agar tidak ikut ter-*commit*.

---

## Langkah 1 — Profil Data (sebelum memetakan)

Langkah ini penting agar konversi **tidak mengarang data**.

| Dataset | Temuan |
|---|---|
| Direktori bank sampah | 435 baris, `id_referensi` unik, 29 kecamatan |
| | 5 baris tanpa alamat (0100, 0129, 0301, 0302, 0303) → **tidak dibuat** triple `schema:address` |
| | Kolom `menerima_jenis_plastik` dan `google_maps_url` **kosong seluruhnya** → tidak ada triple `ex:menerimaJenisPlastik` / `schema:hasMap` |
| Katalog jenis plastik | 7 baris (resin 1–7). Kolom `Contoh` berisi contoh **produk hasil daur ulang** (dikonfirmasi oleh kolom `Deskripsi`). Resin 7 bernilai `-` → tidak dibuat produk |

---

## Langkah 2 — Menentukan Strategi URI

Semua individu memakai namespace yang sama dengan T-Box: `ex: = https://example.org/daurulang#`.

| Entitas | Pola URI | Contoh |
|---|---|---|
| Bank sampah | `ex:BankSampah_{id_referensi}` | `ex:BankSampah_BANDUNG23-0001` |
| Kecamatan | `ex:Kecamatan_{NamaTanpaSpasi}` | `ex:Kecamatan_AstanaAnyar` |
| Kota | `ex:Kota_{Nama}` | `ex:Kota_Bandung` |
| Jenis plastik | `ex:JenisPlastik_{NamaKelas}` | `ex:JenisPlastik_PET` |
| Produk daur ulang | `ex:Produk_{NamaTanpaSpasi}` | `ex:Produk_BotolMinuman` |

**Alasan:** URI dibangun dari kunci yang ada di data (ID / nama), sehingga stabil dan bebas duplikat. Kecamatan & produk dijadikan **resource** (bukan literal) agar bisa dihubungkan, di-*query*, dan nanti ditautkan ke Wikidata (Tahap 3). Nama individu plastik (`ex:JenisPlastik_PET`) sengaja dibedakan dari nama kelas (`ex:PET`) agar kelas dan individu tidak tercampur.

---

## Langkah 3 — Pemetaan Kolom → Kelas & Properti T-Box

### 3a. `direktori_bank_sampah_bandung_2023.csv`

| Kolom CSV | Triple yang dihasilkan | Jenis |
|---|---|---|
| (setiap baris) | `?bank a ex:BankSampah` | kelas |
| `id_referensi` | `?bank schema:identifier "BANDUNG23-0001"` | datatype |
| `nama_di_pdf` | `?bank schema:name "..."` | datatype |
| `alamat_di_pdf` | `?bank schema:address "..."` (jika tidak kosong) | datatype |
| `kecamatan_di_pdf` | `?bank ex:beradaDiKecamatan ex:Kecamatan_X` | object |
| | `ex:Kecamatan_X a ex:Kecamatan ; schema:name "X" ; ex:bagianDariKota ex:Kota_Bandung` | |
| `menerima_jenis_plastik` | `?bank ex:menerimaJenisPlastik ex:JenisPlastik_Y` (**hanya jika terisi** — saat ini kosong) | object |
| `google_maps_url` | `?bank schema:hasMap "..."^^xsd:anyURI` (**hanya jika terisi** — saat ini kosong) | datatype |

> `ex:bagianDariKota ex:Kota_Bandung` diturunkan dari cakupan dataset itu sendiri (judul *Direktori Bank Sampah Kota Bandung 2023*, prefix ID `BANDUNG23-`), bukan informasi dari luar.

### 3b. `katalog_jenis_plastik.csv`

| Kolom CSV | Triple yang dihasilkan |
|---|---|
| `Resin` | `?p a ex:PET` (via tabel 1→PET … 7→Other) dan `?p ex:kodeResin 1` (`xsd:integer`) |
| `Nama bahan` | `?p schema:name "Polyethylene Terephthalate"` |
| `Singkatan` | `?p schema:alternateName "PET", "PETE"` (dipecah pada `/`) |
| `Deskripsi` | `?p schema:description "..."@id` |
| `Singkatan` + `Nama bahan` | `?p ex:search_terms "PET", "PETE", "Polyethylene Terephthalate"` |
| `Contoh` | `?p ex:memilikiContohProduk ex:Produk_Z` dan `ex:Produk_Z a ex:ProdukDaurUlang ; schema:name "Z"@id` (dipecah pada `;`) |

### Keputusan desain yang perlu dipahami

1. **Hanya tipe spesifik yang ditulis** (`ex:JenisPlastik_PET a ex:PET`). Tipe `ex:JenisPlastik` / `ex:EntitasDaurUlang` **tidak** ditulis eksplisit — itu akan disimpulkan reasoner lewat `rdfs:subClassOf`. Ini menjadi bahan perbandingan *Tanpa vs Dengan Reasoning* di Tahap 4.
2. **`ex:beradaDiKota` tidak ditulis langsung** untuk bank sampah. Informasi kota sudah tercakup lewat rantai `beradaDiKecamatan → bagianDariKota`; penyimpulannya diserahkan ke Tahap 4 (catatan: T-Box saat ini belum memiliki `owl:propertyChainAxiom`/aturan SWRL untuk itu, jadi perlu ditambahkan di Tahap 4).
3. **Tidak ada kelas/properti baru**. Kelas `ContohSampahPlastik`, `ProsesDaurUlang`, dan properti `terbuatDari`, `dapatDiolahDengan`, `menghasilkanProduk` belum diisi karena datanya tidak ada di dua CSV ini — akan diisi dari ekstraksi teks `artikel.csv` (NER/RE).
4. **Bahasa literal**: deskripsi & nama produk diberi tag `@id`; nama diri (bank sampah, kecamatan) dan nama kimia dibiarkan tanpa tag.

---

## Langkah 4 — Implementasi (`scripts/build_abox_structured.py`)

Alur skrip:

```mermaid
flowchart LR
    A["ontology_tbox.ttl"] --> V
    B["direktori_bank_sampah.csv"] --> C1["konversi_bank_sampah()"]
    D["katalog_jenis_plastik.csv"] --> C2["konversi_jenis_plastik()"]
    C1 --> G["Graph A-Box"]
    C2 --> G
    G --> V["validasi() terhadap T-Box"]
    V -->|OK| S["serialize → data_abox_structured.ttl"]
    V -->|Gagal| X["Tampilkan error, tidak menyimpan"]
```

Bagian kunci:

- `bersih()` — trim teks; sel kosong / `-` dianggap **tidak ada** → tidak menghasilkan triple.
- `slug()` — membentuk local name URI yang aman (`"Astana Anyar"` → `AstanaAnyar`).
- `RESIN_KE_KELAS` — pemetaan eksplisit kode resin ke subkelas T-Box.
- `g.add((s, p, o))` — membuat satu triple; satu baris CSV dipecah menjadi beberapa triple.
- `Literal(kode, datatype=XSD.integer)` — sesuai `rdfs:range xsd:integer` pada `ex:kodeResin`.

Jalankan:

```powershell
.\.venv\Scripts\python.exe scripts\build_abox_structured.py
```

---

## Langkah 5 — Validasi Konsistensi terhadap T-Box

Fungsi `validasi()` memuat T-Box lalu memeriksa:

| Cek | Penjelasan |
|---|---|
| Deklarasi | Setiap kelas pada `rdf:type` harus `owl:Class` di T-Box; setiap predikat harus `owl:ObjectProperty`/`owl:DatatypeProperty` |
| Jenis nilai | ObjectProperty → objek harus resource; DatatypeProperty → objek harus literal |
| Domain | Subjek harus bertipe (atau subkelas dari) `rdfs:domain` properti |
| Range | Objek harus bertipe `rdfs:range`; untuk `ex:kodeResin` literal wajib `xsd:integer` |
| Disjoint | Tidak ada individu dengan dua kelas yang `owl:AllDisjointClasses` / `owl:disjointWith` |

File **hanya disimpan jika validasi lolos**, lalu di-*parse* ulang untuk memastikan Turtle valid. Validator sudah diuji negatif (menyisipkan triple salah domain, salah range, literal `"lima"` untuk `kodeResin`, dan individu PET+HDPE) — semuanya terdeteksi.

---

## Langkah 6 — Hasil

```
[1] T-Box dimuat           : 124 triples
[2] Bank sampah dikonversi : 2259 triples
[3] Jenis plastik dikonversi: 106 triples
[4] Validasi terhadap T-Box: OK (kelas, properti, domain/range, disjoint)
[5] Tersimpan              : data_abox_structured.ttl (2365 triples)

BankSampah 435 | Kecamatan 29 | Kota 1 | JenisPlastik 7 | ProdukDaurUlang 18
```

Cek perhitungan bank sampah: 435 × 4 (type, identifier, name, kecamatan) + 430 alamat + 29 × 3 (kecamatan) + 2 (kota) = **2259** ✔

Contoh keluaran:

```turtle
ex:BankSampah_BANDUNG23-0001 a ex:BankSampah ;
    ex:beradaDiKecamatan ex:Kecamatan_Andir ;
    schema:address "JL.BP.OHE RT.04/RW.05" ;
    schema:identifier "BANDUNG23-0001" ;
    schema:name "BANK SAMPAH CAMPAKA HARUM" .

ex:JenisPlastik_PET a ex:PET ;
    ex:kodeResin 1 ;
    ex:memilikiContohProduk ex:Produk_BotolMinuman, ex:Produk_Karpet, ex:Produk_SeratTekstil ;
    ex:search_terms "PET", "PETE", "Polyethylene Terephthalate" ;
    schema:alternateName "PET", "PETE" ;
    schema:description "PET adalah plastik berkode resin 1 ..."@id ;
    schema:name "Polyethylene Terephthalate" .
```

---

## Langkah Berikutnya

1. Ekstraksi `artikel.csv` (spaCy NER → ER/RE dengan SBERT memakai `ex:search_terms`) → `data_abox_text.ttl`.
2. Gabungkan `data_abox_structured.ttl` + `data_abox_text.ttl` → `data_abox.ttl` (luaran resmi Tahap 2).
