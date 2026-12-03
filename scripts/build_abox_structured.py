"""
Tahap 2 (Bagian 1) - Konversi dataset terstruktur menjadi A-Box (RDF Turtle).

Input :
  - ontology_tbox.ttl                                   (T-Box, acuan kelas & properti)
  - datasets/direktori_bank_sampah_bandung_2023.csv     (data bank sampah)
  - datasets/katalog_jenis_plastik.csv                  (data jenis plastik)
Output:
  - data_abox_structured.ttl

Prinsip:
  1. Hanya memakai kelas & properti yang sudah dideklarasikan di T-Box.
  2. Tidak menambahkan informasi yang tidak ada di dataset (sel kosong -> tidak dibuat triple).
  3. Hasil divalidasi otomatis terhadap T-Box (deklarasi, domain/range, disjoint).

Jalankan dari root proyek:
  .venv\\Scripts\\python.exe scripts\\build_abox_structured.py
"""

from __future__ import annotations

import re
import sys
from pathlib import Path
from urllib.parse import urlencode

import pandas as pd
from rdflib import Graph, Literal, Namespace, URIRef
from rdflib.namespace import OWL, RDF, RDFS, XSD

# ---------------------------------------------------------------------------
# 0. Konfigurasi path & namespace
# ---------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
TBOX_PATH = ROOT / "ontology_tbox.ttl"
BANK_CSV = ROOT / "datasets" / "direktori_bank_sampah_bandung_2023.csv"
BANK_INDUK_CSV = ROOT / "datasets" / "bank_sampah_induk_bandung.csv"
PLASTIK_CSV = ROOT / "datasets" / "katalog_jenis_plastik.csv"
OUTPUT_PATH = ROOT / "data_abox_structured.ttl"

# Namespace HARUS sama persis dengan T-Box.
EX = Namespace("https://example.org/daurulang#")
SCHEMA = Namespace("https://schema.org/")

# Seluruh direktori berasal dari "Direktori Bank Sampah Kota Bandung 2023"
# (lihat nama file & prefix id_referensi "BANDUNG23-"). Karena itu setiap
# kecamatan pada dataset adalah bagian dari Kota Bandung.
NAMA_KOTA = "Bandung"

# Pemetaan kode resin (kolom "Resin") -> subkelas JenisPlastik di T-Box.
RESIN_KE_KELAS = {
    1: EX.PET,
    2: EX.HDPE,
    3: EX.PVC,
    4: EX.LDPE,
    5: EX.PP,
    6: EX.PS,
    7: EX.Other,
}


# ---------------------------------------------------------------------------
# 1. Utilitas
# ---------------------------------------------------------------------------
def bersih(nilai) -> str | None:
    """Trim string; kembalikan None jika sel kosong / NaN / '-'."""
    if nilai is None or (isinstance(nilai, float) and pd.isna(nilai)):
        return None
    teks = str(nilai).strip()
    return teks if teks and teks != "-" else None


def slug(teks: str) -> str:
    """'Astana Anyar' -> 'AstanaAnyar', 'botol deterjen' -> 'BotolDeterjen'."""
    kata = re.findall(r"[A-Za-z0-9]+", teks)
    return "".join(k[:1].upper() + k[1:] for k in kata)


def pecah(teks: str | None, pemisah: str) -> list[str]:
    """Pecah sel multi-nilai lalu buang elemen kosong."""
    if not teks:
        return []
    return [b for b in (p.strip() for p in re.split(pemisah, teks)) if b and b != "-"]


def buat_url_maps(nama: str | None, alamat: str | None, kec: str | None) -> str:
    """
    Bentuk URL pencarian Google Maps otomatis dari nama, alamat (jika ada),
    kecamatan, dan Kota Bandung. Catatan: tautan pencarian otomatis, bukan
    tautan lokasi terverifikasi.
    """
    bagian = [
        b
        for b in (
            nama,
            alamat,
            f"Kecamatan {kec}" if kec else None,
            f"Kota {NAMA_KOTA}",
        )
        if b
    ]
    return "https://www.google.com/maps/search/?" + urlencode({"api": "1", "query": ", ".join(bagian)})


# ---------------------------------------------------------------------------
# 2. Bangun A-Box
# ---------------------------------------------------------------------------
def buat_graph() -> Graph:
    """Buat RDFLib Graph kosong dengan binding prefix standar sesuai ontology_tbox.ttl."""
    g = Graph()
    g.bind("ex", EX)
    g.bind("schema", SCHEMA)
    g.bind("owl", OWL)
    g.bind("rdfs", RDFS)
    g.bind("xsd", XSD)
    return g


def konversi_bank_sampah(g: Graph) -> None:
    """Konversi CSV direktori bank sampah menjadi triple BankSampah, Kecamatan, dan Kota."""
    # Baca direktori utama (435 bank sampah 2023) + suplemen Bank Sampah Induk resmi DLH Kota Bandung
    frames = [pd.read_csv(BANK_CSV, dtype=str, keep_default_na=False, encoding="utf-8")]
    if BANK_INDUK_CSV.exists():
        frames.append(pd.read_csv(BANK_INDUK_CSV, dtype=str, keep_default_na=False, encoding="utf-8"))
    df = pd.concat(frames, ignore_index=True)

    # Deklarasikan satu individu Kota Bandung yang dirujuk seluruh kecamatan
    kota_uri = EX[f"Kota_{slug(NAMA_KOTA)}"]
    g.add((kota_uri, RDF.type, EX.Kota))
    g.add((kota_uri, SCHEMA.name, Literal(NAMA_KOTA)))

    kecamatan_dibuat: set[URIRef] = set()

    for _, row in df.iterrows():
        id_ref = bersih(row["id_referensi"])
        if not id_ref:
            continue  # baris tanpa identitas tidak dapat dijadikan resource

        # Bentuk URI unik berbasis id_referensi direktori (mis. ex:BankSampah_BANDUNG23-0001)
        bank = EX[f"BankSampah_{id_ref}"]
        g.add((bank, RDF.type, EX.BankSampah))
        g.add((bank, SCHEMA.identifier, Literal(id_ref)))

        # Hanya tulis atribut jika sel pada CSV terisi (tidak menambah data dummy)
        if nama := bersih(row["nama_di_pdf"]):
            g.add((bank, SCHEMA.name, Literal(nama)))
        if alamat := bersih(row["alamat_di_pdf"]):
            g.add((bank, SCHEMA.address, Literal(alamat)))

        # Relasi ke kecamatan (resource, bukan literal) agar bisa di-query & dinalar
        if kec := bersih(row["kecamatan_di_pdf"]):
            kec_uri = EX[f"Kecamatan_{slug(kec)}"]
            g.add((bank, EX.beradaDiKecamatan, kec_uri))
            if kec_uri not in kecamatan_dibuat:
                g.add((kec_uri, RDF.type, EX.Kecamatan))
                g.add((kec_uri, SCHEMA.name, Literal(kec)))
                g.add((kec_uri, EX.bagianDariKota, kota_uri))
                kecamatan_dibuat.add(kec_uri)

        # Kolom opsional: hanya diisi jika datanya ada (saat ini kosong di dataset 2023)
        for kode in pecah(bersih(row["menerima_jenis_plastik"]), r"[;,]"):
            kelas = _kelas_dari_singkatan(kode)
            if kelas is not None:
                g.add((bank, EX.menerimaJenisPlastik, EX[f"JenisPlastik_{slug(_label_kelas(kelas))}"]))
            else:
                print(f"  [WARN] {id_ref}: jenis plastik '{kode}' tidak dikenali, dilewati.")

        # Pertahankan URL di CSV jika sudah tersedia; jika kosong, buat URL pencarian Google Maps otomatis
        url = bersih(row["google_maps_url"]) or buat_url_maps(nama, alamat, kec)
        g.add((bank, SCHEMA.hasMap, Literal(url, datatype=XSD.anyURI)))


def _label_kelas(kelas: URIRef) -> str:
    """Ambil local name di belakang '#' dari URIRef kelas (mis. '...#PET' -> 'PET')."""
    return str(kelas).split("#")[-1]


def _kelas_dari_singkatan(kode: str) -> URIRef | None:
    """Petakan kode angka (1..7) atau singkatan resin (PET/PETE/HDPE/...) ke kelas T-Box."""
    kode = kode.strip().upper()
    if kode.isdigit():
        return RESIN_KE_KELAS.get(int(kode))
    alias = {"PETE": "PET", "OTHER": "Other", "OTHERS": "Other"}
    nama = alias.get(kode, kode)
    return next((k for k in RESIN_KE_KELAS.values() if _label_kelas(k) == nama), None)


def konversi_jenis_plastik(g: Graph) -> None:
    """Konversi CSV katalog jenis plastik (resin 1–7) menjadi individu JenisPlastik & ProdukDaurUlang."""
    df = pd.read_csv(PLASTIK_CSV, dtype=str, keep_default_na=False, encoding="utf-8")

    for _, row in df.iterrows():
        kode = int(bersih(row["Resin"]))
        kelas = RESIN_KE_KELAS[kode]
        plastik = EX[f"JenisPlastik_{_label_kelas(kelas)}"]

        # Individu bertipe subkelas spesifik (mis. ex:PET).
        # Tipe ex:JenisPlastik sengaja TIDAK ditulis eksplisit: akan
        # disimpulkan reasoner lewat rdfs:subClassOf (bahan uji Tahap 4).
        g.add((plastik, RDF.type, kelas))
        g.add((plastik, EX.kodeResin, Literal(kode, datatype=XSD.integer)))

        singkatan = bersih(row["Singkatan"])
        nama_bahan = bersih(row["Nama bahan"])
        deskripsi = bersih(row["Deskripsi"])

        if nama_bahan:
            g.add((plastik, SCHEMA.name, Literal(nama_bahan)))
        # Pecah singkatan gabungan (mis. 'PET/PETE' -> ['PET', 'PETE'])
        alt = pecah(singkatan, r"/")
        for a in alt:
            g.add((plastik, SCHEMA.alternateName, Literal(a)))
        if deskripsi:
            g.add((plastik, SCHEMA.description, Literal(deskripsi, lang="id")))

        # search_terms: hanya dari nilai yang ADA di dataset (singkatan + nama bahan) untuk ER SBERT
        istilah = alt + pecah(nama_bahan, r"\s/\s")
        for t in dict.fromkeys(istilah):  # unik, urutan dipertahankan
            g.add((plastik, EX.search_terms, Literal(t)))

        # Kolom "Contoh" = contoh produk hasil daur ulang (resin 7 bernilai '-' sehingga dilewati)
        for produk in pecah(bersih(row["Contoh"]), r";"):
            produk_uri = EX[f"Produk_{slug(produk)}"]
            g.add((produk_uri, RDF.type, EX.ProdukDaurUlang))
            g.add((produk_uri, SCHEMA.name, Literal(produk, lang="id")))
            g.add((plastik, EX.memilikiContohProduk, produk_uri))


# ---------------------------------------------------------------------------
# 3. Validasi terhadap T-Box
# ---------------------------------------------------------------------------
def superclasses(tbox: Graph, kelas: URIRef) -> set[URIRef]:
    """Kumpulkan seluruh kelas induk (transitif via rdfs:subClassOf), termasuk kelas itu sendiri."""
    return set(tbox.transitive_objects(kelas, RDFS.subClassOf))


def validasi(abox: Graph, tbox: Graph) -> list[str]:
    """
    Validasi seluruh triple A-Box terhadap skema T-Box:
      - 3a. Semua kelas & properti harus terdaftar dan sesuai jenis (Object vs Datatype).
      - 3b. Subjek & objek setiap properti harus mematuhi rdfs:domain dan rdfs:range.
      - 3c. Tidak boleh melanggar owl:AllDisjointClasses maupun owl:disjointWith.
    """
    err: list[str] = []
    kelas_tbox = set(tbox.subjects(RDF.type, OWL.Class))
    prop_obj = set(tbox.subjects(RDF.type, OWL.ObjectProperty))
    prop_dt = set(tbox.subjects(RDF.type, OWL.DatatypeProperty))

    # 3a. Semua kelas & predikat harus terdaftar di T-Box
    for s, p, o in abox:
        if p == RDF.type:
            if o not in kelas_tbox:
                err.append(f"Kelas tidak ada di T-Box: {o}")
        elif p not in prop_obj | prop_dt:
            err.append(f"Properti tidak ada di T-Box: {p}")
        elif p in prop_obj and isinstance(o, Literal):
            err.append(f"ObjectProperty berisi literal: {s} {p} {o!r}")
        elif p in prop_dt and not isinstance(o, Literal):
            err.append(f"DatatypeProperty berisi resource: {s} {p} {o}")

    # Tipe (asserted + superclass) tiap individu
    tipe: dict[URIRef, set[URIRef]] = {}
    for s, o in abox.subject_objects(RDF.type):
        tipe.setdefault(s, set()).update(superclasses(tbox, o))

    # 3b. Kesesuaian domain & range
    for p in prop_obj | prop_dt:
        domain = tbox.value(p, RDFS.domain)
        rng = tbox.value(p, RDFS.range)
        for s, o in abox.subject_objects(p):
            if domain is not None and domain not in tipe.get(s, set()):
                err.append(f"Domain {p.n3(abox.namespace_manager)}: {s} bukan {domain}")
            if rng is None:
                continue
            if isinstance(o, Literal):
                if rng.startswith(str(XSD)) and o.datatype not in (rng, None) and not (
                    rng == XSD.string and o.language
                ):
                    err.append(f"Range {p}: literal {o!r} bukan {rng}")
                if rng == XSD.integer and o.datatype != XSD.integer:
                    err.append(f"Range {p}: literal {o!r} bukan xsd:integer")
            elif rng not in tipe.get(o, set()):
                err.append(f"Range {p.n3(abox.namespace_manager)}: {o} bukan {rng}")

    # 3c. Disjointness (AllDisjointClasses & disjointWith)
    pasangan = set()
    for node in tbox.subjects(RDF.type, OWL.AllDisjointClasses):
        anggota = list(tbox.items(tbox.value(node, OWL.members)))
        pasangan |= {(a, b) for a in anggota for b in anggota if a != b}
    pasangan |= {(a, b) for a, b in tbox.subject_objects(OWL.disjointWith)}
    for ind, ts in tipe.items():
        for a, b in pasangan:
            if a in ts and b in ts:
                err.append(f"Disjoint dilanggar: {ind} bertipe {a} dan {b}")
    return err


# ---------------------------------------------------------------------------
# 4. Main
# ---------------------------------------------------------------------------
def main() -> int:
    tbox = Graph().parse(TBOX_PATH, format="turtle")
    print(f"[1] T-Box dimuat           : {len(tbox)} triples")

    abox = buat_graph()
    konversi_bank_sampah(abox)
    n_bank = len(abox)
    print(f"[2] Bank sampah dikonversi : {n_bank} triples")
    konversi_jenis_plastik(abox)
    print(f"[3] Jenis plastik dikonversi: {len(abox) - n_bank} triples")

    errors = validasi(abox, tbox)
    if errors:
        print(f"[X] Validasi GAGAL ({len(errors)} masalah):")
        for e in errors[:30]:
            print("    -", e)
        return 1
    print("[4] Validasi terhadap T-Box: OK (kelas, properti, domain/range, disjoint)")

    abox.serialize(OUTPUT_PATH, format="turtle")
    cek = Graph().parse(OUTPUT_PATH, format="turtle")  # uji parse ulang
    print(f"[5] Tersimpan              : {OUTPUT_PATH.name} ({len(cek)} triples)")

    # Ringkasan
    def hitung(kelas):
        return len(set(abox.subjects(RDF.type, kelas)))

    print("\nRingkasan individu:")
    print(f"  BankSampah      : {hitung(EX.BankSampah)} (schema:hasMap: {len(set(abox.subjects(SCHEMA.hasMap, None)))})")
    print(f"  Kecamatan       : {hitung(EX.Kecamatan)}")
    print(f"  Kota            : {hitung(EX.Kota)}")
    print(f"  JenisPlastik    : {sum(hitung(k) for k in RESIN_KE_KELAS.values())}")
    print(f"  ProdukDaurUlang : {hitung(EX.ProdukDaurUlang)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
