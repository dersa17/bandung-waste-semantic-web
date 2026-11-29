"""
===============================================================================
LIVE DEMO TAHAP 2 — TEKS MENTAH -> RDF TRIPLES BERSIH (TURTLE) SECARA OTOMATIS
===============================================================================

Tujuan Skrip:
  Mendemonstrasikan secara langsung (Live Demo Presentasi Milestone 2) bagaimana
  satu paragraf teks mentah berbahasa Indonesia diubah otomatis menjadi RDF
  triples bersih berformat Turtle (.ttl) yang mematuhi skema `ontology_tbox.ttl`.

Alur End-to-End (4 Tahap Otomatis):
  Paragraf Teks Mentah (str)
      │
      ▼
  [1] NER  : spaCy (`spacy.blank("id")` + `sentencizer`) + IndoBERT Transformer
             + Kamus Domain, Gazetteer A-Box, & Pencocokan Pola (`ner_pipeline.py`)
      │      -> mendeteksi token, kalimat, dan entitas domain (termasuk nested).
      ▼
  [2] ER   : Sentence-BERT + Cosine Similarity + Guardrails (`er_pipeline.py`)
      │      -> menyatukan variasi istilah/sinonim ke satu URI standar A-Box
      │         dan menandai entitas ambigu/sub-jenis agar tidak salah taut.
      ▼
  [3] RE   : SBERT Serialization + Validasi Domain/Range T-Box + ER Gate (`re_pipeline.py`)
      │      -> menentukan hubungan (Object Property) antarentitas berdasarkan
      │         `ontology_tbox.ttl` dan memblokir fakta dari entitas ambigu/negasi.
      ▼
  [4] RDF  : Konversi relasi tervalidasi ke RDF Graph (Turtle) memakai RDFLib
             + Validasi otomatis terhadap `ontology_tbox.ttl` (`build_abox_structured.py`).

Catatan Keamanan Data:
  Skrip ini BERSIFAT DEMO / READ-ONLY terhadap A-Box utama. File `data_abox.ttl`
  TIDAK pernah ditimpa; hasil Turtle dicetak ke terminal (dan hanya disimpan ke
  file terpisah jika pengguna menyertakan flag `--save`).

Cara Menjalankan dari Root Proyek:
  1. Preset 1 (default — end-to-end lokasi, penerimaan, sampah, proses, & produk):
       .venv\\Scripts\\python.exe scripts\\demo_text_to_rdf.py
  2. Preset 2 (fokus pembuktian penyatuan sinonim & variasi istilah via SBERT):
       .venv\\Scripts\\python.exe scripts\\demo_text_to_rdf.py --preset 2
  3. Preset 3 (fokus guardrail anti-halusinasi: ambigu, sub-jenis, & negasi):
       .venv\\Scripts\\python.exe scripts\\demo_text_to_rdf.py --preset 3
  4. Uji paragraf bebas dari argumen CLI:
       .venv\\Scripts\\python.exe scripts\\demo_text_to_rdf.py --text "Paragraf uji..."
  5. Mode interaktif (ketik paragraf langsung di terminal saat sesi tanya jawab):
       .venv\\Scripts\\python.exe scripts\\demo_text_to_rdf.py --interactive
"""

from __future__ import annotations

import argparse
import os
import sys
import warnings
from pathlib import Path
from typing import Any

# Redam peringatan non-kritis dari HuggingFace Hub / Transformers agar output demo di terminal bersih
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")

# RDFLib untuk membangun RDF Graph, Literal bertag bahasa (@id), dan pengecekan rdf:type
from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDF

# Tambahkan folder `scripts/` ke `sys.path` agar modul pipeline Tahap 2 dapat di-import dari root proyek
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

# Import fungsi & path dari seluruh modul pipeline Tahap 2 (tanpa duplikasi logika)
from build_abox_final import (  # noqa: E402
    ABOX_STRUCTURED_PATH,  # path ke data_abox_structured.ttl (acuan individu CSV yang sudah eksis)
    EX,                    # namespace ontologi lokal (https://example.org/daurulang#)
    SCHEMA,                # namespace Schema.org (https://schema.org/)
    TBOX_PATH,             # path ke ontology_tbox.ttl (acuan validasi skema)
    buat_graph_kosong,     # pembuat RDFLib Graph dengan prefix ex:, schema:, owl:, rdfs:, xsd:
    qname_ke_uriref,       # konverter qname ('ex:JenisPlastik_PET') -> URIRef penuh
)
from build_abox_structured import validasi as validasi_tbox  # noqa: E402
from er_pipeline import EntityResolver  # noqa: E402
from ner_pipeline import buat_pipeline_ner  # noqa: E402
from re_pipeline import RelationExtractor  # noqa: E402

# ---------------------------------------------------------------------------
# 1. Daftar 3 Skenario Preset untuk Presentasi Live Demo (7 Menit)
# ---------------------------------------------------------------------------
# Setiap preset berformat: nomor_preset -> (judul_skenario, paragraf_teks_mentah)
PRESETS: dict[int, tuple[str, str]] = {
    # Preset 1: Membuktikan alur end-to-end lengkap lintas 7 Object Property T-Box:
    # beradaDiKecamatan, bagianDariKota, menerimaJenisPlastik, terbuatDari,
    # dapatDiolahDengan, menghasilkanProduk, dan memilikiContohProduk.
    1: (
        "End-to-End Lengkap (Bank Sampah + Wilayah + Sampah Plastik + Proses + Produk)",
        (
            "Bank Sampah Pinter berlokasi di Kecamatan Buahbatu, Kota Bandung. "
            "Bank Sampah Pinter mengumpulkan sampah botol PET dan polipropilen. "
            "Limbah PET tersebut diolah dengan ekstrusi untuk menghasilkan granulat PET. "
            "Selain itu, limbah HDPE digunakan untuk pembuatan paving block."
        ),
    ),
    # Preset 2: Membuktikan peran ER (SBERT + Cosine Similarity) menyatukan variasi istilah
    # (PETE -> PET, polivinilklorida & PVC -> PVC, low-density polyethylene -> LDPE)
    # ke URI baku sehingga bebas dari triples kotor.
    2: (
        "Penyatuan Sinonim & Variasi Istilah (SBERT Cosine Similarity)",
        (
            "Plastik PETE dan polivinilklorida banyak ditemukan pada sampah pipa berbahan PVC. "
            "Sementara itu, limbah low-density polyethylene digunakan untuk pembuatan paving blok beton."
        ),
    ),
    # Preset 3: Membuktikan guardrail anti-halusinasi saat menghadapi 4 jebakan data:
    # (a) Bank Sampah Resik tanpa kecamatan -> CANDIDATE_REVIEW (diblokir),
    # (b) "tidak menerima PVC" -> diblokir Guardrail Negasi,
    # (c) "polietilen" -> UNRESOLVED_AMBIGUOUS (diblokir),
    # (d) "styrofoam" -> UNRESOLVED_SUBTYPE (diblokir).
    # Hanya fakta yang benar-benar pasti (botol PET terbuatDari PET) yang lolos ke Turtle.
    3: (
        "Guardrail Anti-Halusinasi (Entitas Ambigu, Sub-Jenis, & Klausa Negasi)",
        (
            "Bank Sampah Resik menerima botol PET tetapi tidak menerima PVC. "
            "Selain itu, limbah polietilen dan styrofoam sedang dikaji dengan teknologi ekstrusi."
        ),
    ),
}


# ---------------------------------------------------------------------------
# 2. Konversi Relasi Tervalidasi Menjadi RDF Graph (Format Turtle via RDFLib)
# ---------------------------------------------------------------------------
def bangun_graph_demo(
    validated_relations: list[dict[str, Any]],
    g_structured: Graph,
) -> Graph:
    """
    Mengubah daftar relasi tervalidasi hasil RE (`validated_relations`) menjadi
    objek `rdflib.Graph` bersih siap diserialisasi ke Turtle.

    Aturan Penting:
      - Individu yang SUDAH ADA di `data_abox_structured.ttl` (mis. `ex:JenisPlastik_PET`,
        `ex:BankSampah_BANDUNG23-0143`, `ex:Kecamatan_BuahBatu`) TIDAK ditulis ulang
        deklarasi `rdf:type`-nya agar tidak menduplikasi/menimpa tipe subkelas spesifik
        (`ex:PET`..`ex:Other`) yang disiapkan untuk Reasoning Tahap 4.
      - Hanya individu BARU (mis. `ex:Sampah_BotolPET`, `ex:Proses_Ekstrusi`,
        `ex:Produk_GranulatPET`) yang ditambahkan deklarasi `rdf:type`, `schema:name`,
        dan `ex:search_terms`.
    """
    g_demo = buat_graph_kosong()
    # Kumpulkan himpunan URI seluruh individu yang sudah terdefinisi di A-Box terstruktur
    individu_terstruktur = set(g_structured.subjects(RDF.type, None))
    # Penampung metadata individu baru: URI -> (URIRef_kelas_TBox, label_teks)
    individu_baru: dict[URIRef, tuple[URIRef, str]] = {}

    for rel in validated_relations:
        # Konversi qname Subjek, Predikat, dan Objek menjadi URIRef penuh RDFLib
        s_u = qname_ke_uriref(rel["subject"])
        p_u = qname_ke_uriref(rel["predicate"])
        o_u = qname_ke_uriref(rel["object"])

        # Cek apakah subjek/objek termasuk individu baru di luar data CSV
        if s_u not in individu_terstruktur and s_u not in individu_baru:
            individu_baru[s_u] = (qname_ke_uriref(rel["subject_class"]), rel["subject_text"])
        if o_u not in individu_terstruktur and o_u not in individu_baru:
            individu_baru[o_u] = (qname_ke_uriref(rel["object_class"]), rel["object_text"])

        # Tambahkan triple fakta relasi (Subject - Predicate - Object) ke graf demo
        g_demo.add((s_u, p_u, o_u))

    # Tulis deklarasi tipe kelas, nama (@id), dan istilah pencarian untuk setiap individu baru
    for u, (kelas_u, label) in sorted(individu_baru.items(), key=lambda x: str(x[0])):
        g_demo.add((u, RDF.type, kelas_u))
        g_demo.add((u, SCHEMA.name, Literal(label, lang="id")))
        g_demo.add((u, EX.search_terms, Literal(label)))

    return g_demo


# ---------------------------------------------------------------------------
# 3. Eksekutor 4 Tahap Pipeline pada Satu Paragraf Input
# ---------------------------------------------------------------------------
def jalankan_demo(
    teks: str,
    nlp,
    resolver: EntityResolver,
    re_engine: RelationExtractor,
    g_structured: Graph,
    tbox: Graph,
    judul: str = "Input Teks Mentah",
    save_path: Path | None = None,
) -> int:
    """
    Menjalankan alur lengkap NER -> ER -> RE -> Konversi RDF Turtle + Validasi T-Box
    untuk satu paragraf teks dan mencetak log setiap tahap secara transparan di terminal.

    Mengembalikan exit code `0` jika seluruh validasi T-Box lolos, atau `1` jika ada error.
    """
    print("=" * 88)
    print(f"DEMO OTOMATIS TEKS -> RDF TRIPLES | {judul}")
    print("=" * 88)
    print(f"Paragraf Input:\n  \"{teks}\"\n")

    # -----------------------------------------------------------------------
    # TAHAP [1] NER — Tokenisasi, Segmentasi Kalimat, IndoBERT + Domain NER
    # -----------------------------------------------------------------------
    doc = nlp(teks)
    # Daftar kalimat hasil `sentencizer` spaCy (dipakai untuk pembatasan klausa di RE)
    sentences = [s.text.strip() for s in doc.sents]
    # Metadata seluruh entitas domain (mendukung entitas bersarang seperti "botol PET" & "PET")
    entities = doc._.domain_ents_meta
    print(f"[1] NER (spaCy + IndoBERT) -> {len(doc)} token, {len(sentences)} kalimat, {len(entities)} entitas:")
    for e in entities:
        skor_b = f" (BERT={e['bert_score']:.4f})" if e["bert_score"] is not None else ""
        print(f"    - {e['text']:<28} [{e['label']:<17}] via {'+'.join(e['sources'])}{skor_b}")

    # -----------------------------------------------------------------------
    # TAHAP [2] ER — Pemetaan Variasi Istilah ke URI A-Box (SBERT + Cosine)
    # -----------------------------------------------------------------------
    # Reset memori entitas baru agar setiap skenario demo bersifat independen/bersih
    resolver.reset_discovery()
    entities_resolved = resolver.resolve_segment(teks, entities)
    print("\n[2] Entity Resolution (SBERT + Cosine Similarity):")
    for r in entities_resolved:
        er = r["er"]
        ket = f" | {er['note']}" if er.get("note") else ""
        print(
            f"    - {r['text']:<28} -> {str(er['uri']):<30} "
            f"[{er['status']}] (CosSim={er.get('sbert_score', 0):.4f}){ket}"
        )

    # -----------------------------------------------------------------------
    # TAHAP [3] RE — SBERT Serialization + Validasi T-Box + ER Verification Gate
    # -----------------------------------------------------------------------
    re_out = re_engine.extract_relations(teks, sentences, entities_resolved)
    val_rels = re_out["validated_relations"]  # relasi valid yang lolos T-Box & ER Gate
    blk_rels = re_out["blocked_relations"]    # kandidat yang ditolak (ambigu/negasi/skor rendah)
    print(f"\n[3] Relation Extraction (SBERT Serialization + T-Box): Valid={len(val_rels)}, Diblokir={len(blk_rels)}")
    for rel in val_rels:
        print(
            f"    [OK]      {rel['subject']} --{rel['predicate']}--> {rel['object']} "
            f"(SBERT={rel['sbert_score']:.4f} | '{rel['serialization']}')"
        )
    for blk in blk_rels:
        print(
            f"    [BLOCKED] {blk.get('subject_text')} --{blk['predicate']}--> {blk.get('object_text')} "
            f"| {blk['reason']}"
        )

    # -----------------------------------------------------------------------
    # TAHAP [4] RDF Turtle (RDFLib) & Validasi Otomatis terhadap `ontology_tbox.ttl`
    # -----------------------------------------------------------------------
    g_demo = bangun_graph_demo(val_rels, g_structured)
    # Validasi dijalankan terhadap gabungan `g_structured + g_demo` (di memori saja) supaya
    # tipe kelas dari individu lama (mis. `ex:JenisPlastik_PET a ex:PET`) ikut terverifikasi
    # dalam pengecekan `rdfs:domain`, `rdfs:range`, dan `owl:AllDisjointClasses`.
    errors = validasi_tbox(g_structured + g_demo, tbox)

    print(f"\n[4] Hasil RDF Triples Bersih (Format Turtle — {len(g_demo)} triples):")
    print("-" * 88)
    ttl_str = g_demo.serialize(format="turtle")
    print(ttl_str.strip() if len(g_demo) else "  (Tidak ada triple valid yang dihasilkan dari paragraf ini.)")
    print("-" * 88)

    if errors:
        print(f"[X] Validasi T-Box GAGAL ({len(errors)} masalah):")
        for err in errors:
            print("    -", err)
        return 1
    print("[OK] Validasi T-Box: LOLOS (0 error — seluruh kelas, properti, domain/range, & disjoint valid)")

    # Opsi penyimpanan hanya ke path yang diminta pengguna lewat `--save` (tidak menimpa data_abox.ttl)
    if save_path is not None:
        save_path.write_text(ttl_str, encoding="utf-8")
        print(f"[OK] Turtle demo disimpan ke: {save_path}")

    return 0


# ---------------------------------------------------------------------------
# 4. Entry Point CLI & Inisialisasi Model (Dimuat Sekali di Awal)
# ---------------------------------------------------------------------------
def main() -> int:
    """Parse argumen CLI, muat seluruh model/graf satu kali, lalu jalankan mode demo pilihan."""
    parser = argparse.ArgumentParser(
        description="Live Demo Tahap 2: Ubah paragraf teks mentah menjadi RDF triples (Turtle) bersih."
    )
    # Jika dijalankan tanpa argumen (mis. tombol Run di editor), default menjalankan Preset 1
    parser.add_argument("--preset", type=int, choices=[1, 2, 3], default=1, help="Pilih skenario preset (1/2/3).")
    parser.add_argument("--text", type=str, default=None, help="Paragraf teks mentah bebas untuk diuji.")
    parser.add_argument("--interactive", action="store_true", help="Mode interaktif untuk mengetik teks di terminal.")
    parser.add_argument("--save", type=str, default=None, help="Opsional: simpan hasil Turtle ke file terpisah.")
    args = parser.parse_args()

    # Inisialisasi komponen pipeline satu kali di awal agar eksekusi (terutama mode interaktif) cepat
    print("Memuat model pipeline Tahap 2 (spaCy + IndoBERT + SBERT + T-Box + A-Box)...")
    nlp = buat_pipeline_ner()
    resolver = EntityResolver()
    # Bagikan instance SBERT dari `resolver` ke `RelationExtractor` agar model SBERT tidak dimuat 2x
    re_engine = RelationExtractor(model=resolver.model)
    tbox = Graph().parse(TBOX_PATH, format="turtle")
    g_structured = Graph().parse(ABOX_STRUCTURED_PATH, format="turtle")
    print("Siap!\n")

    save_path = Path(args.save) if args.save else None

    # Mode A: Interaktif — cocok saat sesi Q&A bila dosen ingin mengetik kalimat uji langsung
    if args.interactive:
        print("Ketik paragraf Bahasa Indonesia lalu tekan Enter (ketik 'exit' untuk keluar):")
        while True:
            try:
                teks = input("\nTeks > ").strip()
            except (EOFError, KeyboardInterrupt):
                print("\nSelesai.")
                return 0
            if not teks or teks.lower() in ("exit", "quit", "keluar"):
                return 0
            jalankan_demo(teks, nlp, resolver, re_engine, g_structured, tbox, judul="Mode Interaktif")

    # Mode B: Teks bebas langsung dari argumen `--text "..."`
    elif args.text:
        return jalankan_demo(
            args.text, nlp, resolver, re_engine, g_structured, tbox, judul="Teks CLI", save_path=save_path
        )

    # Mode C: Salah satu dari 3 skenario preset (`--preset 1`, `--preset 2`, atau `--preset 3`)
    else:
        judul, teks = PRESETS[args.preset]
        return jalankan_demo(
            teks,
            nlp,
            resolver,
            re_engine,
            g_structured,
            tbox,
            judul=f"Preset {args.preset}: {judul}",
            save_path=save_path,
        )


if __name__ == "__main__":
    sys.exit(main())
