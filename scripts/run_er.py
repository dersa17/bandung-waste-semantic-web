"""
Tahap 2 (Bagian 3) — Eksekusi & Pengujian Entity Resolution (SBERT & Cosine Similarity).

Input :
  - outputs/ner_results.json     (entitas hasil NER pada 12 artikel / 24 segmen)
  - data_abox_structured.ttl     (individu & ex:search_terms A-Box terstruktur)

Output:
  - outputs/er_results.json      (hasil ER per segmen + skor Cosine Similarity, siap untuk RE)

Jalankan dari root proyek:
  .venv\\Scripts\\python.exe scripts\\run_er.py
"""

from __future__ import annotations

import json
import os
import sys
import warnings
from collections import Counter
from pathlib import Path
from typing import Any

os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")
warnings.filterwarnings("ignore")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from er_pipeline import EntityResolver, SBERT_MODEL_ID, normalisasi_ortografi_kimia  # noqa: E402

NER_IN_PATH = ROOT / "outputs" / "ner_results.json"
ER_OUT_PATH = ROOT / "outputs" / "er_results.json"


def cetak_perbandingan_cosine_similarity(resolver: EntityResolver) -> None:
    """
    Tampilkan perbandingan skor Cosine Similarity SBERT antaristilah untuk bahan BAB III (Bagian 3.2):
      - Variasi istilah/sinonim/typo yang berhasil dipetakan ke URI A-Box standar
      - Kasus ambigu (margin tipis) & sub-jenis yang sengaja ditahan agar tidak salah peta
      - Deduplikasi variasi frasa proses & benda daur ulang
    """
    print("=" * 92)
    print("PERBANDINGAN SKOR COSINE SIMILARITY SBERT ANTARISTILAH (BUKTI BAB III BAGIAN 3.2)")
    print("=" * 92)

    print("\n  A. Variasi Istilah Jenis Plastik & Wilayah -> Top-2 Kandidat A-Box:")
    sampel_plastik = [
        "PETE",
        "High Density Polythylene",
        "low-density polyethylene",
        "polipropilen",
        "polivinilklorida",
        "polisterina",
        "polietilen",
        "styrofoam",
    ]
    for istilah in sampel_plastik:
        norm = normalisasi_ortografi_kimia(istilah)
        pakai = norm if norm != istilah.lower() else istilah
        top = resolver.index.rank_plastik(pakai, k=2)
        c1, c2 = top[0], top[1]
        margin = c1["score"] - c2["score"]
        norm_ket = f" (norm='{norm}')" if norm != istilah.lower() else ""
        print(
            f"    - {istilah:<26}{norm_ket:<26} -> "
            f"#1 {c1['uri']} ({c1['score']:.4f}, '{c1['matched_term']}') | "
            f"#2 {c2['uri']} ({c2['score']:.4f}) | margin={margin:.4f}"
        )

    top_kec = resolver.index.rank_kecamatan("Kecamatan Buahbatu", k=2)
    print(
        f"    - {'Kecamatan Buahbatu':<26}{'':<26} -> "
        f"#1 {top_kec[0]['uri']} ({top_kec[0]['score']:.4f}, '{top_kec[0]['matched_term']}') | "
        f"#2 {top_kec[1]['uri']} ({top_kec[1]['score']:.4f})"
    )

    print("\n  B. Perbandingan Pasangan Frasa (Sinonim/Varian vs Istilah Berbeda):")
    pasangan = [
        ("daur ulang dengan mekanis", "daur ulang mekanis", "Varian frasa proses yang sama (disatukan)"),
        ("klem pemegang pipa paralon", "klem pipa paralon", "Varian frasa produk yang sama (disatukan)"),
        ("High Density Polythylene", "High-Density Polyethylene", "Typo sumber vs nama baku A-Box"),
        ("Kecamatan Buahbatu", "Kecamatan Buah Batu", "Varian ejaan spasi wilayah"),
        ("styrofoam", "Polystyrene", "Sub-jenis, skor rendah (tidak disamakan penuh)"),
        ("botol PET", "paving block", "Entitas berbeda (skor rendah)"),
    ]
    for a, b, ket in pasangan:
        sc = resolver.hitung_kemiripan_pasangan(a, b)
        print(f"    - '{a}' <-> '{b}' = {sc:.4f}  | {ket}")
    print()


def verifikasi_hasil_er(hasil_artikel: list[dict[str, Any]]) -> list[str]:
    """
    Pengujian fungsional ER untuk memastikan pemetaan kunci akurat dan
    guardrail anti-salah-pemetaan aktif pada seluruh kasus sensitif.
    """
    lookup: dict[tuple[str, str], dict[str, Any]] = {}
    for art in hasil_artikel:
        aid = art["id_artikel"]
        for col, seg in art["segmen"].items():
            for ent in seg["entities_resolved"]:
                lookup[(f"{aid}|{col}", ent["text"])] = ent["er"]

    cek_wajib = [
        ("ART001|teks_parafrasa", "PETE", "ex:JenisPlastik_PET", None),
        ("ART001|teks_parafrasa", "PE-HD", "ex:JenisPlastik_HDPE", "RESOLVED_CONTEXT_SYNONYM"),
        ("ART001|teks_parafrasa", "V", "ex:JenisPlastik_PVC", "RESOLVED_CONTEXT_SYNONYM"),
        ("ART001|teks_parafrasa", "Kode resin 5", "ex:JenisPlastik_PP", "RESOLVED_ABOX_EXACT"),
        ("ART003|teks_parafrasa", "Kecamatan Buahbatu", "ex:Kecamatan_BuahBatu", None),
        ("ART003|teks_parafrasa", "Bank Sampah Pinter", "ex:BankSampah_BANDUNG23-0143", "RESOLVED_SBERT_BLOCKED"),
        ("ART004|teks_kutipan", "Bank Sampah Resik", "ex:BankSampah_BANDUNG23-0059", "CANDIDATE_REVIEW"),
        ("ART005|teks_kutipan", "daur ulang dengan mekanis", "ex:Proses_DaurUlangMekanis", None),
        ("ART005|teks_parafrasa", "daur ulang mekanis", "ex:Proses_DaurUlangMekanis", "NEW_ENTITY_DEDUPLICATED"),
        ("ART008|teks_kutipan", "High Density Polythylene", "ex:JenisPlastik_HDPE", "RESOLVED_SBERT"),
        ("ART009|teks_parafrasa", "low-density polyethylene", "ex:JenisPlastik_LDPE", "RESOLVED_SBERT"),
        ("ART010|teks_kutipan", "styrofoam", None, "UNRESOLVED_SUBTYPE"),
        ("ART012|teks_kutipan", "polietilen", None, "UNRESOLVED_AMBIGUOUS"),
        ("ART012|teks_kutipan", "polipropilen", "ex:JenisPlastik_PP", "RESOLVED_SBERT"),
        ("ART012|teks_kutipan", "polivinilklorida", "ex:JenisPlastik_PVC", "RESOLVED_SBERT"),
        ("ART012|teks_kutipan", "polisterina", "ex:JenisPlastik_PS", "RESOLVED_SBERT"),
    ]

    errors: list[str] = []
    for seg_key, teks, exp_uri, exp_status in cek_wajib:
        res = lookup.get((seg_key, teks))
        if res is None:
            errors.append(f"Entitas uji tidak ditemukan: {seg_key} -> {teks!r}")
            continue
        if res.get("uri") != exp_uri:
            errors.append(f"{seg_key} '{teks}': URI={res.get('uri')}, seharusnya {exp_uri}")
        if exp_status and res.get("status") != exp_status:
            errors.append(f"{seg_key} '{teks}': status={res.get('status')}, seharusnya {exp_status}")
    return errors


def main() -> int:
    print(f"[1] Memuat SBERT ({SBERT_MODEL_ID}) & indeks A-Box terstruktur...")
    resolver = EntityResolver(model_name=SBERT_MODEL_ID)
    idx = resolver.index
    print(
        f"    Indeks A-Box termuat: {len(idx.plastik_by_kode)} JenisPlastik "
        f"({len(idx.plastik_terms)} istilah/search_terms), {len(idx.kota_cands)} Kota, "
        f"{len(idx.kec_cands)} Kecamatan, {len(idx.bank_cands)} BankSampah, "
        f"{len(idx.produk_cands)} ProdukDaurUlang.\n"
    )

    ner_data = json.loads(NER_IN_PATH.read_text(encoding="utf-8"))
    hasil_artikel: list[dict[str, Any]] = []
    status_counter: Counter = Counter()

    n_art = len(ner_data["artikel"])
    print(f"[2] Menjalankan Entity Resolution pada {n_art} artikel ({n_art * 2} segmen)...\n")
    for art in ner_data["artikel"]:
        aid = art["id_artikel"]
        entri = {k: v for k, v in art.items() if k != "segmen"}
        entri["segmen"] = {}

        print(f"=== {aid} | {art['topik']} ===")
        for col in ("teks_kutipan", "teks_parafrasa"):
            seg = art["segmen"][col]
            resolved = resolver.resolve_segment(seg["text"], seg["entities"])
            entri["segmen"][col] = {
                "text": seg["text"],
                "sentences": seg["sentences"],
                "entities_resolved": resolved,
            }
            print(f"  [{col}] ({len(resolved)} entitas)")
            for r in resolved:
                er = r["er"]
                status_counter[er["status"]] += 1
                print(
                    f"    - {r['text']:<30} [{r['label']:<17}] -> "
                    f"{str(er['uri']):<30} [{er['status']}] (CosSim={er.get('sbert_score', 0):.4f})"
                )
        hasil_artikel.append(entri)
        print()

    # Tampilkan bukti perbandingan skor Cosine Similarity antaristilah
    cetak_perbandingan_cosine_similarity(resolver)

    print("=" * 92)
    print(f"RINGKASAN DISTRIBUSI STATUS ER ({sum(status_counter.values())} Mention Entitas)")
    print("=" * 92)
    for st, n in status_counter.most_common():
        print(f"  {st:<30}: {n}")

    # Pengujian fungsional
    errors = verifikasi_hasil_er(hasil_artikel)
    if errors:
        print(f"\n[X] Pengujian fungsional ER GAGAL ({len(errors)} masalah):")
        for err in errors:
            print("    -", err)
        return 1
    print("\n[3] Pengujian fungsional ER  : OK (seluruh 16 kasus uji pemetaan & guardrail terpenuhi)")

    # Simpan luaran untuk tahap RE & A-Box
    ER_OUT_PATH.write_text(
        json.dumps(
            {
                "metadata": {
                    "sbert_model": SBERT_MODEL_ID,
                    "abox_reference": "data_abox_structured.ttl",
                    "total_artikel": len(hasil_artikel),
                    "total_mentions": sum(status_counter.values()),
                    "distribusi_status": dict(status_counter),
                },
                "artikel": hasil_artikel,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[4] Tersimpan                : {ER_OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
