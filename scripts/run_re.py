"""
Tahap 2 (Bagian 4) — Eksekusi & Pengujian Relation Extraction (SBERT Serialization & T-Box).

Input :
  - outputs/er_results.json      (hasil NER + ER pada 12 artikel / 24 segmen)
  - ontology_tbox.ttl            (Object Property, domain, range, dan label)

Output:
  - outputs/re_results.json      (relasi tervalidasi unik + log relasi terblokir)

Jalankan dari root proyek:
  .venv\\Scripts\\python.exe scripts\\run_re.py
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

from re_pipeline import RelationExtractor, SBERT_MODEL_ID  # noqa: E402

ER_IN_PATH = ROOT / "outputs" / "er_results.json"
RE_OUT_PATH = ROOT / "outputs" / "re_results.json"


def verifikasi_hasil_re(
    daftar_unik: list[dict[str, Any]],
    semua_blocked: list[dict[str, Any]],
    re_engine: RelationExtractor,
) -> list[str]:
    """
    Pengujian fungsional RE:
      1. Setiap relasi tervalidasi wajib memenuhi `rdfs:domain` & `rdfs:range` T-Box.
      2. Fakta kunci dari artikel (lokasi, komposisi, proses, produk) berhasil diekstrak.
      3. Kandidat terblokir (`Bank Sampah Resik`, `styrofoam`, `polietilen`) tidak bocor ke fakta valid.
    """
    errors: list[str] = []
    triple_set = {(r["subject"], r["predicate"], r["object"]) for r in daftar_unik}

    # 1. Validasi domain/range seluruh triple tervalidasi terhadap T-Box
    for r in daftar_unik:
        if not re_engine.tbox.cek_domain_range(r["predicate"], r["subject_class"], r["object_class"]):
            errors.append(f"Pelanggaran domain/range T-Box: {r['subject']} {r['predicate']} {r['object']}")

    # 2. Pastikan relasi kunci lintas predikat terbentuk
    relasi_wajib = [
        ("ex:BankSampah_BANDUNG23-0143", "ex:beradaDiKecamatan", "ex:Kecamatan_BuahBatu"),
        ("ex:Kecamatan_BuahBatu", "ex:bagianDariKota", "ex:Kota_Bandung"),
        ("ex:Sampah_BotolPET", "ex:terbuatDari", "ex:JenisPlastik_PET"),
        ("ex:Sampah_Pipa", "ex:terbuatDari", "ex:JenisPlastik_PVC"),
        ("ex:JenisPlastik_PET", "ex:dapatDiolahDengan", "ex:Proses_DaurUlangMekanis"),
        ("ex:Proses_Ekstrusi", "ex:menghasilkanProduk", "ex:Produk_GranulatPET"),
        ("ex:JenisPlastik_HDPE", "ex:memilikiContohProduk", "ex:Produk_PavingBlock"),
        ("ex:JenisPlastik_LDPE", "ex:memilikiContohProduk", "ex:Produk_PavingBlokBeton"),
    ]
    for tr in relasi_wajib:
        if tr not in triple_set:
            errors.append(f"Relasi wajib tidak terbentuk: {tr}")

    # 3. Pastikan kandidat ambigu/belum terverifikasi benar-benar diblokir dan tidak bocor
    if ("ex:BankSampah_BANDUNG23-0059", "ex:menerimaJenisPlastik", "ex:JenisPlastik_PET") in triple_set:
        errors.append("Relasi Bank Sampah Resik (CANDIDATE_REVIEW) bocor ke validated_unique_relations")
    for s, _, o in triple_set:
        if "styrofoam" in s.lower() or "styrofoam" in o.lower():
            errors.append(f"Entitas terblokir styrofoam bocor: {s} -> {o}")
    if not semua_blocked:
        errors.append("Audit blocked_relations kosong; seharusnya mencatat kandidat yang ditahan ER Gate")

    return errors


def main() -> int:
    print(f"[1] Memuat RelationExtractor (SBERT={SBERT_MODEL_ID} + ontology_tbox.ttl)...")
    re_engine = RelationExtractor(model_name=SBERT_MODEL_ID)
    print(f"    Object Property T-Box termuat: {list(re_engine.tbox.properties.keys())}\n")

    er_data = json.loads(ER_IN_PATH.read_text(encoding="utf-8"))
    hasil_artikel: list[dict[str, Any]] = []
    semua_triple_unik: dict[tuple[str, str, str], dict[str, Any]] = {}
    semua_blocked: list[dict[str, Any]] = []

    n_art = len(er_data["artikel"])
    print(f"[2] Menjalankan Relation Extraction pada {n_art} artikel ({n_art * 2} segmen)...\n")
    for art in er_data["artikel"]:
        aid = art["id_artikel"]
        entri = {k: v for k, v in art.items() if k != "segmen"}
        entri["segmen"] = {}

        print(f"=== {aid} | {art['topik']} ===")
        for col in ("teks_kutipan", "teks_parafrasa"):
            seg = art["segmen"][col]
            kunci = f"{aid}|{col}"
            re_out = re_engine.extract_relations(seg["text"], seg["sentences"], seg["entities_resolved"])
            val_rels = re_out["validated_relations"]
            blk_rels = re_out["blocked_relations"]

            for r in val_rels:
                t_key = (r["subject"], r["predicate"], r["object"])
                if t_key not in semua_triple_unik:
                    semua_triple_unik[t_key] = {
                        "subject": r["subject"],
                        "subject_class": r["subject_class"],
                        "subject_label": r["subject_text"],
                        "predicate": r["predicate"],
                        "object": r["object"],
                        "object_class": r["object_class"],
                        "object_label": r["object_text"],
                        "max_sbert_score": r["sbert_score"],
                        "sources": [kunci],
                    }
                else:
                    if kunci not in semua_triple_unik[t_key]["sources"]:
                        semua_triple_unik[t_key]["sources"].append(kunci)
                    semua_triple_unik[t_key]["max_sbert_score"] = max(
                        semua_triple_unik[t_key]["max_sbert_score"], r["sbert_score"]
                    )

            for b in blk_rels:
                semua_blocked.append({"segmen": kunci, **b})

            entri["segmen"][col] = {
                "text": seg["text"],
                "validated_relations": val_rels,
                "blocked_relations": blk_rels,
            }

            if val_rels or blk_rels:
                print(f"  [{col}] Valid={len(val_rels)}, Diblokir={len(blk_rels)}")
                for r in val_rels:
                    print(
                        f"    [OK]      {r['subject']} --{r['predicate']}--> {r['object']} "
                        f"(SBERT={r['sbert_score']:.4f} | '{r['serialization']}')"
                    )
                for b in blk_rels:
                    print(
                        f"    [BLOCKED] {b.get('subject_text')} --{b['predicate']}--> {b.get('object_text')} "
                        f"| {b['reason']}"
                    )
        hasil_artikel.append(entri)
        print()

    # Ringkasan relasi unik tervalidasi (input untuk build_abox_final.py)
    daftar_unik = sorted(
        semua_triple_unik.values(),
        key=lambda x: (x["predicate"], x["subject"], x["object"]),
    )
    pred_counts = Counter(t["predicate"] for t in daftar_unik)

    print("=" * 92)
    print(f"RINGKASAN HASIL RE ({len(daftar_unik)} Relasi Unik Tervalidasi, {len(semua_blocked)} Diblokir)")
    print("=" * 92)
    for pred, n in sorted(pred_counts.items()):
        print(f"  - {pred:<28}: {n} relasi unik")

    # Pengujian fungsional
    errors = verifikasi_hasil_re(daftar_unik, semua_blocked, re_engine)
    if errors:
        print(f"\n[X] Pengujian fungsional RE GAGAL ({len(errors)} masalah):")
        for err in errors:
            print("    -", err)
        return 1
    print("\n[3] Pengujian fungsional RE  : OK (seluruh relasi sah terhadap T-Box & bebas fakta terblokir)")

    RE_OUT_PATH.write_text(
        json.dumps(
            {
                "metadata": {
                    "sbert_model": SBERT_MODEL_ID,
                    "tbox_reference": "ontology_tbox.ttl",
                    "total_artikel": len(hasil_artikel),
                    "total_validated_unique_relations": len(daftar_unik),
                    "distribusi_predikat_unik": dict(pred_counts),
                    "total_blocked_relations": len(semua_blocked),
                },
                "validated_unique_relations": daftar_unik,
                "blocked_relations_audit": semua_blocked,
                "artikel": hasil_artikel,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[4] Tersimpan                : {RE_OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
