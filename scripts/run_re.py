"""
Tahap 2 (Bagian 4) - Eksekusi & Evaluasi Relation Extraction (RE) berbasis SBERT & Cosine Similarity.

Input :
  - outputs/er_results.json      (hasil NER + ER pada 12 artikel / 24 segmen)
  - ontology_tbox.ttl            (Object Property, domain, range, label)
  - resources/re_gold.json       (gold standard RE in-domain)
  - resources/re_unseen_test.json (uji holdout end-to-end NER -> ER -> RE pada 5 teks baru)

Output:
  - outputs/re_results.json      (relasi tervalidasi + relasi terblokir untuk audit + daftar triple unik)
  - outputs/re_evaluation.json   (Precision, Recall, F1 Baseline Pure SBERT vs Hybrid RE)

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

from er_pipeline import EntityResolver  # noqa: E402
from ner_pipeline import buat_pipeline_ner  # noqa: E402
from re_pipeline import RelationExtractor, SBERT_MODEL_ID  # noqa: E402

ER_IN_PATH = ROOT / "outputs" / "er_results.json"
RE_GOLD_PATH = ROOT / "resources" / "re_gold.json"
RE_UNSEEN_PATH = ROOT / "resources" / "re_unseen_test.json"
RE_OUT_PATH = ROOT / "outputs" / "re_results.json"
RE_EVAL_PATH = ROOT / "outputs" / "re_evaluation.json"


# ---------------------------------------------------------------------------
# 1. Utilitas perhitungan metrik evaluasi relasi (Precision, Recall, F1)
# ---------------------------------------------------------------------------
def _hitung_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    """Hitung Precision, Recall, dan F1-Score dari TP, FP, dan FN."""
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = (2 * p * r / (p + r)) if (p + r) else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(p, 4),
        "recall": round(r, 4),
        "f1": round(f1, 4),
    }


def _evaluasi_relasi(
    pred_map: dict[str, set[tuple[str, str, str]]],
    gold_map: dict[str, set[tuple[str, str, str]]],
) -> dict[str, Any]:
    """Evaluasi exact triple match (subject, predicate, object) per segmen & per predikat."""
    tp = fp = fn = 0
    per_pred: dict[str, Counter] = {}
    daftar_fp: list[dict[str, Any]] = []
    daftar_fn: list[dict[str, Any]] = []

    for kunci, g_set in gold_map.items():
        p_set = pred_map.get(kunci, set())
        inter = g_set & p_set
        sisa_fp = p_set - g_set
        sisa_fn = g_set - p_set

        tp += len(inter)
        fp += len(sisa_fp)
        fn += len(sisa_fn)

        for _, p, _ in inter:
            per_pred.setdefault(p, Counter())["tp"] += 1
        for s, p, o in sorted(sisa_fp):
            per_pred.setdefault(p, Counter())["fp"] += 1
            daftar_fp.append({"segmen": kunci, "triple": [s, p, o]})
        for s, p, o in sorted(sisa_fn):
            per_pred.setdefault(p, Counter())["fn"] += 1
            daftar_fn.append({"segmen": kunci, "triple": [s, p, o]})

    return {
        "overall": _hitung_prf(tp, fp, fn),
        "per_predicate": {
            p: _hitung_prf(c["tp"], c["fp"], c["fn"]) for p, c in sorted(per_pred.items())
        },
        "false_positives": daftar_fp,
        "false_negatives": daftar_fn,
    }


def _cetak_baris(nama: str, m: dict[str, Any]) -> None:
    """Cetak satu baris ringkasan metrik TP/FP/FN/P/R/F1 dengan format sejajar."""
    print(
        f"  {nama:<42} TP={m['tp']:>3}  FP={m['fp']:>3}  FN={m['fn']:>3}  "
        f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}"
    )


# ---------------------------------------------------------------------------
# 2. Alur eksekusi utama (In-Domain + Unseen Holdout End-to-End)
# ---------------------------------------------------------------------------
def main() -> int:
    """Jalankan evaluasi RE in-domain dan uji generalisasi end-to-end (NER -> ER -> RE)."""
    print(f"[1] Memuat RelationExtractor (SBERT={SBERT_MODEL_ID} + ontology_tbox.ttl)...")
    re_engine = RelationExtractor(model_name=SBERT_MODEL_ID)
    print(f"    Object Property T-Box termuat: {list(re_engine.tbox.properties.keys())}\n")

    er_data = json.loads(ER_IN_PATH.read_text(encoding="utf-8"))
    gold_raw = json.loads(RE_GOLD_PATH.read_text(encoding="utf-8"))
    gold_map = {
        k: {tuple(t) for t in v}
        for k, v in gold_raw.items()
        if not k.startswith("_")
    }

    hasil_artikel: list[dict[str, Any]] = []
    pred_base_map: dict[str, set[tuple[str, str, str]]] = {}
    pred_hyb_map: dict[str, set[tuple[str, str, str]]] = {}
    semua_triple_unik: dict[tuple[str, str, str], dict[str, Any]] = {}
    semua_blocked: list[dict[str, Any]] = []

    print("[2] Menjalankan Relation Extraction pada 12 artikel (24 segmen)...\n")
    for art in er_data["artikel"]:
        aid = art["id_artikel"]
        entri = {k: v for k, v in art.items() if k != "segmen"}
        entri["segmen"] = {}

        print(f"=== {aid} | {art['topik']} (Target: {art['target_pengujian']}) ===")
        for col in ("teks_kutipan", "teks_parafrasa"):
            seg = art["segmen"][col]
            kunci = f"{aid}|{col}"
            base_rels = re_engine.extract_baseline_pure_sbert(seg["text"], seg["entities_resolved"])
            hyb_out = re_engine.extract_hybrid_re(seg["text"], seg["sentences"], seg["entities_resolved"])
            val_rels = hyb_out["validated_relations"]
            blk_rels = hyb_out["blocked_relations"]

            pred_base_map[kunci] = {(r["subject"], r["predicate"], r["object"]) for r in base_rels}
            pred_hyb_map[kunci] = {(r["subject"], r["predicate"], r["object"]) for r in val_rels}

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
                "baseline_pure_sbert_relations": base_rels,
                "validated_relations": val_rels,
                "blocked_relations": blk_rels,
            }

            if val_rels or blk_rels:
                print(f"  [{col}] Valid={len(val_rels)}, Blocked={len(blk_rels)}, Baseline={len(base_rels)}")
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

    # Evaluasi In-Domain
    ev_base = _evaluasi_relasi(pred_base_map, gold_map)
    ev_hyb = _evaluasi_relasi(pred_hyb_map, gold_map)

    print("=" * 88)
    print("EVALUASI RE IN-DOMAIN (artikel.csv: 24 Segmen, Total Gold =", sum(len(v) for v in gold_map.values()), "relasi)")
    print("Catatan: F1 Hybrid in-domain BUKAN jaminan generalisasi; cek Unseen Holdout di bawah.")
    print("=" * 88)
    _cetak_baris("1. Baseline Pure SBERT Serialization", ev_base["overall"])
    _cetak_baris("2. Hybrid RE (ER Gate + T-Box + SBERT)", ev_hyb["overall"])
    print("\nMetrik Per-Predikat (Hybrid RE In-Domain):")
    for p, m in ev_hyb["per_predicate"].items():
        _cetak_baris(f"  - {p}", m)
    if ev_hyb["false_positives"]:
        print("  FP Hybrid:", ev_hyb["false_positives"])
    if ev_hyb["false_negatives"]:
        print("  FN Hybrid:", ev_hyb["false_negatives"])

    # Uji Generalisasi End-to-End (NER -> ER -> RE) pada Unseen Holdout
    print("\n" + "=" * 88)
    print("UJI GENERALISASI END-TO-END (NER -> ER -> RE): UNSEEN HOLDOUT (5 Teks Baru)")
    print("=" * 88)
    nlp_ner = buat_pipeline_ner(pakai_bert=True)
    er_resolver = EntityResolver(model_name=SBERT_MODEL_ID)
    unseen_raw = json.loads(RE_UNSEEN_PATH.read_text(encoding="utf-8"))

    u_gold_map: dict[str, set[tuple[str, str, str]]] = {}
    u_base_map: dict[str, set[tuple[str, str, str]]] = {}
    u_hyb_map: dict[str, set[tuple[str, str, str]]] = {}
    u_detail: list[dict[str, Any]] = []

    for item in unseen_raw["kasus_unseen"]:
        uid = item["id"]
        teks = item["text"]
        u_gold_map[uid] = {tuple(t) for t in item["gold_relations"]}

        doc = nlp_ner(teks)
        sents = [s.text.strip() for s in doc.sents]
        er_resolver.reset_discovery()
        ents_res = er_resolver.resolve_segment_hybrid(teks, doc._.domain_ents_meta)

        b_rels = re_engine.extract_baseline_pure_sbert(teks, ents_res)
        h_out = re_engine.extract_hybrid_re(teks, sents, ents_res)

        u_base_map[uid] = {(r["subject"], r["predicate"], r["object"]) for r in b_rels}
        u_hyb_map[uid] = {(r["subject"], r["predicate"], r["object"]) for r in h_out["validated_relations"]}

        print(f"--- {uid}: {item['deskripsi']} ---")
        print(f"  Teks  : {teks}")
        for r in h_out["validated_relations"]:
            print(f"  [OK]      {r['subject']} --{r['predicate']}--> {r['object']} (SBERT={r['sbert_score']:.4f})")
        for b in h_out["blocked_relations"]:
            print(f"  [BLOCKED] {b.get('subject_text')} --{b['predicate']}--> {b.get('object_text')} | {b['reason']}")

        u_detail.append(
            {
                "id": uid,
                "deskripsi": item["deskripsi"],
                "text": teks,
                "gold_relations": item["gold_relations"],
                "validated_relations": h_out["validated_relations"],
                "blocked_relations": h_out["blocked_relations"],
            }
        )

    ev_u_base = _evaluasi_relasi(u_base_map, u_gold_map)
    ev_u_hyb = _evaluasi_relasi(u_hyb_map, u_gold_map)

    print("\nRingkasan Metrik Unseen Holdout End-to-End (Total Gold =", sum(len(v) for v in u_gold_map.values()), "relasi):")
    _cetak_baris("1. Baseline Pure SBERT Serialization", ev_u_base["overall"])
    _cetak_baris("2. Hybrid RE (ER Gate + T-Box + SBERT)", ev_u_hyb["overall"])
    if ev_u_hyb["false_positives"]:
        print("  FP Unseen Hybrid:", ev_u_hyb["false_positives"])
    if ev_u_hyb["false_negatives"]:
        print("  FN Unseen Hybrid:", ev_u_hyb["false_negatives"])

    # Ringkasan triple unik tervalidasi (siap untuk tahap berikutnya: pembentukan data_abox_text.ttl)
    daftar_unik = sorted(
        semua_triple_unik.values(),
        key=lambda x: (x["predicate"], x["subject"], x["object"]),
    )
    pred_counts = Counter(t["predicate"] for t in daftar_unik)
    print(f"\n[3] Total relasi unik tervalidasi dari artikel.csv: {len(daftar_unik)} ({dict(pred_counts)})")
    print(f"    Total kandidat diblokir (ambigu/unverified)   : {len(semua_blocked)}")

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

    RE_EVAL_PATH.write_text(
        json.dumps(
            {
                "catatan_metodologis": (
                    "Evaluasi in-domain mengukur presisi/recall RE pada 12 artikel rujukan "
                    "(artikel.csv) dan bukan jaminan generalisasi; uji generalisasi end-to-end "
                    "(NER -> ER -> RE) diukur terpisah pada 5 teks unseen_holdout."
                ),
                "in_domain": {
                    "total_gold_relations": sum(len(v) for v in gold_map.values()),
                    "baseline_pure_sbert": ev_base,
                    "hybrid_re": ev_hyb,
                },
                "unseen_holdout_end_to_end": {
                    "total_gold_relations": sum(len(v) for v in u_gold_map.values()),
                    "baseline_pure_sbert": ev_u_base,
                    "hybrid_re": ev_u_hyb,
                    "detail": u_detail,
                },
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"[4] Tersimpan: {RE_OUT_PATH.relative_to(ROOT)} & {RE_EVAL_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
