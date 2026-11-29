"""
Tahap 2 (Bagian 3) - Eksekusi & Evaluasi Entity Resolution (ER) berbasis SBERT & Cosine Similarity.

Input :
  - outputs/ner_results.json     (entitas hasil NER pada 12 artikel / 24 segmen)
  - data_abox_structured.ttl     (individu & ex:search_terms A-Box terstruktur)
  - resources/er_gold.json       (gold standard pemetaan URI & status ER untuk evaluasi)

Output:
  - outputs/er_results.json      (hasil ER per segmen, siap masuk tahap RE)
  - outputs/er_evaluation.json   (perbandingan kuantitatif Baseline Pure SBERT vs Hybrid ER)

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

from er_pipeline import EntityResolver, SBERT_MODEL_ID  # noqa: E402

NER_IN_PATH = ROOT / "outputs" / "ner_results.json"
ER_GOLD_PATH = ROOT / "resources" / "er_gold.json"
ER_UNSEEN_PATH = ROOT / "resources" / "er_unseen_test.json"
ER_OUT_PATH = ROOT / "outputs" / "er_results.json"
ER_EVAL_PATH = ROOT / "outputs" / "er_evaluation.json"


def _evaluasi_er(
    hasil_artikel: list[dict[str, Any]], gold_map: dict[str, list[dict[str, Any]]]
) -> dict[str, Any]:
    """
    Bandingkan akurasi Baseline Pure SBERT vs Hybrid ER terhadap er_gold.json.
    Kriteria benar:
      - Untuk entitas dengan expected_uri (link ke A-Box / kategori / kandidat review):
        URI cocok DAN untuk kasus ambigu/non-link (expected_uri=None) sistem TIDAK salah link!
      - Untuk entitas baru (expected_type='NEW_ENTITY'):
        tidak salah dipetakan ke URI A-Box lama, dan jika expected_uri diisi, konsisten setelah dedup.
    """
    stats = {
        "baseline_pure_sbert": {"correct": 0, "total": 0, "by_label": {}, "errors": []},
        "hybrid_er": {"correct": 0, "total": 0, "by_label": {}, "errors": []},
    }

    for art in hasil_artikel:
        aid = art["id_artikel"]
        for col, seg in art["segmen"].items():
            kunci = f"{aid}|{col}"
            gold_ents = gold_map[kunci]
            pred_ents = seg["entities_resolved"]
            assert len(gold_ents) == len(pred_ents), f"Jumlah entitas tidak sama di {kunci}"

            for g_item, p_item in zip(gold_ents, pred_ents):
                lbl = p_item["label"]
                exp_uri = g_item["expected_uri"]
                exp_mode = g_item["expected_mode"]  # LINK | CATEGORY_MEMBER | CANDIDATE_REVIEW | NO_LINK | NEW_ENTITY

                for mode_name in ("baseline_pure_sbert", "hybrid_er"):
                    pr = p_item[mode_name]
                    pred_uri = pr.get("uri")
                    pred_status = pr.get("status", "")

                    if exp_mode == "LINK":
                        ok = pred_uri == exp_uri and pred_status not in ("CANDIDATE_REVIEW", "UNRESOLVED", "UNRESOLVED_AMBIGUOUS")
                    elif exp_mode == "CATEGORY_MEMBER":
                        ok = pred_uri == exp_uri and pred_status == "RESOLVED_CATEGORY_MEMBER"
                    elif exp_mode == "CANDIDATE_REVIEW":
                        lex_uris = {c["uri"] for c in pr.get("lexical_matches_in_city", [])}
                        ok = pred_status == "CANDIDATE_REVIEW" and (pred_uri == exp_uri or exp_uri in lex_uris)
                    elif exp_mode == "NO_LINK":
                        ok = pred_uri is None
                    elif exp_mode == "NEW_ENTITY":
                        if exp_uri:
                            ok = pred_uri == exp_uri
                        else:
                            ok = pred_status.startswith("NEW_ENTITY")
                    else:
                        ok = False

                    st = stats[mode_name]
                    st["total"] += 1
                    lbl_bucket = st["by_label"].setdefault(lbl, {"correct": 0, "total": 0})
                    lbl_bucket["total"] += 1
                    if ok:
                        st["correct"] += 1
                        lbl_bucket["correct"] += 1
                    else:
                        st["errors"].append(
                            {
                                "segmen": kunci,
                                "text": p_item["text"],
                                "label": lbl,
                                "expected_mode": exp_mode,
                                "expected_uri": exp_uri,
                                "pred_status": pred_status,
                                "pred_uri": pred_uri,
                                "score": pr.get("sbert_score", pr.get("score")),
                            }
                        )

    for mode_name in ("baseline_pure_sbert", "hybrid_er"):
        st = stats[mode_name]
        st["accuracy"] = round(st["correct"] / st["total"], 4) if st["total"] else 0.0
        for lbl, b in st["by_label"].items():
            b["accuracy"] = round(b["correct"] / b["total"], 4) if b["total"] else 0.0

    return stats


def main() -> int:
    """Jalankan Baseline Pure SBERT vs Hybrid ER pada artikel.csv dan set unseen holdout."""
    # Langkah 1: Muat model SBERT dan bangun indeks embedding A-Box terstruktur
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

    print("[2] Menjalankan Entity Resolution pada 12 artikel (24 segmen)...\n")
    for art in ner_data["artikel"]:
        aid = art["id_artikel"]
        entri = {k: v for k, v in art.items() if k != "segmen"}
        entri["segmen"] = {}

        print(f"=== {aid} | {art['topik']} ===")
        for col in ("teks_kutipan", "teks_parafrasa"):
            seg = art["segmen"][col]
            resolved = resolver.resolve_segment_hybrid(seg["text"], seg["entities_all"])
            entri["segmen"][col] = {
                "text": seg["text"],
                "sentences": seg["sentences"],
                "entities_resolved": resolved,
            }
            print(f"  [{col}] ({len(resolved)} entitas)")
            for r in resolved:
                h = r["hybrid_er"]
                b = r["baseline_pure_sbert"]
                status_counter[h["status"]] += 1
                print(
                    f"    - {r['text']:<32} [{r['label']:<17}] | "
                    f"Base={str(b['uri']):<28} ({b['score']:.4f}) | "
                    f"Hyb={str(h['uri']):<30} [{h['status']}] (sc={h.get('sbert_score', 0):.4f})"
                )
        hasil_artikel.append(entri)
        print()

    print("=" * 88)
    print("RINGKASAN DISTRIBUSI STATUS HYBRID ER (102 Mention Entitas)")
    print("=" * 88)
    for st, n in status_counter.most_common():
        print(f"  {st:<30}: {n}")

    # Simpan er_results.json
    ER_OUT_PATH.write_text(
        json.dumps(
            {
                "metadata": {
                    "sbert_model": SBERT_MODEL_ID,
                    "abox_reference": "data_abox_structured.ttl",
                    "total_artikel": len(hasil_artikel),
                    "total_mentions": sum(status_counter.values()),
                    "distribusi_status_hybrid": dict(status_counter),
                },
                "artikel": hasil_artikel,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    if ER_GOLD_PATH.exists():
        gold_raw = json.loads(ER_GOLD_PATH.read_text(encoding="utf-8"))
        gold_map = {k: v for k, v in gold_raw.items() if not k.startswith("_")}
        ev = _evaluasi_er(hasil_artikel, gold_map)

        print("\n" + "=" * 88)
        print("EVALUASI KOMPARATIF ER: BASELINE PURE SBERT vs HYBRID ER (102 Mention)")
        print("=" * 88)
        for mode in ("baseline_pure_sbert", "hybrid_er"):
            m = ev[mode]
            print(f"  {mode:<24}: {m['correct']:>3}/{m['total']} (Accuracy = {m['accuracy']:.4f}, Errors = {len(m['errors'])})")
            for lbl, b in m["by_label"].items():
                print(f"    - {lbl:<20}: {b['correct']:>2}/{b['total']} ({b['accuracy']:.4f})")
            if m["errors"] and mode == "hybrid_er":
                print("    Detail error Hybrid ER:")
                for err in m["errors"]:
                    print("     ", err)

        ER_EVAL_PATH.write_text(json.dumps(ev, ensure_ascii=False, indent=2), encoding="utf-8")

    # Uji Generalisasi ER (Unseen Holdout)
    ev_unseen = None
    if ER_UNSEEN_PATH.exists():
        resolver.reset_discovery()
        unseen_raw = json.loads(ER_UNSEEN_PATH.read_text(encoding="utf-8"))
        unseen_artikel = []
        unseen_gold = {}
        print("\n" + "=" * 88)
        print("UJI GENERALISASI ER: UNSEEN HOLDOUT (4 Teks / 14 Mention Baru di Luar artikel.csv)")
        print("=" * 88)
        for item in unseen_raw["kasus_unseen"]:
            uid = item["id"]
            resolved = resolver.resolve_segment_hybrid(item["text"], item["entities"])
            unseen_artikel.append({"id_artikel": uid, "segmen": {"unseen": {"entities_resolved": resolved}}})
            unseen_gold[f"{uid}|unseen"] = [
                {"text": e["text"], "expected_mode": e["expected_mode"], "expected_uri": e["expected_uri"]}
                for e in item["entities"]
            ]
            print(f"  [{uid}] {item['text']}")
            for r in resolved:
                h = r["hybrid_er"]
                b = r["baseline_pure_sbert"]
                print(
                    f"    - {r['text']:<28} [{r['label']:<13}] | "
                    f"Base={str(b['uri']):<28} ({b['score']:.4f}) | "
                    f"Hyb={str(h['uri']):<28} [{h['status']}] (sc={h.get('sbert_score', 0):.4f})"
                )
        ev_unseen = _evaluasi_er(unseen_artikel, unseen_gold)
        print("\n  Ringkasan Akurasi Unseen Holdout ER:")
        for mode in ("baseline_pure_sbert", "hybrid_er"):
            m = ev_unseen[mode]
            print(f"    {mode:<24}: {m['correct']:>2}/{m['total']} (Accuracy = {m['accuracy']:.4f}, Errors = {len(m['errors'])})")
            if m["errors"] and mode == "hybrid_er":
                for err in m["errors"]:
                    print("      FN/Err Hybrid:", err)

    if ER_GOLD_PATH.exists():
        gabung_eval = {
            "catatan_metodologis": (
                "Akurasi in-domain diukur pada 102 mention dari 12 artikel rujukan (artikel.csv) "
                "dan bukan jaminan generalisasi; uji generalisasi diukur terpisah pada unseen_holdout."
            ),
            "in_domain": ev,
            "unseen_holdout": ev_unseen,
        }
        ER_EVAL_PATH.write_text(json.dumps(gabung_eval, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n[3] Tersimpan: {ER_OUT_PATH.relative_to(ROOT)} & {ER_EVAL_PATH.relative_to(ROOT)}")
    else:
        print(f"\n[3] Tersimpan: {ER_OUT_PATH.relative_to(ROOT)} (er_gold.json belum ada, evaluasi dilewati)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
