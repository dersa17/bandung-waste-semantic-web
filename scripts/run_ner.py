"""
Tahap 2 (Bagian 2) - Eksekusi & Evaluasi Komparatif Pipeline NER.

Evaluasi mencakup:
  A. In-Domain (`datasets/artikel.csv`, 12 artikel / 24 segmen vs `resources/ner_gold.json`)
  B. Unseen Holdout (`resources/ner_unseen_test.json`, 6 teks baru yang TIDAK dipakai
     dalam penyusunan kamus maupun aturan NER)

Pada kedua set uji, dibandingkan 3 mode:
  1. Baseline IndoBERT (tanpa Domain NER)
  2. Rule-based NER (tanpa IndoBERT: hanya Gazetteer A-Box + Lexicon + Matcher)
  3. Hybrid NER (spaCy + IndoBERT Transformer + Domain NER)

Output:
  - outputs/ner_results.json      (hasil Hybrid NER pada artikel.csv, siap untuk ER & RE)
  - outputs/ner_evaluation.json   (ringkasan metrik 3 mode pada In-Domain & Unseen Holdout)

Jalankan dari root proyek:
  .venv\\Scripts\\python.exe scripts\\run_ner.py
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

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from ner_pipeline import DOMAIN_LABELS, MODEL_BERT_ID, buat_pipeline_ner  # noqa: E402

ARTIKEL_CSV = ROOT / "datasets" / "artikel.csv"
GOLD_PATH = ROOT / "resources" / "ner_gold.json"
UNSEEN_PATH = ROOT / "resources" / "ner_unseen_test.json"
OUT_DIR = ROOT / "outputs"
NER_OUT_PATH = OUT_DIR / "ner_results.json"
EVAL_OUT_PATH = OUT_DIR / "ner_evaluation.json"


# ---------------------------------------------------------------------------
# 1. Utilitas perhitungan metrik evaluasi (Precision, Recall, F1-Score)
# ---------------------------------------------------------------------------
def _hitung_prf(tp: int, fp: int, fn: int) -> dict[str, Any]:
    """Hitung Precision, Recall, dan F1-Score dari jumlah TP, FP, dan FN."""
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


def _evaluasi_multiset(
    pred_map: dict[str, list[tuple[str, str]]],
    gold_map: dict[str, list[tuple[str, str]]],
    abaikan_label: bool = False,
) -> dict[str, Any]:
    """
    Hitung Precision/Recall/F1 berbasis exact multiset (teks, label) atau span-only.
    Multiset (Counter) digunakan agar kemunculan berulang entitas dalam satu segmen tetap dihitung akurat.
    """
    tp_total = fp_total = fn_total = 0
    per_label: dict[str, Counter] = {lbl: Counter() for lbl in DOMAIN_LABELS}
    daftar_fp: list[dict[str, str]] = []
    daftar_fn: list[dict[str, str]] = []

    for kunci, gold_list in gold_map.items():
        if kunci.startswith("_"):
            continue
        preds = pred_map.get(kunci, [])
        if abaikan_label:
            c_gold = Counter(t for t, _ in gold_list)
            c_pred = Counter(t for t, _ in preds)
        else:
            c_gold = Counter((t, l) for t, l in gold_list)
            c_pred = Counter((t, l) for t, l in preds)

        # Irisan = True Positive, kelebihan prediksi = False Positive, sisa gold = False Negative
        irisan = c_gold & c_pred
        sisa_fp = c_pred - c_gold
        sisa_fn = c_gold - c_pred

        tp_total += sum(irisan.values())
        fp_total += sum(sisa_fp.values())
        fn_total += sum(sisa_fn.values())

        if not abaikan_label:
            for (teks, lbl), n in irisan.items():
                per_label.setdefault(lbl, Counter())["tp"] += n
            for (teks, lbl), n in sisa_fp.items():
                per_label.setdefault(lbl, Counter())["fp"] += n
                for _ in range(n):
                    daftar_fp.append({"segmen": kunci, "text": teks, "label": lbl})
            for (teks, lbl), n in sisa_fn.items():
                per_label.setdefault(lbl, Counter())["fn"] += n
                for _ in range(n):
                    daftar_fn.append({"segmen": kunci, "text": teks, "label": lbl})

    hasil: dict[str, Any] = {"overall": _hitung_prf(tp_total, fp_total, fn_total)}
    if not abaikan_label:
        hasil["per_label"] = {
            lbl: _hitung_prf(c["tp"], c["fp"], c["fn"])
            for lbl, c in per_label.items()
            if (c["tp"] + c["fp"] + c["fn"]) > 0
        }
        hasil["false_positives"] = daftar_fp
        hasil["false_negatives"] = daftar_fn
    return hasil


def _peta_bert_sederhana(ent: dict[str, Any]) -> str:
    """Pemetaan minimal label generik IndoBERT (tanpa kamus domain) untuk pembanding."""
    lbl = ent["label"]
    t_low = ent["text"].lower()
    if lbl in ("GPE", "LOC"):
        if t_low.startswith("kecamatan "):
            return "KECAMATAN"
        if t_low.startswith("kota "):
            return "KOTA"
        return lbl
    if lbl == "ORG":
        if "bank sampah" in t_low:
            return "BANK_SAMPAH"
        return "ORGANISASI"
    if lbl == "PRD":
        return "JENIS_PLASTIK"
    return lbl


def _cetak_baris(nama: str, m: dict[str, Any]) -> None:
    """Cetak satu baris tabel metrik (TP, FP, FN, Precision, Recall, F1) dengan format sejajar."""
    print(
        f"  {nama:<42} TP={m['tp']:>3}  FP={m['fp']:>3}  FN={m['fn']:>3}  "
        f"P={m['precision']:.4f}  R={m['recall']:.4f}  F1={m['f1']:.4f}"
    )


# ---------------------------------------------------------------------------
# 2. Pengujian generalisasi pada set Unseen Holdout
# ---------------------------------------------------------------------------
def _evaluasi_unseen(nlp_hybrid, nlp_rule) -> dict[str, Any]:
    """Jalankan studi ablasi (IndoBERT vs Rule-based vs Hybrid) pada 6 teks baru di luar kamus."""
    data = json.loads(UNSEEN_PATH.read_text(encoding="utf-8"))
    daftar = data["artikel_unseen"]

    gold_map: dict[str, list[tuple[str, str]]] = {}
    pred_bert_span: dict[str, list[tuple[str, str]]] = {}
    pred_bert_mapped: dict[str, list[tuple[str, str]]] = {}
    pred_rule: dict[str, list[tuple[str, str]]] = {}
    pred_hybrid: dict[str, list[tuple[str, str]]] = {}
    detail_per_teks: list[dict[str, Any]] = []

    print("=" * 80)
    print("UJI GENERALISASI: UNSEEN HOLDOUT (6 Artikel Baru di Luar Kamus & Aturan)")
    print("=" * 80)

    for item in daftar:
        uid = item["id"]
        teks = item["text"]
        gold_list = [(e[0], e[1]) for e in item["gold"]]
        for teks_e, _ in gold_list:
            if teks_e not in teks:
                raise ValueError(f"Unseen gold tidak ditemukan di teks {uid}: {teks_e}")
        gold_map[uid] = gold_list

        doc_hyb = nlp_hybrid(teks)
        doc_rul = nlp_rule(teks)

        bert_raw = doc_hyb._.bert_raw_ents
        pred_bert_span[uid] = [(b["text"], b["label"]) for b in bert_raw]
        pred_bert_mapped[uid] = [(b["text"], _peta_bert_sederhana(b)) for b in bert_raw]
        pred_rule[uid] = [(m["text"], m["label"]) for m in doc_rul._.domain_ents_meta]
        pred_hybrid[uid] = [(m["text"], m["label"]) for m in doc_hyb._.domain_ents_meta]

        print(f"--- {uid}: {item['deskripsi']} ---")
        print(f"  Teks      : {teks}")
        print(f"  Gold ({len(gold_list):>2}) : {gold_list}")
        print(f"  Rule ({len(pred_rule[uid]):>2}) : {pred_rule[uid]}")
        print(f"  Hyb  ({len(pred_hybrid[uid]):>2}) : {[(m['text'], m['label'], '+'.join(m['sources'])) for m in doc_hyb._.domain_ents_meta]}")

        detail_per_teks.append(
            {
                "id": uid,
                "deskripsi": item["deskripsi"],
                "text": teks,
                "gold": gold_list,
                "bert_baseline": bert_raw,
                "rule_only": doc_rul._.domain_ents_meta,
                "hybrid": doc_hyb._.domain_ents_meta,
            }
        )

    ev_bert_span = _evaluasi_multiset(pred_bert_span, gold_map, abaikan_label=True)
    ev_bert_map = _evaluasi_multiset(pred_bert_mapped, gold_map, abaikan_label=False)
    ev_rule = _evaluasi_multiset(pred_rule, gold_map, abaikan_label=False)
    ev_hyb = _evaluasi_multiset(pred_hybrid, gold_map, abaikan_label=False)

    print("\nRingkasan Metrik Unseen Holdout (Total Gold =", sum(len(v) for v in gold_map.values()), "entitas):")
    _cetak_baris("1. IndoBERT Baseline (span-only)", ev_bert_span["overall"])
    _cetak_baris("2. IndoBERT Baseline (mapped label)", ev_bert_map["overall"])
    _cetak_baris("3. Rule-based NER (tanpa IndoBERT)", ev_rule["overall"])
    _cetak_baris("4. Hybrid NER (IndoBERT + Domain NER)", ev_hyb["overall"])

    if ev_rule["false_negatives"]:
        print(f"\n  FN Rule-based ({len(ev_rule['false_negatives'])}): {[(x['segmen'], x['text'], x['label']) for x in ev_rule['false_negatives']]}")
    if ev_hyb["false_negatives"]:
        print(f"  FN Hybrid     ({len(ev_hyb['false_negatives'])}): {[(x['segmen'], x['text'], x['label']) for x in ev_hyb['false_negatives']]}")
    if ev_hyb["false_positives"]:
        print(f"  FP Hybrid     ({len(ev_hyb['false_positives'])}): {[(x['segmen'], x['text'], x['label']) for x in ev_hyb['false_positives']]}")

    return {
        "total_teks": len(daftar),
        "total_gold_entities": sum(len(v) for v in gold_map.values()),
        "indobert_baseline_span_only": ev_bert_span,
        "indobert_baseline_mapped_label": ev_bert_map,
        "rule_based_without_bert": ev_rule,
        "hybrid_ner_exact": ev_hyb,
        "detail": detail_per_teks,
    }


def main() -> int:
    print(f"[1] Memuat dua pipeline untuk studi ablasi:")
    print(f"    - Hybrid NER     : spaCy + {MODEL_BERT_ID} + Domain NER")
    print(f"    - Rule-based NER : spaCy + Domain NER (tanpa IndoBERT)")
    nlp_hybrid = buat_pipeline_ner(pakai_bert=True)
    nlp_rule = buat_pipeline_ner(pakai_bert=False)
    print(f"    Komponen Hybrid    : {nlp_hybrid.pipe_names}")
    print(f"    Komponen Rule-based: {nlp_rule.pipe_names}\n")

    df = pd.read_csv(ARTIKEL_CSV, dtype=str, keep_default_na=False, encoding="utf-8")
    gold_raw = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
    gold_map: dict[str, list[tuple[str, str]]] = {
        k: [(e[0], e[1]) for e in v]
        for k, v in gold_raw.items()
        if not k.startswith("_")
    }

    # Cek integritas gold terhadap artikel.csv
    missing_gold = []
    for _, row in df.iterrows():
        for col in ("teks_kutipan", "teks_parafrasa"):
            k = f"{row['id_artikel']}|{col}"
            for teks_e, lbl_e in gold_map.get(k, []):
                if teks_e not in row[col]:
                    missing_gold.append((k, teks_e, lbl_e))
    if missing_gold:
        print(f"[X] Gold standard tidak sinkron dengan artikel.csv: {missing_gold}")
        return 1

    print(f"[2] Memproses {len(df)} artikel In-Domain (24 segmen)...\n")

    hasil_artikel: list[dict[str, Any]] = []
    pred_hybrid: dict[str, list[tuple[str, str]]] = {}
    pred_rule: dict[str, list[tuple[str, str]]] = {}
    pred_bert_mapped: dict[str, list[tuple[str, str]]] = {}
    pred_bert_span: dict[str, list[tuple[str, str]]] = {}

    distribusi_label: Counter = Counter()
    distribusi_sumber: Counter = Counter()

    for _, row in df.iterrows():
        aid = row["id_artikel"]
        entri_artikel: dict[str, Any] = {
            "id_artikel": aid,
            "judul": row["judul"],
            "sumber": row["sumber"],
            "tanggal_publikasi": row["tanggal_publikasi"],
            "url": row["url"],
            "topik": row["topik"],
            "target_pengujian": row["target_pengujian"],
            "catatan_validasi": row["catatan_validasi"],
            "segmen": {},
        }

        for col in ("teks_kutipan", "teks_parafrasa"):
            teks = row[col]
            kunci = f"{aid}|{col}"
            doc_hyb = nlp_hybrid(teks)
            doc_rul = nlp_rule(teks)

            bert_raw = doc_hyb._.bert_raw_ents
            domain_meta = doc_hyb._.domain_ents_meta
            primary_ents = [
                {"text": e.text, "label": e.label_, "start_char": e.start_char, "end_char": e.end_char}
                for e in doc_hyb.ents
            ]

            pred_hybrid[kunci] = [(m["text"], m["label"]) for m in domain_meta]
            pred_rule[kunci] = [(m["text"], m["label"]) for m in doc_rul._.domain_ents_meta]
            pred_bert_mapped[kunci] = [(b["text"], _peta_bert_sederhana(b)) for b in bert_raw]
            pred_bert_span[kunci] = [(b["text"], b["label"]) for b in bert_raw]

            for m in domain_meta:
                distribusi_label[m["label"]] += 1
                distribusi_sumber["+".join(m["sources"])] += 1

            entri_artikel["segmen"][col] = {
                "text": teks,
                "sentences": [s.text.strip() for s in doc_hyb.sents],
                "token_count": len(doc_hyb),
                "bert_baseline_ents": bert_raw,
                "entities_primary": primary_ents,
                "entities_all": domain_meta,
            }

        hasil_artikel.append(entri_artikel)

    # Evaluasi In-Domain
    eval_bert_span = _evaluasi_multiset(pred_bert_span, gold_map, abaikan_label=True)
    eval_bert_mapped = _evaluasi_multiset(pred_bert_mapped, gold_map, abaikan_label=False)
    eval_rule = _evaluasi_multiset(pred_rule, gold_map, abaikan_label=False)
    eval_hybrid = _evaluasi_multiset(pred_hybrid, gold_map, abaikan_label=False)

    print("=" * 80)
    print("RINGKASAN EVALUASI IN-DOMAIN (artikel.csv: 24 Segmen / 102 Entitas Gold)")
    print("Catatan: F1 Hybrid = 1.0000 adalah performa in-domain, BUKAN jaminan generalisasi.")
    print("=" * 80)
    _cetak_baris("1. IndoBERT Baseline (span-only)", eval_bert_span["overall"])
    _cetak_baris("2. IndoBERT Baseline (mapped label)", eval_bert_mapped["overall"])
    _cetak_baris("3. Rule-based NER (tanpa IndoBERT)", eval_rule["overall"])
    _cetak_baris("4. Hybrid NER (IndoBERT + Domain NER)", eval_hybrid["overall"])

    if eval_rule["false_negatives"]:
        print(f"\n  FN Rule-based In-Domain: {eval_rule['false_negatives']}")
    if eval_rule["false_positives"]:
        print(f"  FP Rule-based In-Domain: {eval_rule['false_positives']}")
    print()

    # Evaluasi Unseen Holdout
    eval_unseen = _evaluasi_unseen(nlp_hybrid, nlp_rule)

    # Simpan luaran
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    NER_OUT_PATH.write_text(
        json.dumps(
            {
                "metadata": {
                    "model_bert": MODEL_BERT_ID,
                    "spacy_pipeline": nlp_hybrid.pipe_names,
                    "domain_labels": list(DOMAIN_LABELS),
                    "total_artikel": len(hasil_artikel),
                    "total_segmen": len(hasil_artikel) * 2,
                },
                "artikel": hasil_artikel,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    EVAL_OUT_PATH.write_text(
        json.dumps(
            {
                "catatan_metodologis": (
                    "Evaluasi in-domain mengukur akurasi ekstraksi pada 12 artikel rujukan "
                    "(artikel.csv) yang turut menginformasikan desain skema dan kamus domain, "
                    "sehingga F1=1.0000 bukan ukuran generalisasi. Generalisasi diukur terpisah "
                    "pada set unseen_holdout yang tidak digunakan dalam penyusunan kamus/aturan."
                ),
                "in_domain": {
                    "total_gold_entities": sum(len(v) for v in gold_map.values()),
                    "distribusi_label_hybrid": dict(distribusi_label),
                    "distribusi_sumber_hybrid": dict(distribusi_sumber),
                    "indobert_baseline_span_only": eval_bert_span,
                    "indobert_baseline_mapped_label": eval_bert_mapped,
                    "rule_based_without_bert": eval_rule,
                    "hybrid_ner_exact": eval_hybrid,
                },
                "unseen_holdout": eval_unseen,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )

    print(f"\n[3] Tersimpan: {NER_OUT_PATH.relative_to(ROOT)} & {EVAL_OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
