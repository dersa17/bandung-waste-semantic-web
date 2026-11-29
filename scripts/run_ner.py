"""
Tahap 2 (Bagian 2) — Eksekusi & Pengujian Fungsional Pipeline NER (`datasets/artikel.csv`).

Input :
  - datasets/artikel.csv           (12 artikel / 24 segmen teks kutipan & parafrasa)
  - data_abox_structured.ttl       (sumber gazetteer dinamis via RDFLib)
  - resources/domain_lexicon.json  (kamus domain standar)

Output:
  - outputs/ner_results.json       (hasil tokenisasi, segmentasi kalimat, & entitas NER)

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
OUT_DIR = ROOT / "outputs"
NER_OUT_PATH = OUT_DIR / "ner_results.json"


def verifikasi_hasil_ner(hasil_artikel: list[dict[str, Any]]) -> list[str]:
    """
    Pengujian fungsional untuk memastikan kasus kunci NER pada `artikel.csv`
    terdeteksi dengan benar (bukan benchmarking metrik).
    """
    indeks: dict[str, set[tuple[str, str]]] = {}
    for art in hasil_artikel:
        aid = art["id_artikel"]
        for col, seg in art["segmen"].items():
            indeks[f"{aid}|{col}"] = {(e["text"], e["label"]) for e in seg["entities"]}

    kasus_wajib = [
        ("ART001|teks_parafrasa", "PETE", "JENIS_PLASTIK"),
        ("ART001|teks_parafrasa", "V", "JENIS_PLASTIK"),
        ("ART001|teks_parafrasa", "Kode resin 5", "KODE_RESIN"),
        ("ART003|teks_parafrasa", "Bank Sampah Pinter", "BANK_SAMPAH"),
        ("ART003|teks_parafrasa", "Kecamatan Buahbatu", "KECAMATAN"),
        ("ART003|teks_parafrasa", "Kota Bandung", "KOTA"),
        ("ART004|teks_parafrasa", "botol PET", "BENDA_PLASTIK"),  # entitas bersarang
        ("ART004|teks_parafrasa", "PET", "JENIS_PLASTIK"),        # entitas di dalam "botol PET"
        ("ART005|teks_kutipan", "daur ulang dengan mekanis", "PROSES_DAUR_ULANG"),
        ("ART008|teks_kutipan", "High Density Polythylene", "JENIS_PLASTIK"),  # deteksi typo via IndoBERT
        ("ART012|teks_parafrasa", "BPOM", "ORGANISASI"),
    ]

    errors: list[str] = []
    for seg_key, teks, label in kasus_wajib:
        if (teks, label) not in indeks.get(seg_key, set()):
            errors.append(f"Entitas wajib tidak ditemukan di {seg_key}: ({teks!r}, {label})")
    return errors


def main() -> int:
    print(f"[1] Memuat pipeline NER (spaCy + {MODEL_BERT_ID} + Domain NER)...")
    nlp = buat_pipeline_ner()
    print(f"    Komponen aktif: {nlp.pipe_names}\n")

    df = pd.read_csv(ARTIKEL_CSV, dtype=str, keep_default_na=False, encoding="utf-8")
    print(f"[2] Menjalankan NER pada {len(df)} artikel ({len(df) * 2} segmen teks)...\n")

    hasil_artikel: list[dict[str, Any]] = []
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

        print(f"=== {aid} | {row['topik']} ===")
        for col in ("teks_kutipan", "teks_parafrasa"):
            teks = row[col]
            doc = nlp(teks)
            sentences = [s.text.strip() for s in doc.sents]
            entities = doc._.domain_ents_meta

            for m in entities:
                distribusi_label[m["label"]] += 1
                distribusi_sumber["+".join(m["sources"])] += 1

            entri_artikel["segmen"][col] = {
                "text": teks,
                "sentences": sentences,
                "token_count": len(doc),
                "indobert_raw": doc._.bert_raw_ents,
                "entities": entities,
            }

            print(f"  [{col}] token={len(doc)}, kalimat={len(sentences)}, entitas={len(entities)}")
            for m in entities:
                skor_txt = f" (BERT={m['bert_score']:.4f})" if m["bert_score"] is not None else ""
                print(f"    - {m['text']:<30} [{m['label']:<17}] via {'+'.join(m['sources'])}{skor_txt}")
        hasil_artikel.append(entri_artikel)
        print()

    # Ringkasan log NER
    print("=" * 82)
    print(f"RINGKASAN LOG PENGUJIAN NER ({sum(distribusi_label.values())} Entitas dari {len(hasil_artikel) * 2} Segmen)")
    print("=" * 82)
    print("  Distribusi per Label:")
    for lbl in DOMAIN_LABELS:
        if distribusi_label[lbl]:
            print(f"    - {lbl:<20}: {distribusi_label[lbl]}")
    print("  Distribusi Sumber Deteksi:")
    for src, n in distribusi_sumber.most_common():
        print(f"    - {src:<36}: {n}")

    # Pengujian fungsional
    errors = verifikasi_hasil_ner(hasil_artikel)
    if errors:
        print(f"\n[X] Pengujian fungsional NER GAGAL ({len(errors)} masalah):")
        for err in errors:
            print("    -", err)
        return 1
    print("\n[3] Pengujian fungsional NER : OK (seluruh 11 kasus uji kunci terpenuhi)")

    # Simpan luaran untuk tahap ER & RE
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    NER_OUT_PATH.write_text(
        json.dumps(
            {
                "metadata": {
                    "model_bert": MODEL_BERT_ID,
                    "spacy_pipeline": nlp.pipe_names,
                    "domain_labels": list(DOMAIN_LABELS),
                    "total_artikel": len(hasil_artikel),
                    "total_segmen": len(hasil_artikel) * 2,
                    "total_entitas": sum(distribusi_label.values()),
                    "distribusi_label": dict(distribusi_label),
                },
                "artikel": hasil_artikel,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"[4] Tersimpan                : {NER_OUT_PATH.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
