#!/usr/bin/env python3
"""
Statistica de trunchiere per tokenizer: cate articole depasesc max_length (512)
si distributia lungimii in tokeni, pentru fiecare model din scenariul base
(acopera ambele familii de tokenizere: WordPiece si SentencePiece).

Rezultatul = un tabel citabil in lucrare (sectiunea de date).

Utilizare (din radacina proiectului):
    python src/analysis/tokenization_check/truncation_stats.py

Salveaza: truncation_stats.csv + truncation_stats.txt in acelasi director.
"""
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
from transformers import AutoTokenizer

from src.training.config import MODELS, SCENARIOS, FACTUAL_JSON, get_label_config

OUTPUT_DIR = Path(__file__).resolve().parent
MAX_LEN = 512


def load_used(num_classes: int = 3) -> pd.DataFrame:
    cfg = get_label_config(num_classes)
    df = pd.DataFrame(json.load(open(FACTUAL_JSON, encoding="utf-8")))
    df = df[df["full_text"].notna() & (df["full_text"].str.len() > 500)].copy()
    df["label_norm"] = df["label"].map(cfg["normalization"])
    return df[df["label_norm"].notna()].copy()


def main() -> None:
    df = load_used()
    texts = df["full_text"].tolist()
    n = len(texts)
    print(f"Articole folosite: {n}\n")

    rows = []
    for alias in SCENARIOS["base"]:
        model_id = MODELS[alias]
        try:
            tok = AutoTokenizer.from_pretrained(model_id)
            lens = np.array([len(tok.encode(t, add_special_tokens=True)) for t in texts])
        except Exception as exc:
            print(f"[SKIP] {alias} ({model_id}): {exc}")
            continue
        over = int((lens > MAX_LEN).sum())
        rows.append({
            "alias": alias,
            "model": model_id,
            "median_tokeni": int(np.median(lens)),
            "mean_tokeni": int(lens.mean()),
            "p90_tokeni": int(np.percentile(lens, 90)),
            "max_tokeni": int(lens.max()),
            f"peste_{MAX_LEN}": over,
            "pct_trunchiat": round(over / n * 100, 1),
            f"incap_<= {MAX_LEN}": n - over,
        })
        print(f"  {alias:<14} median={rows[-1]['median_tokeni']:>4}  "
              f"peste {MAX_LEN}: {over}/{n} ({rows[-1]['pct_trunchiat']}%)")

    stats = pd.DataFrame(rows)
    csv_path = OUTPUT_DIR / "truncation_stats.csv"
    txt_path = OUTPUT_DIR / "truncation_stats.txt"
    stats.to_csv(csv_path, index=False)
    header = (f"Statistică trunchiere la max_length={MAX_LEN} - {n} articole folosite "
              f"(text>500 char + etichetă mapată)\n" + "=" * 78 + "\n")
    txt_path.write_text(header + stats.to_string(index=False) + "\n", encoding="utf-8")

    print("\n" + header + stats.to_string(index=False))
    print(f"\nSalvat: {csv_path}\n        {txt_path}")


if __name__ == "__main__":
    main()
