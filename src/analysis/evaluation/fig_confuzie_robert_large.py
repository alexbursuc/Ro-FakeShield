#!/usr/bin/env python3
"""Figura matricei de confuzie pentru Ro-FakeShield (Cap. 5).

Cel mai bun model al studiului dupa Macro F1: RoBERT-large, Configuratia 2,
seed 42. Reconstruieste split-ul de test (acelasi seed => acelasi split ca pe
Kaggle), verifica alinierea cu test_predictions.npz, apoi deseneaza matricea de
confuzie (numere absolute) cu etichetele de clasa folosite in lucrare.

Output: dissertation/final_paper/pics/cap5/confuzie_robert_large.{png,pdf}
Ruleaza din radacina proiectului, cu .venv_ml (matplotlib, sklearn).
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(PROJECT_ROOT))
from src.training.dataset import load_and_normalize, split_dataset  # noqa: E402

NPZ = (PROJECT_ROOT / "src/training/results/large_config2/seed_42"
       / "scenario_large/3class/readerbench_RoBERT-large/test_predictions.npz")
OUT_DIR = PROJECT_ROOT / "dissertation" / "final_paper" / "pics" / "cap5"
DISPLAY = ["REAL", "PARȚIAL", "FALS"]  # ordinea interna: REAL=0, PARTIAL=1, FALS=2
# garda de reproductibilitate: matricea citata in proza Sectiunii 5.1
EXPECTED_CM = np.array([[30, 31, 4], [26, 72, 20], [22, 44, 177]])


def main():
    d = np.load(NPZ)
    preds, true = d["predictions"], d["true_labels"]

    # verifica ca split-ul local reproduce ordinea etichetelor din npz
    df = load_and_normalize(num_classes=3)
    _, _, test_df = split_dataset(df, seed=42)
    assert len(test_df) == len(true) == 426, f"asteptam 426 exemple, avem {len(true)}"
    assert (test_df.reset_index(drop=True)["label_id"].to_numpy() == true).all(), \
        "split-ul local NU corespunde ordinii din npz"

    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(true, preds):
        cm[t, p] += 1
    assert (cm == EXPECTED_CM).all(), f"matrice neasteptata:\n{cm}"

    fig, ax = plt.subplots(figsize=(5.2, 4.4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), DISPLAY, fontsize=12)
    ax.set_yticks(range(3), DISPLAY, fontsize=12)
    ax.set_xlabel("Clasa prezisă", fontsize=13)
    ax.set_ylabel("Clasa reală", fontsize=13)
    thr = cm.max() / 2
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14,
                    color="white" if cm[i, j] > thr else "black")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"confuzie_robert_large.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Scris: {OUT_DIR}/confuzie_robert_large.png|pdf  (acuratete {(preds == true).mean():.4f})")


if __name__ == "__main__":
    main()
