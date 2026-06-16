"""Analiza erorilor pentru cel mai bun model (dupa Macro F1, seed 42).

Reconstruieste split-ul de test (acelasi seed 42 => acelasi split ca pe Kaggle),
verifica alinierea cu test_predictions.npz, apoi produce:
  - matricea de confuzie (text + PNG)
  - statistici de incredere (softmax) pe predictii corecte vs gresite
  - lista erorilor sortate dupa incredere, cu URL si eticheta reala/prezisa

Usage:
    python error_analysis_best.py <cale/catre/test_predictions.npz> <prefix_output>
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve()
while not (ROOT / "src").is_dir():
    ROOT = ROOT.parent
sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from src.training.dataset import load_and_normalize, split_dataset

NPZ = Path(sys.argv[1]) if len(sys.argv) > 1 else (
    ROOT / "src/training/results/large_config2/seed_42"
    / "scenario_large/3class/readerbench_RoBERT-large/test_predictions.npz"
)
PREFIX = sys.argv[2] if len(sys.argv) > 2 else "robert_large_cfg2"
OUT_DIR = ROOT / "src/analysis/output/error_analysis"
ID2LABEL = {0: "REAL", 1: "PARTIAL", 2: "FALS"}


def softmax(logits: np.ndarray) -> np.ndarray:
    z = logits - logits.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def main() -> None:
    d = np.load(NPZ)
    preds, true, logits = d["predictions"], d["true_labels"], d["logits"]

    df = load_and_normalize(num_classes=3)
    _, _, test_df = split_dataset(df, seed=42)
    test_df = test_df.reset_index(drop=True)

    assert len(test_df) == len(true), f"{len(test_df)} vs {len(true)}"
    mismatch = (test_df["label_id"].to_numpy() != true).sum()
    print(f"Aliniere split local vs npz: {len(true) - mismatch}/{len(true)} etichete identice")
    assert mismatch == 0, "Split-ul local NU corespunde ordinii din npz!"

    probs = softmax(logits)
    conf = probs[np.arange(len(preds)), preds]
    correct = preds == true

    # Matricea de confuzie
    cm = np.zeros((3, 3), dtype=int)
    for t, p in zip(true, preds):
        cm[t, p] += 1
    labels = [ID2LABEL[i] for i in range(3)]
    cm_df = pd.DataFrame(cm, index=[f"real:{l}" for l in labels],
                         columns=[f"prezis:{l}" for l in labels])
    print("\nMatrice de confuzie (test, n=426):")
    print(cm_df.to_string())

    print(f"\nAcuratete: {correct.mean():.4f}  ({correct.sum()}/{len(true)})")
    print(f"Incredere medie predictii corecte: {conf[correct].mean():.4f}")
    print(f"Incredere medie predictii gresite:  {conf[~correct].mean():.4f}")

    print("\nIncredere pe tip de eroare (real -> prezis): n, medie, mediana, max")
    err = pd.DataFrame({
        "true": [ID2LABEL[t] for t in true],
        "pred": [ID2LABEL[p] for p in preds],
        "conf": conf,
        "url": test_df["url"].to_numpy(),
        "label_brut": test_df["label"].to_numpy(),
    })
    err_only = err[~correct].copy()
    g = err_only.groupby(["true", "pred"])["conf"].agg(["count", "mean", "median", "max"])
    print(g.round(4).to_string())

    bins = pd.cut(err_only["conf"], [0, 0.5, 0.7, 0.9, 1.0])
    print("\nDistributia increderii la erori:")
    print(bins.value_counts().sort_index().to_string())

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    err_sorted = err_only.sort_values("conf", ascending=False)
    err_sorted.to_csv(OUT_DIR / f"{PREFIX}_errors.csv", index=False)
    cm_df.to_csv(OUT_DIR / f"{PREFIX}_confusion_matrix.csv")

    print("\nTop 10 erori cu incredere maxima:")
    for _, r in err_sorted.head(10).iterrows():
        print(f"  {r['conf']:.3f}  {r['true']:8s} -> {r['pred']:8s}  {r['url']}")

    # Figura: matrice de confuzie
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), labels)
    ax.set_yticks(range(3), labels)
    ax.set_xlabel("Clasa prezisă")
    ax.set_ylabel("Clasa reală")
    for i in range(3):
        for j in range(3):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "black")
    fig.colorbar(im, ax=ax, shrink=0.85)
    fig.tight_layout()
    fig.savefig(OUT_DIR / f"{PREFIX}_confusion_matrix.png", dpi=200)
    print(f"\nSalvat: {OUT_DIR}")


if __name__ == "__main__":
    main()
