#!/usr/bin/env python3
"""Figura de caracterizare a corpusului (Cap. 3): trei panouri.

(a) distributia claselor, (b) boxplot lungimi in cuvinte pe clasa,
(c) evolutia anuala pe format editorial. Reproduce layout-ul figurii
caracterizare_corpus.png pe corpusul curent (filtru >=500 caractere +
LABEL_NORMALIZATION, identic cu antrenarea).

Output: dissertation/final_paper/pics/cap3/caracterizare_corpus.{png,pdf}
Ruleaza din radacina proiectului, cu .venv_ml (matplotlib).
"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.pyplot as plt

PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(PROJECT_ROOT))
from src.training.config import LABEL_NORMALIZATION, FACTUAL_JSON  # noqa: E402

OUT_DIR = PROJECT_ROOT / "dissertation" / "final_paper" / "pics" / "cap3"
LABEL_ORDER = ["REAL", "PARTIAL", "FALS"]
CLASS_COLORS = {"REAL": "#2ecc71", "PARTIAL": "#f0a830", "FALS": "#e8554d"}
FMT_COLORS = {"Declarații": "#34495e", "Dezinformări": "#95a5a6"}
# procentele canonice ale proiectului (suma 100,0; aceleasi in text si in clean_report.md)
CANON_PCT = {"REAL": "15,3%", "PARTIAL": "27,8%", "FALS": "56,9%"}
EXPECTED = {"REAL": 433, "PARTIAL": 787, "FALS": 1614}


def ro_thousands(n):
    return f"{n:,}".replace(",", ".")


def load():
    raw = json.load(open(FACTUAL_JSON, encoding="utf-8"))
    arts = []
    for a in raw:
        text = a.get("full_text", "") or ""
        if len(text) < 500:
            continue
        label = LABEL_NORMALIZATION.get(a.get("label", ""))
        if label is None:
            continue
        m = re.search(r"\b(20\d{2})\b", str(a.get("publish_date", "")))
        arts.append({
            "label": label,
            "wc": len(text.split()),
            "fmt": a.get("article_format", "") or "",
            "year": int(m.group(1)) if m else None,
        })
    return arts


def main():
    arts = load()
    cls = Counter(a["label"] for a in arts)
    assert dict(cls) == EXPECTED, f"corpus neasteptat: {dict(cls)} != {EXPECTED}"

    fig = plt.figure(figsize=(15, 10))
    gs = fig.add_gridspec(2, 2, height_ratios=[1, 0.95], hspace=0.32, wspace=0.18)
    ax_a = fig.add_subplot(gs[0, 0])
    ax_b = fig.add_subplot(gs[0, 1])
    ax_c = fig.add_subplot(gs[1, :])

    # (a) distributia claselor
    vals = [cls[l] for l in LABEL_ORDER]
    bars = ax_a.bar(LABEL_ORDER, vals, color=[CLASS_COLORS[l] for l in LABEL_ORDER], width=0.55)
    for bar, l in zip(bars, LABEL_ORDER):
        ax_a.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 28,
                  f"{ro_thousands(cls[l])}\n({CANON_PCT[l]})",
                  ha="center", va="bottom", fontsize=13, fontweight="bold")
    ax_a.set_ylim(0, 2000)
    ax_a.set_ylabel("Număr articole", fontsize=13)
    ax_a.set_title("(a) Distribuția claselor", fontsize=15, fontweight="bold")
    ax_a.set_yticks(range(0, 2001, 250))
    ax_a.set_yticklabels([ro_thousands(v) for v in range(0, 2001, 250)])
    ax_a.tick_params(labelsize=12)

    # (b) lungimea articolelor (cuvinte) pe clasa
    data = [[a["wc"] for a in arts if a["label"] == l] for l in LABEL_ORDER]
    bp = ax_b.boxplot(data, tick_labels=LABEL_ORDER, patch_artist=True, widths=0.5,
                      medianprops=dict(color="black", linewidth=2.2),
                      flierprops=dict(marker="o", markersize=3, markerfacecolor="none",
                                      markeredgecolor="#999999", alpha=0.5))
    for patch, l in zip(bp["boxes"], LABEL_ORDER):
        patch.set_facecolor(CLASS_COLORS[l])
        patch.set_alpha(0.85)
    for i, l in enumerate(LABEL_ORDER):
        med = int(st.median(data[i]))
        ax_b.text(i + 1.0, med + 60, str(med), ha="center", fontsize=13, fontweight="bold")
    ax_b.set_ylim(0, 1600)
    ax_b.set_ylabel("Număr cuvinte", fontsize=13)
    ax_b.set_title("(b) Lungimea articolelor", fontsize=15, fontweight="bold")
    ax_b.tick_params(labelsize=12)

    # (c) evolutia anuala pe format (blog-post intra la Dezinformari, 3 articole)
    yr_fmt = defaultdict(Counter)
    for a in arts:
        if a["year"]:
            grp = "Declarații" if a["fmt"] == "declaratii" else "Dezinformări"
            yr_fmt[a["year"]][grp] += 1
    years = sorted(yr_fmt)
    decl = [yr_fmt[y]["Declarații"] for y in years]
    dezi = [yr_fmt[y]["Dezinformări"] for y in years]
    ax_c.bar(years, decl, color=FMT_COLORS["Declarații"], label="Declarații", width=0.75)
    ax_c.bar(years, dezi, bottom=decl, color=FMT_COLORS["Dezinformări"], label="Dezinformări",
             width=0.75)
    ax_c.set_xticks(years)
    ax_c.set_xlabel("An", fontsize=13)
    ax_c.set_ylabel("Număr articole", fontsize=13)
    ax_c.set_title("(c) Evoluția setului de date", fontsize=15, fontweight="bold")
    ax_c.legend(fontsize=13, loc="upper left", frameon=False)
    ax_c.tick_params(labelsize=12)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"caracterizare_corpus.{ext}", bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"Scris: {OUT_DIR}/caracterizare_corpus.png|pdf  (N={len(arts)})")


if __name__ == "__main__":
    main()
