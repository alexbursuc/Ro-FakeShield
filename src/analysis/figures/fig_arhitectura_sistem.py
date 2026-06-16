#!/usr/bin/env python3
"""Figura arhitecturii sistemului Ro-FakeShield (Cap. 3, Figura 2).

Schema in trei etape: construirea corpusului, fine-tuning-ul comparativ si
selectia modelului. Diagrama nu este bazata pe date (este un desen
schematic); cifrele afisate reflecta setul de date: 2834 articole, comparatie
controlata de 12 encodere (3 mono x 3 multi x 2 scale) plus doua extensii
(mmBERT si RoLlama), evaluare pe un singur seed (fara multi-seed sau test de
semnificatie).

Output: dissertation/final_paper/pics/cap3/arhitectura_sistem.{png,pdf}
Ruleaza din radacina proiectului, cu .venv_ml (matplotlib).
"""
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
OUT_DIR = PROJECT_ROOT / "dissertation" / "final_paper" / "pics" / "cap3"

# paleta (acordata cu varianta anterioara a figurii)
BLUE = ("#cfe2f3", "#3d6eb5")
GRAY = ("#eeeeee", "#999999")
GREEN = ("#d9ead3", "#6aa84f")      # corpus + casete monolingve
ORANGE = ("#fce5cd", "#e69138")     # casete multilingve
PURPLE = ("#e6d9f2", "#8e7cc3")     # evaluare
EXT = ("#f3f3f3", "#b0b0b0")        # extensii
ROFAKE = ("#38761d", "#274e13")     # modelul selectat (text alb)
BAR = {"FALS": "#38761d", "PARȚIAL": "#6aa84f", "REAL": "#b6d7a8"}

GREEN_TXT = "#38761d"
ORANGE_TXT = "#b45f06"


def rbox(ax, cx, cy, w, h, fill, edge, lw=1.4):
    p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                       boxstyle="round,pad=0,rounding_size=1.3",
                       linewidth=lw, facecolor=fill, edgecolor=edge, zorder=2)
    ax.add_patch(p)


def titlebody(ax, cx, cy, w, h, title, body, fill, edge, tcolor="black",
              title_fs=10.5, body_fs=9.0, lw=1.4):
    rbox(ax, cx, cy, w, h, fill, edge, lw)
    if title and body:
        ax.text(cx, cy + h * 0.20, title, ha="center", va="center",
                fontsize=title_fs, fontweight="bold", color=tcolor, zorder=3)
        ax.text(cx, cy - h * 0.22, body, ha="center", va="center",
                fontsize=body_fs, color=tcolor, zorder=3, linespacing=1.25)
    else:
        ax.text(cx, cy, title or body, ha="center", va="center",
                fontsize=title_fs if title else body_fs,
                fontweight="bold" if title else "normal",
                color=tcolor, zorder=3, linespacing=1.25)


def varrow(ax, cx, y0, y1):
    ax.add_patch(FancyArrowPatch((cx, y0), (cx, y1), arrowstyle="-|>",
                 mutation_scale=14, lw=1.4, color="#555555", zorder=1))


def harrow(ax, x0, x1, y):
    ax.add_patch(FancyArrowPatch((x0, y), (x1, y), arrowstyle="-|>",
                 mutation_scale=16, lw=1.6, color="#555555", zorder=1))


def main():
    fig, ax = plt.subplots(figsize=(12, 7))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")

    # separatoare de coloana
    for x in (33.5, 67.5):
        ax.plot([x, x], [6, 90], color="#cccccc", lw=1.0, zorder=0)

    # anteturile coloanelor
    for x, t in ((16, "Dataset"), (50, "Fine-tuning"), (84, "Selecție")):
        ax.text(x, 95, t, ha="center", va="center", fontsize=15, fontweight="bold")

    # coloana 1: Dataset
    cx1, w1 = 16, 25
    titlebody(ax, cx1, 84, w1, 8, "Factual.ro", "verificări jurnalistice publice", *BLUE)
    varrow(ax, cx1, 79.5, 75.5)
    titlebody(ax, cx1, 71, w1, 8, "Colectare web", "sitemap → descărcare → parsare", *GRAY)
    varrow(ax, cx1, 66.5, 62.5)
    titlebody(ax, cx1, 58, w1, 8, "Normalizare etichete", "16 forme brute → 3 clase", *GRAY)
    varrow(ax, cx1, 53.5, 44.8)
    # corpus + bare (caseta inglobeaza barele de distributie)
    rbox(ax, cx1, 37, w1, 15, *GREEN)
    ax.text(cx1, 42, "Corpus etichetat", ha="center", va="center",
            fontsize=10.5, fontweight="bold", zorder=3)
    ax.text(cx1, 38.3, "2.834 articole, limba română", ha="center", va="center",
            fontsize=9.0, zorder=3)
    # bare de distributie (procente rotunjite din 56,9 / 27,8 / 15,3)
    bx0, bw, by, bh = cx1 - w1 / 2 + 2, w1 - 4, 31, 3.6
    segs = [("FALS", 0.57), ("PARȚIAL", 0.28), ("REAL", 0.15)]
    x = bx0
    for name, frac in segs:
        seg_w = bw * frac
        ax.add_patch(plt.Rectangle((x, by), seg_w, bh, facecolor=BAR[name],
                     edgecolor="white", lw=1.0, zorder=3))
        pct = {"FALS": "57%", "PARȚIAL": "28%", "REAL": "15%"}[name]
        tc = "white" if name != "REAL" else "#274e13"
        ax.text(x + seg_w / 2, by + bh / 2, f"{name}\n{pct}", ha="center", va="center",
                fontsize=6.6, color=tc, zorder=4, linespacing=1.0)
        x += seg_w

    # coloana 2: Fine-tuning
    cx2 = 50
    ax.text(43, 80.5, "monolingv (RO)", ha="center", va="center",
            fontsize=10, fontweight="bold", color=GREEN_TXT)
    ax.text(58, 80.5, "multilingv", ha="center", va="center",
            fontsize=10, fontweight="bold", color=ORANGE_TXT)

    # etichete de scala
    ax.text(35.2, 70, "base", ha="center", va="center", fontsize=9.5,
            rotation=90, color="#444444")
    ax.text(35.2, 52, "large", ha="center", va="center", fontsize=9.5,
            rotation=90, color="#444444")

    mono_base = "RoBERT (Dum.)\nRoBERT (R.B.)\nRoBERT-tweet"
    multi_base = "XLM-R\nmDeBERTa\nmBERT"
    mono_large = "RoBERT-large\njurBERT-large\nRoBERT-tweet-L"
    multi_large = "XLM-R-large\nInfoXLM-large\nRemBERT"
    bw2, bh2 = 13.5, 13
    for (cx, cy, txt, col) in [
        (43, 70, mono_base, GREEN), (58, 70, multi_base, ORANGE),
        (43, 52, mono_large, GREEN), (58, 52, multi_large, ORANGE),
    ]:
        rbox(ax, cx, cy, bw2, bh2, *col)
        ax.text(cx, cy, txt, ha="center", va="center", fontsize=8.6,
                color="black", zorder=3, linespacing=1.4)

    # caseta de extensii (12 + 2 = 14 modele)
    titlebody(ax, cx2, 39, 28, 6.5, "", "Extensii: mmBERT · RoLlama 3.1 (QLoRA)",
              *EXT, body_fs=9.0)

    # coloana 3: Selectie
    cx3, w3 = 84, 22
    titlebody(ax, cx3, 66, w3, 12, "Evaluare",
              "macro-F1 · F1 pe clasă\nmatrice de confuzie", *PURPLE,
              title_fs=10.5, body_fs=8.8)
    varrow(ax, cx3, 59.5, 50.5)
    titlebody(ax, cx3, 43, w3, 12, "Ro-FakeShield",
              "modelul selectat\npentru limba română", *ROFAKE, tcolor="white",
              title_fs=11.5, body_fs=9.0)

    # sageti intre coloane
    harrow(ax, 29.0, 36.5, 58)     # Dataset -> Fine-tuning (intra in grila)
    harrow(ax, 65.5, 73.0, 64)     # Fine-tuning -> Selectie (intra in Evaluare)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.tight_layout(pad=0.4)
    for ext in ("png", "pdf"):
        fig.savefig(OUT_DIR / f"arhitectura_sistem.{ext}", dpi=200, bbox_inches="tight")
    print("scris:", OUT_DIR / "arhitectura_sistem.png")


if __name__ == "__main__":
    main()
