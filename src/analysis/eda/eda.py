#!/usr/bin/env python3
"""Analiza exploratorie a dataset-ului Factual.ro: dashboard (distributie etichete, lungime text,
timeline), cuvinte discriminative per label (TF-ratio), top cuvinte si top surse per label.
Rulare: python src/analysis/eda/eda.py [--output DIR]."""

import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import numpy as np

# Cai
PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.config import LABEL_NORMALIZATION, FACTUAL_JSON

DEFAULT_OUTPUT = PROJECT_ROOT / "src" / "analysis" / "output" / "dataset" / "eda"

LABEL_COLORS = {"REAL": "#2ecc71", "PARTIAL": "#f39c12", "FALS": "#e74c3c"}
LABEL_ORDER  = ["REAL", "PARTIAL", "FALS"]

RO_STOPWORDS = {
    "un", "o", "cel", "cea", "cei", "cele", "al", "ai", "ale",
    "unui", "unei", "unor", "unii", "unele", "decât", "face", "două", "fiind",
    "asemenea", "precum", "așa", "asupra", "împotriva", "unde", "faptul",
    "eu", "tu", "el", "ea", "noi", "voi", "ei", "ele", "româniei",
    "meu", "mea", "mei", "tale", "lui", "nostru", "noastră", "voastră", "lor",
    "îmi", "îți", "îi", "ne", "vă", "le", "se", "mi", "ti", "i", "mă", "te", "îl",
    "și", "sau", "dar", "că", "dacă", "când", "cum", "care", "ce",
    "în", "la", "de", "pe", "cu", "din", "pentru", "prin", "despre",
    "între", "după", "înainte", "față", "lângă", "contra", "dintre",
    "până", "fără", "sub", "peste", "spre", "către",
    "deoarece", "fiindcă", "întrucât", "deși", "totuși",
    "deci", "astfel", "mai", "mult", "puțin", "atât", "fie", "nici", "ori",
    "este", "sunt", "era", "erau", "fost", "fi", "ești", "e", "suntem", "sunteți",
    "a", "au", "am", "ați", "ar", "aș", "va", "vor", "voi", "vei", "vom", "veți",
    "poate", "pot", "putem", "puteți", "trebuie", "trebuia",
    "se", "să", "nu", "da", "ba", "are", "există",
    "aici", "acolo", "acum", "atunci", "ieri", "azi", "mâine",
    "deja", "încă", "doar", "chiar", "tocmai", "aproape",
    "foarte", "destul", "prea", "cât", "câte",
    "acesta", "aceasta", "acestea", "aceștia", "acest", "această",
    "acel", "acea", "acei", "acele", "tot", "toți", "toate", "toată",
    "orice", "oricare", "oricine", "nimeni", "nimic", "cineva", "ceva",
    "mii", "sute", "milioane", "miliarde",
    "an", "ani", "luni", "luna", "zile", "zi", "ora", "ore",
    "iar", "însă", "ci", "loc", "parte", "fel",
    "conform", "potrivit", "privind", "referitor",
    "le", "li", "ni", "vi", "si", "sa", "no", "nr", "etc", "vs",
    "fost", "avut", "spus", "făcut", "dat", "luat",
    "intr", "intre", "într", "arată", "aceste", "mare", "multe", "alte", "ceea",
}


# Utilitati

def clean_words(text: str) -> list[str]:
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-záàâăéèêîíóòôúùûșțşţ\s]", " ", text)
    return [w for w in text.split() if len(w) >= 3 and w not in RO_STOPWORDS]


def load_data(json_path: Path) -> list[dict]:
    with open(json_path, encoding="utf-8") as f:
        raw = json.load(f)
    articles = []
    for a in raw:
        text = a.get("full_text", "") or ""
        if len(text) < 500:
            continue
        label = LABEL_NORMALIZATION.get(a.get("label", ""))
        if label is None:
            continue
        articles.append({
            "label":    label,
            "text":     text,
            "words":    clean_words(text),
            "wc":       len(text.split()),
            "date":     a.get("publish_date", ""),
            "source":   a.get("source", "") or "",
        })
    return articles


def parse_year(date_str: str) -> int | None:
    if not date_str or str(date_str) == "nan":
        return None
    m = re.search(r"\b(20\d{2})\b", str(date_str))
    return int(m.group(1)) if m else None


# 1. EDA Dashboard

def plot_dashboard(articles: list[dict], output_dir: Path) -> None:
    fig = plt.figure(figsize=(18, 6))
    fig.suptitle("Dataset Factual.ro - Prezentare generală", fontsize=16, fontweight="bold", y=1.01)

    # subplot 1: distributie etichete
    ax1 = fig.add_subplot(1, 3, 1)
    counts = Counter(a["label"] for a in articles)
    labels = LABEL_ORDER
    values = [counts[l] for l in labels]
    colors = [LABEL_COLORS[l] for l in labels]
    bars = ax1.bar(labels, values, color=colors, edgecolor="white", linewidth=1.5, width=0.55)

    for bar, val in zip(bars, values):
        pct = val / sum(values) * 100
        ax1.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 20,
                 f"{val:,}\n({pct:.1f}%)", ha="center", va="bottom", fontsize=11, fontweight="bold")

    ax1.set_title("Distribuția etichetelor", fontsize=13, fontweight="bold")
    ax1.set_ylabel("Număr articole")
    ax1.set_ylim(0, max(values) * 1.22)
    ax1.spines[["top", "right"]].set_visible(False)
    ax1.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    # subplot 2: distributie lungime text per label (box plots)
    ax2 = fig.add_subplot(1, 3, 2)
    wc_by_label = {l: [a["wc"] for a in articles if a["label"] == l] for l in LABEL_ORDER}
    bp = ax2.boxplot(
        [wc_by_label[l] for l in LABEL_ORDER],
        labels=LABEL_ORDER,
        patch_artist=True,
        medianprops=dict(color="black", linewidth=2),
        whiskerprops=dict(linewidth=1.2),
        capprops=dict(linewidth=1.2),
        flierprops=dict(marker="o", markersize=2, alpha=0.3),
    )
    for patch, label in zip(bp["boxes"], LABEL_ORDER):
        patch.set_facecolor(LABEL_COLORS[label])
        patch.set_alpha(0.75)

    ax2.set_title("Lungimea articolelor (cuvinte)", fontsize=13, fontweight="bold")
    ax2.set_ylabel("Număr cuvinte")
    ax2.spines[["top", "right"]].set_visible(False)
    # Annotate medians
    for i, label in enumerate(LABEL_ORDER):
        med = np.median(wc_by_label[label])
        ax2.text(i + 1, med + 30, f"{int(med)}", ha="center", va="bottom", fontsize=9, fontweight="bold")

    # subplot 3: timeline articole per an
    ax3 = fig.add_subplot(1, 3, 3)
    years_by_label = defaultdict(Counter)
    for a in articles:
        y = parse_year(a["date"])
        if y and 2015 <= y <= 2026:
            years_by_label[a["label"]][y] += 1

    all_years = sorted({y for l in years_by_label.values() for y in l})
    x = np.arange(len(all_years))
    width = 0.25
    for i, label in enumerate(LABEL_ORDER):
        vals = [years_by_label[label].get(y, 0) for y in all_years]
        ax3.bar(x + i * width, vals, width, label=label,
                color=LABEL_COLORS[label], alpha=0.85, edgecolor="white")

    ax3.set_title("Articole per an", fontsize=13, fontweight="bold")
    ax3.set_xlabel("An")
    ax3.set_ylabel("Număr articole")
    ax3.set_xticks(x + width)
    ax3.set_xticklabels(all_years, rotation=45, ha="right", fontsize=9)
    ax3.legend(title="Label", fontsize=9)
    ax3.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = output_dir / "eda_dashboard.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [1/4] Salvat: {out}")


# 2. Cuvinte distinctive (TF-ratio)

def plot_discriminative(articles: list[dict], output_dir: Path, top_n: int = 15) -> None:
    # Construim vocabularul per label
    words_by_label: dict[str, Counter] = {l: Counter() for l in LABEL_ORDER}
    for a in articles:
        words_by_label[a["label"]].update(a["words"])

    total_by_label = {l: sum(c.values()) for l, c in words_by_label.items()}

    # Scor distinctiv: freq_in_label / freq_in_rest
    # Pastram doar cuvinte cu min 20 aparitii in label
    def distinctiveness(label: str, top: int) -> list[tuple[str, float]]:
        other_total = sum(t for l, t in total_by_label.items() if l != label)
        other_counts: Counter = Counter()
        for l, c in words_by_label.items():
            if l != label:
                other_counts.update(c)

        scores = []
        for word, cnt in words_by_label[label].items():
            if cnt < 20:
                continue
            freq_here  = cnt / total_by_label[label]
            freq_other = (other_counts[word] + 1) / (other_total + 1)  # +1 smoothing
            score = freq_here / freq_other
            scores.append((word, round(score, 3)))
        scores.sort(key=lambda x: -x[1])
        return scores[:top]

    fig, axes = plt.subplots(1, 3, figsize=(18, 7))
    fig.suptitle("Cuvinte distinctive per label\n(cât de mult mai frecvent față de celelalte clase)",
                 fontsize=14, fontweight="bold")

    for ax, label in zip(axes, LABEL_ORDER):
        top = distinctiveness(label, top_n)
        if not top:
            ax.set_visible(False)
            continue
        words  = [w for w, _ in top][::-1]
        scores = [s for _, s in top][::-1]
        color  = LABEL_COLORS[label]

        bars = ax.barh(words, scores, color=color, alpha=0.82, edgecolor="white")
        for bar, score in zip(bars, scores):
            ax.text(bar.get_width() + 0.02, bar.get_y() + bar.get_height() / 2,
                    f"×{score:.1f}", va="center", fontsize=8)

        ax.set_title(f"[ {label} ]", fontsize=13, fontweight="bold", color=color)
        ax.set_xlabel("Raport frecvență (față de alte clase)")
        ax.spines[["top", "right"]].set_visible(False)
        ax.axvline(x=1, color="gray", linestyle="--", linewidth=0.8, alpha=0.6)

    plt.tight_layout()
    out = output_dir / "eda_discriminative.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [2/4] Salvat: {out}")


# 3. Top cuvinte bar charts

def plot_top_words(articles: list[dict], output_dir: Path, top_n: int = 10) -> None:
    words_by_label: dict[str, Counter] = {l: Counter() for l in LABEL_ORDER}
    for a in articles:
        words_by_label[a["label"]].update(a["words"])

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Top {top_n} cuvinte per label", fontsize=14, fontweight="bold")

    for ax, label in zip(axes, LABEL_ORDER):
        top = words_by_label[label].most_common(top_n)
        words  = [w for w, _ in top][::-1]
        counts = [c for _, c in top][::-1]
        color  = LABEL_COLORS[label]

        bars = ax.barh(words, counts, color=color, alpha=0.82, edgecolor="white")
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_width() + 10, bar.get_y() + bar.get_height() / 2,
                    f"{cnt:,}", va="center", fontsize=9)

        ax.set_title(f"[ {label} ]  ({sum(words_by_label[label].values()):,} cuvinte)",
                     fontsize=12, fontweight="bold", color=color)
        ax.set_xlabel("Frecvență")
        ax.spines[["top", "right"]].set_visible(False)
        ax.xaxis.set_major_formatter(mticker.FuncFormatter(lambda x, _: f"{int(x):,}"))

    plt.tight_layout()
    out = output_dir / "eda_top_words_chart.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [3/4] Salvat: {out}")


# 4. Analiza surselor

def plot_sources(articles: list[dict], output_dir: Path, top_n: int = 10) -> None:
    # Normalizare surse (Digi24 / Digi 24 -> Digi24)
    def norm_source(s: str) -> str:
        s = s.strip()
        replacements = {
            "Digi 24": "Digi24",
            "Digi24.ro": "Digi24",
            "Pro TV": "PRO TV",
            "ProTV": "PRO TV",
        }
        return replacements.get(s, s)

    sources_by_label: dict[str, Counter] = {l: Counter() for l in LABEL_ORDER}
    for a in articles:
        src = a["source"]
        if not src or str(src) == "nan":
            continue
        sources_by_label[a["label"]][norm_source(src)] += 1

    # Top surse overall (pentru ordonare consistenta)
    overall: Counter = Counter()
    for c in sources_by_label.values():
        overall.update(c)
    top_sources = [s for s, _ in overall.most_common(top_n)]

    fig, axes = plt.subplots(1, 3, figsize=(18, 6))
    fig.suptitle(f"Top {top_n} surse citate per label", fontsize=14, fontweight="bold")

    for ax, label in zip(axes, LABEL_ORDER):
        counter = sources_by_label[label]
        top  = counter.most_common(top_n)
        srcs   = [s for s, _ in top][::-1]
        counts = [c for _, c in top][::-1]
        color  = LABEL_COLORS[label]

        bars = ax.barh(srcs, counts, color=color, alpha=0.82, edgecolor="white")
        for bar, cnt in zip(bars, counts):
            ax.text(bar.get_width() + 0.5, bar.get_y() + bar.get_height() / 2,
                    str(cnt), va="center", fontsize=9)

        total_with_source = sum(counter.values())
        ax.set_title(f"[ {label} ]  ({total_with_source} articole cu sursă)",
                     fontsize=12, fontweight="bold", color=color)
        ax.set_xlabel("Număr apariții")
        ax.spines[["top", "right"]].set_visible(False)

    plt.tight_layout()
    out = output_dir / "eda_sources.png"
    fig.savefig(out, bbox_inches="tight", dpi=150)
    plt.close(fig)
    print(f"  [4/4] Salvat: {out}")


# Entry point

def main() -> None:
    parser = argparse.ArgumentParser(description="EDA vizualizări dataset Factual.ro")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top", type=int, default=10, help="Top N cuvinte/surse (implicit 10)")
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Încarc date din: {FACTUAL_JSON}")
    articles = load_data(FACTUAL_JSON)

    label_counts = Counter(a["label"] for a in articles)
    print(f"Articole utilizate: {len(articles):,}  ->  {dict(label_counts)}\n")

    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.grid": False,
        "figure.facecolor": "white",
        "axes.facecolor": "white",
    })

    plot_dashboard(articles, args.output)
    plot_discriminative(articles, args.output)
    plot_top_words(articles, args.output, top_n=args.top)
    plot_sources(articles, args.output, top_n=args.top)

    print(f"\nToate vizualizările salvate în: {args.output}")


if __name__ == "__main__":
    main()
