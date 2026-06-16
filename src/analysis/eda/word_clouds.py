#!/usr/bin/env python3
"""Word clouds din dataset-ul Factual.ro: cate o imagine pentru toate articolele si pe clase
(REAL / PARTIAL / FALS). Rulare: python src/analysis/eda/word_clouds.py [--output DIR]."""

import argparse
import json
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Cai
PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.config import LABEL_NORMALIZATION, FACTUAL_JSON

DEFAULT_OUTPUT = PROJECT_ROOT / "src" / "analysis" / "output" / "dataset" / "wordclouds"

# Stopwords romana
# Sursa: compilat manual din cele mai frecvente cuvinte functionale romanesti
RO_STOPWORDS = {
    # Articole si pronume
    "un", "o", "cel", "cea", "cei", "cele", "al", "ai", "ale",
    "unui", "unei", "unor", "unii", "unele",
    "eu", "tu", "el", "ea", "noi", "voi", "ei", "ele",
    "meu", "mea", "mei", "tale", "lui", "ei", "nostru", "noastră", "noştri",
    "voastră", "voştri", "lor",
    "îmi", "îți", "îi", "ne", "vă", "le", "se", "mi", "ti", "i",
    "mă", "te", "îl", "o",
    # Prepozitii si conjunctii
    "și", "sau", "dar", "că", "dacă", "când", "cum", "care", "ce",
    "în", "la", "de", "pe", "cu", "din", "pentru", "prin", "despre",
    "între", "după", "înainte", "asupra", "față", "lângă", "contra","dintre",
    "până", "fără", "sub", "peste", "spre", "către",
    "că", "deoarece", "fiindcă", "întrucât", "deși", "totuși",
    "deci", "astfel", "prin urmare", "mai", "mult", "puțin", "atât",
    "fie", "nici", "ori", "nici", "atât","un", "o", "cel", "cea", "cei", "cele", "al", "ai", "ale","are","există", "dintre", "arată","aceste", "mare","multe","alte","ceea",
    "unui", "unei", "unor", "unii", "unele","decât","face","unui","două","fiind", "asemenea", "precum","așa","asupra","împotriva","unde","faptul",
    "eu", "tu", "el", "ea", "noi", "voi", "ei", "ele","româniei",
    # Verbe auxiliare si copulativ
    "este", "sunt", "era", "erau", "fost", "fi", "fii", "fiu",
    "este", "ești", "e", "suntem", "sunteți",
    "a", "au", "am", "ai", "ați", "ar", "aș", "ați",
    "va", "vor", "voi", "vei", "vom", "veți",
    "poate", "pot", "putem", "puteți", "pot",
    "trebuie", "poate", "trebuia","există" ,
    "se", "să", "nu", "da", "ba", "are",
    # Adverbe frecvente
    "aici", "acolo", "acum", "atunci", "ieri", "azi", "mâine",
    "deja", "încă", "doar", "chiar", "tocmai", "aproape",
    "foarte", "destul", "prea", "atât", "cât", "câte",
    "acesta", "aceasta", "acestea", "aceștia", "acest", "această",
    "acel", "acea", "acei", "acele", "acel",
    "tot", "toți", "toate", "toată", "orice", "oricare", "oricine",
    "nimeni", "nimic", "cineva", "ceva", "nicio", "niciun",
    # Cifre ca text si unitati
    "mii", "sute", "milioane", "miliarde",
    "an", "ani", "luni", "luna", "zile", "zi", "ora", "ore",
    # Cuvinte foarte frecvente in articole de stiri
    "care", "că", "când", "cum", "unde", "cine", "cât", "câți","mare",
    "iar", "însă", "ci", "ba", "fie", "ori",
    "din", "din", "față", "urma", "loc", "parte", "fel",
    "conform", "potrivit", "privind", "referitor", "legătură",
    "domnul", "doamna", "domniei",
    # Cuvinte scurte generice
    "le", "li", "ne", "ni", "va", "vi", "si", "sa",
    "cel", "cea", "cei", "cele",
    "no", "nr", "etc", "vs",
}

# Configurare vizuala per label
LABEL_CONFIG = {
    "ALL":     {"title": "Toate articolele",         "colormap": "viridis",  "bg": "white"},
    "REAL":    {"title": "Articole ADEVĂRAT (REAL)", "colormap": "Greens",   "bg": "white"},
    "PARTIAL": {"title": "Articole PARȚIAL",         "colormap": "Oranges",  "bg": "white"},
    "FALS":    {"title": "Articole FALS",            "colormap": "Reds",     "bg": "white"},
}


# Functii

def load_texts_by_label(json_path: Path) -> dict[str, list[str]]:
    """Incarca textele articolelor grupate pe label normalizat."""
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    groups: dict[str, list[str]] = {"ALL": [], "REAL": [], "PARTIAL": [], "FALS": []}

    for article in data:
        text = article.get("full_text", "") or ""
        if len(text) < 500:
            continue

        raw_label = article.get("label", "")
        label_3class = LABEL_NORMALIZATION.get(raw_label)
        if label_3class is None:
            continue

        groups["ALL"].append(text)
        groups[label_3class].append(text)

    return groups


def clean_text(text: str) -> str:
    """Normalizare text: lowercase, elimina cifre si semne de punctuatie."""
    text = text.lower()
    # Elimina URL-uri
    text = re.sub(r"https?://\S+", " ", text)
    # Elimina cifre si caractere speciale (pastreaza literele romane)
    text = re.sub(r"[^a-záàâăéèêîíóòôúùûșțşţ\s]", " ", text)
    # Colapseaza spatii multiple
    text = re.sub(r"\s+", " ", text).strip()
    return text


def build_word_cloud(texts: list[str], colormap: str, bg_color: str) -> WordCloud:
    """Construieste un WordCloud din lista de texte."""
    combined = " ".join(clean_text(t) for t in texts)

    wc = WordCloud(
        width=1600,
        height=900,
        background_color=bg_color,
        colormap=colormap,
        stopwords=RO_STOPWORDS,
        max_words=150,
        min_word_length=3,
        collocations=False,     # evita bigrame automate
        prefer_horizontal=0.85,
    ).generate(combined)

    return wc


def save_word_clouds(output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Încarc articolele din: {FACTUAL_JSON}")
    groups = load_texts_by_label(FACTUAL_JSON)

    for label, texts in groups.items():
        if not texts:
            print(f"  [{label}] Niciun text - sărit.")
            continue

        cfg = LABEL_CONFIG[label]
        print(f"  [{label}] {len(texts)} articole -> generez word cloud...")

        wc = build_word_cloud(texts, cfg["colormap"], cfg["bg"])

        fig, ax = plt.subplots(figsize=(16, 9), dpi=150)
        ax.imshow(wc, interpolation="bilinear")
        ax.axis("off")
        ax.set_title(cfg["title"], fontsize=22, fontweight="bold", pad=16)

        out_path = output_dir / f"wordcloud_{label}.png"
        fig.savefig(out_path, bbox_inches="tight", dpi=150)
        plt.close(fig)
        print(f"  [{label}] Salvat: {out_path}")

    print(f"\nWord clouds salvate în: {output_dir}")


# Entry point

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generare word clouds din dataset-ul Factual.ro"
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_OUTPUT,
        help=f"Director output (implicit: {DEFAULT_OUTPUT})",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    save_word_clouds(args.output)


if __name__ == "__main__":
    main()
