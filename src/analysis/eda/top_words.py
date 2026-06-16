#!/usr/bin/env python3
"""
Top 10 cuvinte per label si overall din dataset-ul Factual.ro.

Utilizare:
    python src/analysis/eda/top_words.py
    python src/analysis/eda/top_words.py --top 20 --output src/analysis/output/
"""

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

# Cai
PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(PROJECT_ROOT))

from src.training.config import LABEL_NORMALIZATION, FACTUAL_JSON

DEFAULT_OUTPUT = PROJECT_ROOT / "src" / "analysis" / "output" / "dataset" / "top_words"

# Stopwords romana
RO_STOPWORDS = {
    "un", "o", "cel", "cea", "cei", "cele", "al", "ai", "ale","are","există", "dintre", "arată","aceste", "mare","multe","alte","ceea",
    "unui", "unei", "unor", "unii", "unele","decât","face","unui","două","fiind", "asemenea", "precum","așa","asupra","împotriva","unde","faptul",
    "eu", "tu", "el", "ea", "noi", "voi", "ei", "ele","româniei",
    "meu", "mea", "mei", "tale", "lui", "ei", "nostru", "noastră",
    "voastră", "lor",
    "îmi", "îți", "îi", "ne", "vă", "le", "se", "mi", "ti", "i",
    "mă", "te", "îl",
    "și", "sau", "dar", "că", "dacă", "când", "cum", "care", "ce",
    "în", "la", "de", "pe", "cu", "din", "pentru", "prin", "despre",
    "între", "după", "înainte", "față", "lângă", "contra",
    "până", "fără", "sub", "peste", "spre", "către",
    "deoarece", "fiindcă", "întrucât", "deși", "totuși",
    "deci", "astfel", "mai", "mult", "puțin", "atât",
    "fie", "nici", "ori",
    "este", "sunt", "era", "erau", "fost", "fi", "fii", "fiu",
    "ești", "e", "suntem", "sunteți",
    "a", "au", "am", "ai", "ați", "ar", "aș",
    "va", "vor", "voi", "vei", "vom", "veți",
    "poate", "pot", "putem", "puteți",
    "trebuie", "trebuia",
    "se", "să", "nu", "da", "ba",
    "aici", "acolo", "acum", "atunci", "ieri", "azi", "mâine",
    "deja", "încă", "doar", "chiar", "tocmai", "aproape",
    "foarte", "destul", "prea", "cât", "câte",
    "acesta", "aceasta", "acestea", "aceștia", "acest", "această",
    "acel", "acea", "acei", "acele",
    "tot", "toți", "toate", "toată", "orice", "oricare", "oricine",
    "nimeni", "nimic", "cineva", "ceva", "nicio", "niciun",
    "mii", "sute", "milioane", "miliarde",
    "an", "ani", "luni", "luna", "zile", "zi", "ora", "ore",
    "iar", "însă", "ci",
    "din", "loc", "parte", "fel",
    "conform", "potrivit", "privind", "referitor",
    "le", "li", "ni", "vi", "si", "sa",
    "no", "nr", "etc", "vs",
    "fost", "avut", "spus", "făcut", "dat", "luat",
    "intr", "intre", "într",
}


def clean_text(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"[^a-záàâăéèêîíóòôúùûșțşţ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def get_words(text: str) -> list[str]:
    return [
        w for w in clean_text(text).split()
        if len(w) >= 3 and w not in RO_STOPWORDS
    ]


def load_groups(json_path: Path) -> dict[str, list[str]]:
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    groups: dict[str, list[str]] = {"ALL": [], "REAL": [], "PARTIAL": [], "FALS": []}

    for article in data:
        text = article.get("full_text", "") or ""
        if len(text) < 500:
            continue
        label_3class = LABEL_NORMALIZATION.get(article.get("label", ""))
        if label_3class is None:
            continue
        words = get_words(text)
        groups["ALL"].extend(words)
        groups[label_3class].extend(words)

    return groups


def format_results(groups: dict[str, list[str]], top_n: int) -> str:
    label_titles = {
        "ALL":     "Toate articolele (ALL)",
        "REAL":    "Articole ADEVĂRAT (REAL)",
        "PARTIAL": "Articole PARȚIAL (PARTIAL)",
        "FALS":    "Articole FALS (FALS)",
    }

    lines = []
    lines.append(f"TOP {top_n} CUVINTE PE LABEL - Dataset Factual.ro")
    lines.append("=" * 50)

    for label, words in groups.items():
        counter = Counter(words)
        top = counter.most_common(top_n)
        article_count = len([w for w in words]) // max(1, sum(1 for _ in words) // max(len(words), 1))

        lines.append("")
        lines.append(f"[ {label_titles[label]} ]")
        lines.append(f"  Total cuvinte (după filtrare): {len(words):,}")
        lines.append("-" * 40)
        for rank, (word, count) in enumerate(top, 1):
            lines.append(f"  {rank:>2}. {word:<25} {count:>6,}")

    return "\n".join(lines)


def save_csv(groups: dict[str, list[str]], top_n: int, output_dir: Path) -> None:
    import csv

    csv_path = output_dir / "top_words.csv"
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["label", "rank", "word", "count"])
        for label, words in groups.items():
            counter = Counter(words)
            for rank, (word, count) in enumerate(counter.most_common(top_n), 1):
                writer.writerow([label, rank, word, count])

    print(f"CSV salvat: {csv_path}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Top N cuvinte per label din dataset-ul Factual.ro"
    )
    parser.add_argument("--top", type=int, default=10, help="Număr de cuvinte top (implicit: 10)")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=True)

    print(f"Încarc articolele din: {FACTUAL_JSON}")
    groups = load_groups(FACTUAL_JSON)

    for label, words in groups.items():
        print(f"  [{label}] {len(words):,} cuvinte din {len(set(words)):,} unice")

    # Afisare in terminal
    print()
    report = format_results(groups, args.top)
    print(report)

    # Salvare .txt
    txt_path = args.output / "top_words.txt"
    with open(txt_path, "w", encoding="utf-8") as f:
        f.write(report)
    print(f"\nRaport salvat: {txt_path}")

    # Salvare .csv
    save_csv(groups, args.top, args.output)


if __name__ == "__main__":
    main()
