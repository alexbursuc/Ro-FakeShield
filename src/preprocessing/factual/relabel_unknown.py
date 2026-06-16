#!/usr/bin/env python3
"""relabel_unknown.py - re-eticheteaza articolele cu label=UNKNOWN din factual_articles.json.

Strategia: refetch HTML pentru fiecare articol UNKNOWN si extrage verdictul din img.barometru-card
(fix adaugat in factual_parser.py). Rulare: python relabel_unknown.py [--limit N --delay S].
"""

import time
import json
import argparse
import logging
import requests
import pandas as pd
from pathlib import Path
from collections import Counter

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s")
logger = logging.getLogger(__name__)

import sys
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))
project_root = ROOT / "src"  # datele sunt sub src/data/
from src.preprocessing.factual.factual_parser import FactualHTMLParser

DATA_JSON = project_root / "data" / "factual" / "scraped" / "factual_articles.json"
DATA_CSV  = project_root / "data" / "factual" / "scraped" / "factual_articles.csv"


def fetch_html(session: requests.Session, url: str, delay: float) -> str:
    for attempt in range(3):
        try:
            r = session.get(url, timeout=20, allow_redirects=True)
            if r.status_code == 200:
                r.encoding = "utf-8"
                return r.text
            elif r.status_code == 404:
                return ""
        except Exception as e:
            logger.warning(f"  Attempt {attempt+1}/3 failed for {url}: {e}")
        if attempt < 2:
            time.sleep(delay * (2 ** attempt))
    return ""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--delay", type=float, default=1.5)
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    # Load existing data
    with open(DATA_JSON, encoding="utf-8") as f:
        data = list(json.load(f))

    unknowns_idx = [i for i, r in enumerate(data) if r.get("label") == "UNKNOWN"]
    logger.info(f"Total articole: {len(data)}")
    logger.info(f"UNKNOWN de re-etichetat: {len(unknowns_idx)}")

    if args.limit:
        unknowns_idx = unknowns_idx[:args.limit]
        logger.info(f"Limitat la: {len(unknowns_idx)}")

    session = requests.Session()
    session.headers.update({
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept-Encoding": "gzip, deflate",
    })

    html_parser = FactualHTMLParser()
    relabeled = 0
    still_unknown = 0
    label_counts: Counter = Counter()

    for n, idx in enumerate(unknowns_idx, 1):
        record = data[idx]
        url    = record["url"]

        if n % 50 == 0:
            logger.info(f"  Progress: {n}/{len(unknowns_idx)} | re-etichetat: {relabeled}")

        html = fetch_html(session, url, args.delay)
        if not html:
            still_unknown += 1
            time.sleep(args.delay)
            continue

        # Extrage doar verdictul (fara a re-parsa tot articolul)
        from bs4 import BeautifulSoup
        soup = BeautifulSoup(html, "lxml")

        # Build minimal jsonld for verdict extractor
        jsonld = html_parser._extract_jsonld(soup)
        new_label = html_parser._extract_verdict(soup, url, jsonld)

        if new_label and new_label != "UNKNOWN":
            data[idx]["label"] = new_label
            relabeled += 1
            label_counts[new_label] += 1
        else:
            still_unknown += 1

        time.sleep(args.delay)

    # Save updated data
    logger.info(f"\nRe-etichetat: {relabeled} | Rămas UNKNOWN: {still_unknown}")
    logger.info(f"Distribuție label-uri noi: {dict(label_counts)}")

    with open(DATA_JSON, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, default=str)

    df = pd.DataFrame(data)
    df.to_csv(DATA_CSV, index=False, encoding="utf-8")

    logger.info(f"Salvat: {DATA_JSON}")

    # Final distribution
    all_labels = Counter(r.get("label", "UNKNOWN") for r in data)
    logger.info("\nDistribuție finală label-uri:")
    for label, count in all_labels.most_common():
        logger.info(f"  {label:35s}: {count}")


if __name__ == "__main__":
    main()
