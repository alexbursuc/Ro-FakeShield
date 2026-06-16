#!/usr/bin/env python3
"""Descopera si salveaza toate URL-urile de articole de pe Veridica.ro.

Veridica foloseste un sitemap-index.xml cu ~65 sub-sitemaps lunare; scriptul parseaza indexul,
descarca fiecare sub-sitemap si scrie src/data/veridica/sitemap/veridica_all_urls.csv.
Rulare: python run_veridica_sitemap.py.
"""

import requests
import pandas as pd
from pathlib import Path
from xml.etree import ElementTree

import advertools as adv
from tqdm import tqdm

project_root = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists()) / "src"
OUTPUT_DIR   = project_root / "data" / "veridica" / "sitemap"
OUTPUT_CSV   = OUTPUT_DIR / "veridica_all_urls.csv"
INDEX_URL    = "https://www.veridica.ro/sitemaps/sitemap-index.xml"

HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/120.0.0.0 Safari/537.36"
    ),
    "Accept-Encoding": "gzip, deflate",
}

# Exclude sitemaps care nu contin articole
EXCLUDE_SITEMAP_PATTERNS = [
    "sitemap-section", "sitemap-pages", "sitemap-events",
    "sitemap-authors", "google_news",
]


def get_monthly_sitemaps() -> list:
    """Parseaza sitemap-index.xml si returneaza URL-urile sub-sitemapurilor lunare."""
    resp = requests.get(INDEX_URL, headers=HEADERS, timeout=30)
    resp.raise_for_status()

    root = ElementTree.fromstring(resp.content)
    ns = {"sm": "http://www.sitemaps.org/schemas/sitemap/0.9"}

    sitemaps = []
    for loc_el in root.findall(".//sm:loc", ns):
        url = loc_el.text.strip()
        if any(pat in url for pat in EXCLUDE_SITEMAP_PATTERNS):
            continue
        sitemaps.append(url)

    return sitemaps


def fetch_sitemap_urls(sitemap_url: str) -> pd.DataFrame:
    """Descarca un sub-sitemap si returneaza DataFrame cu URL-urile."""
    try:
        df = adv.sitemap_to_df(sitemap_url, recursive=False)
        return df if not df.empty else pd.DataFrame()
    except Exception as e:
        print(f"   Eroare la {sitemap_url}: {e}")
        return pd.DataFrame()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 70)
    print("DESCOPERIRE URL-URI VERIDICA.RO")
    print("=" * 70)

    print(f"Parsez indexul: {INDEX_URL}")
    monthly_sitemaps = get_monthly_sitemaps()
    print(f"   -> {len(monthly_sitemaps)} sub-sitemaps lunare găsite")

    all_dfs = []
    with tqdm(total=len(monthly_sitemaps), desc="Sub-sitemaps", unit="sitemap") as pbar:
        for url in monthly_sitemaps:
            df = fetch_sitemap_urls(url)
            if not df.empty:
                all_dfs.append(df)
            pbar.update(1)

    if not all_dfs:
        print("Nu s-au găsit URL-uri!")
        return

    combined = pd.concat(all_dfs, ignore_index=True)
    combined = combined.drop_duplicates(subset=["loc"]).reset_index(drop=True)

    # Exclude versiunile in engleza/rusa
    combined = combined[~combined["loc"].str.contains("/en/|/ru/", na=False)]

    combined.to_csv(OUTPUT_CSV, index=False, encoding="utf-8")
    print(f"\nSalvat: {len(combined)} URL-uri în {OUTPUT_CSV}")

    # Statistici pe sectiuni relevante
    relevant_sections = [
        "/monitor-fake-news/",
        "/fake-news-dezinformare-propaganda/",
        "/teoria-conspiratiei/",
        "/presa-rusa-pro-kremlin/",
        "/investigatie/",
        "/russkii-mir/",
        "/campanii-electorale/",
    ]
    print("\nURL-uri pe secțiuni relevante:")
    relevant_total = 0
    for section in relevant_sections:
        count = combined["loc"].str.contains(section, na=False).sum()
        if count > 0:
            print(f"   {section:48s} -> {count:4d}")
            relevant_total += count

    print(f"\n   {'TOTAL RELEVANT':48s} -> {relevant_total:4d}")
    print(f"   {'TOTAL TOATE SECȚIUNILE':48s} -> {len(combined):4d}")


if __name__ == "__main__":
    main()
