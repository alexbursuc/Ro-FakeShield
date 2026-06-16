"""Scraper pentru Veridica.ro: extrage articolele din sectiunile de dezinformare/fact-check
(monitor-fake-news, fake-news-dezinformare-propaganda, teoria-conspiratiei, presa pro-Kremlin,
russkii-mir, investigatie), etichetate DEZINFORMARE, respectiv INVESTIGATIE pentru /investigatie/."""

import time
import json
import logging
import requests
import pandas as pd
from pathlib import Path
from datetime import datetime
from typing import List, Dict, Optional

from tqdm import tqdm

import sys
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))
from src.preprocessing.veridica.veridica_parser import VeridicaHTMLParser, URL_SECTION_LABELS, IRRELEVANT_SECTIONS

(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - %(message)s",
    handlers=[
        logging.FileHandler(ROOT / "logs" / "veridica_scraping.log", encoding="utf-8"),
        logging.StreamHandler(),
    ],
)
logger = logging.getLogger(__name__)

# Sectiuni relevante (path fragments)
RELEVANT_SECTIONS = [s for s, _, _ in URL_SECTION_LABELS]


class VeridicaScraper:

    def __init__(
        self,
        csv_path: str,
        output_dir: str = "data/veridica/scraped",
        delay: float = 2.0,
        max_retries: int = 3,
        save_every: int = 50,
    ):
        self.csv_path   = Path(csv_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.delay       = delay
        self.max_retries = max_retries
        self.save_every  = save_every

        self.parser = VeridicaHTMLParser()

        self.session = requests.Session()
        self.session.headers.update({
            "User-Agent": (
                "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept":          "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
            "Accept-Language": "ro-RO,ro;q=0.9,en-US;q=0.8,en;q=0.7",
            # Fara 'br' (Brotli) - requests nu il decodeaza automat
            "Accept-Encoding": "gzip, deflate",
            "DNT":             "1",
            "Connection":      "keep-alive",
        })

        self.stats = {
            "total_urls": 0,
            "successful": 0,
            "failed":     0,
            "start_time": None,
            "end_time":   None,
        }

        self.output_csv      = self.output_dir / "veridica_articles.csv"
        self.output_json     = self.output_dir / "veridica_articles.json"
        self.failed_urls_file= self.output_dir / "failed_urls.txt"
        self.progress_file   = self.output_dir / "scraping_progress.json"

        self.existing_data: List[Dict] = []
        self.processed_urls: set = set()
        self._load_existing_data()

        logger.info("Veridica Scraper inițializat")
        logger.info(f"   Output: {self.output_dir}")
        logger.info(f"    Delay: {self.delay}s | Retries: {self.max_retries}")

    # RESUME

    def _load_existing_data(self):
        if self.output_csv.exists():
            try:
                df = pd.read_csv(self.output_csv)
                self.existing_data  = df.to_dict("records")
                self.processed_urls = set(df["url"].tolist())
                logger.info(f"Resume: {len(self.processed_urls)} URL-uri deja procesate")
            except Exception as e:
                logger.warning(f" Nu s-au putut încărca datele existente: {e}")

    # SAVE

    def _save_progress(self, new_articles: List[Dict], force: bool = False):
        if not new_articles and not force:
            return
        try:
            all_data = self.existing_data + new_articles
            df = pd.DataFrame(all_data)
            df.to_csv(self.output_csv, index=False, encoding="utf-8")
            with open(self.output_json, "w", encoding="utf-8") as f:
                json.dump(all_data, f, ensure_ascii=False, indent=2, default=str)
            with open(self.progress_file, "w", encoding="utf-8") as f:
                json.dump(
                    {"last_update": datetime.now().isoformat(),
                     "total_processed": len(all_data),
                     "stats": self.stats},
                    f, ensure_ascii=False, indent=2,
                )
            logger.info(f"Salvat: {len(all_data)} articole totale")
        except Exception as e:
            logger.error(f"Eroare salvare: {e}")

    # FETCH

    def _fetch_html(self, url: str) -> Optional[str]:
        for attempt in range(self.max_retries):
            try:
                response = self.session.get(url, timeout=30, allow_redirects=True)
                if response.status_code == 200:
                    response.encoding = "utf-8"
                    return response.text
                elif response.status_code == 404:
                    logger.warning(f" 404: {url}")
                    return None
                elif response.status_code == 429:
                    wait = self.delay * (4 ** attempt)
                    logger.warning(f" 429 Rate limited. Aștept {wait:.0f}s...")
                    time.sleep(wait)
                else:
                    logger.warning(f" HTTP {response.status_code}: {url}")
            except requests.exceptions.Timeout:
                logger.warning(f" Timeout {url} (retry {attempt+1}/{self.max_retries})")
            except requests.exceptions.ConnectionError:
                logger.warning(f"Connection error {url} (retry {attempt+1}/{self.max_retries})")
            except Exception as e:
                logger.warning(f"{url}: {e}")

            if attempt < self.max_retries - 1:
                time.sleep(self.delay * (2 ** attempt))

        return None

    # SCRAPE SINGLE URL

    def scrape_url(self, url: str) -> Optional[Dict]:
        try:
            html = self._fetch_html(url)
            if not html:
                return None
            return self.parser.parse_article(html, url)
        except Exception as e:
            logger.error(f"Eroare critică {url}: {e}")
            return None

    # LOAD & FILTER URLS

    def load_urls_from_csv(self) -> List[str]:
        """Incarca si filtreaza doar URL-uri din sectiunile relevante."""
        df = pd.read_csv(self.csv_path)
        url_col = "loc" if "loc" in df.columns else df.columns[0]
        raw = df[url_col].dropna().astype(str).tolist()

        urls = []
        for val in raw:
            val = val.strip()
            if not val.startswith("http"):
                continue
            if "veridica.ro" not in val:
                continue
            # Exclude versiunile in engleza/rusa
            if "/en/" in val or "/ru/" in val:
                continue
            # Exclude sectiunile irelevante
            if any(s in val for s in IRRELEVANT_SECTIONS):
                continue
            # Pastreaza doar sectiunile relevante
            if not any(s in val for s in RELEVANT_SECTIONS):
                continue
            # Cel putin 2 segmente de path (exclude paginile de categorie goale)
            path = val.rstrip("/").split("veridica.ro")[-1]
            if len([s for s in path.split("/") if s]) < 2:
                continue
            urls.append(val)

        urls = list(set(urls))
        new_urls = [u for u in urls if u not in self.processed_urls]

        logger.info(f"URL-uri relevante: {len(urls)}")
        logger.info(f"Noi de procesat: {len(new_urls)}")
        return new_urls

    # RUN

    def run(self, limit: Optional[int] = None):
        logger.info("=" * 70)
        logger.info("PORNIRE SCRAPING VERIDICA.RO")
        logger.info("=" * 70)

        self.stats["start_time"] = datetime.now().isoformat()
        urls = self.load_urls_from_csv()

        if limit:
            urls = urls[:limit]
            logger.info(f" LIMITAT la {limit} URL-uri")

        self.stats["total_urls"] = len(urls)
        if not urls:
            logger.warning(" Nu există URL-uri de procesat!")
            return

        articles:     List[Dict] = []
        failed_urls:  List[str]  = []

        with tqdm(total=len(urls), desc="Scraping", unit="art") as pbar:
            for i, url in enumerate(urls, 1):
                pbar.set_description(f"Art {i}/{len(urls)}")
                article = self.scrape_url(url)

                if article and article.get("extraction_success"):
                    articles.append(article)
                    self.stats["successful"] += 1
                else:
                    failed_urls.append(url)
                    self.stats["failed"] += 1
                    if article and article.get("processing_errors"):
                        logger.debug(f" Skip {url}: {article['processing_errors']}")

                pbar.set_postfix({"": self.stats["successful"], "": self.stats["failed"]})

                if len(articles) > 0 and len(articles) % self.save_every == 0:
                    self._save_progress(articles)

                time.sleep(self.delay)
                pbar.update(1)

        logger.info("Salvare finală...")
        self._save_progress(articles, force=True)

        if failed_urls:
            with open(self.failed_urls_file, "w", encoding="utf-8") as f:
                f.write("\n".join(failed_urls))
            logger.info(f"{len(failed_urls)} URL-uri eșuate salvate")

        self.stats["end_time"] = datetime.now().isoformat()
        self._print_report()

    # REPORT

    def _print_report(self):
        total = self.stats["successful"] + self.stats["failed"]
        rate  = (self.stats["successful"] / total * 100) if total > 0 else 0
        logger.info("")
        logger.info("=" * 70)
        logger.info("RAPORT FINAL VERIDICA.RO")
        logger.info("=" * 70)
        logger.info(f"  Succes: {self.stats['successful']}")
        logger.info(f"  Eșuate: {self.stats['failed']}")
        logger.info(f"  Total:  {total}")
        logger.info(f"  Rata:   {rate:.1f}%")
        if self.stats["start_time"] and self.stats["end_time"]:
            start = datetime.fromisoformat(self.stats["start_time"])
            end   = datetime.fromisoformat(self.stats["end_time"])
            logger.info(f"   Timp:   {end - start}")
        logger.info(f"\n  CSV:    {self.output_csv}")
        logger.info(f"  JSON:   {self.output_json}")
        logger.info("=" * 70)
