"""Scraper principal pentru Factual.ro: rate limiting configurabil, retry cu exponential backoff,
salvare incrementala si resume (continua de unde a ramas), filtrare URL-uri valide, sesiune keep-alive."""

import time
import json
import hashlib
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
from src.preprocessing.factual.factual_parser import FactualHTMLParser

# Configurare logging (fisierele de log merg in <root>/logs/, nu in sursa)
(ROOT / "logs").mkdir(exist_ok=True)
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler(ROOT / "logs" / "factual_scraping.log", encoding='utf-8'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)


class FactualScraper:
    """Scraper pentru Factual.ro. Suporta ambele formate de articole:
    structured /declaratii/{verdict}-{slug}/ si blog-post /{verdict-description}/."""

    def __init__(
        self,
        csv_path: str,
        output_dir: str = "data/factual/scraped",
        delay: float = 2.0,
        max_retries: int = 3,
        save_every: int = 50,
    ):
        self.csv_path = Path(csv_path)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.delay = delay
        self.max_retries = max_retries
        self.save_every = save_every

        # Parser
        self.parser = FactualHTMLParser()

        # Session HTTP
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': (
                'Mozilla/5.0 (Windows NT 10.0; Win64; x64) '
                'AppleWebKit/537.36 (KHTML, like Gecko) '
                'Chrome/120.0.0.0 Safari/537.36'
            ),
            'Accept': 'text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8',
            'Accept-Language': 'ro-RO,ro;q=0.9,en-US;q=0.8,en;q=0.7',
            # Nu includem 'br' (Brotli) - requests nu il decodeaza automat
            # si returneaza bytes corupti in loc de HTML
            'Accept-Encoding': 'gzip, deflate',
            'DNT': '1',
            'Connection': 'keep-alive',
            'Upgrade-Insecure-Requests': '1',
        })

        # Statistici
        self.stats = {
            'total_urls': 0,
            'successful': 0,
            'failed': 0,
            'skipped': 0,
            'start_time': None,
            'end_time': None,
        }

        # Fisiere de output
        self.output_csv = self.output_dir / 'factual_articles.csv'
        self.output_json = self.output_dir / 'factual_articles.json'
        self.failed_urls_file = self.output_dir / 'failed_urls.txt'
        self.progress_file = self.output_dir / 'scraping_progress.json'

        # Resume capability
        self.existing_data: List[Dict] = []
        self.processed_urls: set = set()
        self._load_existing_data()

        logger.info(f"Scraper inițializat")
        logger.info(f"   Output: {self.output_dir}")
        logger.info(f"    Delay: {self.delay}s | Retries: {self.max_retries}")
        logger.info(f"   Save every: {self.save_every} articole")

    # RESUME

    def _load_existing_data(self):
        """Incarca datele existente pentru resume."""
        if self.output_csv.exists():
            try:
                df = pd.read_csv(self.output_csv)
                self.existing_data = df.to_dict('records')
                self.processed_urls = set(df['url'].tolist())
                logger.info(f"Resume: {len(self.processed_urls)} URL-uri deja procesate")
            except Exception as e:
                logger.warning(f" Nu s-au putut încărca datele existente: {e}")

    # SAVE PROGRESS

    def _save_progress(self, new_articles: List[Dict], force: bool = False):
        """Salveaza progresul incremental."""
        if not new_articles and not force:
            return

        try:
            all_data = self.existing_data + new_articles

            # CSV
            df = pd.DataFrame(all_data)
            df.to_csv(self.output_csv, index=False, encoding='utf-8')

            # JSON backup
            with open(self.output_json, 'w', encoding='utf-8') as f:
                json.dump(all_data, f, ensure_ascii=False, indent=2, default=str)

            # Progress metadata
            progress = {
                'last_update': datetime.now().isoformat(),
                'total_processed': len(all_data),
                'stats': self.stats,
            }
            with open(self.progress_file, 'w', encoding='utf-8') as f:
                json.dump(progress, f, ensure_ascii=False, indent=2)

            logger.info(f"Salvat: {len(all_data)} articole totale")

        except Exception as e:
            logger.error(f"Eroare salvare: {e}")

    # FETCH HTML

    def _fetch_html(self, url: str) -> Optional[str]:
        """Descarca HTML cu retry logic si exponential backoff."""
        for attempt in range(self.max_retries):
            try:
                response = self.session.get(url, timeout=30, allow_redirects=True)

                if response.status_code == 200:
                    response.encoding = 'utf-8'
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
                logger.warning(f"{url}: {e} (retry {attempt+1}/{self.max_retries})")

            if attempt < self.max_retries - 1:
                wait_time = self.delay * (2 ** attempt)
                time.sleep(wait_time)

        return None

    # SCRAPE SINGLE URL

    def scrape_url(self, url: str) -> Optional[Dict]:
        """Scrapeaza un singur URL si returneaza datele parsate."""
        try:
            html = self._fetch_html(url)
            if not html:
                return None

            article_data = self.parser.parse_article(html, url)

            if not article_data.get('extraction_success'):
                logger.warning(f" Extragere incompletă: {url}")

            return article_data

        except Exception as e:
            logger.error(f"Eroare critică: {url}: {e}")
            return None

    # LOAD & FILTER URLS

    def load_urls_from_csv(self) -> List[str]:
        """Incarca si filtreaza STRICT doar URL-uri de articole fact-check."""

        # CSV-ul are header (coloana 'loc') - nu folosi header=None
        df = pd.read_csv(self.csv_path)
        url_col = "loc" if "loc" in df.columns else df.columns[0]
        raw_values = df[url_col].dropna().astype(str).tolist()

        urls = []

        for val in raw_values:
            val = val.strip()

            # trebuie sa fie URL complet
            if not val.startswith("http"):
                continue

            # doar factual.ro
            if "factual.ro" not in val:
                continue

            # elimina pagini non-articol
            forbidden = [
                "/tag/", "/category/", "/autor/", "/about",
                "/aboneaza", "/contact", "/wp-",
                "/feed", "#", "?",
                "/declaratii/2025-live-", "/declaratii/2024-live-",
                "/declaratii/2023-live-",
            ]
            if any(x in val.lower() for x in forbidden):
                continue

            # articole structured (/declaratii/ sau /declaratii-highlight/)
            if "/declaratii/" in val or "/declaratii-highlight/" in val:
                # Exclude paginile de categorie goale (ex: /declaratii/, /declaratii-false/)
                path = val.rstrip("/").split("factual.ro")[-1]
                segments = [s for s in path.split("/") if s]
                if len(segments) >= 2:
                    urls.append(val)
                continue

            slug = val.rstrip("/").split("/")[-1]

            verdict_prefixes = [
                "adevarat-", "fals-", "trunchiat-",
                "continut-", "partial-", "imposibil-",
            ]

            if any(slug.startswith(p) for p in verdict_prefixes):
                urls.append(val)

        # scoate duplicate
        urls = list(set(urls))

        # exclude deja procesate
        new_urls = [u for u in urls if u not in self.processed_urls]

        logger.info(f"Valide articole fact-check: {len(urls)}")
        logger.info(f"Noi de procesat: {len(new_urls)}")

        return new_urls

    # RUN

    def run(self, limit: Optional[int] = None):
        """Ruleaza sitemap_manager-ul complet."""
        logger.info("=" * 70)
        logger.info("PORNIRE SCRAPING FACTUAL.RO")
        logger.info("=" * 70)

        self.stats['start_time'] = datetime.now().isoformat()

        urls = self.load_urls_from_csv()

        if limit:
            urls = urls[:limit]
            logger.info(f" LIMITAT la {limit} URL-uri")

        self.stats['total_urls'] = len(urls)

        if not urls:
            logger.warning(" Nu există URL-uri de procesat!")
            return

        articles: List[Dict] = []
        failed_urls: List[str] = []

        with tqdm(total=len(urls), desc="Scraping", unit="art") as pbar:
            for i, url in enumerate(urls, 1):
                pbar.set_description(f"Art {i}/{len(urls)}")

                article = self.scrape_url(url)

                if article and article.get('extraction_success'):
                    # Salvam DOAR articolele cu titlu + continut + data
                    articles.append(article)
                    self.stats['successful'] += 1
                else:
                    failed_urls.append(url)
                    self.stats['failed'] += 1
                    if article and article.get('processing_errors'):
                        logger.debug(f" Skip {url}: {article['processing_errors']}")

                pbar.set_postfix({
                    '': self.stats['successful'],
                    '': self.stats['failed'],
                })

                # Salvare incrementala
                if len(articles) > 0 and len(articles) % self.save_every == 0:
                    self._save_progress(articles)

                # Rate limiting
                time.sleep(self.delay)
                pbar.update(1)

        # Salvare finala
        logger.info("Salvare finală...")
        self._save_progress(articles, force=True)

        # URL-uri esuate
        if failed_urls:
            with open(self.failed_urls_file, 'w', encoding='utf-8') as f:
                f.write('\n'.join(failed_urls))
            logger.info(f"{len(failed_urls)} URL-uri eșuate salvate")

        self.stats['end_time'] = datetime.now().isoformat()
        self._print_report()

    # REPORT

    def _print_report(self):
        """Afiseaza raportul final."""
        total = self.stats['successful'] + self.stats['failed']
        rate = (self.stats['successful'] / total * 100) if total > 0 else 0

        logger.info("")
        logger.info("=" * 70)
        logger.info("RAPORT FINAL")
        logger.info("=" * 70)
        logger.info(f"  Succes: {self.stats['successful']}")
        logger.info(f"  Eșuate: {self.stats['failed']}")
        logger.info(f"  Total:  {total}")
        logger.info(f"  Rata:   {rate:.1f}%")

        if self.stats['start_time'] and self.stats['end_time']:
            start = datetime.fromisoformat(self.stats['start_time'])
            end = datetime.fromisoformat(self.stats['end_time'])
            logger.info(f"   Timp:   {end - start}")

        logger.info(f"\n  CSV:    {self.output_csv}")
        logger.info(f"  JSON:   {self.output_json}")
        if self.failed_urls_file.exists():
            logger.info(f"  Failed: {self.failed_urls_file}")
        logger.info("=" * 70)

