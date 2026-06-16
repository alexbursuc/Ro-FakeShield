import logging
import re
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd
import requests

import sys
ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))
from src.constants.truth_barometer_factual import BarometerTruthFactual  # noqa: E402

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

warnings.filterwarnings('ignore', category=UserWarning)


@dataclass
class FactualArticle:
    """
    Structura de date pentru un articol de pe Factual.ro
    """
    # Identificatori
    url: str
    content_hash: str
    extraction_timestamp: str

    # Continut principal pentru BERT
    title: str
    context: str
    input_statement: str
    fact: str
    similar_fact: Optional[str]
    output_statement: str


    # Metadata jurnalistica
    author: Optional[str]
    publish_date: Optional[str]
    description: Optional[str]
    domain: Optional[str]
    subcategory: Optional[str]
    source: Optional[str]
    tags: List[str]

    # Features pentru detectia fake news
    word_count: int
    sentence_count: int
    paragraph_count: int
    avg_sentence_length: float
    avg_word_length: float

    # Analiza stilistica (importante pentru BERT features)
    reading_ease_score: float
    reading_grade_level: float
    lexical_diversity: float  # Type-Token Ratio

    # Features de credibilitate
    has_quotes: bool
    quote_count: int
    source_mentions: List[str]
    source_count: int
    external_links_count: int

    # Analiza emotionala/senzationala
    emotional_words_count: int
    sensational_words_count: int
    caps_word_ratio: float
    exclamation_count: int
    question_count: int

    # Entitati si structura
    named_entities: List[Dict[str, str]]  # {"text": "Iohannis", "label": "PERSON"}
    person_mentions: List[str]
    organization_mentions: List[str]
    location_mentions: List[str]

    # Metadata tehnice
    html_structure_score: float  # Calitatea structurii HTML
    image_count: int
    video_count: int
    processing_errors: List[str]
    extraction_success: bool


def get_factual_values():
    return [
        value
        for key, value in BarometerTruthFactual.__dict__.items()
        if not key.startswith("__") and isinstance(value, str)
    ]

def is_article_verified(url: str):
    factual_values = get_factual_values()
    for factual in factual_values:
        if factual in url:
            return True
    return False


def validate_url(url: str):
    regex = re.compile(
        r'^(?:http|ftp)s?://'  # http:// or https://
        r'(?:(?:[A-Z0-9](?:[A-Z0-9-]{0,61}[A-Z0-9])?\.)+(?:[A-Z]{2,6}\.?|[A-Z0-9-]{2,}\.?)|'  # domain...
        r'localhost|'  # localhost...
        r'\d{1,3}\.\d{1,3}\.\d{1,3}\.\d{1,3})'  # ...or ip
        r'(?::\d+)?'  # optional port
        r'(?:/?|[/?]\S+)$', re.IGNORECASE)
    if re.match(regex, url) is not None:
        if is_article_verified(url):
            return True
    print('URL invalid --> ', url)



class FactualArticleExtractor:
    """
    Clasa pentru extragerea datelor din articolele de pe Factual.ro
    """

    def __init__(self, delay=1):
        """
        Initializeaza extractorul

        Args:
            delay (int): Intarzierea intre cereri in secunde
        """
        self.BASE_DIR_FACTUAL = ROOT / "src"
        self.factual_urls_path_csv = self.BASE_DIR_FACTUAL / "data" / "factual" / "sitemap" / "factual_all_urls.csv"

        self.delay = delay
        self.session = requests.Session()
        self.session.headers.update({
            'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/91.0.4472.124 Safari/537.36'
        })

        # Lista pentru a stoca toate articolele extrase
        self.articles = []

    def count_valid_urls(self):

        valid_urls = 0
        if not self.factual_urls_path_csv.exists():
            print(f"Fișierul nu există: {self.factual_urls_path_csv}")
            return 0
        try:

            df = pd.read_csv(self.factual_urls_path_csv)

            if df.empty:
                print("Fișierul este gol.")
                return 0

            url_column = df.columns[0]
            total_urls = len(df[url_column])

            for i, url in enumerate(df[url_column], start=1):
                if is_article_verified(url):
                    valid_urls = valid_urls + 1
                continue
            print('Numar total de url uri --> ', total_urls)
            print('Numar total de url uri valide --> ', valid_urls)
        except Exception as e:
            print(f"Eroare la citirea fișierului: {e}")







# Exemplu de utilizare
if __name__ == "__main__":

    # html = test()

    extractor = FactualArticleExtractor()
    extractor.count_valid_urls()
    # with open('html.html', 'w+', encoding='utf-8') as f:
    #     f.write(html)