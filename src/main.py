# from src.preprocessing.news_extract_manager import quick_test_extraction, extract_from_csv, RecorderExtractor

from src.sitemap_manager.sitemap_manager import create_site_config, UniversalSitemapMonitor
import argparse
import sys
from pathlib import Path

import json
from collections import Counter

sys.path.insert(0, str(Path(__file__).parent))





if __name__ == "__main__":
    with open('data/factual/scraped/factual_articles.json') as f:
        data = json.load(f)
    print('Labels:', Counter(r['label'] for r in data))
    print('Domains:', Counter(r['domain'] for r in data))


    # # Exemplu 1: Monitor pentru un singur site (Recorder.ro)
    # print("=" * 60)
    # print("Monitor pentru Recorder.ro")
    # print("=" * 60)
    #
    # recorder_monitor = UniversalSitemapMonitor()
    # recorder_result = recorder_monitor.incremental_update()


    # # Exemplu 2: Monitor pentru Factual
    # print("\n" + "=" * 60)
    # print("Monitor pentru Factual")
    # print("=" * 60)
    #
    # factual_config = create_site_config(
    #     site_name="Factual",
    #     base_url="https://www.factual.ro"
    # )
    #
    # factual_monitor = UniversalSitemapMonitor(factual_config)
    # factual_result = factual_monitor.incremental_update()

    # # # Exemplu 2: Monitor pentru Rador
    # print("\n" + "=" * 60)
    # print("Monitor pentru Rador")
    # print("=" * 60)
    #
    # factual_config = create_site_config(
    #     site_name="Rador",
    #     base_url="https://www.rador.ro"
    # )
    #
    # factual_monitor = UniversalSitemapMonitor(factual_config)
    # factual_result = factual_monitor.incremental_update()
    #
    # # Exemplu 3: Monitor multi-site
    # print("\n" + "=" * 60)
    # print("Monitor Multi-Site")
    # print("=" * 60)
    #
    # multi_config = [
    #     create_site_config("Recorder.ro", "https://recorder.ro"),
    #     create_site_config("Digi24", "https://www.digi24.ro"),
    #     create_site_config("HotNews", "https://www.hotnews.ro")
    # ]
    #
    # multi_monitor = MultiSiteMonitor(multi_config)
    # multi_results = multi_monitor.update_all_sites()





    # csv_path = 'preprocessing/recorder/recorder_all_urls.csv'
    # sample_size = 50
    #
    # print(f"EXTRACTOR - BERT FAKE NEWS DETECTION")
    # print(f"CSV: {csv_path}")
    # print(f"Sample: {sample_size} articole")
    # print("=" * 70)
    #
    # # Test rapid pentru verificare
    # quick_test_extraction(csv_path, 2)
    #
    # # Extragere completa
    # print(f"\nINCEPE EXTRAGEREA COMPLETA")
    #
    # df = extract_from_csv(
    #     csv_path=csv_path,
    #     output_dir=f"dataset_{datetime.now().strftime('%Y%m%d_%H%M')}",
    #     sample_size=sample_size,
    #     categories=None  # Toate categoriile
    # )
    #
    # if not df.empty:
    #     print(f"\nDATASET CREAT CU SUCCES!")
    #     print(f"Total articole: {len(df)}")
    #     print(f"Rate de succes: {(df['extraction_success'].sum() / len(df)) * 100:.1f}%")
    #     print(f"Categorii: {df['category'].nunique()}")
    #     print(f"Autori: {df['author'].nunique()}")
    #     print(f"\nDataset gata pentru antrenarea BERT!")
    # else:
    #     print(f"\nNu s-au putut extrage articole")

