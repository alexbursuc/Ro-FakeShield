#!/usr/bin/env python3
"""Rulare scraping Veridica.ro.

Utilizare: python run_veridica_scraping.py [--test | --limit N | --delay S]
(fara argumente = toate articolele, cu confirmare).
"""

import argparse
import sys
from pathlib import Path

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))
project_root = ROOT / "src"  # datele sunt sub src/data/

from src.preprocessing.veridica.veridica_scraper import VeridicaScraper


def main():
    parser = argparse.ArgumentParser(
        description="Scraper pentru articole Veridica.ro",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Exemple:
  %(prog)s --test                 # Test pe 10 articole
  %(prog)s --limit 100            # Primele 100 articole
  %(prog)s --delay 3 --limit 50   # 50 articole, 3s delay
  %(prog)s                        # Toate articolele (cu confirmare)
        """,
    )

    default_csv = str(
        project_root / "data" / "veridica" / "sitemap" / "veridica_all_urls.csv"
    )
    default_out = str(project_root / "data" / "veridica" / "scraped")

    parser.add_argument("--csv",        type=str,   default=default_csv)
    parser.add_argument("--output",     type=str,   default=default_out)
    parser.add_argument("--delay",      type=float, default=2.0)
    parser.add_argument("--retries",    type=int,   default=3)
    parser.add_argument("--save-every", type=int,   default=50)
    parser.add_argument("--test",       action="store_true", help="Mod test: 10 URL-uri")
    parser.add_argument("--limit",      type=int,   default=None)

    args = parser.parse_args()

    csv_path = Path(args.csv)
    if not csv_path.exists():
        print(f"CSV-ul nu există: {csv_path}")
        print("   Rulează mai întâi: python run_veridica_sitemap.py")
        sys.exit(1)

    print("=" * 70)
    print("VERIDICA.RO SCRAPER")
    print("=" * 70)
    print(f"  CSV:    {args.csv}")
    print(f"  Output: {args.output}")
    print(f"   Delay:  {args.delay}s")
    print(f"  Retries:{args.retries}")

    scraper = VeridicaScraper(
        csv_path   = args.csv,
        output_dir = args.output,
        delay      = args.delay,
        max_retries= args.retries,
        save_every = args.save_every,
    )

    limit = None
    if args.test:
        limit = 10
        print("  MOD TEST: 10 URL-uri")
    elif args.limit:
        limit = args.limit
        print(f"  LIMIT: {limit} URL-uri")
    else:
        print("  MOD COMPLET: toate URL-urile")
    print("=" * 70)
    print()

    if not args.test and limit is None:
        response = input(" Continui cu sitemap_manager-ul COMPLET? (da/nu): ")
        if response.lower() not in ("da", "yes", "y"):
            print("Anulat.")
            sys.exit(0)

    try:
        scraper.run(limit=limit)
    except KeyboardInterrupt:
        print("\n Întrerupt (Ctrl+C). Progresul a fost salvat!")
        sys.exit(0)
    except Exception as e:
        print(f"\nEroare critică: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
