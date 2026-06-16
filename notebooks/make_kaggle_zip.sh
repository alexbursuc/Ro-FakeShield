#!/usr/bin/env bash
# Creeaza un zip cu proiectul (cod + dataset + skill) gata de urcat pe Kaggle
# ca Dataset (Add Data -> Upload). Exclude mediile virtuale, rezultatele si cache-urile.
#
# Utilizare:  bash notebooks/make_kaggle_zip.sh
# Rezultat:   ../fakeshield_kaggle.zip  (langa folderul proiectului)

set -euo pipefail
cd "$(dirname "$0")/.."          # radacina proiectului
OUT="../fakeshield_kaggle.zip"
rm -f "$OUT"

# Includem DOAR ce foloseste training-ul pe Kaggle (fara scraping/analiza/Veridica):
#   src/training/                          - codul de antrenare
#   src/data/factual/scraped/factual_articles.json - dataset-ul
#   .claude/skills/train-models/           - significance_test.py (folosit de notebook)
#   pyproject.toml                         - referinta deps
zip -r "$OUT" \
    src/training \
    src/inference \
    src/data/factual/scraped/factual_articles.json \
    .claude/skills/train-models \
    pyproject.toml \
    -x '*/__pycache__/*' \
    -x '*.pyc' \
    -x '*.log' \
    -x 'src/training/results/*' \
    -x '*/.DS_Store' \
    > /dev/null

echo "Creat: $(cd .. && pwd)/fakeshield_kaggle.zip"
echo "Fișiere-cheie incluse:"
unzip -l "$OUT" | awk '{print $4}' | grep -E '(run_comparison\.py|factual_articles\.json|significance_test\.py|config\.py)$' | sed 's/^/  /' || true
echo "Mărime: $(du -h "$OUT" | cut -f1)"
echo
echo "Urcă-l pe Kaggle: Add Data -> Upload -> selectează fakeshield_kaggle.zip"
echo "(Kaggle îl dezarhivează automat; notebook-ul îl găsește singur dupa src/training/run_comparison.py)"
