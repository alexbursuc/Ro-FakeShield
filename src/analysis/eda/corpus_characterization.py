#!/usr/bin/env python3
"""Agregate descriptive pentru caracterizarea corpusului final (Sec. 3.2.3).

Reutilizeaza exact normalizarea folosita la antrenare (text >= 500 caractere +
LABEL_NORMALIZATION), astfel incat cifrele sa corespunda corpusului de 2.842.
Tipareste statisticile; figura se genereaza separat.
"""
import json
import re
import statistics as st
import sys
from collections import Counter, defaultdict
from pathlib import Path

PROJECT_ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(PROJECT_ROOT))
from src.training.config import LABEL_NORMALIZATION, FACTUAL_JSON  # noqa: E402

LABEL_ORDER = ["REAL", "PARTIAL", "FALS"]


def parse_year(s):
    if not s or str(s) == "nan":
        return None
    m = re.search(r"\b(20\d{2})\b", str(s))
    return int(m.group(1)) if m else None


def load():
    raw = json.load(open(FACTUAL_JSON, encoding="utf-8"))
    arts = []
    for a in raw:
        text = a.get("full_text", "") or ""
        if len(text) < 500:
            continue
        label = LABEL_NORMALIZATION.get(a.get("label", ""))
        if label is None:
            continue
        arts.append({
            "label": label,
            "chars": len(text),
            "wc": len(text.split()),
            "fmt": a.get("article_format", "") or "",
            "domain": (a.get("domain", "") or "").strip(),
            "year": parse_year(a.get("publish_date", "")),
        })
    return arts


def pstat(xs):
    xs = sorted(xs)
    n = len(xs)
    q = lambda p: xs[min(n - 1, int(p * n))]
    return dict(n=n, min=xs[0], p25=q(.25), median=int(st.median(xs)),
                mean=round(st.mean(xs), 1), p75=q(.75), p90=q(.90), max=xs[-1])


def main():
    arts = load()
    print(f"TOTAL: {len(arts)}")

    cls = Counter(a["label"] for a in arts)
    print("\n== CLASE ==")
    for l in LABEL_ORDER:
        print(f"  {l:8} {cls[l]:5}  {cls[l]/len(arts)*100:5.1f}%")

    print("\n== LUNGIME (cuvinte) global ==")
    print("  ", pstat([a["wc"] for a in arts]))
    print("== LUNGIME (caractere) global ==")
    print("  ", pstat([a["chars"] for a in arts]))

    print("\n== LUNGIME (cuvinte) per clasa ==")
    for l in LABEL_ORDER:
        print(f"  {l:8}", pstat([a["wc"] for a in arts if a["label"] == l]))

    print("\n== FORMAT (article_format) ==")
    fmt = Counter(a["fmt"] for a in arts)
    for k, v in fmt.most_common():
        print(f"  {k:24} {v:5}  {v/len(arts)*100:5.1f}%")
    print("  -- format x clasa --")
    fc = defaultdict(Counter)
    for a in arts:
        fc[a["fmt"]][a["label"]] += 1
    for k in fmt:
        print(f"  {k:24}", dict(fc[k]))

    print("\n== AN (publish_date) ==")
    yr = Counter(a["year"] for a in arts if a["year"])
    n_no_year = sum(1 for a in arts if not a["year"])
    for y in sorted(yr):
        print(f"  {y}: {yr[y]}")
    print(f"  fara_an: {n_no_year}")
    yrs = [a["year"] for a in arts if a["year"]]
    print(f"  span: {min(yrs)}-{max(yrs)}  (cu an: {len(yrs)})")

    print("\n== DOMENIU (top 20) ==")
    dom = Counter(a["domain"] for a in arts if a["domain"])
    n_no_dom = sum(1 for a in arts if not a["domain"])
    print(f"  domenii distincte: {len(dom)}  | fara domeniu: {n_no_dom}")
    for k, v in dom.most_common(20):
        print(f"  {k:32} {v:5}  {v/len(arts)*100:4.1f}%")


if __name__ == "__main__":
    main()
