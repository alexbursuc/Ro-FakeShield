#!/usr/bin/env python3
"""Inspectie trunchiere: arata ce vede modelul dupa tokenizare la max_length=512 si ce text se pierde,
pentru articolele care depasesc limita.

Scop: a vedea daca trunchierea la cap (primii 512 tokeni) pierde contextul relevant, in special
verdictul/concluzia fact-check-urilor, care apar la final. Rulare: python .../inspect_truncation.py
[--num-examples N --model ALIAS]; raport pe ecran si in truncation_report.txt.
"""
import argparse
import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
from transformers import AutoTokenizer

from src.training.config import MODELS, FACTUAL_JSON, get_label_config

OUTPUT_DIR = Path(__file__).resolve().parent


def load_used_articles(num_classes: int = 3) -> pd.DataFrame:
    """Reproduce exact filtrul din dataset.py: text > 500 chars + eticheta mapata."""
    cfg = get_label_config(num_classes)
    with open(FACTUAL_JSON, encoding="utf-8") as f:
        df = pd.DataFrame(json.load(f))
    df = df[df["full_text"].notna() & (df["full_text"].str.len() > 500)].copy()
    df["label_norm"] = df["label"].map(cfg["normalization"])
    return df[df["label_norm"].notna()].copy()


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="ro-bert", help="Alias sau ID HuggingFace")
    ap.add_argument("--max-length", type=int, default=512)
    ap.add_argument("--num-examples", type=int, default=3)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    model_id = MODELS.get(args.model, args.model)
    tok = AutoTokenizer.from_pretrained(model_id)
    ML = args.max_length

    df = load_used_articles()

    # Lungimea in tokeni (cu tokeni speciali, cum o face training-ul)
    df["n_tokens"] = df["full_text"].apply(lambda t: len(tok.encode(t, add_special_tokens=True)))

    over = df[df["n_tokens"] > ML].copy()
    # Luam DOAR articole cu concluzie reala (nu NaN) - cazul relevant pentru
    # „se pierde verdictul?". Fallback la oricare doar daca nu exista niciunul.
    if "conclusion" in over.columns:
        pool = over[over["conclusion"].notna()
                    & (over["conclusion"].astype(str).str.strip().str.len() > 20)]
    else:
        pool = over
    if len(pool) == 0:
        pool = over
    sample = pool.sample(n=min(args.num_examples, len(pool)), random_state=args.seed)

    lines: list[str] = []

    def out(s: str = "") -> None:
        print(s)
        lines.append(s)

    out("=" * 78)
    out(f"INSPECȚIE TRUNCHIERE - model={model_id}  max_length={ML}")
    out(f"Total articole folosite: {len(df)} | peste {ML} tokeni: {len(over)} "
        f"({len(over)/len(df)*100:.1f}%)")
    out("=" * 78)

    for i, (_, row) in enumerate(sample.iterrows(), 1):
        full = row["full_text"]
        ids = tok.encode(full, add_special_tokens=True)
        kept_ids = ids[:ML]
        lost_ids = ids[ML:]
        kept_text = tok.decode(kept_ids[1:-1] if len(kept_ids) > 2 else kept_ids,
                               skip_special_tokens=True)
        lost_text = tok.decode(lost_ids, skip_special_tokens=True)

        # Detectam daca concluzia supravietuieste prin OFFSET de tokeni (robust),
        # nu prin substring in textul decodat (decode-ul altereaza spatierea/diacriticele).
        _c = row.get("conclusion")
        concl = str(_c).strip() if pd.notna(_c) else ""
        concl_in_kept = False
        if concl:
            pos = full.lower().find(concl[:80].lower())
            if pos >= 0:
                enc = tok(full, return_offsets_mapping=True,
                          add_special_tokens=True, truncation=False)
                concl_tok = next(
                    (ti for ti, (s, e) in enumerate(enc["offset_mapping"]) if e > pos),
                    len(ids),
                )
                concl_in_kept = concl_tok < ML

        out("\n" + "#" * 78)
        out(f"# EXEMPLU {i}")
        out("#" * 78)
        out(f"Verdict (etichetă):  {row.get('label')}  ->  {row['label_norm']}")
        out(f"Format articol:      {row.get('article_format', '?')}")
        out(f"Tokeni totali:       {row['n_tokens']}   (limită {ML})")
        out(f"Tokeni păstrați:     {len(kept_ids)} ({len(kept_ids)/row['n_tokens']*100:.0f}% din articol)")
        out(f"Tokeni pierduți:     {len(lost_ids)} ({len(lost_ids)/row['n_tokens']*100:.0f}% TĂIAT)")
        out(f"Caractere: total {len(full)} | păstrate ~{len(kept_text)} | pierdute ~{len(lost_text)}")
        if concl:
            out(f"Concluzia supraviețuiește în primii {ML} tokeni? "
                f"{'DA' if concl_in_kept else 'NU - se pierde!'}")

        out("\n--- TEXT COMPLET (original) ----------------------------------------------")
        out(full)
        out("\n--- CE VEDE MODELUL (primii %d tokeni, decodat) ---------------------------" % ML)
        out(kept_text)
        out("\n--- CE SE PIERDE (tokenii %d+, tăiați) ------------------------------------" % (ML + 1))
        out(lost_text)

    report_path = OUTPUT_DIR / "truncation_report.txt"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    out("\n" + "=" * 78)
    out(f"Raport salvat: {report_path}")


if __name__ == "__main__":
    main()
