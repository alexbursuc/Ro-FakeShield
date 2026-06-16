"""
Recalcul statistici pentru subsectiunea 3.3.2 (Strategii de reprezentare textuala)
pe corpusul de fine-tuning de 2.842 articole (filtru lungime >500 + normalizare 3 clase),
tokenizator ro-bert (modelul principal). Script ad-hoc de verificare, read-only pe date.
"""
import sys
from pathlib import Path

import pandas as pd
from transformers import AutoTokenizer
from transformers.utils import logging as hf_logging

hf_logging.set_verbosity_error()

ROOT = Path("/Users/bursucalex/Desktop/Personal/masterino/cercetare/project/FakeShield")
sys.path.insert(0, str(ROOT))
from src.training.config import LABEL_NORMALIZATION, FACTUAL_JSON  # noqa: E402

# --- Replica exacta load_and_normalize(num_classes=3) ---
import json  # noqa: E402

with open(FACTUAL_JSON, encoding="utf-8") as f:
    data = json.load(f)
df = pd.DataFrame(data)
n_raw = len(df)
df = df[df["full_text"].notna() & (df["full_text"].str.len() > 500)].copy()
n_len = len(df)
df["label_norm"] = df["label"].map(LABEL_NORMALIZATION)
df = df[df["label_norm"].notna()].copy()
N = len(df)

# --- claim_conclusion (replica _build_text_column) ---
def build_cc(row):
    claim = str(row.get("claim") or "").strip()
    concl = str(row.get("conclusion") or "").strip()
    if claim == "nan":
        claim = ""
    if concl == "nan":
        concl = ""
    if claim and concl:
        return pd.Series([claim + " " + concl, True])
    return pd.Series([str(row.get("full_text") or ""), False])

cc = df.apply(build_cc, axis=1)
df["cc_text"] = cc[0]
df["cc_eff"] = cc[1]
eff = df[df["cc_eff"]].copy()
n_eff = len(eff)
n_fb = N - n_eff

# --- Lungimi in caractere ---
ft_len = df["full_text"].str.len()
cc_len = eff["cc_text"].str.len()

# --- Tokenizare ro-bert ---
tok = AutoTokenizer.from_pretrained("dumitrescustefan/bert-base-romanian-cased-v1")
ft_tok = df["full_text"].map(lambda t: len(tok(t)["input_ids"]))
cc_tok = eff["cc_text"].map(lambda t: len(tok(t)["input_ids"]))

ratio = ft_len / ft_tok  # caractere / sub-token, per articol
median_ratio = ratio.median()

print("=" * 60)
print(f"N brut JSON: {n_raw}")
print(f"N după filtru lungime (>500): {n_len}")
print(f"N după normalizare 3 clase (CORPUS FINE-TUNING): {N}")
print("=" * 60)
print("\n--- full_text (pe {} articole) ---".format(N))
print(f"  mediană caractere : {ft_len.median():.1f}")
print(f"  medie caractere   : {ft_len.mean():.1f}")
print(f"  maxim caractere   : {ft_len.max()}")
print(f"  peste 512 tokeni ro-bert : {(ft_tok > 512).mean()*100:.1f}%  "
      f"({(ft_tok > 512).sum()}/{N})")
print(f"  caractere/sub-token (mediană) : {median_ratio:.2f}")
print(f"  => 512 tokeni ≈ {512*median_ratio:.0f} caractere")

print("\n--- claim_conclusion EFECTIV (pe {} articole) ---".format(n_eff))
print(f"  efectiv : {n_eff} ({n_eff/N*100:.1f}%)  |  fallback : {n_fb} ({n_fb/N*100:.1f}%)")
print(f"  mediană caractere : {cc_len.median():.1f}")
print(f"  medie caractere   : {cc_len.mean():.1f}")
print(f"  maxim caractere   : {cc_len.max()}")
print(f"  peste 512 tokeni ro-bert : {(cc_tok > 512).mean()*100:.2f}%  "
      f"({(cc_tok > 512).sum()}/{n_eff})")

print("\n--- raporturi ---")
print(f"  mediană full_text / mediană cc_efectiv = "
      f"{ft_len.median()/cc_len.median():.2f}x")
print("=" * 60)