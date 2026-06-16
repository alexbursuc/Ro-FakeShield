"""Incarcare date, normalizare etichete, split stratificat, tokenizare.

Suporta 3 clase (REAL/PARTIAL/FALS) sau 2 (REAL/FAKE) si strategiile de text full_text /
claim_conclusion. Punct de intrare: build_dataset(model_id, num_classes=3, text_strategy="full_text").
"""

import json
import logging
from pathlib import Path

import pandas as pd
from datasets import Dataset, DatasetDict
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer

from src.training.config import (
    DEFAULT_MAX_LENGTH,
    DEFAULT_SEED,
    FACTUAL_JSON,
    TEST_RATIO,
    VAL_RATIO,
    get_label_config,
)

logger = logging.getLogger(__name__)


# Construirea coloanei de text

def _build_text_column(df: pd.DataFrame, strategy: str) -> pd.Series:
    """Coloana de text dupa strategie: 'full_text' (implicit) sau 'claim_conclusion'
    (claim + concluzie la articolele structurate, full_text in rest)."""
    if strategy == "full_text":
        return df["full_text"]

    if strategy == "claim_conclusion":
        def get_claim_conclusion(row):
            claim = str(row.get("claim") or "").strip()
            conclusion = str(row.get("conclusion") or "").strip()
            # Tratam NaN-urile din pandas
            if claim == "nan":
                claim = ""
            if conclusion == "nan":
                conclusion = ""
            if claim and conclusion:
                return claim + " " + conclusion
            # Fallback la full_text daca nu sunt disponibile
            return str(row.get("full_text") or "")

        return df.apply(get_claim_conclusion, axis=1)

    if strategy == "claim_only":
        # Doar afirmatia verificata (disponibila si la inferenta). Ablatie non-leaky:
        # spre deosebire de concluzie, claim-ul NU contine verdictul fact-checker-ului.
        def get_claim(row):
            claim = str(row.get("claim") or "").strip()
            if claim in ("", "nan"):
                return str(row.get("full_text") or "")  # fallback pt. articolele fara claim
            return claim

        return df.apply(get_claim, axis=1)

    raise ValueError(
        f"Strategie text necunoscută: {strategy!r}. "
        "Opțiuni: full_text, claim_conclusion, claim_only"
    )


# Incarcare si normalizare

def load_and_normalize(
    json_path: Path = FACTUAL_JSON,
    num_classes: int = 3,
) -> pd.DataFrame:
    """
    Incarca articolele brute si normalizeaza etichetele.

    Args:
        json_path:   Calea catre JSON-ul cu articole.
        num_classes:  2 (REAL/FAKE) sau 3 (REAL/PARTIAL/FALS).

    Returns:
        DataFrame filtrat cu coloanele: url, full_text, claim, conclusion,
        label (brut), label_norm, label_id
    """
    cfg = get_label_config(num_classes)

    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)

    df = pd.DataFrame(data)

    # Pastram doar articolele cu text suficient de lung
    df = df[df["full_text"].notna() & (df["full_text"].str.len() > 500)].copy()

    # Normalizare etichete
    df["label_norm"] = df["label"].map(cfg["normalization"])

    # Eliminam etichetele nemapate (ambigue / prea rare)
    before = len(df)
    df = df[df["label_norm"].notna()].copy()
    after = len(df)

    logger.info(
        f"[{num_classes}-class] Încărcate: {before} articole. "
        f"Eliminate: {before - after} (etichete nemapate). "
        f"Utilizate: {after}."
    )

    df["label_id"] = df["label_norm"].map(cfg["label2id"])

    dist = df["label_norm"].value_counts().to_dict()
    logger.info(f"Distribuție etichete: {dist}")

    return df


# Split stratificat

def split_dataset(
    df: pd.DataFrame,
    val_ratio: float = VAL_RATIO,
    test_ratio: float = TEST_RATIO,
    seed: int = DEFAULT_SEED,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split stratificat: train / val / test."""
    temp_ratio = val_ratio + test_ratio
    train_df, temp_df = train_test_split(
        df,
        test_size=temp_ratio,
        stratify=df["label_id"],
        random_state=seed,
    )
    relative_test = test_ratio / temp_ratio
    val_df, test_df = train_test_split(
        temp_df,
        test_size=relative_test,
        stratify=temp_df["label_id"],
        random_state=seed,
    )
    return train_df, val_df, test_df


# Construire DatasetDict HuggingFace

def build_dataset(
    model_name: str,
    max_length: int = DEFAULT_MAX_LENGTH,
    text_strategy: str = "full_text",
    num_classes: int = 3,
    seed: int = DEFAULT_SEED,
) -> tuple[DatasetDict, AutoTokenizer]:
    """
    Pipeline complet: incarcare -> normalizare -> split -> tokenizare.

    Args:
        model_name:     ID-ul modelului HuggingFace (folosit pentru tokenizer).
        max_length:     Numar maxim de tokeni per exemplu (trunchiere).
        text_strategy:  "full_text" sau "claim_conclusion".
        num_classes:    2 (REAL/FAKE) sau 3 (REAL/PARTIAL/FALS).
        seed:           Seed pentru reproducibilitate.

    Returns:
        (DatasetDict cu split-urile train/validation/test, tokenizer)
    """
    df = load_and_normalize(num_classes=num_classes)
    train_df, val_df, test_df = split_dataset(df, seed=seed)

    logger.info(
        f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}"
    )
    for name, sdf in [("train", train_df), ("val", val_df), ("test", test_df)]:
        dist = sdf["label_norm"].value_counts().to_dict()
        logger.info(f"  {name}: {dist}")

    tokenizer = AutoTokenizer.from_pretrained(model_name)

    def tokenize_batch(batch: dict) -> dict:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
            padding=False,  # DataCollatorWithPadding gestioneaza padding-ul la batch
        )

    def make_hf_dataset(split_df: pd.DataFrame) -> Dataset:
        text_col = _build_text_column(split_df, text_strategy)
        ds = Dataset.from_dict(
            {
                "text": text_col.tolist(),
                "labels": split_df["label_id"].tolist(),
            }
        )
        return ds.map(tokenize_batch, batched=True, remove_columns=["text"])

    dataset = DatasetDict(
        {
            "train": make_hf_dataset(train_df),
            "validation": make_hf_dataset(val_df),
            "test": make_hf_dataset(test_df),
        }
    )

    logger.info(f"Text strategy: {text_strategy} | Max length: {max_length}")
    return dataset, tokenizer
