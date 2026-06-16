#!/usr/bin/env python3
"""Antrenarea unui singur model pentru detectia stirilor false in romana.

Utilizare (din radacina): python src/training/run_training.py --model ro-bert
    [--epochs N --batch-size N --num-classes 2 --text-strategy claim_conclusion]
Aliasuri --model: ro-bert (dumitrescustefan), ro-bert-2 (readerbench), xlm-roberta, mbert.
"""

import argparse
import json
import logging
import sys
from pathlib import Path

# Adauga radacina proiectului la sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from src.training.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_SEED,
    MODELS,
    RESULTS_DIR,
)
from src.training.dataset import build_dataset
from src.training.trainer import train_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Antrenare model BERT pentru detecția fake news în română",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument(
        "--model",
        required=True,
        help="Alias sau ID HuggingFace al modelului",
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--num-classes",
        type=int,
        default=3,
        choices=[2, 3],
        help="Număr de clase: 3 (REAL/PARTIAL/FALS) sau 2 (REAL/FAKE). Implicit: 3",
    )
    parser.add_argument(
        "--text-strategy",
        default="full_text",
        choices=["full_text", "claim_conclusion", "claim_only"],
        help="Strategie text: full_text (implicit), claim_conclusion sau claim_only",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=RESULTS_DIR,
        help="Director pentru rezultate (implicit: src/training/results/)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    # Rezolva aliasul -> ID HuggingFace
    model_name = MODELS.get(args.model, args.model)
    safe_name = model_name.replace("/", "_")

    # Directorul include num_classes si text_strategy pentru separare
    suffix = f"_{args.num_classes}class"
    if args.text_strategy != "full_text":
        suffix += f"_{args.text_strategy}"
    model_output_dir = args.output_dir / f"{safe_name}{suffix}"
    model_output_dir.mkdir(parents=True, exist_ok=True)

    class_label = "REAL/FAKE" if args.num_classes == 2 else "REAL/PARTIAL/FALS"

    logger.info("=" * 60)
    logger.info(f"Model:          {model_name}")
    logger.info(f"Clase:          {args.num_classes} ({class_label})")
    logger.info(f"Text strategy:  {args.text_strategy}")
    logger.info(f"Epoci:          {args.epochs}")
    logger.info(f"Batch size:     {args.batch_size}")
    logger.info(f"Max length:     {args.max_length}")
    logger.info(f"LR:             {args.lr}")
    logger.info(f"Seed:           {args.seed}")
    logger.info(f"Output:         {model_output_dir}")
    logger.info("=" * 60)

    # Construire dataset
    dataset, tokenizer = build_dataset(
        model_name=model_name,
        max_length=args.max_length,
        text_strategy=args.text_strategy,
        num_classes=args.num_classes,
        seed=args.seed,
    )

    # Antrenare (save_final=True -> pastreaza modelul in {dir}/model/ pentru inferenta)
    metrics = train_model(
        model_name=model_name,
        dataset=dataset,
        tokenizer=tokenizer,
        output_dir=model_output_dir,
        num_classes=args.num_classes,
        epochs=args.epochs,
        batch_size=args.batch_size,
        learning_rate=args.lr,
        seed=args.seed,
        save_final=True,
    )

    # Adauga metadata la metrici
    metrics["text_strategy"] = args.text_strategy

    # Salvare metrici
    metrics_path = model_output_dir / "metrics.json"
    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False)

    logger.info("=" * 60)
    logger.info(f"Rezultate salvate la: {metrics_path}")
    logger.info(f"Test macro_F1:  {metrics.get('test_macro_f1', 'N/A')}")
    logger.info(f"Test accuracy:  {metrics.get('test_accuracy', 'N/A')}")
    for key, val in sorted(metrics.items()):
        if key.startswith("test_f1_"):
            label = key.replace("test_f1_", "").upper()
            logger.info(f"Test F1 {label}:  {val}")
    logger.info(f"Timp antrenare: {metrics.get('training_time_seconds', 'N/A')}s")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
