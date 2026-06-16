#!/usr/bin/env python3
"""Antreneaza toate modelele pe acelasi dataset si exporta un tabel comparativ.

Utilizare (din radacina): python src/training/run_comparison.py [--epochs N --batch-size N
--num-classes 2 --text-strategy claim_conclusion]. Rezultate in src/training/results/:
{model}/metrics.json + comparison_table.csv / .json.
"""

import argparse
import json
import logging
import platform
import shutil
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

import pandas as pd


def capture_environment(args: argparse.Namespace) -> dict:
    """Mediu de rulare + hiperparametri - pentru reproducibilitate in lucrare."""
    env: dict = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "platform": platform.platform(),
        "python": platform.python_version(),
        "hyperparams": {
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch": args.batch_size * args.grad_accum,
            "max_length": args.max_length,
            "lr": args.lr,
            "seed": args.seed,
            "gradient_checkpointing": args.gradient_checkpointing,
        },
    }
    try:
        import torch
        import transformers
        import datasets as hf_datasets

        env["versions"] = {
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "datasets": hf_datasets.__version__,
        }
        env["cuda_available"] = torch.cuda.is_available()
        if torch.cuda.is_available():
            env["gpu"] = torch.cuda.get_device_name(0)
            env["gpu_vram_gb"] = round(
                torch.cuda.get_device_properties(0).total_memory / 1e9, 1
            )
        else:
            env["device"] = "cpu/mps"
    except Exception as exc:  # pragma: no cover
        env["versions_error"] = str(exc)
    return env

from src.training.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_MAX_LENGTH,
    DEFAULT_SEED,
    MODELS,
    RESULTS_DIR,
    SCENARIOS,
    get_label_config,
)
from src.training.dataset import build_dataset
from src.training.trainer import train_model

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
)
logger = logging.getLogger(__name__)


def build_row(alias, model_name, metrics, num_classes, text_strategy, id2label):
    """Construieste un rand de tabel din metricile unui model."""
    row = {
        "alias": alias,
        "model": model_name,
        "num_classes": num_classes,
        "text_strategy": text_strategy,
        "accuracy": metrics.get("test_accuracy"),
        "macro_f1": metrics.get("test_macro_f1"),
        "weighted_f1": metrics.get("test_weighted_f1"),
    }
    for idx, label_name in id2label.items():
        row[f"f1_{label_name}"] = metrics.get(f"test_f1_{label_name.lower()}")
    row["training_time_s"] = metrics.get("training_time_seconds")
    row["status"] = "ok"
    return row


def write_table(output_dir: Path, new_rows: list):
    """Scrie comparison_table.csv/.json, fuzionand cu ce exista deja pe disc.

    Cheia e `alias` - randurile noi le suprascriu pe cele vechi. Astfel, rularile
    per-model (fiecare model in procesul lui, cu timeout) se acumuleaza in acelasi
    tabel, iar o rulare partiala ramane folosibila pentru combine_results.
    """
    csv_path = output_dir / "comparison_table.csv"
    merged: dict = {}
    if csv_path.exists():
        try:
            for r in pd.read_csv(csv_path).to_dict("records"):
                merged[r["alias"]] = r
        except Exception:
            pass
    for r in new_rows:
        merged[r["alias"]] = r
    df = pd.DataFrame(list(merged.values()))
    df.to_csv(csv_path, index=False)
    df.to_json(output_dir / "comparison_table.json", orient="records", indent=2, force_ascii=False)
    return df


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Compară toate modelele BERT pe fake news detection în română",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    parser.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=DEFAULT_BATCH_SIZE)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--lr", type=float, default=DEFAULT_LR)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--grad-accum",
        type=int,
        default=1,
        help="Pași de gradient accumulation (batch efectiv = batch_size × grad_accum). "
        "Util pt. modelele large pe GPU mic.",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Activează gradient checkpointing (mai puțină memorie, mai lent). "
        "Recomandat pt. modelele large pe 16GB VRAM.",
    )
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
    )
    parser.add_argument(
        "--scenario",
        choices=list(SCENARIOS.keys()),
        default=None,
        help="Scenariu predefinit de comparație 3v3: 'base' sau 'large'. "
        "Fixează directorul results/scenario_{name}/ și (dacă nu dai --models) "
        "lista de modele a scenariului.",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=None,
        choices=list(MODELS.keys()),
        help="Subsetul de modele de antrenat. Dacă e dat, selectează modelele chiar "
        "și cu --scenario (care atunci doar fixează directorul de output). "
        "Implicit: toate, sau modelele scenariului dacă e dat --scenario.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = get_label_config(args.num_classes)
    id2label = cfg["id2label"]

    # Selectie modele: --models (daca e dat) primeaza; --scenario fixeaza directorul
    # si, daca --models lipseste, da lista implicita de modele.
    if args.scenario:
        base_dir = args.output_dir / f"scenario_{args.scenario}"
        model_keys = args.models if args.models else SCENARIOS[args.scenario]
    else:
        base_dir = args.output_dir
        model_keys = args.models if args.models else list(MODELS.keys())

    # Subdirector separat pe num_classes + text_strategy
    suffix = f"{args.num_classes}class"
    if args.text_strategy != "full_text":
        suffix += f"_{args.text_strategy}"
    output_dir = base_dir / suffix
    output_dir.mkdir(parents=True, exist_ok=True)

    run_start = time.time()
    results = []
    selected_models = {k: MODELS[k] for k in model_keys}

    class_label = "REAL/FAKE" if args.num_classes == 2 else "REAL/PARTIAL/FALS"
    logger.info(f"Modele:     {list(selected_models.keys())}")
    logger.info(f"Clase:      {args.num_classes} ({class_label})")
    logger.info(f"Text:       {args.text_strategy}")
    logger.info(f"Epoci: {args.epochs} | Batch: {args.batch_size} | LR: {args.lr}")

    for alias, model_name in selected_models.items():
        logger.info("")
        logger.info("=" * 60)
        logger.info(f"[{alias}] {model_name}")
        logger.info("=" * 60)

        safe_name = model_name.replace("/", "_")
        model_output_dir = output_dir / safe_name
        model_output_dir.mkdir(parents=True, exist_ok=True)

        # Resume: daca modelul are deja metrics.json, nu-l reantrena.
        metrics_path = model_output_dir / "metrics.json"
        if metrics_path.exists():
            logger.info(f"[{alias}] deja antrenat - skip (resume)")
            try:
                with open(metrics_path, encoding="utf-8") as f:
                    metrics = json.load(f)
                results.append(
                    build_row(alias, model_name, metrics, args.num_classes,
                              args.text_strategy, id2label)
                )
                write_table(output_dir, results)
                continue
            except Exception as exc:
                logger.warning(f"[{alias}] metrics.json invalid ({exc}) - reantrenez")

        try:
            dataset, tokenizer = build_dataset(
                model_name=model_name,
                max_length=args.max_length,
                text_strategy=args.text_strategy,
                num_classes=args.num_classes,
                seed=args.seed,
            )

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
                gradient_accumulation_steps=args.grad_accum,
                gradient_checkpointing=args.gradient_checkpointing,
            )
            metrics["text_strategy"] = args.text_strategy

            # Salvare metrici individuale
            with open(model_output_dir / "metrics.json", "w", encoding="utf-8") as f:
                json.dump(metrics, f, indent=2, ensure_ascii=False)

            # Stergem checkpoint-ul (model salvat) - nu e necesar pentru analiza si
            # umple discul Kaggle (~19.5GB). Pastram doar metrics.json + .npz.
            shutil.rmtree(model_output_dir / "checkpoint", ignore_errors=True)

            results.append(
                build_row(alias, model_name, metrics, args.num_classes,
                          args.text_strategy, id2label)
            )
            write_table(output_dir, results)   # tabel incremental dupa fiecare model
            logger.info(
                f"[{alias}] macro_F1={metrics.get('test_macro_f1')} "
                f"acc={metrics.get('test_accuracy')}"
            )

        except Exception as exc:
            logger.error(f"[{alias}] EROARE: {exc}", exc_info=True)
            results.append(
                {
                    "alias": alias,
                    "model": model_name,
                    "status": f"EROARE: {exc}",
                }
            )
            write_table(output_dir, results)
        finally:
            # Eliberam memoria intre modele - insurance contra fragmentarii VRAM
            # cand rulam 6 modele secvential intr-un singur proces.
            import gc
            import torch

            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Salvare tabel comparativ (fuzionat cu ce exista deja pe disc)
    comparison_df = write_table(output_dir, results)
    csv_path = output_dir / "comparison_table.csv"
    json_path = output_dir / "comparison_table.json"

    # Mediu de rulare + timp total (pentru sectiunea „setup experimental" din lucrare)
    env = capture_environment(args)
    env["total_runtime_seconds"] = round(time.time() - run_start, 1)
    env["scenario"] = args.scenario
    env["num_classes"] = args.num_classes
    env["models"] = list(selected_models.values())
    env_path = output_dir / "environment.json"
    with open(env_path, "w", encoding="utf-8") as f:
        json.dump(env, f, indent=2, ensure_ascii=False)
    logger.info(f"Mediu salvat la:  {env_path}")
    gpu = env.get("gpu", env.get("device", "?"))
    logger.info(f"Mediu: {gpu} | total {env['total_runtime_seconds']}s")

    logger.info("")
    logger.info("=" * 60)
    logger.info(f"REZULTATE FINALE ({args.num_classes} clase, {args.text_strategy})")
    logger.info("=" * 60)

    display_cols = ["alias", "accuracy", "macro_f1"]
    for idx, label_name in id2label.items():
        col = f"f1_{label_name}"
        if col in comparison_df.columns:
            display_cols.append(col)
    display_cols.append("training_time_s")
    display_cols = [c for c in display_cols if c in comparison_df.columns]

    print(comparison_df[display_cols].to_string(index=False))
    logger.info(f"\nTabel salvat la: {csv_path}")
    logger.info(f"JSON salvat la:  {json_path}")


if __name__ == "__main__":
    main()
