"""Fine-tuning QLoRA pentru LLM-uri decoder pe clasificarea in 3 clase.

Perechea mono-vs-multi la scara LLM (RoLlama3.1-8b-Instruct vs Llama-3.1-8B-Instruct):
acelasi protocol de date si metrici ca run_comparison (split stratificat pe seed,
512 tokeni, cross-entropy ponderata, selectie pe macro-F1 de validare), dar cu
adaptoare LoRA peste modelul cuantizat pe 4 biti (QLoRA) in loc de full fine-tuning.
Scrie aceleasi artefacte ca pipeline-ul BERT: metrics.json, test_predictions.npz,
training_history.json, in {output_dir}/{model_id_cu_underscore}/.

Cere: peft, bitsandbytes, GPU cu compute capability >= 7.5 (T4 da, P100 nu).
Modelele gated (meta-llama/*) au nevoie de HF_TOKEN in mediu la descarcare.

Exemplu:
    python src/training/run_llm.py --model-id OpenLLM-Ro/RoLlama3.1-8b-Instruct \
        --output-dir src/training/results/llm/seed_42/3class
"""

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch
from datasets import Dataset, DatasetDict
from peft import LoraConfig, TaskType, get_peft_model, prepare_model_for_kbit_training
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    BitsAndBytesConfig,
    DataCollatorWithPadding,
    TrainingArguments,
)

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").exists())
sys.path.insert(0, str(ROOT))

from src.training.config import (  # noqa: E402
    DEFAULT_MAX_LENGTH,
    DEFAULT_SEED,
    DEFAULT_WARMUP_RATIO,
    get_label_config,
)
from src.training.dataset import _build_text_column, load_and_normalize, split_dataset  # noqa: E402
from src.training.evaluate import make_compute_metrics  # noqa: E402
from src.training.trainer import WeightedLossTrainer, compute_class_weights  # noqa: E402

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)

# Modulele tinta LoRA pentru arhitecturile Llama/Mistral (atentie + MLP)
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def build_llm_dataset(tokenizer, num_classes, max_length, seed, limit=None):
    """Acelasi flux ca dataset.build_dataset, dar cu tokenizer-ul deja configurat
    (LLM-urile decoder nu au pad token; il setam inainte de tokenizare)."""
    df = load_and_normalize(num_classes=num_classes)
    train_df, val_df, test_df = split_dataset(df, seed=seed)
    if limit:
        train_df, val_df, test_df = train_df[:limit], val_df[: limit // 2], test_df[: limit // 2]
    logger.info(f"Split: train={len(train_df)}, val={len(val_df)}, test={len(test_df)}")

    def make_split(split_df):
        ds = Dataset.from_dict(
            {
                "text": _build_text_column(split_df, "full_text").tolist(),
                "labels": split_df["label_id"].tolist(),
            }
        )
        return ds.map(
            lambda b: tokenizer(b["text"], truncation=True, max_length=max_length, padding=False),
            batched=True,
            remove_columns=["text"],
        )

    return DatasetDict(
        {"train": make_split(train_df), "validation": make_split(val_df), "test": make_split(test_df)}
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-id", required=True, help="ID HuggingFace (ex: OpenLLM-Ro/RoLlama3.1-8b-Instruct)")
    parser.add_argument("--revision", default=None, help="Revizia HF (pin pentru reproducibilitate)")
    parser.add_argument("--num-classes", type=int, default=3, choices=[2, 3])
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--lr", type=float, default=2e-4, help="LR pentru adaptoarele LoRA (nu 2e-5 ca la full FT)")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=4)
    parser.add_argument("--eval-batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit", type=int, default=None, help="Subset pentru smoke test (ex: 64)")
    parser.add_argument(
        "--cpu-debug",
        action="store_true",
        help="Smoke test local fara GPU: sare peste cuantizarea 4-bit (LoRA fp32 pe CPU). "
        "Doar pentru verificarea lantului de antrenare, nu pentru rezultate.",
    )
    args = parser.parse_args()

    cfg = get_label_config(args.num_classes)
    safe_name = args.model_id.replace("/", "_")
    output_dir = args.output_dir / safe_name
    output_dir.mkdir(parents=True, exist_ok=True)

    metrics_path = output_dir / "metrics.json"
    if metrics_path.exists():
        logger.info(f"[{args.model_id}] deja antrenat - skip (resume)")
        return

    tokenizer = AutoTokenizer.from_pretrained(args.model_id, revision=args.revision)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = build_llm_dataset(tokenizer, args.num_classes, args.max_length, args.seed, args.limit)

    model_kwargs = dict(
        revision=args.revision,
        num_labels=cfg["num_labels"],
        id2label=cfg["id2label"],
        label2id=cfg["label2id"],
    )
    if args.cpu_debug:
        logger.info(f"[cpu-debug] Incarcare model fp32 pe CPU: {args.model_id}")
        model = AutoModelForSequenceClassification.from_pretrained(args.model_id, **model_kwargs)
    else:
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.float16,  # T4 nu are bf16
        )
        logger.info(f"Incarcare model 4-bit: {args.model_id} (rev={args.revision or 'main'})")
        model = AutoModelForSequenceClassification.from_pretrained(
            args.model_id,
            quantization_config=bnb_config,
            device_map={"": 0},
            torch_dtype=torch.float16,
            **model_kwargs,
        )
    model.config.pad_token_id = tokenizer.pad_token_id
    model.config.use_cache = False

    if not args.cpu_debug:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=True,
            gradient_checkpointing_kwargs={"use_reentrant": False},
        )
    lora_config = LoraConfig(
        task_type=TaskType.SEQ_CLS,  # adauga automat capul de clasificare la modules_to_save
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.05,
        target_modules=LORA_TARGET_MODULES,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    training_args = TrainingArguments(
        output_dir=str(output_dir / "checkpoint"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.eval_batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        warmup_ratio=DEFAULT_WARMUP_RATIO,
        optim="adamw_torch" if args.cpu_debug else "paged_adamw_8bit",  # 8-bit: incape in 16GB
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        label_names=["labels"],  # PeftModel ascunde semnatura modelului de baza; fara asta
        # Trainer nu colecteaza etichetele la evaluare si compute_metrics nu ruleaza deloc
        logging_steps=25,
        seed=args.seed,
        report_to="none",
        fp16=not args.cpu_debug,
    )

    trainer = WeightedLossTrainer(
        class_weights=compute_class_weights(dataset, cfg["num_labels"], cfg["id2label"]),
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=make_compute_metrics(cfg["num_labels"], cfg["id2label"]),
    )

    logger.info("Incepe antrenarea QLoRA...")
    start = time.time()
    trainer.train()
    training_time = round(time.time() - start, 1)

    test_metrics = trainer.evaluate(dataset["test"], metric_key_prefix="test")
    import peft as _peft
    import transformers as _transformers

    test_metrics.update(
        {
            "training_time_seconds": training_time,
            "model_name": args.model_id,
            "revision": args.revision or "main",
            "num_classes": args.num_classes,
            "method": "qlora-4bit" if not args.cpu_debug else "lora-cpu-debug",
            "lora_r": args.lora_r,
            "lr": args.lr,
            "epochs": args.epochs,
            "max_length": args.max_length,
            "seed": args.seed,
            "versions": {
                "transformers": _transformers.__version__,
                "peft": _peft.__version__,
                "torch": torch.__version__,
            },
        }
    )
    logger.info(f"Test -> macro_F1={test_metrics.get('test_macro_f1')}, acc={test_metrics.get('test_accuracy')}")

    predictions_output = trainer.predict(dataset["test"])
    np.savez(
        output_dir / "test_predictions.npz",
        predictions=np.argmax(predictions_output.predictions, axis=-1),
        true_labels=predictions_output.label_ids,
        logits=predictions_output.predictions,
    )

    with open(output_dir / "training_history.json", "w", encoding="utf-8") as f:
        json.dump(
            {
                "log_history": trainer.state.log_history,
                "best_metric": trainer.state.best_metric,
                "best_model_checkpoint": trainer.state.best_model_checkpoint,
            },
            f,
            indent=2,
            ensure_ascii=False,
        )

    with open(metrics_path, "w", encoding="utf-8") as f:
        json.dump(test_metrics, f, indent=2, ensure_ascii=False)
    logger.info(f"Metrici salvate la: {metrics_path}")

    # Stergem checkpoint-urile (adaptoarele raman mici, dar pe Kaggle conteaza spatiul)
    import shutil

    shutil.rmtree(output_dir / "checkpoint", ignore_errors=True)


if __name__ == "__main__":
    main()
