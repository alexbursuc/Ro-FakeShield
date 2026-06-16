"""Wrapper peste HuggingFace Trainer: cross-entropy ponderata pentru dezechilibru de clase,
salvarea celui mai bun model dupa macro_F1 pe validation, suport pentru 2 sau 3 clase."""

import json
import logging
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from datasets import DatasetDict
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.training.config import (
    DEFAULT_BATCH_SIZE,
    DEFAULT_EPOCHS,
    DEFAULT_LR,
    DEFAULT_SEED,
    DEFAULT_WARMUP_RATIO,
    DEFAULT_WEIGHT_DECAY,
    get_label_config,
)
from src.training.evaluate import make_compute_metrics

logger = logging.getLogger(__name__)


# Trainer cu pierdere ponderata

class WeightedLossTrainer(Trainer):
    """
    Extinde Trainer cu cross-entropy ponderata pentru dezechilibru de clase.
    Ponderile sunt calculate automat din frecventa inversa a claselor in train.
    """

    def __init__(self, class_weights: torch.Tensor, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.class_weights = class_weights

    def compute_loss(self, model, inputs, return_outputs=False, **kwargs):
        labels = inputs.get("labels")
        outputs = model(**inputs)
        logits = outputs.get("logits")

        loss = F.cross_entropy(
            logits,
            labels,
            weight=self.class_weights.to(logits.device),
        )
        return (loss, outputs) if return_outputs else loss


# Calculul ponderilor de clasa

def compute_class_weights(dataset: DatasetDict, num_labels: int, id2label: dict) -> torch.Tensor:
    """
    Pondere inversa frecventei, normalizata astfel incat suma = num_labels.
    Protectie impotriva claselor cu 0 exemple.
    """
    labels = np.array(dataset["train"]["labels"])
    counts = np.bincount(labels, minlength=num_labels).astype(float)

    # Protectie: daca o clasa are 0 exemple, folosim 1 pentru a evita inf
    counts = np.where(counts > 0, counts, 1.0)
    weights = 1.0 / counts
    weights = weights / weights.sum() * num_labels  # normalizare

    logger.info(
        "Ponderi clase: "
        + ", ".join(f"{id2label[i]}={weights[i]:.3f}" for i in range(num_labels))
    )
    return torch.tensor(weights, dtype=torch.float)


# Antrenare

def train_model(
    model_name: str,
    dataset: DatasetDict,
    tokenizer: AutoTokenizer,
    output_dir: Path,
    num_classes: int = 3,
    epochs: int = DEFAULT_EPOCHS,
    batch_size: int = DEFAULT_BATCH_SIZE,
    learning_rate: float = DEFAULT_LR,
    warmup_ratio: float = DEFAULT_WARMUP_RATIO,
    weight_decay: float = DEFAULT_WEIGHT_DECAY,
    seed: int = DEFAULT_SEED,
    gradient_accumulation_steps: int = 1,
    gradient_checkpointing: bool = False,
    save_final: bool = False,
) -> dict:
    """
    Antreneaza un model de clasificare si il evalueaza pe test set.

    Args:
        model_name:    ID-ul modelului HuggingFace.
        dataset:       DatasetDict cu split-urile train/validation/test.
        tokenizer:     Tokenizer-ul corespunzator modelului.
        output_dir:    Director unde se salveaza checkpoint-ul.
        num_classes:   2 (REAL/FAKE) sau 3 (REAL/PARTIAL/FALS).
        epochs:        Numar de epoci.
        batch_size:    Dimensiunea batch-ului (train + eval).
        learning_rate: Rata de invatare initiala.
        warmup_ratio:  Proportie de pasi pentru warmup.
        weight_decay:  Regularizare L2.
        seed:          Seed pentru reproducibilitate.

    Returns:
        Dict cu metrici de test + timp de antrenare.
    """
    cfg = get_label_config(num_classes)
    num_labels = cfg["num_labels"]
    label2id = cfg["label2id"]
    id2label = cfg["id2label"]

    logger.info(f"Inițializare model: {model_name} ({num_classes} clase)")
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=num_labels,
        id2label=id2label,
        label2id=label2id,
        ignore_mismatched_sizes=True,
    )

    data_collator = DataCollatorWithPadding(tokenizer=tokenizer)
    class_weights = compute_class_weights(dataset, num_labels, id2label)
    compute_metrics_fn = make_compute_metrics(num_labels, id2label)

    checkpoint_dir = output_dir / "checkpoint"

    # gradient_checkpointing reduce memoria (necesar pt. modelele large pe 16GB),
    # cu cost de viteza. Trebuie dezactivat use_cache cand e activ.
    if gradient_checkpointing:
        model.gradient_checkpointing_enable()
        model.config.use_cache = False

    training_args = TrainingArguments(
        output_dir=str(checkpoint_dir),
        num_train_epochs=epochs,
        per_device_train_batch_size=batch_size,
        per_device_eval_batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        gradient_checkpointing=gradient_checkpointing,
        learning_rate=learning_rate,
        warmup_ratio=warmup_ratio,
        weight_decay=weight_decay,
        eval_strategy="epoch",
        save_strategy="epoch",
        save_total_limit=1,        # pastreaza doar cel mai bun checkpoint (spatiu Kaggle)
        save_only_model=True,      # doar greutatile, fara optimizer state (~3x mai mic pe disc)
        load_best_model_at_end=True,
        metric_for_best_model="macro_f1",
        greater_is_better=True,
        logging_steps=50,
        seed=seed,
        report_to="none",          # fara wandb / tensorboard
        fp16=torch.cuda.is_available(),
    )

    trainer = WeightedLossTrainer(
        class_weights=class_weights,
        model=model,
        args=training_args,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        processing_class=tokenizer,
        data_collator=data_collator,
        compute_metrics=compute_metrics_fn,
    )

    logger.info("Începe antrenarea...")
    start = time.time()
    trainer.train()
    training_time = round(time.time() - start, 1)
    logger.info(f"Antrenare finalizată în {training_time}s")

    # Evaluare pe test set
    logger.info("Evaluare pe test set...")
    test_metrics = trainer.evaluate(dataset["test"], metric_key_prefix="test")
    test_metrics["training_time_seconds"] = training_time
    test_metrics["model_name"] = model_name
    test_metrics["num_classes"] = num_classes

    logger.info(
        f"Test -> macro_F1={test_metrics.get('test_macro_f1')}, "
        f"accuracy={test_metrics.get('test_accuracy')}"
    )

    # Salvare predictii pe test set (pentru confusion matrix + error analysis)
    predictions_output = trainer.predict(dataset["test"])
    preds = np.argmax(predictions_output.predictions, axis=-1)
    true_labels = predictions_output.label_ids

    predictions_path = output_dir / "test_predictions.npz"
    np.savez(
        predictions_path,
        predictions=preds,
        true_labels=true_labels,
        logits=predictions_output.predictions,
    )
    logger.info(f"Predicții test salvate la: {predictions_path}")

    # Salvam istoricul de antrenare (curba macro_f1 / loss pe epoci) intr-un fisier
    # mic, INDEPENDENT de checkpoint - pentru grafice de validare + justificarea
    # numarului de epoci. Necesar fiindca checkpoint-ul (cu trainer_state.json) e sters.
    history_path = output_dir / "training_history.json"
    with open(history_path, "w", encoding="utf-8") as f:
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
    logger.info(f"Istoric antrenare salvat la: {history_path}")

    # Salvam modelul final (cel mai bun, deja reincarcat) + tokenizer pentru inferenta.
    # Folosit pentru cele mai bune modele, ca sa le poti testa pe stiri noi.
    if save_final:
        final_dir = output_dir / "model"
        trainer.save_model(str(final_dir))
        tokenizer.save_pretrained(str(final_dir))
        logger.info(f"Model final salvat pentru inferență la: {final_dir}")

    return test_metrics
