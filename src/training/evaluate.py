"""
Metrici de evaluare pentru clasificare text.

make_compute_metrics -> fabrica de functii compatibile cu HuggingFace Trainer
full_report          -> raport detaliat (matrice de confuzie, per-clasa)
"""

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
from transformers import EvalPrediction

from src.training.config import ID2LABEL, NUM_LABELS


def make_compute_metrics(num_labels: int, id2label: dict[int, str]):
    """
    Fabrica de functii compute_metrics, parametrizata pe numarul de clase.

    Utilizare:
        compute_fn = make_compute_metrics(3, {0: "REAL", 1: "PARTIAL", 2: "FALS"})
        trainer = Trainer(..., compute_metrics=compute_fn)
    """
    label_indices = list(range(num_labels))

    def compute_metrics(eval_pred: EvalPrediction) -> dict:
        logits, labels = eval_pred
        if isinstance(logits, tuple):
            logits = logits[0]

        predictions = np.argmax(logits, axis=-1)

        macro_f1 = f1_score(labels, predictions, average="macro", zero_division=0)
        weighted_f1 = f1_score(labels, predictions, average="weighted", zero_division=0)
        accuracy = accuracy_score(labels, predictions)

        per_class_f1 = f1_score(
            labels, predictions,
            average=None, zero_division=0, labels=label_indices,
        )

        metrics = {
            "accuracy": round(float(accuracy), 4),
            "macro_f1": round(float(macro_f1), 4),
            "weighted_f1": round(float(weighted_f1), 4),
        }
        for idx, label_name in id2label.items():
            metrics[f"f1_{label_name.lower()}"] = round(float(per_class_f1[idx]), 4)

        return metrics

    return compute_metrics


# Instanta implicita pentru 3 clase (backwards compatible)
compute_metrics = make_compute_metrics(NUM_LABELS, ID2LABEL)


def full_report(
    logits: np.ndarray,
    labels: np.ndarray,
    num_labels: int = NUM_LABELS,
    id2label: dict[int, str] = ID2LABEL,
) -> dict:
    """
    Raport complet: classification_report + matrice de confuzie.

    Util pentru evaluarea finala pe test set, in afara Trainer-ului.
    """
    if isinstance(logits, tuple):
        logits = logits[0]

    predictions = np.argmax(logits, axis=-1)
    label_names = [id2label[i] for i in range(num_labels)]

    report = classification_report(
        labels,
        predictions,
        target_names=label_names,
        output_dict=True,
        zero_division=0,
    )

    cm = confusion_matrix(labels, predictions, labels=list(range(num_labels)))

    return {
        "classification_report": report,
        "confusion_matrix": cm.tolist(),
        "label_names": label_names,
    }
