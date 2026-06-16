#!/usr/bin/env python3
"""Inferenta: clasifica stiri noi cu un model antrenat (REAL / PARTIAL / FALS).

Modelul trebuie salvat cu save_final=True (vezi run_training.py), din directorul {rezultate}/model/;
ruleaza pe GPU, MPS sau CPU. Utilizare: python src/inference/predict.py --model-dir DIR
(--text "..." | --files a.txt b.txt | --input-dir stiri/).
"""
import argparse
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_MAX_LENGTH = 512


def pick_device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load(model_dir: str):
    tok = AutoTokenizer.from_pretrained(model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(model_dir)
    model.eval()
    device = pick_device()
    model.to(device)
    # id2label vine din config-ul modelului (setat la antrenare)
    id2label = {int(k): v for k, v in model.config.id2label.items()}
    return model, tok, id2label, device


@torch.no_grad()
def predict_one(text: str, model, tok, id2label, device, max_length=DEFAULT_MAX_LENGTH) -> dict:
    n_tokens = len(tok.encode(text, add_special_tokens=True))
    enc = tok(text, truncation=True, max_length=max_length, return_tensors="pt").to(device)
    logits = model(**enc).logits[0]
    probs = F.softmax(logits, dim=-1).cpu().tolist()
    pred_id = int(torch.tensor(probs).argmax())
    return {
        "predicted": id2label[pred_id],
        "confidence": probs[pred_id],
        "probs": {id2label[i]: round(p, 4) for i, p in enumerate(probs)},
        "n_tokens": n_tokens,
        "truncated": n_tokens > max_length,
    }


def collect_texts(args) -> list[tuple[str, str]]:
    """Returneaza lista de (nume, text)."""
    items = []
    if args.text:
        items.append(("--text", args.text))
    for f in args.files or []:
        items.append((f, Path(f).read_text(encoding="utf-8")))
    if args.input_dir:
        for p in sorted(Path(args.input_dir).glob("*.txt")):
            items.append((p.name, p.read_text(encoding="utf-8")))
    return items


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, help="Directorul modelului salvat ({...}/model)")
    ap.add_argument("--text", help="Un singur text de clasificat")
    ap.add_argument("--files", nargs="+", help="Fișiere .txt (un articol per fișier)")
    ap.add_argument("--input-dir", help="Folder cu fișiere .txt")
    ap.add_argument("--max-length", type=int, default=DEFAULT_MAX_LENGTH)
    args = ap.parse_args()

    texts = collect_texts(args)
    if not texts:
        ap.error("dă --text, --files sau --input-dir")

    model, tok, id2label, device = load(args.model_dir)
    print(f"Model: {args.model_dir}  | device: {device}  | clase: {list(id2label.values())}\n")

    for name, text in texts:
        r = predict_one(text, model, tok, id2label, device, args.max_length)
        trunc = f"  TRUNCHIAT (text {r['n_tokens']} tokeni > {args.max_length})" if r["truncated"] else ""
        print("=" * 70)
        print(f"[{name}]")
        print(f"  Predicție:   {r['predicted']}  (încredere {r['confidence']:.1%}){trunc}")
        print(f"  Probabilități: " + "  ".join(f"{k}={v:.2%}" for k, v in r["probs"].items()))
        preview = " ".join(text.split())[:160]
        print(f"  Text: {preview}...")


if __name__ == "__main__":
    main()
