"""Parity check: HF reference model vs the converted MLX variant on a fixture set.

Asserts that top-1 token-class agreement is above a configurable threshold and
emits a per-message CSV diff. The fixture lives at Tests/PrivacyFilterKitTests/Fixtures/golden_messages.json.

Usage:
    python scripts/05_parity_check.py --variant int4 --threshold 0.99
"""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import torch
from transformers import AutoModelForTokenClassification, AutoTokenizer

ROOT = Path(__file__).resolve().parent.parent
HF_DIR = ROOT / "artifacts" / "01_hf"
FIXTURE = ROOT / "Tests" / "PrivacyFilterKitTests" / "Fixtures" / "golden_messages.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["bf16", "int8", "int4"], default="bf16")
    parser.add_argument("--threshold", type=float, default=0.99)
    return parser.parse_args()


def reference_predictions(messages: list[str]) -> list[list[int]]:
    tokenizer = AutoTokenizer.from_pretrained(HF_DIR)
    model = AutoModelForTokenClassification.from_pretrained(HF_DIR)
    model.eval()
    out: list[list[int]] = []
    for text in messages:
        encoded = tokenizer(text, return_tensors="pt", truncation=True, max_length=512)
        with torch.no_grad():
            logits = model(**encoded).logits[0]
        out.append(logits.argmax(dim=-1).tolist())
    return out


def mlx_predictions(messages: list[str], variant: str) -> list[list[int]]:
    # The Swift model is what's actually shipped; here we shell out to the CLI
    # for end-to-end parity (it loads the same artifact bundle).
    raise SystemExit(
        "Stub: invoke the Swift CLI via `swift run privacy-filter-cli --model-dir ... --predict-tags <text>`.\n"
        "Wire that subcommand in Sources/privacy-filter-cli/main.swift and remove this stub."
    )


def main() -> None:
    args = parse_args()
    fixture = json.loads(FIXTURE.read_text()) if FIXTURE.exists() else {"messages": []}
    messages: list[str] = [m["text"] for m in fixture.get("messages", [])]
    if not messages:
        raise SystemExit(f"No fixtures at {FIXTURE}")

    ref = reference_predictions(messages)
    out = mlx_predictions(messages, args.variant)

    rows = []
    total = matches = 0
    for text, r, o in zip(messages, ref, out):
        n = min(len(r), len(o))
        agree = sum(1 for i in range(n) if r[i] == o[i])
        rows.append((text[:60], n, agree, agree / n if n else 0.0))
        total += n
        matches += agree

    csv_path = ROOT / "artifacts" / "05_parity" / f"{args.variant}.csv"
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["text", "tokens", "matches", "ratio"])
        writer.writerows(rows)

    ratio = matches / total if total else 0.0
    print(f"Top-1 agreement: {ratio:.4f} (target >= {args.threshold})")
    if ratio < args.threshold:
        raise SystemExit(1)
    print("Next: python scripts/06_export_bundle.py --variant " + args.variant)


if __name__ == "__main__":
    main()
