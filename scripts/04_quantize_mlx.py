"""Optional int4 / int8 quantization pass over the bf16 weights.

Produces two variants side by side so the integrator can pick:
    artifacts/04_quant/bf16/   (== a copy of 03_mlx, kept for symmetry)
    artifacts/04_quant/int4/   (group_size=64 affine quant)
    artifacts/04_quant/int8/

Embedding + classifier-head + transition matrix layers are kept full-precision —
quantizing the head trashes label probabilities for low-frequency classes.
"""
from __future__ import annotations

import shutil
from pathlib import Path

import mlx.core as mx
import mlx.nn as nn

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "artifacts" / "03_mlx" / "weights.safetensors"
DST = ROOT / "artifacts" / "04_quant"

PROTECTED_PREFIXES = (
    "embed",
    "wte",
    "classifier",
    "score",
    "crf",
    "transitions",
)


def is_protected(name: str) -> bool:
    return any(name.startswith(prefix) for prefix in PROTECTED_PREFIXES)


def quantize_variant(bits: int, group_size: int = 64) -> Path:
    out_dir = DST / f"int{bits}"
    out_dir.mkdir(parents=True, exist_ok=True)

    arrays = mx.load(str(SRC))
    quantized: dict[str, mx.array] = {}
    for name, value in arrays.items():
        if is_protected(name) or value.ndim < 2:
            quantized[name] = value
            continue
        w_q, scales, biases = mx.quantize(value, group_size=group_size, bits=bits)
        quantized[f"{name}.weight"] = w_q
        quantized[f"{name}.scales"] = scales
        quantized[f"{name}.biases"] = biases

    mx.save_safetensors(
        str(out_dir / "weights.safetensors"),
        quantized,
        metadata={"format": "mlx-quant", "bits": str(bits), "group_size": str(group_size)},
    )
    return out_dir


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    bf16_dir = DST / "bf16"
    bf16_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(SRC, bf16_dir / "weights.safetensors")

    for bits in (8, 4):
        out = quantize_variant(bits=bits)
        print(f"Wrote {out}")

    print("\nNext: python scripts/05_parity_check.py --variant int4   # or bf16 / int8")


if __name__ == "__main__":
    main()
