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

# mlx 0.21.1 is missing some Metal quantize kernels (e.g. affine_quantize_uint16_t_gs_64_b_8
# for int8 + group_size=64). Run quantize on CPU to dodge the kernel lookup.
QUANT_STREAM = mx.cpu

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
        # CPU affine-quantize requires float32 input; cast back to bf16 for scales/biases
        # to match what the Metal path would have produced.
        as_fp32 = value.astype(mx.float32, stream=QUANT_STREAM)
        w_q, scales, biases = mx.quantize(as_fp32, group_size=group_size, bits=bits, stream=QUANT_STREAM)
        scales = scales.astype(value.dtype, stream=QUANT_STREAM)
        biases = biases.astype(value.dtype, stream=QUANT_STREAM)
        mx.eval(w_q, scales, biases)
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
