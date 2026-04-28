"""Convert HF safetensors weights to MLX-friendly safetensors layout.

The privacy-filter model uses sparse MoE FFN blocks which mlx-lm does not yet
convert out of the box. We do a custom rename + dtype downcast to bf16 here,
preserving every parameter under a name the Swift forward pass expects.

Inputs : artifacts/01_hf/  (safetensors weights from HF)
         artifacts/02_config/model_config.json
Outputs: artifacts/03_mlx/
            weights.safetensors
            convert_report.json   (mapping table + any dropped/renamed parameters)
"""
from __future__ import annotations

import json
import re
from pathlib import Path

import mlx.core as mx
import numpy as np
import torch
from safetensors import safe_open
from safetensors.numpy import save_file
from tqdm import tqdm

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "artifacts" / "01_hf"
DST = ROOT / "artifacts" / "03_mlx"

# HF-name -> MLX-name rewrites. Patterns are applied in order.
RENAMES: list[tuple[str, str]] = [
    # Strip the classifier-head wrapper if any.
    (r"^model\.", ""),
    # Standard transformer naming. Real renames depend on actual checkpoint key namespace,
    # filled in once we inspect a real download.
]


def rename(key: str) -> str:
    for pattern, replacement in RENAMES:
        key = re.sub(pattern, replacement, key)
    return key


def to_bf16_numpy(tensor: torch.Tensor) -> np.ndarray:
    if tensor.dtype == torch.bfloat16:
        return tensor.view(torch.uint16).cpu().numpy()
    if tensor.dtype in (torch.float32, torch.float16):
        return tensor.to(torch.bfloat16).view(torch.uint16).cpu().numpy()
    return tensor.cpu().numpy()


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    safetensor_files = sorted(SRC.glob("*.safetensors"))
    if not safetensor_files:
        raise SystemExit(f"No safetensors in {SRC}. Run 01_download_hf.py first.")

    out: dict[str, np.ndarray] = {}
    report: dict[str, dict[str, str]] = {}

    for st in safetensor_files:
        with safe_open(st, framework="pt") as f:
            for key in tqdm(f.keys(), desc=st.name):
                tensor = f.get_tensor(key)
                new_key = rename(key)
                out[new_key] = to_bf16_numpy(tensor)
                report[key] = {
                    "renamed": new_key,
                    "shape": list(tensor.shape),
                    "dtype": str(tensor.dtype),
                }

    save_file(out, str(DST / "weights.safetensors"), metadata={"format": "mlx-bf16"})
    (DST / "convert_report.json").write_text(json.dumps(report, indent=2))

    # Round-trip load with MLX to verify the shard is readable.
    arrays = mx.load(str(DST / "weights.safetensors"))
    print(f"Wrote {len(out)} arrays. MLX round-trip loaded {len(arrays)} arrays.")
    print("Next: python scripts/04_quantize_mlx.py")


if __name__ == "__main__":
    main()
