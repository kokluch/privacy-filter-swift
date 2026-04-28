"""Export label table, tokenizer config, model config, and (if present) CRF transition matrix.

Inputs : artifacts/01_hf/
Outputs: artifacts/02_config/
            id2label.json
            label2id.json
            tokenizer.json
            tokenizer_config.json
            special_tokens_map.json
            model_config.json    (subset consumed by Swift)
            transitions.json     (only if learned transitions exist in the model)
"""
from __future__ import annotations

import json
import shutil
from pathlib import Path
from types import SimpleNamespace

import torch
from safetensors import safe_open

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "artifacts" / "01_hf"
DST = ROOT / "artifacts" / "02_config"

# Candidate parameter names a CRF / linear-chain transition matrix could be stored under.
TRANSITION_KEYS = (
    "crf.transitions",
    "transitions",
    "classifier.transitions",
    "decoder.transitions",
)


def copy(name: str, *, optional: bool = False) -> None:
    src = SRC / name
    if not src.exists():
        if optional:
            return
        raise FileNotFoundError(src)
    shutil.copy2(src, DST / name)


def load_config() -> SimpleNamespace:
    """Load config.json directly. The upstream `openai_privacy_filter` model_type
    is not registered in stock transformers, so AutoConfig cannot resolve it.
    The script only reads simple scalar/dict attributes, so a SimpleNamespace works."""
    raw = json.loads((SRC / "config.json").read_text())
    if "num_labels" not in raw and "id2label" in raw:
        raw["num_labels"] = len(raw["id2label"])
    return SimpleNamespace(**raw)


def export_label_tables(config: SimpleNamespace) -> None:
    id2label = {int(k): v for k, v in config.id2label.items()}
    label2id = {v: int(k) for k, v in id2label.items()}
    (DST / "id2label.json").write_text(
        json.dumps({str(k): v for k, v in sorted(id2label.items())}, indent=2)
    )
    (DST / "label2id.json").write_text(json.dumps(label2id, indent=2))
    print(f"Wrote {len(id2label)} labels.")


def export_model_config(config: SimpleNamespace) -> None:
    payload = {
        "hiddenSize": int(getattr(config, "hidden_size", 640)),
        "numLayers": int(getattr(config, "num_hidden_layers", 8)),
        "numAttentionHeads": int(getattr(config, "num_attention_heads", 14)),
        "numKeyValueHeads": int(getattr(config, "num_key_value_heads", 2)),
        "numExperts": int(getattr(config, "num_local_experts", 128)),
        "topK": int(getattr(config, "num_experts_per_tok", 4)),
        "vocabSize": int(getattr(config, "vocab_size", 50257)),
        "maxPositionEmbeddings": int(getattr(config, "max_position_embeddings", 131072)),
        "numLabels": int(getattr(config, "num_labels", 33)),
    }
    (DST / "model_config.json").write_text(json.dumps(payload, indent=2))
    print(f"Wrote model_config.json: {payload}")


def export_transitions() -> None:
    safetensor_files = sorted(SRC.glob("*.safetensors"))
    for st in safetensor_files:
        with safe_open(st, framework="pt") as f:
            for key in TRANSITION_KEYS:
                if key in f.keys():
                    tensor: torch.Tensor = f.get_tensor(key)
                    matrix = tensor.detach().to(torch.float32).cpu().tolist()
                    (DST / "transitions.json").write_text(json.dumps(matrix))
                    print(f"Found transition matrix at {key} ({tensor.shape})")
                    return
    print("No CRF transitions in checkpoint — Swift will derive a BIOES validity mask.")


def main() -> None:
    DST.mkdir(parents=True, exist_ok=True)
    config = load_config()
    export_label_tables(config)
    export_model_config(config)
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "vocab.json",
        "merges.txt",
    ):
        copy(name, optional=True)
    export_transitions()
    print("\nNext: python scripts/03_convert_mlx.py")


if __name__ == "__main__":
    main()
