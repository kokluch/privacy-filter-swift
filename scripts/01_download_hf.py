"""Download openai/privacy-filter from Hugging Face into artifacts/01_hf/.

Idempotent — re-running only fetches missing files. Uses HF_TOKEN env var if present.
"""
from __future__ import annotations

import os
from pathlib import Path

from huggingface_hub import snapshot_download

REPO_ID = "openai/privacy-filter"
ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts" / "01_hf"


def main() -> None:
    ARTIFACTS.mkdir(parents=True, exist_ok=True)
    token = os.environ.get("HF_TOKEN")
    path = snapshot_download(
        repo_id=REPO_ID,
        local_dir=ARTIFACTS,
        local_dir_use_symlinks=False,
        token=token,
        allow_patterns=[
            "*.json",
            "*.safetensors",
            "tokenizer*",
            "special_tokens_map.json",
            "vocab*",
            "merges*",
        ],
    )
    print(f"Downloaded to {path}")
    print("Next: python scripts/02_export_config.py")


if __name__ == "__main__":
    main()
