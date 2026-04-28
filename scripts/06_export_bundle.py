"""Pack the chosen variant into a versioned, hash-stamped bundle.

The bundle layout is what the integrating app consumes via `ModelSource.directory(url)`
or `.bundle(...)`. Files are addressed by SHA-256 in MANIFEST.json so we can verify
integrity at runtime.

Output: artifacts/06_bundle/privacy-filter-<variant>-v<semver>/
    weights.safetensors
    tokenizer.json
    tokenizer_config.json
    special_tokens_map.json
    id2label.json
    model_config.json
    transitions.json   (optional — present only if 02_export_config.py emitted one)
    MANIFEST.json
And: privacy-filter-<variant>-v<semver>.tar.gz at the artifacts/06_bundle/ root.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CFG = ROOT / "artifacts" / "02_config"
QUANT = ROOT / "artifacts" / "04_quant"
DST = ROOT / "artifacts" / "06_bundle"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=["bf16", "int8", "int4"], default="int4")
    parser.add_argument("--version", default="0.1.0")
    return parser.parse_args()


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    args = parse_args()
    variant_dir = QUANT / args.variant
    weights = variant_dir / "weights.safetensors"
    if not weights.exists():
        raise SystemExit(f"Missing {weights}. Run 04_quantize_mlx.py first.")

    bundle_name = f"privacy-filter-{args.variant}-v{args.version}"
    bundle = DST / bundle_name
    bundle.mkdir(parents=True, exist_ok=True)

    files: list[Path] = []
    files.append(_copy(weights, bundle / "weights.safetensors"))
    for name in (
        "tokenizer.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
        "id2label.json",
        "model_config.json",
    ):
        src = CFG / name
        if src.exists():
            files.append(_copy(src, bundle / name))

    transitions = CFG / "transitions.json"
    if transitions.exists():
        files.append(_copy(transitions, bundle / "transitions.json"))

    manifest = {
        "name": bundle_name,
        "version": args.version,
        "variant": args.variant,
        "files": {p.name: sha256(p) for p in files},
    }
    (bundle / "MANIFEST.json").write_text(json.dumps(manifest, indent=2))

    archive = DST / f"{bundle_name}.tar.gz"
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(bundle, arcname=bundle_name)
    print(f"Wrote bundle {bundle}")
    print(f"Wrote archive {archive}")


def _copy(src: Path, dst: Path) -> Path:
    shutil.copy2(src, dst)
    return dst


if __name__ == "__main__":
    main()
