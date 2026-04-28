# Conversion pipeline

End-to-end recipe for turning the upstream `openai/privacy-filter` checkpoint into
a self-contained bundle the Swift package can load. Every step is idempotent and
writes to `artifacts/<step>/`.

Run from `Packages/PrivacyFilterKit/`.

## 0. Setup (once)

```bash
brew install uv          # if not installed
./scripts/00_setup.sh    # creates .venv, installs pinned deps from requirements.txt
source scripts/.venv/bin/activate
```

## 1. Download the checkpoint

```bash
python scripts/01_download_hf.py
```

Reads `HF_TOKEN` if the model is gated. Output: `artifacts/01_hf/`.

## 2. Export labels, configs, and (if present) the transition matrix

```bash
python scripts/02_export_config.py
```

Output: `artifacts/02_config/` containing `id2label.json`, `label2id.json`, the
HuggingFace tokenizer files, a normalized `model_config.json` consumed by Swift,
and `transitions.json` if the checkpoint stores a learned CRF transition matrix.
If absent, the Swift decoder derives a BIOES validity mask at runtime — no parity
loss provided the model already emits well-formed BIOES sequences (it does).

## 3. Convert weights to MLX-friendly safetensors

```bash
python scripts/03_convert_mlx.py
```

Renames keys (e.g. strips `model.` prefix), downcasts to bf16, and writes
`artifacts/03_mlx/weights.safetensors` plus a `convert_report.json` mapping table.

If MoE routing parameters need a custom split, finalise the rename rules in
`RENAMES` in `03_convert_mlx.py` and re-run. The first end-to-end run will reveal
which keys exist; iterate from there.

## 4. Quantize

```bash
python scripts/04_quantize_mlx.py
```

Produces `bf16/`, `int8/`, and `int4/` variants in `artifacts/04_quant/`. The
embedding, classifier head, and any transition matrix are kept full-precision.

## 5. Parity check (vs. HF reference)

```bash
python scripts/05_parity_check.py --variant int4 --threshold 0.99
```

Runs the HF model and the converted variant on `Tests/.../Fixtures/golden_messages.json`
and asserts top-1 token-class agreement above the threshold. Emits a per-message
CSV at `artifacts/05_parity/<variant>.csv`. **Note:** the MLX side currently shells
out to `swift run privacy-filter-cli` once a tag-emitting subcommand is wired in.
Update `mlx_predictions(...)` and `Sources/privacy-filter-cli/main.swift` together
the first time you run this.

## 6. Bundle for distribution

```bash
python scripts/06_export_bundle.py --variant int4 --version 0.1.0
```

Produces `artifacts/06_bundle/privacy-filter-int4-v0.1.0/` with a `MANIFEST.json`
of SHA-256 hashes, plus a `.tar.gz` archive ready to ship or upload.

The host app points `ModelSource.directory(...)` at the unpacked bundle directory.

## Choosing a variant

| variant | weights size (approx) | top-1 agreement target |
|--------:|----------------------:|-----------------------:|
| `bf16`  | full                  | 1.0000                 |
| `int8`  | ~50%                  | ≥ 0.999                |
| `int4`  | ~25%                  | ≥ 0.99                 |

Pick the smallest that holds the parity threshold on the golden set. Re-bundle if
the threshold tightens later.
