# PrivacyFilterKit

Swift package that runs the [`openai/privacy-filter`](https://huggingface.co/openai/privacy-filter)
token-classification model on-device via MLX-Swift, exposing a small Swift API for
extracting eight categories of privacy-sensitive spans from text:

- `accountNumber`
- `address`
- `email`
- `person`
- `phone`
- `url`
- `date`
- `secret`

The package is project-agnostic. It does not bundle weights, does not fetch over the
network, and does not decide where weights live — the host app supplies a
`ModelSource` (a directory URL, or a `Bundle` + subdirectory).

## Public API

```swift
import PrivacyFilterKit

let kit = try await PrivacyFilterKit(source: .directory(modelDir))

let names: [String] = try await kit.extractNames(from: "Hi Alice and Bob, ...")
let entities: [Entity] = try await kit.extractEntities(from: text)
```

`Entity` carries `type`, `text`, and a `Range<String.Index>` into the original input.

## Layout

```
Sources/
    PrivacyFilterKit/         library target
    privacy-filter-cli/       executable for end-to-end smoke tests
Tests/
    PrivacyFilterKitTests/    Swift Testing suites + fixtures
scripts/                      reproducible HF→MLX conversion pipeline (see pipeline.md)
examples/                     small standalone usage examples
```

## Building & testing

```bash
cd Packages/PrivacyFilterKit
swift build
swift test
```

Decoder, label, and span-builder tests run without weights. Golden-set and performance
suites are skipped unless `PRIVACY_FILTER_MODEL_DIR` points at a converted bundle:

```bash
PRIVACY_FILTER_MODEL_DIR=/path/to/privacy-filter-int4-v0.1.0 swift test
```

## Producing a model bundle

The conversion pipeline lives entirely under `scripts/`. It is run **outside this
package** (no Python in CI) and produces a self-contained tarball that the host app
can ship or download. See [`pipeline.md`](pipeline.md) for the script-by-script
walkthrough.

## CLI

```bash
swift run privacy-filter-cli --model-dir /path/to/bundle "Hi Alice, your code is 1234."
# private_person  [3,8)   Alice
# secret          [22,26) 1234
```

## Integration

The host app picks where weights live. Two common patterns:

```swift
// Bundled in the app (size hit, but available immediately).
let kit = try await PrivacyFilterKit(source: .bundle(.main, subdirectory: "PrivacyFilter"))

// Downloaded on first launch into Caches/.
let kit = try await PrivacyFilterKit(source: .directory(cacheURL))
```

Either way, the directory must contain the files emitted by `scripts/06_export_bundle.py`:
`weights.safetensors`, `tokenizer.json`, `tokenizer_config.json`, `id2label.json`,
`model_config.json`, optional `transitions.json`, and `MANIFEST.json`.
