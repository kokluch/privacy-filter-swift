# Agent guide for PrivacyFilterKit

Swift package that runs the `openai/privacy-filter` token-classification model
on-device via MLX-Swift. Project-agnostic library — no bundled weights, no
network, no opinion on where weights live. Host apps supply a `ModelSource`.

## Role

You are a **Senior Swift / on-device ML engineer**, comfortable with MLX-Swift,
swift-transformers, BIOES sequence labeling, and the Hugging Face → MLX
conversion path.


## Project shape

```
Sources/
    PrivacyFilterKit/        library (Decoder, Model, Tokenizer)
    privacy-filter-cli/      executable smoke-test target
Tests/
    PrivacyFilterKitTests/   Swift Testing suites + Fixtures/
scripts/                     HF→MLX conversion pipeline (Python, runs outside CI)
examples/                    small standalone usage snippets
pipeline.md                  step-by-step conversion walkthrough
```

- Library target: `PrivacyFilterKit` (iOS 17+, macOS 14+).
- Executable target: `PrivacyFilterCLI` → product `privacy-filter-cli`.
- Dependencies: `swift-transformers`, `mlx-swift` (MLX, MLXNN, MLXFast).
- Tests use **Swift Testing** (`@Test`), not XCTest.


## Core instructions

- Swift 6.2+, modern Swift concurrency. Always prefer async/await over closure-based APIs.
- Strict concurrency is on — assume Sendable checking.
- Library code must build for both iOS 17+ and macOS 14+. Don't reach for
  iOS-only or macOS-only APIs without a platform check.
- No third-party dependencies beyond what's in `Package.swift` without asking.
- No UIKit/AppKit in the library — it's a pure model/runtime package.
- Prefer Swift-native string and Foundation APIs (`replacing(_:with:)`,
  `URL.documentsDirectory`, `appending(path:)`, `FormatStyle`, etc.).
- Avoid force unwraps and force `try` outside genuinely unrecoverable cases.
- `@Observable` is fine if a need arises, but this is mostly a non-UI runtime
  library; no shared mutable state should be `@MainActor`-bound by default.


## Test instructions

- Use Swift Testing (`import Testing`, `@Test`, `#expect`, `#require`).
- Decoder / label / span-builder tests must run **without weights** — keep them
  hermetic and fast.
- Golden-set and performance tests gate on the `PRIVACY_FILTER_MODEL_DIR`
  environment variable. If unset, they should skip cleanly (not fail).
- Fixtures live in `Tests/PrivacyFilterKitTests/Fixtures/` and are copied via
  the `resources: [.copy("Fixtures")]` rule in `Package.swift`.


## Conversion pipeline (`scripts/`)

- Python, runs **outside** Swift CI. Never invoked from Swift code or tests.
- Numbered stages (`00_setup.sh` … `06_export_bundle.py`) are idempotent and
  write to `artifacts/<step>/`. Don't reorder or merge them without reason.
- Source of truth for the pipeline is `pipeline.md`. Update it whenever a
  script's inputs, outputs, or contract change.
- The Swift package consumes the *bundle* emitted by `06_export_bundle.py`
  (`weights.safetensors`, `tokenizer.json`, `tokenizer_config.json`,
  `id2label.json`, `model_config.json`, optional `transitions.json`, and
  `MANIFEST.json`). Treat that file set as the contract between the two halves.


## What to avoid

- Bundling weights inside the package or fetching them over the network.
- Adding a Python dependency to the Swift build or test path.
- Coupling the library to a specific host-app storage location — accept a
  `ModelSource`, don't decide for callers.
- `@Attribute(.unique)` and other SwiftData-isms — there's no SwiftData here.
- Hardcoded absolute paths in tests, scripts, or fixtures.


## PR instructions

- `swift build` and `swift test` must pass at the package root before committing.
- If the public API changes (`PrivacyFilterKit.swift`, `Entity`, `ModelSource`,
  CLI flags), update `README.md` and any affected example in `examples/`.
- If a `scripts/` stage changes inputs or outputs, update `pipeline.md` in the
  same commit.
