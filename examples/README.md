# Examples

`basic_extraction.swift` is a standalone snippet. It is **not** a build target of
this package — it documents the calling pattern. Drop it into any Swift project
that depends on `PrivacyFilterKit` and adjust the model directory path.

For an end-to-end CLI smoke test that *is* part of this package, use:

```bash
swift run privacy-filter-cli --model-dir /path/to/bundle "Hi Alice"
```
