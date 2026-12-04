# zemberek-rs

Zero-dependency `#![no_std]` Rust & WebAssembly Turkish NLP engine — powered by [Zemberek-NLP](https://github.com/ahmetaa/zemberek-nlp) (`100.0%` Java parity across morphology, disambiguation, spellchecking, deasciification, and contextual text normalization).

## Highlights

- **Zero External Dependencies:** All 9 workspace crates compile with `0` third-party dependencies in [`Cargo.lock`](Cargo.lock) (`#![no_std]` + `alloc` across core crates) under pure **Apache-2.0**.
- **Zero-Copy `.zmbk` Model Packs:** `64`-byte-aligned binary containers (`zemberek_lite.zmbk` at `3.35 MiB` / `4.50 MiB` Wasm RAM; `zemberek_studio.zmbk` at `22.8 MiB` / `46.44 MiB` warm Wasm RAM) ready for `mmap` on native hosts or streaming `WebAssembly.Memory` loads in browsers and edge runtimes.
- **High Throughput & Bounded Memory:**
  - `276,000 tok/s` uncached strict morphological analysis (`3.62 µs/tok`).
  - `113,300 tok/s` end-to-end morphological analysis + trigram Viterbi disambiguation (`44.7 µs/sentence`).
  - `0.50 ms` per 20-word paragraph proofreading in V8 WebAssembly (`339 KiB` gzipped `.wasm`, `0 B` memory growth across `100,000` sentences).

## Workspace Crates

| Crate | `#![no_std]` | Description |
| :--- | :---: | :--- |
| [`zemberek-pack`](crates/zemberek-pack) | Yes | `64B`-aligned `.zmbk` container, `PackedDictItem`, `MultiLevelMphf`, quantized weight & block-CSR views |
| [`zemberek-core`](crates/zemberek-core) | Yes | Turkish alphabet, casing, phonology, syllable extractor, numeral endings, and pronunciation guesser |
| [`zemberek-tok`](crates/zemberek-tok) | Yes | Single-pass DFA Turkish tokenizer, perceptron sentence extractor, detokenizer, and UTF-8/UTF-16 spans |
| [`zemberek-morph`](crates/zemberek-morph) | Yes | `68,444`-item lexicon, exact & ASCII-tolerant Stem CSR Radix Trie, `DynamicStemTrie`, Byte-FST analyzer & `WordGenerator` |
| [`zemberek-disambig`](crates/zemberek-disambig) | Yes | Quantized `FastPerceptronDisambiguator` (Trigram Viterbi, Beam-8, and Greedy decoders) |
| [`zemberek-spell`](crates/zemberek-spell) | Yes | Error-tolerant Turkish Stem+Ending CSR spellchecker ranked by `CleanWordLm` |
| [`zemberek-deasc`](crates/zemberek-deasc) | Yes | Contextual 2-pass SOV `LatticeDeasciifier` + 5-state `CharacterHarmonyModel` & `CircumflexMode` |
| [`zemberek-norm`](crates/zemberek-norm) | Yes | `SpanLatticePerceptronNormalizer` & span-level diagnostic classifier (`Spelling`, `CliticSplitMerge`, `DeasciifyOrColloquial`) |
| [`zemberek-wasm`](crates/zemberek-wasm) | `std` *(wasm32)* | Zero-copy WebAssembly worker C-ABI (`wasm32-unknown-unknown`) with bounded associative caches |

TypeScript / JavaScript bindings live in [`packages/wasm`](packages/wasm) (`@zemberek/wasm`). Browser extensions and Hunspell dictionaries built on top of `zemberek-rs` live in [`mdakin/zemberek-browser`](https://github.com/mdakin/zemberek-browser).

## Quick Start

### 1. Fetch Prebuilt `.zmbk` Model Packs & Verify Wasm

```bash
# Download zemberek_lite.zmbk and zemberek_step2.zmbk into ./testdata
./tools/fetch_packs.sh

# Build the WebAssembly engine & run V8 checks
cargo build --profile wasm-release --target wasm32-unknown-unknown -p zemberek-wasm
node tools/verify_wasm.mjs
```

### 2. Regenerate `.zmbk` Packs & Run Full Java Parity Suite (Optional)

If you have a local [`zemberek-nlp`](https://github.com/ahmetaa/zemberek-nlp) checkout alongside this repository (`../zemberek-nlp`):

```bash
./tools/export_zmbk.sh ../zemberek-nlp ./testdata
cargo test --workspace --release
```

## Architecture

See [`ARCHITECTURE.md`](ARCHITECTURE.md) for binary `.zmbk` section layouts, FST materialization details, and step-by-step parity gates.

## License

Licensed under the [Apache License, Version 2.0](LICENSE).
