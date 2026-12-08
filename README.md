# FriedFlaxia

**GGUF-first, memory-bounded inference engine for Flaxia Crowd.**

FriedFlaxia is a Rust inference runtime that replaces ONNX Runtime in Flaxia Crowd's
browser and native nodes. It reads standard GGUF files, keeps weights quantized, and
loads only the tensors a task needs.

## Scope

The initial target is the set of models Flaxia Crowd actually runs:

| Task | Model | Format |
|---|---|---|
| Translation (`text-generation`) | PLaMo 3 Translate 0.8B | GGUF (Q4_0) |
| AI tags (`decision`) | LiquidAI d1-omni-600M | GGUF (Q8_0 + mmproj) |
| Post/CC embeddings | EmbeddingGemma 2 | GGUF (Q8_0 + mmproj) |
| NSFW detection | NudeNet 320n + NMS | GGUF (converted from ONNX) |

Everything else in `ai-inference` is out of scope.

## Production path vs reference tools

**Production path = Rust: `friedflaxia-core` (GGUF/tokenizer/model IO and the
forward pass) and `friedflaxia-train` (offline LoRA updates).** The Python
scripts under `tools/` — `tools/convert_dllm.py` in particular — and the
upstream dLLM Python trainer (PEFT/SFT recipes) are **reference implementations
only**. They document the checkpoint mapping and the training algorithm, and
are kept for validation during the migration; they are not part of the shipped
runtime, are not called by Crowd nodes or Theia, and must not be treated as the
source of truth for artifacts. See [tools/README.md](tools/README.md) for the
replacement status and compatibility notes.

Training is off-time only: the inference path stays forward-only and never
updates model weights. `friedflaxia-train` is a separate native CLI that reads
an existing LoRA adapter plus a round file and writes a new adapter GGUF via the
Rust `Writer`; the result is distributed as a new immutable pin. See
[docs/dllm-denoise.md](docs/dllm-denoise.md#offline-training-and-the-off-time-policy).

## Principles

- **GGUF is the weight container.** No custom weight format.
- **Quantization stays in the weights.** Q4_0/Q8_0 blocks are dequantized on the fly;
  embedding gathers work directly on quantized rows.
- **Memory is bounded before loading.** Header parsing and tensor indexes are separate
  from tensor payload loading.
- **Browser and native share the core.** `friedflaxia-core` is dependency-free Rust and
  builds for `wasm32-unknown-unknown` as well as native targets.
- **TDD.** Behavior is defined by tests first, including golden values for quant blocks.

## Status

Implemented and tested:

- GGUF v2/v3 metadata and tensor-index parser, with tokenizer metadata skipping
- Q4_0, Q4_1, Q6_K, Q8_0 and BF16 dequantization, plus F16 scale decoding
- Quantized matrix-vector kernels for Q4_0/Q4_1/Q6_K/Q8_0/F32/BF16
- GGUF tokenizer metadata and tokenizers:
  - BPE for `gpt2` (d1-omni), `gemma4` (EmbeddingGemma 2) and `qwen3` (dLLM)
  - Unigram for `plamo3` (PLaMO 3 Translate)
- Architecture-scoped configuration reader
- Tensor views with quantized row access
- RMSNorm, LayerNorm, tanh/erf GELU, SiLU, softmax, NeoX/YaRN RoPE and pooling
- **EmbeddingGemma 2 text forward pass**
- **EmbeddingGemma 2 vision + audio encoders and multimodal fusion**
- **d1-omni decision forward pass** (text, image and audio prefixes)
- **d1-omni SigLIP2 vision tower and FastConformer audio encoder**
- **NudeNet YOLOv8n 320 forward pass + class-agnostic NMS**
- **PLaMO 3 Translate forward pass** (YaRN/full + plain/SWA RoPE, fused QKV,
  GQA, SwiGLU, post norms, greedy next-token)

Real-model parity:

| Model | Check | Result |
|---|---|---|
| EmbeddingGemma 2 Q8_0 | ONNX `sentence_embedding` | cosine `0.99994`, max abs `0.00136` |
| EmbeddingGemma 2 Q8_0 | HF tokenizer IDs / decode | exact |
| d1-omni Q8_0 | HF tokenizer IDs / decode | exact |
| d1-omni Q8_0 | ONNX decision logits (3 qtypes) | max abs `0.022` |
| EmbeddingGemma 2 + mmproj Q8_0 | vision encoder vs ONNX | max abs `0.16`, cosine `>0.9999` |
| EmbeddingGemma 2 + mmproj Q8_0 | audio encoder vs ONNX | mean abs `0.06`, cosine `0.999` |
| EmbeddingGemma 2 multimodal | end-to-end sentence embedding | cosine `0.9997` |
| d1-omni mmproj Q8_0 | SigLIP2 vision vs ONNX | cosine `0.9997` |
| d1-omni mmproj Q8_0 | FastConformer audio vs ONNX | cosine `0.9999` |
| NudeNet 320n F32 | ONNX raw output | max abs `<0.0002` |
| NudeNet 320n F32 | ONNX NonMaxSuppression | 100 selected boxes exact |
| PLaMO 3 Translate Q4_0 | llama.cpp top-10 logits | exact top-10, max logit delta `<0.5` |
| PLaMO 3 Translate Q4_0 | HF tokenizer IDs / decode | exact |

```sh
FRIEDFLAXIA_EMBED_GEMMA_GGUF=/path/embeddinggemma-2-Q8_0.gguf \
  cargo test --release --test embeddinggemma -- --ignored --nocapture
FRIEDFLAXIA_D1_GGUF=/path/d1-omni-600M-Q8_0.gguf \
  cargo test --release --test d1omni -- --ignored --nocapture
FRIEDFLAXIA_PLAMO_GGUF=/path/plamo-3-translate-0.8b-Q4_0.gguf \
  cargo test --release --test plamo3 -- --ignored --nocapture
```

CI downloads each pinned GGUF, verifies its SHA-256, then runs the tokenizer and
forward parity jobs.

Additionally:

- PLaMO KV cache (`PlamoSession`) with prefill + single-token decode
- Batched Q4_0/Q8_0 matmul kernels (`quant::matmul_*`) and batched encoder /
  prefill passes
- `qwen3-dllm` masked-diffusion denoise step (block attention mask, full logits
  or top-k candidates, LoRA adapters, wasm bindings)
- `qwen3-dllm-lora` adapter loading (`Model.withLora`) and a Rust GGUF `Writer`
  + offline `friedflaxia-train` CLI (`es-lora` / `sft` / `grpo`) for adapter
  updates
- wasm-bindgen package (`friedflaxia-wasm`) with `Model`, `MultimodalModel`
  and `D1MultimodalModel`
- Node smoke test against the real Q8_0 model
- Crowd uses FriedFlaxia for embed-gemma, vector-embed (text/image/audio),
  d1 decisions (text/image/audio), PLaMO translation and NudeNet 320n.

## Batching

`quant::matmul_q4_0` / `matmul_q8_0` dequantize each weight block once and reuse
it across a tile of tokens. EmbeddingGemma's encoder and PLaMO's prefill now go
through those kernels, so the weight matrix is streamed once per 16-token tile
instead of once per token. Single-token decode still uses the per-token kernels, so decode
numbers are unchanged. The ignored test
`embeddinggemma_batched_long_sequence_timing` prints the per-token cost for
9/64/256 tokens.

Flaxia Crowd caps one encoder sequence at 2048 tokens
(`MAX_EMBED_GEMMA_TOKENS`); longer input is truncated with BOS/EOS preserved.

Next slices:

1. Tensor range loader for streaming GGUF payloads
2. WebM frame decoding for video vector-embeddings
3. NudeNet 640m
4. Further SIMD kernels and wasm size/load tuning

## Theia dLLM denoise

Theia runs small masked-diffusion LMs across Crowd nodes and merges their
per-position token distributions. The implemented `denoise_step` / `denoise_topk`
API, the block attention mask, the implemented LoRA adapter path
(`Model.withLora`, Crowd adapter pins and `theia-expert-*` capability wiring),
and the remaining work (block/KV cache, real-model parity, a real LoRA pin) are
documented in [docs/dllm-denoise.md](docs/dllm-denoise.md). The offline training
CLI and the "no learning during inference" policy are described in the same
note. The Rust `Writer` now produces loadable `qwen3-dllm-lora` GGUFs, so the
Python converter and Python trainer remain reference material only.

## wasm

```sh
./scripts/build-wasm.sh web          # browser ESM package
./scripts/build-wasm.sh nodejs /tmp/friedflaxia-nodejs
node scripts/wasm-smoke.cjs /tmp/friedflaxia-nodejs /path/embeddinggemma-2-Q8_0.gguf
```

## Development

```sh
cargo fmt --check
cargo clippy --all-targets -- -D warnings
cargo test
```

Inspect a GGUF header:

```sh
cargo run --example inspect -- /path/to/model.gguf
```

The parser only needs the header and the alignment padding, so a bounded HTTP Range
request is enough for inspection.

## Credits

- [GGUF](https://github.com/ggml-org/ggml) from the ggml / llama.cpp project — the model file format
- [wasm-bindgen](https://rustwasm.github.io/wasm-bindgen/) / [js-sys](https://github.com/rustwasm/wasm-bindgen/tree/main/crates/js-sys) / [wasm-bindgen-futures](https://rustwasm.github.io/wasm-bindgen/) — WebAssembly bindings
- [libm](https://github.com/rust-lang/libm) (a port of musl's libm) — portable math
- [fancy-regex](https://github.com/fancy-regex/fancy-regex) / [regex](https://github.com/rust-lang/regex) — tokenizer regexes
- [serde](https://serde.rs/) / [serde_json](https://github.com/serde-rs/json) — JSON

## License

MIT
