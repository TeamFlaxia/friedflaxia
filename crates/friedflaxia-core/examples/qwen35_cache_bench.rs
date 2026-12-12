//! Cached vs. uncached latency for the `qwen3.5-dllm` hybrid backbone.
//!
//! ```sh
//! cargo run --release -p friedflaxia-core --example qwen35_cache_bench -- \
//!   artifacts/qwen35-0.8b-diffusion-q8_0.gguf
//! ```
//!
//! "Uncached" is the free `denoise_topk`, which is what the pre-cache fallback
//! ran on every step (prefix + block recomputed from token 0). "Warm" is the
//! same block through a `DllmSession` whose committed GDN/KV prefix is reused.

use friedflaxia_core::gguf::Gguf;
use friedflaxia_core::models::dllm::{
    DllmConfig, DllmSession, denoise_step, denoise_topk_with_lora_timed,
};
use std::env;
use std::time::Instant;

const CONTEXT: usize = 65;
const BLOCK_START: usize = 32;
const BLOCK_END: usize = 64;

fn check_real_logits(gguf: &Gguf, bytes: &[u8]) {
    // Tiny block through the real Q8_0 weights: compare full logits, not just
    // the top-k ids, for cold and warm cached steps.
    let tokens: Vec<u32> = (0..8).map(|index| 100u32 + index * 11).collect();
    let block = (4, 8);
    let positions = [5usize, 6, 7];
    let mut session = DllmSession::new(gguf, bytes).expect("session");
    for step in 0..2 {
        let cached = session
            .denoise_step(&tokens, &positions, block)
            .expect("cached step");
        let oracle = denoise_step(gguf, bytes, &tokens, &positions, block).expect("uncached step");
        let max_diff = cached
            .logits
            .iter()
            .zip(&oracle.logits)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!("real GGUF step {step}: max |logit diff| cached vs uncached = {max_diff:e}");
        assert!(max_diff <= 2e-5, "real-model cache diverged: {max_diff:e}");
    }
}

fn main() {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| "artifacts/qwen35-0.8b-diffusion-q8_0.gguf".to_owned());
    let bytes = std::fs::read(&path).expect("read GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse GGUF");
    let config = DllmConfig::from_gguf(&gguf).expect("config");
    assert_eq!(config.n_layer, config.layer_kinds.len());

    check_real_logits(&gguf, &bytes);

    // A deterministic, in-vocabulary canvas. 65 tokens matches the reported
    // WASM measurement point; the active block is 32 tokens.
    let mut tokens = Vec::with_capacity(CONTEXT);
    for index in 0..CONTEXT {
        tokens.push(100u32 + (index as u32 * 37) % 4000);
    }
    let block = (BLOCK_START, BLOCK_END);
    let positions: Vec<usize> = (BLOCK_START..BLOCK_END).collect();

    println!(
        "context={} block={:?} linear_layers={} of {}",
        CONTEXT,
        block,
        config
            .layer_kinds
            .iter()
            .filter(|kind| matches!(kind, friedflaxia_core::models::dllm::LayerKind::Linear))
            .count(),
        config.n_layer,
    );

    let started = Instant::now();
    let (oracle, _) =
        denoise_topk_with_lora_timed(&gguf, &bytes, &tokens, &positions, block, 8, None)
            .expect("uncached");
    let uncached_ms = started.elapsed().as_secs_f64() * 1000.0;

    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    let started = Instant::now();
    let cold = session
        .denoise_topk(&tokens, &positions, block, 8)
        .expect("cold cached step");
    let cold_ms = started.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(cold.token_ids, oracle.token_ids, "cold step diverged");

    let started = Instant::now();
    let (warm, timings) = session
        .denoise_topk_with_lora_timed(&tokens, &positions, block, 8, None)
        .expect("warm cached step");
    let warm_ms = started.elapsed().as_secs_f64() * 1000.0;
    assert_eq!(warm.token_ids, oracle.token_ids, "warm step diverged");

    println!("prefix after cold step: {}", session.prefix_len());
    println!("uncached (prefix+block, {BLOCK_END} rows): {uncached_ms:8.1} ms");
    println!("cold session step ({BLOCK_END} rows):          {cold_ms:8.1} ms");
    println!(
        "warm cached step ({} rows):            {warm_ms:8.1} ms  ({:.2}x faster)",
        BLOCK_END - BLOCK_START,
        uncached_ms / warm_ms.max(1e-6)
    );
    println!(
        "warm stage split: embedding {:.0} ms, linear/GDN {:.0} ms, full-attn {:.0} ms, FFN {:.0} ms, logits {:.0} ms, topk {:.0} ms",
        timings.embedding_ms,
        timings.linear_ms,
        timings.full_attention_ms,
        timings.ffn_ms,
        timings.logits_ms,
        timings.topk_ms
    );
}
