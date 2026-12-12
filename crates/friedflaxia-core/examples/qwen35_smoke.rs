//! Smoke test for the `qwen3.5-dllm` hybrid path.
//!
//! ```sh
//! cargo run --release -p friedflaxia-core --example qwen35_smoke -- \
//!   artifacts/qwen35-0.8b-diffusion-q4_0.gguf
//! ```

use friedflaxia_core::gguf::Gguf;
use friedflaxia_core::models::dllm::{DllmConfig, denoise_topk};
use std::env;
use std::time::Instant;

fn main() {
    let path = env::args()
        .nth(1)
        .unwrap_or_else(|| "artifacts/qwen35-0.8b-diffusion-q4_0.gguf".to_owned());
    let bytes = std::fs::read(&path).expect("read GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse GGUF");
    let config = DllmConfig::from_gguf(&gguf).expect("config");
    let linear = config
        .layer_kinds
        .iter()
        .filter(|kind| matches!(kind, friedflaxia_core::models::dllm::LayerKind::Linear))
        .count();
    println!(
        "arch={} layers={} linear={} embd={} ff={} heads={}/{} head_dim={} rotary={} vocab={}",
        gguf.metadata("general.architecture")
            .and_then(|value| value.as_str())
            .unwrap_or("?"),
        config.n_layer,
        linear,
        config.n_embd,
        config.n_ff,
        config.n_head,
        config.n_head_kv,
        config.head_dim,
        config.rotary_dim,
        config.vocab_size,
    );

    // One short prompt-like sequence. IDs are Qwen3.5 specials + ordinary text.
    let tokens = vec![248045u32, 872, 198, 248046, 248077];
    let block = (0, tokens.len());
    let positions: Vec<usize> = (0..tokens.len()).collect();
    let started = Instant::now();
    let output = denoise_topk(&gguf, &bytes, &tokens, &positions, block, 4).expect("denoise");
    println!(
        "denoise {} positions in {} ms; top1={:?} conf={:?}",
        positions.len(),
        started.elapsed().as_millis(),
        output
            .token_ids
            .chunks_exact(output.top_k)
            .map(|row| row[0])
            .collect::<Vec<_>>(),
        output.confidence,
    );
}
