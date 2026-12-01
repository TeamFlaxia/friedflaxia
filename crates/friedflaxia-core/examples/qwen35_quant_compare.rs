//! Compare Qwen3.5 diffusion GGUFs at the distribution level.
//!
//! ```sh
//! cargo run --release -p friedflaxia-core --example qwen35_quant_compare -- \
//!   artifacts/qwen35-0.8b-diffusion-q8_0.gguf \
//!   artifacts/qwen35-0.8b-diffusion-q4_0.gguf \
//!   /tmp/opencode/quant-prompts.txt
//! ```

use friedflaxia_core::gguf::Gguf;
use friedflaxia_core::models::dllm::denoise_topk;
use std::collections::HashSet;
use std::env;
use std::time::Instant;

fn load(path: &str) -> (Vec<u8>, Gguf) {
    let bytes = std::fs::read(path).expect("read GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse GGUF");
    (bytes, gguf)
}

fn main() {
    let args: Vec<String> = env::args().skip(1).collect();
    if args.len() < 3 {
        eprintln!("usage: qwen35_quant_compare <base.gguf> <candidate.gguf>... <prompts.txt>");
        return;
    }
    let base_path = &args[0];
    let prompt_path = &args[args.len() - 1];
    let prompt_text = std::fs::read_to_string(prompt_path).expect("read prompts");
    let prompts: Vec<Vec<u32>> = prompt_text
        .lines()
        .filter(|line| !line.trim().is_empty())
        .map(|line| {
            line.split(',')
                .map(|id| id.trim().parse::<u32>().expect("token id"))
                .collect()
        })
        .collect();

    let (base_bytes, base_gguf) = load(base_path);
    let base_started = Instant::now();
    let base: Vec<_> = prompts
        .iter()
        .map(|tokens| {
            let positions: Vec<usize> = (0..tokens.len()).collect();
            denoise_topk(
                &base_gguf,
                &base_bytes,
                tokens,
                &positions,
                (0, tokens.len()),
                5,
            )
            .expect("base top-k")
        })
        .collect();
    let base_ms = base_started.elapsed().as_secs_f64() * 1000.0;

    for candidate in &args[1..args.len() - 1] {
        let (bytes, gguf) = load(candidate);
        let started = Instant::now();
        let mut positions = 0usize;
        let mut top1 = 0usize;
        let mut overlap = 0usize;
        for (index, tokens) in prompts.iter().enumerate() {
            let ps: Vec<usize> = (0..tokens.len()).collect();
            let out = denoise_topk(&gguf, &bytes, tokens, &ps, (0, tokens.len()), 5)
                .expect("candidate top-k");
            let k = out.top_k;
            for (row, base_row) in out
                .token_ids
                .chunks_exact(k)
                .zip(base[index].token_ids.chunks_exact(base[index].top_k))
            {
                positions += 1;
                if row[0] == base_row[0] {
                    top1 += 1;
                }
                let a: HashSet<u32> = row.iter().copied().collect();
                let b: HashSet<u32> = base_row.iter().copied().collect();
                overlap += a.intersection(&b).count();
            }
        }
        let elapsed = started.elapsed().as_secs_f64() * 1000.0;
        println!(
            "{}: positions={} top1={:.2}% top5_overlap={:.2}/5 time={:.0}ms (base {:.0}ms)",
            candidate,
            positions,
            100.0 * top1 as f64 / positions.max(1) as f64,
            overlap as f64 / positions.max(1) as f64,
            elapsed,
            base_ms,
        );
    }
}
