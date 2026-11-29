use friedflaxia_core::gguf::{Gguf, TensorType};
use friedflaxia_core::models::dllm::{
    DenoiseStepOutput, DenoiseTopKOutput, DllmConfig, DllmModel, DllmSession, PrefixCache,
    denoise_step, denoise_step_with_lora, denoise_topk, denoise_topk_with_lora,
    denoise_topk_with_session_cache_timed, hidden_at, hidden_at_with_lora,
};
use friedflaxia_core::models::lora::{LoraModel, LoraModule};
use friedflaxia_core::simd;
use std::sync::Mutex;

const ALIGNMENT: usize = 32;
const GGUF_VERSION: u32 = 3;
const F32_TYPE: u32 = 0;

fn put_string(out: &mut Vec<u8>, value: &str) {
    out.extend_from_slice(&(value.len() as u64).to_le_bytes());
    out.extend_from_slice(value.as_bytes());
}

fn put_kv_u32(out: &mut Vec<u8>, key: &str, value: u32) {
    put_string(out, key);
    out.extend_from_slice(&4u32.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_kv_f32(out: &mut Vec<u8>, key: &str, value: f32) {
    put_string(out, key);
    out.extend_from_slice(&6u32.to_le_bytes());
    out.extend_from_slice(&value.to_le_bytes());
}

fn put_kv_string(out: &mut Vec<u8>, key: &str, value: &str) {
    put_string(out, key);
    out.extend_from_slice(&8u32.to_le_bytes());
    put_string(out, value);
}

fn align_up(value: usize, alignment: usize) -> usize {
    value.div_ceil(alignment) * alignment
}

fn pseudo_weights(count: usize, seed: u64) -> Vec<f32> {
    let mut state = seed | 1;
    (0..count)
        .map(|_| {
            state = state
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1_442_695_040_888_963_407);
            let unit = ((state >> 33) as f32) / ((1u64 << 31) as f32);
            (unit - 0.5) * 0.4
        })
        .collect()
}

struct TensorSpec {
    name: String,
    dims: Vec<u64>,
    values: Vec<f32>,
}

fn matrix(name: &str, cols: usize, rows: usize, seed: u64) -> TensorSpec {
    TensorSpec {
        name: name.to_string(),
        dims: vec![cols as u64, rows as u64],
        values: pseudo_weights(cols * rows, seed),
    }
}

fn vector(name: &str, len: usize, uniform: bool) -> TensorSpec {
    TensorSpec {
        name: name.to_string(),
        dims: vec![len as u64],
        values: if uniform {
            vec![1.0; len]
        } else {
            (0..len).map(|index| 0.55 + 0.07 * index as f32).collect()
        },
    }
}

#[derive(Clone, Copy)]
struct ModelDims {
    n_layer: usize,
    n_embd: usize,
    n_ff: usize,
    n_head: usize,
    n_head_kv: usize,
    head_dim: usize,
}

impl ModelDims {
    /// One layer, 8-d hidden, 2 query heads, 1 KV head.
    const SIMPLE: Self = Self {
        n_layer: 1,
        n_embd: 8,
        n_ff: 16,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 4,
    };
    /// Two layers, 16-d hidden, 4 query heads / 2 KV heads, non-uniform norms.
    /// This shape catches GQA mapping, multi-layer residuals and norm/RoPE order.
    const HARDENED: Self = Self {
        n_layer: 2,
        n_embd: 16,
        n_ff: 32,
        n_head: 4,
        n_head_kv: 2,
        head_dim: 4,
    };

    fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

fn model_specs(dims: ModelDims, tie_output: bool, uniform_norms: bool) -> Vec<TensorSpec> {
    let mut specs = vec![matrix("token_embd.weight", dims.n_embd, 5, 1)];
    for layer in 0..dims.n_layer {
        let p = format!("blk.{layer}");
        let seed = 100 * (layer as u64 + 1);
        specs.push(vector(
            &format!("{p}.attn_norm.weight"),
            dims.n_embd,
            uniform_norms,
        ));
        specs.push(matrix(
            &format!("{p}.attn_q.weight"),
            dims.n_embd,
            dims.q_dim(),
            seed + 1,
        ));
        specs.push(matrix(
            &format!("{p}.attn_k.weight"),
            dims.n_embd,
            dims.kv_dim(),
            seed + 2,
        ));
        specs.push(matrix(
            &format!("{p}.attn_v.weight"),
            dims.n_embd,
            dims.kv_dim(),
            seed + 3,
        ));
        specs.push(matrix(
            &format!("{p}.attn_output.weight"),
            dims.q_dim(),
            dims.n_embd,
            seed + 4,
        ));
        specs.push(vector(
            &format!("{p}.attn_q_norm.weight"),
            dims.head_dim,
            uniform_norms,
        ));
        specs.push(vector(
            &format!("{p}.attn_k_norm.weight"),
            dims.head_dim,
            uniform_norms,
        ));
        specs.push(vector(
            &format!("{p}.ffn_norm.weight"),
            dims.n_embd,
            uniform_norms,
        ));
        specs.push(matrix(
            &format!("{p}.ffn_gate.weight"),
            dims.n_embd,
            dims.n_ff,
            seed + 5,
        ));
        specs.push(matrix(
            &format!("{p}.ffn_up.weight"),
            dims.n_embd,
            dims.n_ff,
            seed + 6,
        ));
        specs.push(matrix(
            &format!("{p}.ffn_down.weight"),
            dims.n_ff,
            dims.n_embd,
            seed + 7,
        ));
    }
    specs.push(vector("output_norm.weight", dims.n_embd, uniform_norms));
    if !tie_output {
        specs.push(matrix("output.weight", dims.n_embd, 5, 900));
    }
    specs
}

fn build_gguf(specs: Vec<TensorSpec>, dims: ModelDims) -> Vec<u8> {
    build_gguf_with_key_length(specs, dims, Some(dims.head_dim))
}

fn build_gguf_with_key_length(
    specs: Vec<TensorSpec>,
    dims: ModelDims,
    key_length: Option<usize>,
) -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm");
    put_kv_u32(&mut metadata, "qwen3-dllm.block_count", dims.n_layer as u32);
    put_kv_u32(
        &mut metadata,
        "qwen3-dllm.embedding_length",
        dims.n_embd as u32,
    );
    put_kv_u32(
        &mut metadata,
        "qwen3-dllm.feed_forward_length",
        dims.n_ff as u32,
    );
    put_kv_u32(
        &mut metadata,
        "qwen3-dllm.attention.head_count",
        dims.n_head as u32,
    );
    put_kv_u32(
        &mut metadata,
        "qwen3-dllm.attention.head_count_kv",
        dims.n_head_kv as u32,
    );
    if let Some(key_length) = key_length {
        put_kv_u32(
            &mut metadata,
            "qwen3-dllm.attention.key_length",
            key_length as u32,
        );
    }
    put_kv_f32(
        &mut metadata,
        "qwen3-dllm.attention.layer_norm_rms_epsilon",
        1e-6,
    );
    put_kv_f32(&mut metadata, "qwen3-dllm.rope.freq_base", 10_000.0);
    let metadata_count = if key_length.is_some() { 10u64 } else { 9u64 };
    write_gguf(specs, metadata, metadata_count)
}

fn write_gguf(specs: Vec<TensorSpec>, metadata: Vec<u8>, metadata_count: u64) -> Vec<u8> {
    write_gguf_with_offset(specs, metadata, metadata_count, None)
}

fn write_gguf_with_offset(
    specs: Vec<TensorSpec>,
    metadata: Vec<u8>,
    metadata_count: u64,
    first_offset: Option<u64>,
) -> Vec<u8> {
    let mut offsets = Vec::with_capacity(specs.len());
    let mut cursor = 0usize;
    for spec in &specs {
        offsets.push(cursor);
        cursor = align_up(cursor + spec.values.len() * 4, ALIGNMENT);
    }

    let mut out = Vec::new();
    out.extend_from_slice(b"GGUF");
    out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
    out.extend_from_slice(&(specs.len() as u64).to_le_bytes());
    out.extend_from_slice(&metadata_count.to_le_bytes());
    out.extend_from_slice(&metadata);

    for (index, (spec, offset)) in specs.iter().zip(&offsets).enumerate() {
        put_string(&mut out, &spec.name);
        out.extend_from_slice(&(spec.dims.len() as u32).to_le_bytes());
        for dim in &spec.dims {
            out.extend_from_slice(&dim.to_le_bytes());
        }
        out.extend_from_slice(&F32_TYPE.to_le_bytes());
        let written = if index == 0 {
            first_offset.unwrap_or(*offset as u64)
        } else {
            *offset as u64
        };
        out.extend_from_slice(&written.to_le_bytes());
    }

    let data_start = align_up(out.len(), ALIGNMENT);
    out.resize(data_start, 0);
    for (spec, offset) in specs.iter().zip(&offsets) {
        out.resize(data_start + offset, 0);
        for value in &spec.values {
            out.extend_from_slice(&value.to_le_bytes());
        }
    }
    out
}

/// One adapter pair on `blk.{layer}.attn_q`.
#[allow(clippy::too_many_arguments)]
fn build_lora(
    layer: usize,
    rank: usize,
    tensor_rank: usize,
    alpha: f32,
    zero_b: bool,
    only_a: bool,
) -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", rank as u32);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", alpha);
    let mut specs = vec![matrix(
        &format!("blk.{layer}.attn_q.lora_a.weight"),
        8,
        tensor_rank,
        21,
    )];
    if !only_a {
        let mut b = matrix(
            &format!("blk.{layer}.attn_q.lora_b.weight"),
            tensor_rank,
            8,
            22,
        );
        if zero_b {
            b.values.fill(0.0);
        }
        specs.push(b);
    }
    write_gguf(specs, metadata, 4)
}

/// A hand-computable adapter: A selects x0/x1, B scales them by 2 and 3.
fn build_lora_fixed(alpha: f32) -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", alpha);
    let mut a = matrix("blk.0.attn_q.lora_a.weight", 8, 2, 0);
    a.values.fill(0.0);
    a.values[0] = 1.0; // row 0, col 0
    a.values[9] = 1.0; // row 1, col 1
    let mut b = matrix("blk.0.attn_q.lora_b.weight", 2, 8, 0);
    b.values.fill(0.0);
    b.values[0] = 2.0; // row 0, col 0
    b.values[3] = 3.0; // row 1, col 1
    write_gguf(vec![a, b], metadata, 4)
}

/// Adapter for the hardened model's second layer, ffn_down.
fn build_lora_hardened() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    write_gguf(
        vec![
            matrix("blk.1.ffn_down.lora_a.weight", 32, 2, 31),
            matrix("blk.1.ffn_down.lora_b.weight", 2, 16, 32),
        ],
        metadata,
        4,
    )
}

fn build_lora_empty() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    write_gguf(Vec::new(), metadata, 4)
}

fn build_lora_unknown_module() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    write_gguf(
        vec![
            matrix("blk.0.q_proj.lora_a.weight", 8, 2, 41),
            matrix("blk.0.q_proj.lora_b.weight", 2, 8, 42),
        ],
        metadata,
        4,
    )
}

fn build_lora_fixed_ffn_down(alpha: f32) -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", alpha);
    let mut a = matrix("blk.1.ffn_down.lora_a.weight", 32, 2, 0);
    a.values.fill(0.0);
    a.values[0] = 1.0; // row 0, col 0
    a.values[33] = 1.0; // row 1, col 1
    let mut b = matrix("blk.1.ffn_down.lora_b.weight", 2, 16, 0);
    b.values.fill(0.0);
    b.values[0] = 2.0; // row 0, col 0
    b.values[3] = 3.0; // row 1, col 1
    write_gguf(vec![a, b], metadata, 4)
}

fn build_lora_misnamed() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    write_gguf(
        vec![
            matrix("blk.0.attn_q.lora_a.weight", 8, 2, 51),
            matrix("blk.0.attn_q.lora_b.weight", 2, 8, 52),
            matrix("blk.0.ffn_up.lora_A.weight", 8, 2, 53),
            matrix("blk.0.ffn_up.lora_B.weight", 2, 16, 54),
        ],
        metadata,
        4,
    )
}

fn build_lora_noncanonical() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    write_gguf(
        vec![
            matrix("blk.00.attn_q.lora_a.weight", 8, 2, 61),
            matrix("blk.00.attn_q.lora_b.weight", 2, 8, 62),
        ],
        metadata,
        4,
    )
}

fn build_lora_overflow_offset() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    write_gguf_with_offset(
        vec![
            matrix("blk.0.attn_q.lora_a.weight", 8, 2, 71),
            matrix("blk.0.attn_q.lora_b.weight", 2, 8, 72),
        ],
        metadata,
        4,
        Some(u64::MAX),
    )
}

fn build_lora_default_alpha() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    write_gguf(
        vec![
            matrix("blk.0.attn_q.lora_a.weight", 8, 2, 81),
            matrix("blk.0.attn_q.lora_b.weight", 2, 8, 82),
        ],
        metadata,
        3,
    )
}

fn build_lora_without_rank() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    write_gguf(
        vec![
            matrix("blk.0.attn_q.lora_a.weight", 8, 2, 91),
            matrix("blk.0.attn_q.lora_b.weight", 2, 8, 92),
        ],
        metadata,
        3,
    )
}

fn base_config(bytes: &[u8]) -> DllmConfig {
    let gguf = Gguf::parse(bytes).expect("parse base");
    DllmConfig::from_gguf(&gguf).expect("base config")
}

fn lora_from(bytes: Vec<u8>, base: &DllmConfig) -> LoraModel {
    let gguf = Gguf::parse(&bytes).expect("parse lora");
    LoraModel::from_gguf(gguf, bytes, base).expect("load lora")
}

fn build_model(tie_output: bool) -> Vec<u8> {
    build_gguf(
        model_specs(ModelDims::SIMPLE, tie_output, true),
        ModelDims::SIMPLE,
    )
}

fn build_hardened_model() -> Vec<u8> {
    build_gguf(
        model_specs(ModelDims::HARDENED, false, false),
        ModelDims::HARDENED,
    )
}

fn assert_close(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (index, (left, right)) in a.iter().zip(b).enumerate() {
        assert!(
            (left - right).abs() < 1e-5,
            "value {index} differs: {left} != {right}"
        );
    }
}

fn argmax(row: &[f32]) -> usize {
    let mut best = 0usize;
    for index in 1..row.len() {
        if row[index] > row[best] {
            best = index;
        }
    }
    best
}

#[test]
fn denoise_step_returns_logits_and_confidence() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let out = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[2, 3], (2, 4)).expect("denoise");

    assert_eq!(out.vocab_size, 5);
    assert_eq!(out.positions, vec![2, 3]);
    assert_eq!(out.logits.len(), 2 * 5);
    assert_eq!(out.confidence.len(), 2);
    for confidence in &out.confidence {
        assert!(*confidence > 0.0 && *confidence <= 1.0);
    }
    for row in out.logits.chunks_exact(5) {
        assert!(row.iter().any(|value| value.abs() > 1e-9));
    }
}

#[test]
fn denoise_step_is_deterministic() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let first = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[2, 3], (2, 4)).expect("first");
    let second = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[2, 3], (2, 4)).expect("second");
    assert_close(&first.logits, &second.logits);
}

#[test]
fn block_mask_hides_future_tokens() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let base = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[0, 1], (0, 2)).expect("base");
    // Position 3 is outside the active block, so it must not influence the
    // block's queries.
    let changed = denoise_step(&gguf, &bytes, &[1, 2, 3, 0], &[0, 1], (0, 2)).expect("changed");
    assert_close(&base.logits, &changed.logits);
}

#[test]
fn block_mask_is_bidirectional_inside_the_block() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let base = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[0], (0, 2)).expect("base");
    // Query 0 is inside the block, so token 1 (a later block position) must be
    // visible. A causal-only mask would leave these logits unchanged.
    let changed = denoise_step(&gguf, &bytes, &[1, 0, 3, 4], &[0], (0, 2)).expect("changed");
    assert_ne!(base.logits, changed.logits);
}

#[test]
fn block_mask_reads_the_clean_prefix() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let base = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[2, 3], (2, 4)).expect("base");
    let changed = denoise_step(&gguf, &bytes, &[0, 2, 3, 4], &[2, 3], (2, 4)).expect("changed");
    assert_ne!(base.logits, changed.logits);
}

#[test]
fn tied_output_projection_is_supported() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(true);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let out = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[2], (2, 4)).expect("tied output");
    assert_eq!(out.logits.len(), 5);
}

#[test]
fn hardened_model_matches_golden_logits() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1, 2, 3];
    let out = denoise_step(&gguf, &bytes, &tokens, &[0, 4, 7], (0, 8)).expect("hardened");
    assert_eq!(out.positions, vec![0, 4, 7]);
    assert_eq!(out.logits.len(), 3 * 5);
    // Regression lock for the block mask, q/k norm -> RoPE order, residual
    // addition, GQA mapping (4 query / 2 KV heads) and two-layer stacking.
    const GOLDEN: [f32; 15] = [
        -0.5107393,
        -0.2641858,
        -1.0002869,
        0.42415598,
        1.2973803,
        -0.74567235,
        -0.18163148,
        -0.8792292,
        0.6298983,
        1.3569688,
        -0.052192926,
        -0.10673007,
        -0.9995232,
        0.49606305,
        1.153955,
    ];
    for (index, (left, right)) in out.logits.iter().zip(&GOLDEN).enumerate() {
        assert!(
            (left - right).abs() < 1e-4,
            "golden value {index} differs: {left} != {right}"
        );
    }
}

#[test]
fn top_k_matches_the_full_distribution() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let full = denoise_step(&gguf, &bytes, &tokens, &positions, (2, 4)).expect("full");
    let top = denoise_topk(&gguf, &bytes, &tokens, &positions, (2, 4), 2).expect("top-k");

    assert_eq!(top.vocab_size, 5);
    assert_eq!(top.top_k, 2);
    assert_eq!(top.positions, vec![2, 3]);
    assert_eq!(top.token_ids.len(), 2 * 2);
    assert_eq!(top.probabilities.len(), 2 * 2);

    for (row_index, row) in full.logits.chunks_exact(5).enumerate() {
        let expected = argmax(row);
        let ids = &top.token_ids[row_index * 2..row_index * 2 + 2];
        assert_eq!(ids[0] as usize, expected);
        let probabilities = &top.probabilities[row_index * 2..row_index * 2 + 2];
        assert!(probabilities[0] >= probabilities[1]);
        assert!((probabilities[0] - full.confidence[row_index]).abs() < 1e-5);
    }
}

#[test]
fn future_tokens_are_not_read() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let short = denoise_step(&gguf, &bytes, &[1, 2], &[0, 1], (0, 2)).expect("short");
    let long = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[0, 1], (0, 2)).expect("long");
    assert_close(&short.logits, &long.logits);
}

#[test]
fn scoring_a_prefix_position_is_allowed() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let out = denoise_step(&gguf, &bytes, &[1, 2, 3, 4], &[0], (2, 4)).expect("prefix score");
    assert_eq!(out.logits.len(), 5);
}

#[test]
fn zero_lora_matches_the_base_model() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let config = base_config(&bytes);
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let base = denoise_step(&gguf, &bytes, &tokens, &positions, (2, 4)).expect("base");
    let lora = lora_from(build_lora(0, 2, 2, 4.0, true, false), &config);
    assert_eq!(lora.rank(), 2);
    assert!((lora.scale() - 2.0).abs() < 1e-6);
    assert_eq!(lora.pair_count(), 1);
    let adapted = denoise_step_with_lora(&gguf, &bytes, &tokens, &positions, (2, 4), Some(&lora))
        .expect("lora");
    assert_close(&base.logits, &adapted.logits);
}

#[test]
fn nonzero_lora_changes_logits() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let config = base_config(&bytes);
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let base = denoise_step(&gguf, &bytes, &tokens, &positions, (2, 4)).expect("base");
    let lora = lora_from(build_lora(0, 2, 2, 4.0, false, false), &config);
    let adapted = denoise_step_with_lora(&gguf, &bytes, &tokens, &positions, (2, 4), Some(&lora))
        .expect("lora");
    assert_ne!(base.logits, adapted.logits);
    assert!(adapted.logits.iter().all(|value| value.is_finite()));
}

#[test]
fn zero_lora_topk_matches_the_base() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let config = base_config(&bytes);
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let base = denoise_topk(&gguf, &bytes, &tokens, &positions, (2, 4), 2).expect("base");
    let lora = lora_from(build_lora(0, 2, 2, 4.0, true, false), &config);
    let adapted =
        denoise_topk_with_lora(&gguf, &bytes, &tokens, &positions, (2, 4), 2, Some(&lora))
            .expect("lora");
    assert_eq!(base.token_ids, adapted.token_ids);
    assert_close(&base.probabilities, &adapted.probabilities);
}

#[test]
fn lora_apply_matches_a_hand_computed_projection() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let base_bytes = build_model(false);
    let config = base_config(&base_bytes);
    let lora = lora_from(build_lora_fixed(4.0), &config);
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
    let mut out = [0.0f32; 8];
    lora.apply(0, LoraModule::AttnQ, &input, 1, &mut out)
        .expect("apply");
    // A picks x0/x1, B scales them by 2/3, and scale = alpha/rank = 2.
    assert_close(&out, &[4.0, 12.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]);
}

#[test]
fn lora_applies_to_a_second_layer_ffn_down() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let config = base_config(&bytes);
    let lora = lora_from(build_lora_hardened(), &config);
    assert_eq!(lora.pair_count(), 1);
    let tokens = [1, 2, 3, 4, 0, 1, 2, 3];
    let positions = [0, 4, 7];
    let base = denoise_step(&gguf, &bytes, &tokens, &positions, (0, 8)).expect("base");
    let adapted = denoise_step_with_lora(&gguf, &bytes, &tokens, &positions, (0, 8), Some(&lora))
        .expect("lora");
    assert_ne!(base.logits, adapted.logits);
    assert!(adapted.logits.iter().all(|value| value.is_finite()));
}

#[test]
fn lora_rejects_half_a_pair_and_bad_shapes() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let base_bytes = build_model(false);
    let config = base_config(&base_bytes);

    let half = build_lora(0, 2, 2, 4.0, false, true);
    let gguf = Gguf::parse(&half).expect("parse half lora");
    assert!(LoraModel::from_gguf(gguf, half, &config).is_err());

    let bad = build_lora(0, 2, 3, 4.0, false, false);
    let gguf = Gguf::parse(&bad).expect("parse bad lora");
    assert!(LoraModel::from_gguf(gguf, bad, &config).is_err());
}

#[test]
fn lora_rejects_empty_unknown_and_extra_layers() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let base_bytes = build_model(false);
    let config = base_config(&base_bytes);

    let empty = build_lora_empty();
    let gguf = Gguf::parse(&empty).expect("parse empty lora");
    let Err(error) = LoraModel::from_gguf(gguf, empty, &config) else {
        panic!("expected an error");
    };
    assert!(error.to_string().contains("matched no modules"), "{error}");

    let unknown = build_lora_unknown_module();
    let gguf = Gguf::parse(&unknown).expect("parse unknown lora");
    let Err(error) = LoraModel::from_gguf(gguf, unknown, &config) else {
        panic!("expected an error");
    };
    assert!(error.to_string().contains("unsupported module"), "{error}");

    let extra = build_lora(1, 2, 2, 4.0, false, false);
    let gguf = Gguf::parse(&extra).expect("parse extra lora");
    let Err(error) = LoraModel::from_gguf(gguf, extra, &config) else {
        panic!("expected an error");
    };
    assert!(error.to_string().contains("has layer 1"), "{error}");
}

#[test]
fn lora_apply_ffn_down_layer_one_matches_hand_computed() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let base_bytes = build_hardened_model();
    let config = base_config(&base_bytes);
    let lora = lora_from(build_lora_fixed_ffn_down(4.0), &config);
    assert_eq!(lora.pair_count(), 1);
    let mut input = vec![0.0f32; 32];
    input[0] = 1.0;
    input[1] = 2.0;
    let mut out = [0.0f32; 16];
    lora.apply(1, LoraModule::FfnDown, &input, 1, &mut out)
        .expect("apply layer 1");
    let mut expected = [0.0f32; 16];
    expected[0] = 4.0;
    expected[1] = 12.0;
    assert_close(&out, &expected);

    // The adapter only targets layer 1, so layer 0 must be a no-op.
    let mut untouched = [0.0f32; 16];
    lora.apply(0, LoraModule::FfnDown, &input, 1, &mut untouched)
        .expect("apply layer 0");
    assert_eq!(untouched, [0.0f32; 16]);
}

#[test]
fn lora_rejects_misnamed_and_noncanonical_tensors() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let base_bytes = build_model(false);
    let config = base_config(&base_bytes);

    for (bytes, needle) in [
        (build_lora_misnamed(), "malformed lora tensor name"),
        (build_lora_noncanonical(), "non-canonical lora tensor name"),
    ] {
        let gguf = Gguf::parse(&bytes).expect("parse lora");
        let Err(error) = LoraModel::from_gguf(gguf, bytes, &config) else {
            panic!("expected an error");
        };
        assert!(error.to_string().contains(needle), "{error}");
    }
}

#[test]
fn lora_rejects_offset_overflow() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let base_bytes = build_model(false);
    let config = base_config(&base_bytes);
    let bytes = build_lora_overflow_offset();
    let gguf = Gguf::parse(&bytes).expect("parse lora");
    let Err(error) = LoraModel::from_gguf(gguf, bytes, &config) else {
        panic!("expected an error");
    };
    assert!(error.to_string().contains("overflow"), "{error}");
}

#[test]
fn lora_metadata_defaults_and_errors() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let base_bytes = build_model(false);
    let config = base_config(&base_bytes);

    let default_alpha = lora_from(build_lora_default_alpha(), &config);
    assert!((default_alpha.scale() - 1.0).abs() < 1e-6);

    let missing = build_lora_without_rank();
    let gguf = Gguf::parse(&missing).expect("parse missing rank");
    let Err(error) = LoraModel::from_gguf(gguf, missing, &config) else {
        panic!("expected an error");
    };
    assert!(error.to_string().contains("rank"), "{error}");

    for (bytes, needle) in [
        (build_lora(0, 0, 2, 4.0, false, false), "rank"),
        (build_lora(0, 2, 2, 0.0, false, false), "alpha"),
        (build_lora(0, 2, 2, f32::NAN, false, false), "alpha"),
    ] {
        let gguf = Gguf::parse(&bytes).expect("parse bad metadata");
        let Err(error) = LoraModel::from_gguf(gguf, bytes, &config) else {
            panic!("expected an error");
        };
        assert!(error.to_string().contains(needle), "{error}");
    }
}

#[test]
fn rejects_invalid_inputs() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");

    assert!(denoise_step(&gguf, &bytes, &[], &[0], (0, 1)).is_err());
    assert!(denoise_step(&gguf, &bytes, &[1, 2], &[], (0, 2)).is_err());
    assert!(denoise_step(&gguf, &bytes, &[1, 2], &[0], (2, 4)).is_err());
    assert!(denoise_step(&gguf, &bytes, &[1, 2], &[3], (0, 2)).is_err());
    assert!(denoise_step(&gguf, &bytes, &[1, 2], &[0, 0], (0, 2)).is_err());
    assert!(denoise_step(&gguf, &bytes, &[1, 9], &[0], (0, 2)).is_err());
    assert!(denoise_topk(&gguf, &bytes, &[1, 2], &[0], (0, 2), 0).is_err());
    let clamped = denoise_topk(&gguf, &bytes, &[1, 2], &[0], (0, 2), 99).expect("clamped");
    assert_eq!(clamped.top_k, 5);
}

#[test]
fn fixture_tensors_are_f32() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    assert_eq!(gguf.tensor_count(), 14);
    assert_eq!(
        gguf.tensor("blk.0.attn_q.weight").unwrap().tensor_type,
        TensorType::F32
    );
}

#[test]
fn rejects_odd_head_dim() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let dims = ModelDims {
        n_layer: 1,
        n_embd: 6,
        n_ff: 12,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 3,
    };
    let bytes = build_gguf(model_specs(dims, false, true), dims);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let error = denoise_step(&gguf, &bytes, &[1, 2], &[0], (0, 2)).unwrap_err();
    assert!(error.to_string().contains("head_dim"), "{error}");
}

#[test]
fn rejects_missing_key_length_when_not_divisible() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let dims = ModelDims {
        n_layer: 1,
        n_embd: 7,
        n_ff: 14,
        n_head: 2,
        n_head_kv: 1,
        head_dim: 4,
    };
    let bytes = build_gguf_with_key_length(model_specs(dims, false, true), dims, None);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let error = denoise_step(&gguf, &bytes, &[1, 2], &[0], (0, 2)).unwrap_err();
    assert!(error.to_string().contains("key_length"), "{error}");
}

#[test]
#[ignore = "requires FRIEDFLAXIA_DLLM_GGUF pointing at a qwen3-dllm GGUF"]
fn real_dllm_denoise_smoke() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let Ok(path) = std::env::var("FRIEDFLAXIA_DLLM_GGUF") else {
        eprintln!("skipping: FRIEDFLAXIA_DLLM_GGUF is not set");
        return;
    };
    let bytes = std::fs::read(path).expect("read dLLM GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse dLLM GGUF");
    let config = friedflaxia_core::models::dllm::DllmConfig::from_gguf(&gguf).expect("config");

    // The Theia executor depends on the qwen3 tokenizer mode and on control
    // tokens being matched verbatim rather than split into characters.
    let spec =
        friedflaxia_core::gguf::tokenizer::TokenizerSpec::from_gguf(&gguf).expect("tokenizer spec");
    assert_eq!(spec.model, "qwen3");
    let tokenizer =
        friedflaxia_core::tokenizer::BpeTokenizer::from_spec(&spec).expect("qwen3 tokenizer");
    assert_eq!(tokenizer.token_id("<|mask|>"), Some(151_669));
    assert_eq!(tokenizer.token_id("<|im_start|>"), Some(151_644));
    assert_eq!(
        tokenizer
            .encode("<|im_start|>user<|im_end|>", false)
            .unwrap(),
        vec![151_644, 872, 151_645]
    );
    // Qwen3 splits each digit instead of GPT-2's three-digit runs.
    assert_eq!(tokenizer.encode("12", false).unwrap().len(), 2);
    let tokens: Vec<u32> = vec![0; 8];
    let positions: Vec<usize> = (0..8).collect();
    let started = std::time::Instant::now();
    let out = denoise_step(&gguf, &bytes, &tokens, &positions, (0, 8)).expect("denoise");
    assert_eq!(out.vocab_size, config.vocab_size);
    assert_eq!(out.positions.len(), positions.len());
    assert_eq!(out.logits.len(), positions.len() * config.vocab_size);
    assert!(out.logits.iter().all(|value| value.is_finite()));
    assert!(
        out.confidence
            .iter()
            .all(|value| *value >= 0.0 && *value <= 1.0)
    );
    println!(
        "dllm smoke vocab={} positions={} ms={}",
        config.vocab_size,
        out.positions.len(),
        started.elapsed().as_millis()
    );
}

#[test]
#[ignore = "requires FRIEDFLAXIA_DLLM_GGUF pointing at a qwen3-dllm GGUF"]
fn real_dllm_cache_matches_uncached_q4_0() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let Ok(path) = std::env::var("FRIEDFLAXIA_DLLM_GGUF") else {
        eprintln!("skipping: FRIEDFLAXIA_DLLM_GGUF is not set");
        return;
    };
    let bytes = std::fs::read(path).expect("read dLLM GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse dLLM GGUF");
    let config = DllmConfig::from_gguf(&gguf).expect("config");

    let mut tokens = vec![1u32; 16];
    tokens[0] = 151_644;
    tokens[1] = 872;
    tokens[2] = 151_645;
    tokens[3] = 151_669;

    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    // Step 1 commits no prefix (the whole step is one block). Step 2 starts
    // from that empty cache, commits rows [0..8), and its following top-k call
    // reuses those eight cached rows. Step 3 moves the block backwards to a
    // single fresh row, exercising warm-cache reuse, backwards-block
    // truncation and the one-row Q4_0 matmul padding.
    let steps = [
        ((0, 8), vec![4, 5, 6]),
        ((8, 16), vec![12, 13, 14]),
        ((7, 8), vec![7]),
    ];
    for (index, (block, positions)) in steps.into_iter().enumerate() {
        if index == 1 {
            // Simulate the host committing new tokens into the former block.
            for (offset, token) in [12138u32, 525, 151_669, 774].into_iter().enumerate() {
                tokens[8 + offset] = token;
            }
        }
        let expected = denoise_step(&gguf, &bytes, &tokens, &positions, block).expect("oracle");
        let actual = session
            .denoise_step(&tokens, &positions, block)
            .expect("cached");
        assert_eq!(actual.positions, expected.positions);
        assert_eq!(actual.vocab_size, config.vocab_size);
        assert_eq!(session.prefix_len(), [0, 8, 7][index]);
        // Q4_0 kernels can differ by a few ULPs depending on the batch shape.
        for (position, (left, right)) in actual
            .logits
            .chunks_exact(config.vocab_size)
            .zip(expected.logits.chunks_exact(config.vocab_size))
            .enumerate()
        {
            let mut max_delta = 0.0f32;
            for (a, b) in left.iter().zip(right) {
                max_delta = max_delta.max((a - b).abs());
                assert!(a.is_finite() && b.is_finite(), "non-finite logit");
            }
            assert!(
                max_delta < 1e-3,
                "step {index} position {}: max logit delta {max_delta}",
                positions[position]
            );
        }

        let expected_top =
            denoise_topk(&gguf, &bytes, &tokens, &positions, block, 8).expect("oracle");
        let actual_top = session
            .denoise_topk(&tokens, &positions, block, 8)
            .expect("cached");
        assert_eq!(actual_top.token_ids, expected_top.token_ids);
    }
}

// No .gguf base model is checked in under tests/fixtures (only binary golden
// outputs are). The hidden-state tests therefore build tiny F32 GGUF mock
// models in memory with the helpers above; `real_dllm_hidden_at_smoke` below
// exercises an actual GGUF when FRIEDFLAXIA_DLLM_GGUF is set.

/// Recompute the output projection from a hidden vector using public ops so a
/// hidden-state test can prove it is the very vector `denoise_step` consumes.
fn logits_from_hidden(bytes: &[u8], gguf: &Gguf, config: &DllmConfig, hidden: &[f32]) -> Vec<f32> {
    let norm = friedflaxia_core::tensor::tensor(gguf, bytes, "output_norm.weight")
        .expect("output norm")
        .vec()
        .expect("norm values");
    let normed = friedflaxia_core::ops::rms_norm(hidden, Some(&norm), config.eps);
    let name = if gguf.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        "token_embd.weight"
    };
    friedflaxia_core::tensor::tensor(gguf, bytes, name)
        .expect("output projection")
        .matmul(&normed, 1)
        .expect("logits")
}

#[test]
fn hidden_at_is_the_vector_projected_by_denoise_step() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let config = base_config(&bytes);
    let model = DllmModel::new(&gguf, &bytes).expect("model");
    let tokens = [1, 2, 3, 4, 0, 1, 2, 3];
    let block = (0, 8);
    let positions = [0, 4, 7];
    let out = denoise_step(&gguf, &bytes, &tokens, &positions, block).expect("denoise");

    for (row, position) in positions.iter().enumerate() {
        let hidden = model
            .hidden_at(&tokens, block.0, block.1, *position)
            .expect("hidden");
        assert_eq!(hidden.len(), config.n_embd);
        assert!(hidden.iter().all(|value| value.is_finite()));
        let expected = &out.logits[row * config.vocab_size..(row + 1) * config.vocab_size];
        assert_close(
            &logits_from_hidden(&bytes, &gguf, &config, &hidden),
            expected,
        );
    }
}

#[test]
fn hidden_at_free_function_matches_the_model_method() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let model = DllmModel::new(&gguf, &bytes).expect("model");
    let tokens = [1, 2, 3, 4];
    let direct = hidden_at(&gguf, &bytes, &tokens, 2, 4, 3).expect("free function");
    let method = model.hidden_at(&tokens, 2, 4, 3).expect("method");
    assert_close(&direct, &method);
}

#[test]
fn hidden_at_honours_the_block_mask() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    // A token at or after block_end cannot reach a query before block_end.
    let base = hidden_at(&gguf, &bytes, &[1, 2, 3, 4], 0, 2, 0).expect("base");
    let tail_changed = hidden_at(&gguf, &bytes, &[1, 2, 0, 4], 0, 2, 0).expect("tail changed");
    assert_close(&base, &tail_changed);
    // Inside the block attention is bidirectional, so a later block token is
    // visible to an earlier query.
    let base = hidden_at(&gguf, &bytes, &[1, 2, 3, 4], 0, 2, 0).expect("base");
    let block_changed = hidden_at(&gguf, &bytes, &[1, 0, 3, 4], 0, 2, 0).expect("block changed");
    assert_ne!(base, block_changed);
}

#[test]
fn hidden_at_validates_range_and_token_ids() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    assert!(hidden_at(&gguf, &bytes, &[], 0, 1, 0).is_err());
    assert!(hidden_at(&gguf, &bytes, &[1, 2], 0, 0, 0).is_err());
    assert!(hidden_at(&gguf, &bytes, &[2, 1], 2, 1, 0).is_err());
    assert!(hidden_at(&gguf, &bytes, &[1, 2], 0, 3, 0).is_err());
    assert!(hidden_at(&gguf, &bytes, &[1, 2], 0, 2, 2).is_err());
    assert!(hidden_at(&gguf, &bytes, &[1, 2], 0, 2, 3).is_err());
    assert!(hidden_at(&gguf, &bytes, &[1, 9], 0, 2, 0).is_err());
}

#[test]
fn hidden_at_rejects_non_finite_activations() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let dims = ModelDims::SIMPLE;
    let mut specs = model_specs(dims, false, true);
    let embedding = specs
        .iter_mut()
        .find(|spec| spec.name == "token_embd.weight")
        .expect("embedding tensor");
    embedding.values[0] = f32::NAN;
    let bytes = build_gguf(specs, dims);
    let gguf = Gguf::parse(&bytes).expect("parse NaN model");
    let error = hidden_at(&gguf, &bytes, &[0, 1], 0, 2, 0).unwrap_err();
    assert!(error.to_string().contains("finite"), "{error}");
}

#[test]
fn hidden_at_with_lora_changes_the_hidden_vector() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let config = base_config(&bytes);
    let lora = lora_from(build_lora(0, 2, 2, 4.0, false, false), &config);
    let tokens = [1, 2, 3, 4];
    let base = hidden_at(&gguf, &bytes, &tokens, 2, 4, 2).expect("base");
    let adapted = hidden_at_with_lora(&gguf, &bytes, &tokens, 2, 4, 2, Some(&lora)).expect("lora");
    assert_ne!(base, adapted);
    assert!(adapted.iter().all(|value| value.is_finite()));
}

#[test]
#[ignore = "requires FRIEDFLAXIA_DLLM_GGUF pointing at a qwen3-dllm GGUF"]
fn real_dllm_hidden_at_smoke() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let Ok(path) = std::env::var("FRIEDFLAXIA_DLLM_GGUF") else {
        eprintln!("skipping: FRIEDFLAXIA_DLLM_GGUF is not set");
        return;
    };
    let bytes = std::fs::read(path).expect("read dLLM GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse dLLM GGUF");
    let config = base_config(&bytes);
    let tokens = vec![0; 8];
    let hidden = hidden_at(&gguf, &bytes, &tokens, 0, 8, 7).expect("hidden");
    assert_eq!(hidden.len(), config.n_embd);
    assert!(hidden.iter().all(|value| value.is_finite()));
}

// ---------------------------------------------------------------------------
// Block/KV prefix cache: differential tests against the uncached free oracle.
// ---------------------------------------------------------------------------

/// `simd::set_enabled` is process-global, so these tests must not overlap with
/// each other (or with the SIMD parity tests in the same process).
static CACHE_SIMD_LOCK: Mutex<()> = Mutex::new(());

fn assert_bit_exact(a: &[f32], b: &[f32]) {
    assert_eq!(a.len(), b.len());
    for (index, (left, right)) in a.iter().zip(b).enumerate() {
        assert_eq!(
            left.to_bits(),
            right.to_bits(),
            "value {index} differs bit-exactly: {left} != {right}"
        );
    }
}

fn assert_step_exact(actual: &DenoiseStepOutput, expected: &DenoiseStepOutput) {
    assert_eq!(actual.positions, expected.positions);
    assert_eq!(actual.vocab_size, expected.vocab_size);
    assert_bit_exact(&actual.logits, &expected.logits);
    assert_bit_exact(&actual.confidence, &expected.confidence);
}

fn assert_topk_exact(actual: &DenoiseTopKOutput, expected: &DenoiseTopKOutput) {
    assert_eq!(actual.positions, expected.positions);
    assert_eq!(actual.vocab_size, expected.vocab_size);
    assert_eq!(actual.top_k, expected.top_k);
    assert_eq!(actual.token_ids, expected.token_ids);
    assert_bit_exact(&actual.probabilities, &expected.probabilities);
    assert_bit_exact(&actual.confidence, &expected.confidence);
}

#[test]
fn session_empty_cache_matches_free_step_exactly() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let block = (2, 4);

    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, block).expect("oracle");
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    assert_eq!(session.prefix_len(), 0);
    let actual = session
        .denoise_step(&tokens, &positions, block)
        .expect("cached");
    assert_eq!(session.prefix_len(), 2);
    assert_step_exact(&actual, &expected);

    let expected_top = denoise_topk(&gguf, &bytes, &tokens, &positions, block, 3).expect("oracle");
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    let actual_top = session
        .denoise_topk(&tokens, &positions, block, 3)
        .expect("cached");
    assert_topk_exact(&actual_top, &expected_top);
}

#[test]
fn session_warm_prefix_matches_free_step_exactly() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 2];
    let first_block = (2, 4);
    let second_block = (2, 5);

    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    let first = session
        .denoise_step(&tokens, &[2, 3], first_block)
        .expect("first");
    assert_eq!(session.prefix_len(), 2);
    let first_oracle = denoise_step(&gguf, &bytes, &tokens, &[2, 3], first_block).expect("oracle");
    assert_step_exact(&first, &first_oracle);

    let positions = [2, 3, 4];
    let actual = session
        .denoise_step(&tokens, &positions, second_block)
        .expect("warm");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, second_block).expect("oracle");
    assert_eq!(session.prefix_len(), 2);
    assert_step_exact(&actual, &expected);
}

#[test]
fn session_gap_extension_matches_free_step_exactly() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1];
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");

    session
        .denoise_step(&tokens, &[1, 2], (1, 3))
        .expect("first");
    assert_eq!(session.prefix_len(), 1);

    // The new block starts at 4, so rows [1..4) must be computed causally and
    // committed before the next step can reuse them.
    let positions = [3, 4, 5];
    let actual = session
        .denoise_step(&tokens, &positions, (4, 6))
        .expect("gap");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, (4, 6)).expect("oracle");
    assert_eq!(session.prefix_len(), 4);
    assert_step_exact(&actual, &expected);
}

#[test]
fn session_prefix_token_mutation_invalidates() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    let mut tokens = [1, 2, 3, 4, 0, 1];
    session
        .denoise_step(&tokens, &[3, 4], (3, 5))
        .expect("first");
    assert_eq!(session.prefix_len(), 3);

    tokens[1] = 2; // index 1 is a committed prefix position
    let positions = [3, 4];
    let actual = session
        .denoise_step(&tokens, &positions, (3, 5))
        .expect("mutated");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, (3, 5)).expect("oracle");
    assert_step_exact(&actual, &expected);
    assert_eq!(session.prefix_len(), 3);

    // Changing a block token (still before block.1) needs no invalidation.
    tokens[4] = 1;
    let actual = session
        .denoise_step(&tokens, &positions, (3, 5))
        .expect("block token");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, (3, 5)).expect("oracle");
    assert_step_exact(&actual, &expected);
}

#[test]
fn session_backwards_block_invalidates() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1, 2, 3];
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    session
        .denoise_step(&tokens, &[4, 5], (4, 6))
        .expect("first");
    assert_eq!(session.prefix_len(), 4);

    let positions = [2, 3, 4, 5];
    let actual = session
        .denoise_step(&tokens, &positions, (2, 6))
        .expect("backwards");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, (2, 6)).expect("oracle");
    assert_eq!(session.prefix_len(), 2);
    assert_step_exact(&actual, &expected);
}

#[test]
fn session_scores_prefix_positions_with_warm_cache() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1];
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    session
        .denoise_step(&tokens, &[3, 4], (3, 5))
        .expect("first");
    assert_eq!(session.prefix_len(), 3);

    let positions = [0, 1, 2, 3, 4];
    let actual = session
        .denoise_step(&tokens, &positions, (3, 5))
        .expect("prefix scores");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, (3, 5)).expect("oracle");
    assert_step_exact(&actual, &expected);
}

#[test]
fn session_lora_switch_invalidates() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let config = base_config(&bytes);
    let lora_a = lora_from(build_lora(0, 2, 2, 4.0, false, false), &config);
    let lora_b = lora_from(build_lora(0, 2, 2, 8.0, false, false), &config);
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let block = (3, 4);

    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    session
        .denoise_step_with_lora(&tokens, &positions, block, Some(&lora_a))
        .expect("adapter A");
    assert_eq!(session.prefix_len(), 3);

    // A different instance (even with the same tensors) must clear the prefix.
    let actual = session
        .denoise_step_with_lora(&tokens, &positions, block, Some(&lora_b))
        .expect("adapter B");
    let expected = denoise_step_with_lora(&gguf, &bytes, &tokens, &positions, block, Some(&lora_b))
        .expect("oracle B");
    assert_step_exact(&actual, &expected);

    // Some -> None is another identity change.
    let actual = session
        .denoise_step_with_lora(&tokens, &positions, block, None)
        .expect("base");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, block).expect("oracle base");
    assert_step_exact(&actual, &expected);

    // A bound adapter is the default for the plain methods.
    let bound = DllmSession::with_lora(&gguf, &bytes, &lora_a).expect("bound session");
    let mut bound = bound;
    let actual = bound
        .denoise_step(&tokens, &positions, block)
        .expect("bound step");
    let expected = denoise_step_with_lora(&gguf, &bytes, &tokens, &positions, block, Some(&lora_a))
        .expect("oracle A");
    assert_step_exact(&actual, &expected);
}

#[test]
fn session_ignores_tail_with_warm_cache() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1];
    let positions = [2, 3];
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    let warm = session
        .denoise_step(&tokens, &positions, (2, 4))
        .expect("warm");

    let mut changed = tokens;
    changed[4] = 3;
    changed[5] = 0;
    let actual = session
        .denoise_step(&changed, &positions, (2, 4))
        .expect("tail changed");
    let expected = denoise_step(&gguf, &bytes, &changed, &positions, (2, 4)).expect("oracle");
    assert_step_exact(&warm, &actual);
    assert_step_exact(&actual, &expected);
    assert_eq!(session.prefix_len(), 2);
}

#[test]
fn session_hardened_golden_logits_still_pass() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1, 2, 3];
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    let out = session
        .denoise_step(&tokens, &[0, 4, 7], (0, 8))
        .expect("hardened");
    const GOLDEN: [f32; 15] = [
        -0.5107393,
        -0.2641858,
        -1.0002869,
        0.42415598,
        1.2973803,
        -0.74567235,
        -0.18163148,
        -0.8792292,
        0.6298983,
        1.3569688,
        -0.052192926,
        -0.10673007,
        -0.9995232,
        0.49606305,
        1.153955,
    ];
    for (index, (left, right)) in out.logits.iter().zip(&GOLDEN).enumerate() {
        assert!(
            (left - right).abs() < 1e-4,
            "golden value {index} differs: {left} != {right}"
        );
    }
}

#[test]
fn session_cache_is_untouched_on_error_and_clear_resets_it() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1];
    let mut session = DllmSession::new(&gguf, &bytes).expect("session");
    session
        .denoise_step(&tokens, &[3, 4], (3, 5))
        .expect("first");
    assert_eq!(session.prefix_len(), 3);

    // Duplicate positions fail validation before any tensor is read.
    assert!(session.denoise_step(&tokens, &[3, 3], (3, 5)).is_err());
    assert!(session.denoise_topk(&tokens, &[4], (3, 5), 0).is_err());
    assert_eq!(session.prefix_len(), 3);

    let positions = [3, 4];
    let actual = session
        .denoise_step(&tokens, &positions, (3, 5))
        .expect("after error");
    let expected = denoise_step(&gguf, &bytes, &tokens, &positions, (3, 5)).expect("oracle");
    assert_step_exact(&actual, &expected);

    session.clear();
    assert_eq!(session.prefix_len(), 0);
    let actual = session
        .denoise_step(&tokens, &positions, (3, 5))
        .expect("after clear");
    assert_step_exact(&actual, &expected);
}

#[test]
fn session_single_fresh_row_matches_free_step_with_simd_on_and_off() {
    let _guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0];
    let positions = [3, 4];

    for enabled in [true, false] {
        simd::set_enabled(enabled);
        let mut session = DllmSession::new(&gguf, &bytes).expect("session");
        session
            .denoise_step(&tokens, &positions, (4, 5))
            .expect("warm up");
        assert_eq!(session.prefix_len(), 4);
        // Only row 4 is fresh, so the cached matmul batch is padded to two
        // rows to match the uncached kernel.
        let actual = session
            .denoise_step(&tokens, &positions, (4, 5))
            .expect("single row");
        let expected = denoise_step(&gguf, &bytes, &tokens, &positions, (4, 5)).expect("oracle");
        assert_step_exact(&actual, &expected);
    }
    simd::set_enabled(true);
}

fn multi_step_tokens(step: usize) -> Vec<u32> {
    let mut tokens = vec![1, 2, 3, 4, 0, 1, 2, 3];
    match step {
        // Index 0 is inside the prefix committed by the previous step.
        2 => tokens[0] = 3,
        // Index 6 is a tail position for this step and must stay ignored.
        4 => tokens[6] = 2,
        _ => {}
    }
    tokens
}

fn positions_for_block(block: (usize, usize)) -> Vec<usize> {
    let mut positions: Vec<usize> = (0..block.1).filter(|index| index % 2 == 0).collect();
    if !positions.contains(&(block.1 - 1)) {
        positions.push(block.1 - 1);
    }
    positions
}

#[test]
fn session_multi_step_differential_with_simd_on_and_off() {
    let _guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let blocks: [(usize, usize); 6] = [(0, 3), (3, 6), (2, 5), (5, 8), (1, 4), (4, 8)];

    for enabled in [true, false] {
        simd::set_enabled(enabled);
        let mut session = DllmSession::new(&gguf, &bytes).expect("session");
        for (step, block) in blocks.into_iter().enumerate() {
            let tokens = multi_step_tokens(step);
            let positions = positions_for_block(block);

            let expected_step =
                denoise_step(&gguf, &bytes, &tokens, &positions, block).expect("oracle step");
            let actual_step = session
                .denoise_step(&tokens, &positions, block)
                .expect("cached step");
            assert_step_exact(&actual_step, &expected_step);

            // The top-k call reuses the prefix just committed by the logit call.
            let expected_top =
                denoise_topk(&gguf, &bytes, &tokens, &positions, block, 3).expect("oracle topk");
            let actual_top = session
                .denoise_topk(&tokens, &positions, block, 3)
                .expect("cached topk");
            assert_topk_exact(&actual_top, &expected_top);
        }
    }
    simd::set_enabled(true);
}

/// Reference candidates produced by `tools/dllm_reference.py` against the
/// pinned HF checkpoint in BF16. The GGUF is converted to Q8_0, so a few
/// near-tied tail candidates can swap; top-1 must agree and at least seven of
/// eight candidates must overlap.
#[test]
#[ignore = "requires FRIEDFLAXIA_DLLM_Q8_GGUF converted from the pinned HF checkpoint"]
fn real_dllm_matches_pytorch_reference() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let Ok(path) = std::env::var("FRIEDFLAXIA_DLLM_Q8_GGUF") else {
        eprintln!("skipping: FRIEDFLAXIA_DLLM_Q8_GGUF is not set");
        return;
    };
    let bytes = std::fs::read(path).expect("read dLLM GGUF");
    let gguf = Gguf::parse(&bytes).expect("parse dLLM GGUF");
    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("fixtures/dllm-pytorch-top8.json")).expect("fixture");
    let tokens: Vec<u32> = fixture["tokens"]
        .as_array()
        .expect("tokens")
        .iter()
        .map(|value| value.as_u64().expect("token id") as u32)
        .collect();
    let positions: Vec<usize> = fixture["positions"]
        .as_array()
        .expect("positions")
        .iter()
        .map(|value| value.as_u64().expect("position") as usize)
        .collect();
    let block = (
        fixture["block"][0].as_u64().expect("block start") as usize,
        fixture["block"][1].as_u64().expect("block end") as usize,
    );
    let top_k = fixture["top_k"].as_u64().expect("top_k") as usize;
    let actual = denoise_topk(&gguf, &bytes, &tokens, &positions, block, top_k).expect("denoise");

    for (index, position) in positions.iter().enumerate() {
        let expected = &fixture["token_ids"][index];
        let reference: Vec<u32> = expected
            .as_array()
            .expect("candidates")
            .iter()
            .map(|value| value.as_u64().expect("token id") as u32)
            .collect();
        let row = &actual.token_ids[index * top_k..(index + 1) * top_k];
        assert_eq!(
            row[0], reference[0],
            "position {position}: top-1 disagrees with the PyTorch reference"
        );
        let overlap = row.iter().filter(|id| reference.contains(id)).count();
        assert!(
            overlap >= top_k - 1,
            "position {position}: only {overlap}/{top_k} candidates agree with PyTorch: {row:?} vs {reference:?}"
        );
    }
}

// ---------------------------------------------------------------------------
// PHASE 1: streaming small-k top-k, all-zero adapter skip, host-owned cache.
// ---------------------------------------------------------------------------

/// A tiny model with a vocabulary larger than one streaming chunk, so the
/// top-8 path really has to fold several projections into one heap/stat set.
fn build_wide_model(vocab: usize) -> Vec<u8> {
    let dims = ModelDims::SIMPLE;
    let mut specs = model_specs(dims, false, true);
    for spec in &mut specs {
        if spec.name == "token_embd.weight" || spec.name == "output.weight" {
            let seed = if spec.name.starts_with("token") {
                1
            } else {
                900
            };
            spec.dims[1] = vocab as u64;
            spec.values = pseudo_weights(dims.n_embd * vocab, seed);
        }
    }
    build_gguf(specs, dims)
}

#[test]
fn streaming_topk_matches_the_full_logits_path() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    // 1100 rows => three 512-row chunks (the streaming path is exercised).
    let bytes = build_wide_model(1100);
    let gguf = Gguf::parse(&bytes).expect("parse wide dLLM");
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let block = (2, 4);
    let full = denoise_step(&gguf, &bytes, &tokens, &positions, block).expect("full logits");
    let top = denoise_topk(&gguf, &bytes, &tokens, &positions, block, 8).expect("streaming");

    assert_eq!(top.vocab_size, 1100);
    assert_eq!(top.top_k, 8);
    assert_eq!(top.token_ids.len(), 2 * 8);
    assert_eq!(top.probabilities.len(), 2 * 8);
    for (row_index, row) in full.logits.chunks_exact(1100).enumerate() {
        let mut expected: Vec<usize> = (0..1100).collect();
        expected.sort_by(|a, b| row[*b].total_cmp(&row[*a]).then_with(|| a.cmp(b)));
        let ids = &top.token_ids[row_index * 8..(row_index + 1) * 8];
        for (index, id) in ids.iter().enumerate() {
            assert_eq!(*id as usize, expected[index]);
        }
        let probabilities = &top.probabilities[row_index * 8..(row_index + 1) * 8];
        assert!(probabilities.windows(2).all(|pair| pair[0] >= pair[1]));
        assert!(
            (probabilities[0] - full.confidence[row_index]).abs() < 1e-4,
            "confidence differs from the full-logits path"
        );
        let mut sum = 0.0f32;
        for value in row {
            sum += (*value - row[expected[0]]).exp();
        }
        for (offset, value) in probabilities.iter().enumerate() {
            let expected_probability = (row[expected[offset]] - row[expected[0]]).exp() / sum;
            assert!((*value - expected_probability).abs() < 1e-4);
        }
    }
}

/// Both A and B zero, i.e. a genuine no-op adapter (as published for e0..e7).
fn build_all_zero_lora() -> Vec<u8> {
    let mut metadata = Vec::new();
    put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
    put_kv_string(&mut metadata, "general.architecture", "qwen3-dllm-lora");
    put_kv_u32(&mut metadata, "qwen3-dllm-lora.rank", 2);
    put_kv_f32(&mut metadata, "qwen3-dllm-lora.alpha", 4.0);
    let mut specs = vec![matrix("blk.0.attn_q.lora_a.weight", 8, 2, 0)];
    specs.push(matrix("blk.0.attn_q.lora_b.weight", 2, 8, 0));
    for spec in &mut specs {
        spec.values.fill(0.0);
    }
    write_gguf(specs, metadata, 4)
}

#[test]
fn all_zero_adapter_is_flagged_and_skipped() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_model(false);
    let gguf = Gguf::parse(&bytes).expect("parse tiny dLLM");
    let config = base_config(&bytes);
    let tokens = [1, 2, 3, 4];
    let positions = [2, 3];
    let block = (2, 4);

    let zero = lora_from(build_all_zero_lora(), &config);
    assert!(zero.is_zero());
    assert_eq!(zero.pair_count(), 1);
    let base = denoise_step(&gguf, &bytes, &tokens, &positions, block).expect("base");
    let adapted = denoise_step_with_lora(&gguf, &bytes, &tokens, &positions, block, Some(&zero))
        .expect("zero adapter");
    assert_bit_exact(&base.logits, &adapted.logits);
    assert_bit_exact(&base.confidence, &adapted.confidence);

    let nonzero = lora_from(build_lora(0, 2, 2, 4.0, false, false), &config);
    assert!(!nonzero.is_zero());
}

#[test]
fn host_owned_session_cache_reuses_committed_prefix() {
    let _simd_guard = CACHE_SIMD_LOCK.lock().unwrap();
    let bytes = build_hardened_model();
    let gguf = Gguf::parse(&bytes).expect("parse hardened dLLM");
    let tokens = [1, 2, 3, 4, 0, 1, 2, 3];
    let positions = [3, 4];
    let block = (3, 5);
    let mut cache: Option<PrefixCache> = None;

    let (first, timings) = denoise_topk_with_session_cache_timed(
        &gguf, &bytes, &tokens, &positions, block, 8, None, &mut cache,
    )
    .expect("first step");
    assert!(timings.forward_ms >= 0.0);
    assert!(cache.is_some());
    let oracle = denoise_topk(&gguf, &bytes, &tokens, &positions, block, 8).expect("oracle");
    assert_eq!(first.token_ids, oracle.token_ids);

    // A second round on the same canvas takes the warm prefix path and must
    // still agree with the uncached oracle.
    let (second, _) = denoise_topk_with_session_cache_timed(
        &gguf, &bytes, &tokens, &positions, block, 8, None, &mut cache,
    )
    .expect("warm step");
    assert_eq!(second.token_ids, oracle.token_ids);

    // Invalidation (a version change in the host) drops the prefix.
    cache = None;
    let (third, _) = denoise_topk_with_session_cache_timed(
        &gguf, &bytes, &tokens, &positions, block, 8, None, &mut cache,
    )
    .expect("cold step");
    assert_eq!(third.token_ids, oracle.token_ids);
}
