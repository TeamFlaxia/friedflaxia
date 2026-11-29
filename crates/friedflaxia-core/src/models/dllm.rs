//! Masked-diffusion denoising step.
//!
//! A dLLM denoises a whole canvas at once. The forward pass here is a
//! Qwen3-style decoder evaluated with a block-diffusion attention mask:
//!
//! - queries inside the active block `[start, end)` attend to the clean prefix
//!   and bidirectionally to every token in the block,
//! - queries outside the block use causal attention. They are normally not
//!   scored; the caller may still request a prefix position for logprob audits.
//! - tokens at or after `end` are never read, so the backbone runs over the
//!   prefix plus the block only.
//!
//! The host owns sampling, Self-Repulsion and distribution merging. This module
//! returns per-position logits (or top-k candidates) and the max-softmax
//! confidence the host uses for its commit rule.

use super::ModelError;
use super::lora::{LoraModel, LoraModule};
use crate::gguf::{Gguf, ModelConfig};
use crate::ops::{rms_norm, rms_norm_batch, rope_neox_inplace, silu};
use crate::tensor::{TensorView, tensor};
use std::cmp::{Ordering, Reverse};
use std::collections::{BinaryHeap, HashSet};

/// Millisecond clock used by the denoise timing diagnostics.
///
/// `std::time::now_ms()` panics on `wasm32-unknown-unknown`, so the wasm
/// build reads the JS clock instead. Native builds keep `Instant`.
#[cfg(target_arch = "wasm32")]
fn now_ms() -> f64 {
    js_sys::Date::now()
}

#[cfg(not(target_arch = "wasm32"))]
fn now_ms() -> f64 {
    use std::sync::OnceLock;
    static START: OnceLock<std::time::Instant> = OnceLock::new();
    START
        .get_or_init(std::time::Instant::now)
        .elapsed()
        .as_secs_f64()
        * 1000.0
}

/// Architecture string used by Theia's pinned dLLM GGUFs.
pub const DLLM_ARCHITECTURE: &str = "qwen3-dllm";

#[derive(Debug, Clone)]
pub struct DllmConfig {
    pub n_layer: usize,
    pub n_embd: usize,
    pub n_ff: usize,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub eps: f32,
    pub rope_freq_base: f32,
    pub vocab_size: usize,
}

impl DllmConfig {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self, ModelError> {
        let config = ModelConfig::from_gguf(gguf)?;
        if config.architecture() != DLLM_ARCHITECTURE {
            return Err(ModelError::Invalid("expected qwen3-dllm architecture"));
        }
        let n_layer = required_u32(&config, "block_count")? as usize;
        let n_embd = required_u32(&config, "embedding_length")? as usize;
        let n_ff = required_u32(&config, "feed_forward_length")? as usize;
        let n_head = required_u32(&config, "attention.head_count")? as usize;
        let n_head_kv = config
            .u32("attention.head_count_kv")?
            .unwrap_or(n_head as u32) as usize;
        let head_dim = match config.u32("attention.key_length")? {
            Some(value) => value as usize,
            None => {
                // Qwen3 has head_dim != n_embd / n_head, so a missing key length
                // must not silently truncate the head.
                if n_head == 0 || n_embd % n_head != 0 {
                    return Err(ModelError::Shape(
                        "missing attention.key_length (required when n_embd is not divisible by head_count)"
                            .into(),
                    ));
                }
                n_embd / n_head
            }
        };
        let eps = config
            .f32("attention.layer_norm_rms_epsilon")?
            .unwrap_or(1e-6);
        // Qwen3 uses a 1e6 base by default; a converted dLLM GGUF overrides it.
        let rope_freq_base = config.f32("rope.freq_base")?.unwrap_or(1_000_000.0);

        if n_layer == 0 || n_embd == 0 || n_ff == 0 {
            return Err(ModelError::Shape("dllm layer/embedding sizes".into()));
        }
        if n_head == 0 || n_head_kv == 0 || head_dim == 0 || n_head % n_head_kv != 0 {
            return Err(ModelError::Shape("dllm head configuration".into()));
        }
        if head_dim % 2 != 0 {
            // RoPE rotates pairs; an odd head_dim leaves a lane un-rotated.
            return Err(ModelError::Shape("dllm head_dim must be even".into()));
        }
        let token_embd = gguf
            .tensor("token_embd.weight")
            .ok_or_else(|| ModelError::Shape("missing token_embd.weight".into()))?;
        if token_embd.dims.len() != 2 {
            return Err(ModelError::Shape("token_embd.weight rank".into()));
        }
        let vocab_size = usize::try_from(token_embd.dims[1])
            .map_err(|_| ModelError::Shape("dllm vocab size".into()))?;
        if usize::try_from(token_embd.dims[0]).ok() != Some(n_embd) {
            return Err(ModelError::Shape("token_embd.weight columns".into()));
        }
        if vocab_size == 0 {
            return Err(ModelError::Shape("dllm vocab size".into()));
        }

        Ok(Self {
            n_layer,
            n_embd,
            n_ff,
            n_head,
            n_head_kv,
            head_dim,
            eps,
            rope_freq_base,
            vocab_size,
        })
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }
}

fn required_u32(config: &ModelConfig<'_>, key: &str) -> Result<u32, ModelError> {
    config
        .u32(key)?
        .ok_or_else(|| ModelError::Shape(format!("missing {key}")))
}

/// Full-vocabulary logits for the requested positions.
#[derive(Debug, Clone)]
pub struct DenoiseStepOutput {
    /// Row-major `[positions.len()][vocab_size]`.
    pub logits: Vec<f32>,
    pub vocab_size: usize,
    pub positions: Vec<usize>,
    /// Max softmax probability per position.
    pub confidence: Vec<f32>,
}

/// Stage timings for one top-k denoise. Used by hosts for the latency gate;
/// the denoise output shape is unchanged by instrumentation.
#[derive(Debug, Clone, Copy, Default)]
pub struct DenoiseTimings {
    pub forward_ms: f64,
    pub logits_ms: f64,
    pub topk_ms: f64,
}

impl DenoiseTimings {
    pub fn total_ms(&self) -> f64 {
        self.forward_ms + self.logits_ms + self.topk_ms
    }
}

/// Sparse candidates for the requested positions, suitable for delta merging.
#[derive(Debug, Clone)]
pub struct DenoiseTopKOutput {
    pub positions: Vec<usize>,
    /// Row-major `[positions.len()][top_k]`.
    pub token_ids: Vec<u32>,
    /// Softmax probabilities aligned with `token_ids`.
    pub probabilities: Vec<f32>,
    /// Max softmax probability per position (equal to the first probability).
    pub confidence: Vec<f32>,
    pub vocab_size: usize,
    /// Effective k after clamping to the vocabulary size.
    pub top_k: usize,
}

fn validate_input(
    config: &DllmConfig,
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
) -> Result<(), ModelError> {
    if tokens.is_empty() {
        return Err(ModelError::Invalid("tokens must not be empty"));
    }
    if positions.is_empty() {
        return Err(ModelError::Invalid("positions must not be empty"));
    }
    if block.0 >= block.1 || block.1 > tokens.len() {
        return Err(ModelError::Invalid(
            "block must be a non-empty range inside tokens",
        ));
    }
    let mut seen = HashSet::with_capacity(positions.len());
    for position in positions {
        if *position >= block.1 {
            return Err(ModelError::Invalid(
                "positions must be before the block end (the tail is not computed)",
            ));
        }
        if !seen.insert(*position) {
            return Err(ModelError::Invalid("positions must be unique"));
        }
    }
    if tokens.iter().any(|id| *id as usize >= config.vocab_size) {
        return Err(ModelError::Invalid("token id is outside the vocabulary"));
    }
    Ok(())
}

/// Validate, truncate the tail and run the backbone once.
///
/// Both public entry points share this preamble so a future validation or
/// cache change cannot drift between them.
fn run_backbone(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<(DllmConfig, Vec<f32>), ModelError> {
    let config = DllmConfig::from_gguf(gguf)?;
    let hidden = run_backbone_with_config(gguf, file, &config, tokens, positions, block, lora)?;
    Ok((config, hidden))
}

/// The same preamble, with an already parsed config (for reusable handles).
fn run_backbone_with_config(
    gguf: &Gguf,
    file: &[u8],
    config: &DllmConfig,
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<Vec<f32>, ModelError> {
    validate_input(config, tokens, positions, block)?;
    // Tokens at or after block.1 cannot influence a query before block.1 under
    // the block mask, so the backbone only needs the prefix plus the block.
    forward_hidden(gguf, file, config, &tokens[..block.1], block, lora)
}

/// A parsed dLLM GGUF plus its backing bytes, reusable across forwards.
#[derive(Debug, Clone)]
pub struct DllmModel<'a> {
    gguf: &'a Gguf,
    file: &'a [u8],
    config: DllmConfig,
}

impl<'a> DllmModel<'a> {
    pub fn new(gguf: &'a Gguf, file: &'a [u8]) -> Result<Self, ModelError> {
        Ok(Self {
            gguf,
            file,
            config: DllmConfig::from_gguf(gguf)?,
        })
    }

    pub fn config(&self) -> &DllmConfig {
        &self.config
    }

    /// Final hidden state at `position` from one base-model forward pass.
    ///
    /// See [`hidden_at`] for validation and masking semantics.
    pub fn hidden_at(
        &self,
        tokens: &[u32],
        block_start: usize,
        block_end: usize,
        position: usize,
    ) -> Result<Vec<f32>, ModelError> {
        self.hidden_at_with_lora(tokens, block_start, block_end, position, None)
    }

    /// Like [`DllmModel::hidden_at`], with an optional LoRA adapter.
    pub fn hidden_at_with_lora(
        &self,
        tokens: &[u32],
        block_start: usize,
        block_end: usize,
        position: usize,
        lora: Option<&LoraModel>,
    ) -> Result<Vec<f32>, ModelError> {
        let hidden = run_backbone_with_config(
            self.gguf,
            self.file,
            &self.config,
            tokens,
            &[position],
            (block_start, block_end),
            lora,
        )?;
        let width = self.config.n_embd;
        let start = position
            .checked_mul(width)
            .ok_or_else(|| ModelError::Shape("dllm hidden offset".into()))?;
        let end = start
            .checked_add(width)
            .ok_or_else(|| ModelError::Shape("dllm hidden offset".into()))?;
        let row = hidden
            .get(start..end)
            .ok_or_else(|| ModelError::Shape("dllm hidden length".into()))?;
        if row.iter().any(|value| !value.is_finite()) {
            return Err(ModelError::Invalid("hidden activation is not finite"));
        }
        Ok(row.to_vec())
    }
}

/// Committed causal prefix of one denoising session.
///
/// `hidden` is row-major `[prefix_len][n_embd]`; `k`/`v` hold the post-norms,
/// post-RoPE rows of every layer for the same positions. Only positions that
/// were computed causally (strictly before their step's block start) are kept.
#[derive(Debug, Clone)]
pub struct PrefixCache {
    tokens: Vec<u32>,
    hidden: Vec<f32>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Address of the adapter used for the committed rows. `None` means a
    /// base-model step. An adapter switch must invalidate the whole cache.
    lora: Option<usize>,
}

impl PrefixCache {
    fn new(config: &DllmConfig, lora: Option<usize>) -> Self {
        Self {
            tokens: Vec::new(),
            hidden: Vec::new(),
            k: vec![Vec::new(); config.n_layer],
            v: vec![Vec::new(); config.n_layer],
            lora,
        }
    }

    pub fn prefix_len(&self) -> usize {
        self.tokens.len()
    }
}

fn lora_identity(lora: Option<&LoraModel>) -> Option<usize> {
    lora.map(|model| std::ptr::from_ref(model) as usize)
}

/// Reusable dLLM handle with a committed block/KV prefix cache.
///
/// The free functions stay the uncached differential oracle: a session's first
/// step (and every step after an invalidation) produces bit-identical results.
/// LoRA is still passed per step for the `*_with_lora` methods; a constructor
/// bound adapter is simply the default for the plain methods, and its identity
/// participates in cache invalidation.
pub struct DllmSession<'a> {
    gguf: &'a Gguf,
    file: &'a [u8],
    config: DllmConfig,
    bound_lora: Option<&'a LoraModel>,
    cache: PrefixCache,
}

impl<'a> DllmSession<'a> {
    /// Parse the model once and start with an empty cache.
    pub fn new(gguf: &'a Gguf, file: &'a [u8]) -> Result<Self, ModelError> {
        Self::new_with_lora(gguf, file, None)
    }

    /// Like [`DllmSession::new`], with a default adapter for the plain methods.
    pub fn with_lora(
        gguf: &'a Gguf,
        file: &'a [u8],
        lora: &'a LoraModel,
    ) -> Result<Self, ModelError> {
        Self::new_with_lora(gguf, file, Some(lora))
    }

    /// Constructor with an optional default adapter.
    pub fn new_with_lora(
        gguf: &'a Gguf,
        file: &'a [u8],
        lora: Option<&'a LoraModel>,
    ) -> Result<Self, ModelError> {
        let config = DllmConfig::from_gguf(gguf)?;
        let cache = PrefixCache::new(&config, lora_identity(lora));
        Ok(Self {
            gguf,
            file,
            config,
            bound_lora: lora,
            cache,
        })
    }

    /// Rebuild a session around an already-owned cache. Lets a long-lived host
    /// (e.g. the wasm binding) keep the prefix outside the borrowed model while
    /// every fallible step still runs through this type's validation and commit.
    pub fn with_cache(
        gguf: &'a Gguf,
        file: &'a [u8],
        cache: PrefixCache,
        lora: Option<&'a LoraModel>,
    ) -> Result<Self, ModelError> {
        let config = DllmConfig::from_gguf(gguf)?;
        Ok(Self {
            gguf,
            file,
            config,
            bound_lora: lora,
            cache,
        })
    }

    /// Hand the committed prefix back to the host.
    pub fn into_cache(self) -> PrefixCache {
        self.cache
    }

    pub fn config(&self) -> &DllmConfig {
        &self.config
    }

    /// Number of committed causal prefix positions.
    pub fn prefix_len(&self) -> usize {
        self.cache.prefix_len()
    }

    /// Drop every committed row (the adapter binding is kept).
    pub fn clear(&mut self) {
        self.cache = PrefixCache::new(&self.config, lora_identity(self.bound_lora));
    }

    /// Like [`denoise_step`], but reuses the committed prefix.
    pub fn denoise_step(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
    ) -> Result<DenoiseStepOutput, ModelError> {
        let lora = self.bound_lora;
        self.denoise_step_with_lora(tokens, positions, block, lora)
    }

    /// Like [`denoise_step_with_lora`], but reuses the committed prefix.
    pub fn denoise_step_with_lora(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        lora: Option<&LoraModel>,
    ) -> Result<DenoiseStepOutput, ModelError> {
        validate_input(&self.config, tokens, positions, block)?;
        let prefix = self.effective_prefix_len(tokens, block, lora);
        let rows = forward_hidden_cached(
            self.gguf,
            self.file,
            &self.config,
            tokens,
            block,
            lora,
            &self.cache,
            prefix,
        )?;
        let logits = projected_logits(self.gguf, self.file, &self.config, &rows.hidden, positions)?;
        let confidence = logits
            .chunks_exact(self.config.vocab_size)
            .map(|row| {
                let (_, sum) = softmax_stats(row);
                if sum > 0.0 { 1.0 / sum } else { 0.0 }
            })
            .collect();
        let output = DenoiseStepOutput {
            logits,
            vocab_size: self.config.vocab_size,
            positions: positions.to_vec(),
            confidence,
        };
        self.commit(tokens, block, lora, prefix, &rows);
        Ok(output)
    }

    /// Like [`denoise_topk`], but reuses the committed prefix.
    pub fn denoise_topk(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        let lora = self.bound_lora;
        self.denoise_topk_with_lora(tokens, positions, block, top_k, lora)
    }

    /// Like [`denoise_topk_with_lora`], but reuses the committed prefix.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_topk_with_lora(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
        lora: Option<&LoraModel>,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        self.denoise_topk_with_lora_timed(tokens, positions, block, top_k, lora)
            .map(|(output, _)| output)
    }

    /// [`DllmSession::denoise_topk_with_lora`] with per-stage timings.
    #[allow(clippy::too_many_arguments)]
    pub fn denoise_topk_with_lora_timed(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
        lora: Option<&LoraModel>,
    ) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
        if top_k == 0 {
            return Err(ModelError::Invalid("top_k must be at least 1"));
        }
        validate_input(&self.config, tokens, positions, block)?;
        let forward_started = now_ms();
        let prefix = self.effective_prefix_len(tokens, block, lora);
        let rows = forward_hidden_cached(
            self.gguf,
            self.file,
            &self.config,
            tokens,
            block,
            lora,
            &self.cache,
            prefix,
        )?;
        let forward_ms = now_ms() - forward_started;
        let (output, logits_ms, topk_ms) = topk_from_hidden(
            self.gguf,
            self.file,
            &self.config,
            &rows.hidden,
            positions,
            top_k,
        )?;
        self.commit(tokens, block, lora, prefix, &rows);
        Ok((
            output,
            DenoiseTimings {
                forward_ms,
                logits_ms,
                topk_ms,
            },
        ))
    }

    /// Largest prefix that can safely be reused for this step. A changed
    /// committed token truncates to that index, a backwards block truncates to
    /// its start, and a LoRA identity change clears the prefix.
    fn effective_prefix_len(
        &self,
        tokens: &[u32],
        block: (usize, usize),
        lora: Option<&LoraModel>,
    ) -> usize {
        if self.cache.lora != lora_identity(lora) {
            return 0;
        }
        let mut prefix = self.cache.prefix_len().min(tokens.len());
        if let Some(changed) = (0..prefix).find(|&index| tokens[index] != self.cache.tokens[index])
        {
            prefix = changed;
        }
        prefix.min(block.0)
    }

    /// Commit the causal rows `[prefix..block.0)` after every fallible step
    /// operation has succeeded. Nothing is written on `ModelError`.
    fn commit(
        &mut self,
        tokens: &[u32],
        block: (usize, usize),
        lora: Option<&LoraModel>,
        prefix: usize,
        rows: &ForwardRows,
    ) {
        let width = self.config.n_embd;
        let kv_dim = self.config.kv_dim();
        let new_prefix = block.0;
        let added = new_prefix - prefix;
        let mut cache = PrefixCache::new(&self.config, lora_identity(lora));
        cache.tokens.extend_from_slice(&tokens[..new_prefix]);
        cache
            .hidden
            .extend_from_slice(&rows.hidden[..new_prefix * width]);
        for layer in 0..self.config.n_layer {
            let mut k = Vec::with_capacity(new_prefix * kv_dim);
            k.extend_from_slice(&self.cache.k[layer][..prefix * kv_dim]);
            k.extend_from_slice(&rows.fresh_k[layer][..added * kv_dim]);
            let mut v = Vec::with_capacity(new_prefix * kv_dim);
            v.extend_from_slice(&self.cache.v[layer][..prefix * kv_dim]);
            v.extend_from_slice(&rows.fresh_v[layer][..added * kv_dim]);
            cache.k[layer] = k;
            cache.v[layer] = v;
        }
        self.cache = cache;
    }
}

/// Final hidden state at one token position of a real GGUF base model.
///
/// Runs the same single block-masked forward as [`denoise_step`] and returns a
/// copy of the requested `n_embd`-wide hidden vector (the vector fed to
/// `output_norm` and the output projection, before either). Tokens at or after
/// `block_end` are ignored, so callers must pass the whole canvas but only the
/// prefix and active block are evaluated.
///
/// Requires `block_start < block_end <= tokens.len()` and
/// `position < block_end`; every token id must be inside the vocabulary and
/// every returned activation must be finite.
pub fn hidden_at(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
) -> Result<Vec<f32>, ModelError> {
    hidden_at_with_lora(gguf, file, tokens, block_start, block_end, position, None)
}

/// Like [`hidden_at`], with an optional LoRA adapter applied to projections.
pub fn hidden_at_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
    lora: Option<&LoraModel>,
) -> Result<Vec<f32>, ModelError> {
    DllmModel::new(gguf, file)?.hidden_at_with_lora(tokens, block_start, block_end, position, lora)
}

/// One denoising step over `tokens`, returning full logits for `positions`.
pub fn denoise_step(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
) -> Result<DenoiseStepOutput, ModelError> {
    denoise_step_with_lora(gguf, file, tokens, positions, block, None)
}

/// Like [`denoise_step`], with an optional LoRA adapter applied to projections.
pub fn denoise_step_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<DenoiseStepOutput, ModelError> {
    let (config, hidden) = run_backbone(gguf, file, tokens, positions, block, lora)?;
    let logits = projected_logits(gguf, file, &config, &hidden, positions)?;
    let confidence = logits
        .chunks_exact(config.vocab_size)
        .map(|row| {
            let (_, sum) = softmax_stats(row);
            if sum > 0.0 { 1.0 / sum } else { 0.0 }
        })
        .collect();

    Ok(DenoiseStepOutput {
        logits,
        vocab_size: config.vocab_size,
        positions: positions.to_vec(),
        confidence,
    })
}

/// One denoising step returning the top-`k` candidates per position.
///
/// This is the shape the Theia workload needs: a 4B model's vocabulary is large
/// enough that shipping full logits for every position wastes memory and
/// bandwidth, while the host only merges a handful of candidates.
pub fn denoise_topk(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
) -> Result<DenoiseTopKOutput, ModelError> {
    denoise_topk_with_lora(gguf, file, tokens, positions, block, top_k, None)
}

/// Like [`denoise_topk`], with an optional LoRA adapter applied to projections.
#[allow(clippy::too_many_arguments)]
pub fn denoise_topk_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
) -> Result<DenoiseTopKOutput, ModelError> {
    denoise_topk_with_lora_timed(gguf, file, tokens, positions, block, top_k, lora)
        .map(|(output, _)| output)
}

/// [`denoise_topk_with_lora`] plus per-stage timings for latency diagnostics.
#[allow(clippy::too_many_arguments)]
pub fn denoise_topk_with_lora_timed(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
    if top_k == 0 {
        return Err(ModelError::Invalid("top_k must be at least 1"));
    }
    let forward_started = now_ms();
    let (config, hidden) = run_backbone(gguf, file, tokens, positions, block, lora)?;
    let forward_ms = now_ms() - forward_started;
    let (output, logits_ms, topk_ms) =
        topk_from_hidden(gguf, file, &config, &hidden, positions, top_k)?;
    Ok((
        output,
        DenoiseTimings {
            forward_ms,
            logits_ms,
            topk_ms,
        },
    ))
}

/// Run one top-k step against a host-owned prefix cache. The cache is `None`
/// on a fresh session and is filled after a successful step, so consecutive
/// rounds on one canvas reuse the committed causal prefix.
#[allow(clippy::too_many_arguments)]
pub fn denoise_topk_with_session_cache_timed(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
    cache: &mut Option<PrefixCache>,
) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
    if top_k == 0 {
        return Err(ModelError::Invalid("top_k must be at least 1"));
    }
    let config = DllmConfig::from_gguf(gguf)?;
    let owned = cache
        .take()
        .unwrap_or_else(|| PrefixCache::new(&config, lora_identity(lora)));
    // The adapter is passed per step; a constructor-bound adapter would only
    // duplicate that identity, so the session is created unbound.
    let mut session = DllmSession::with_cache(gguf, file, owned, None)?;
    let result = session.denoise_topk_with_lora_timed(tokens, positions, block, top_k, lora);
    *cache = Some(session.into_cache());
    result
}

/// Small `k` takes the streaming path; larger requests keep the original
/// full-logits path so their arithmetic is untouched.
const STREAM_TOPK_MAX_K: usize = 8;
/// Vocabulary rows projected per streaming chunk. 512 rows × 32 positions is
/// 64 KiB of logits, independent of a 150k-entry vocabulary.
const STREAM_TOPK_CHUNK_ROWS: usize = 512;

/// Shared entry point for the free and cached top-k paths.
fn topk_from_hidden(
    gguf: &Gguf,
    file: &[u8],
    config: &DllmConfig,
    hidden: &[f32],
    positions: &[usize],
    top_k: usize,
) -> Result<(DenoiseTopKOutput, f64, f64), ModelError> {
    if top_k <= STREAM_TOPK_MAX_K {
        projected_topk_streaming(gguf, file, config, hidden, positions, top_k)
    } else {
        let started = now_ms();
        let logits = projected_logits(gguf, file, config, hidden, positions)?;
        let logits_ms = now_ms() - started;
        let started = now_ms();
        let output = topk_from_logits(config, positions, &logits, top_k);
        let topk_ms = now_ms() - started;
        Ok((output, logits_ms, topk_ms))
    }
}

/// Top-k over a fully materialized logits buffer (the original behavior).
fn topk_from_logits(
    config: &DllmConfig,
    positions: &[usize],
    logits: &[f32],
    top_k: usize,
) -> DenoiseTopKOutput {
    let vocab_size = config.vocab_size;
    let k = top_k.min(vocab_size);
    let mut token_ids = Vec::with_capacity(positions.len() * k);
    let mut probabilities = Vec::with_capacity(positions.len() * k);
    let mut confidence = Vec::with_capacity(positions.len());
    for row in logits.chunks_exact(vocab_size) {
        let (max, sum) = softmax_stats(row);
        confidence.push(if sum > 0.0 { 1.0 / sum } else { 0.0 });
        for index in top_k_indices(row, k) {
            token_ids.push(index as u32);
            probabilities.push(if sum > 0.0 {
                (score(row, index) - max).exp() / sum
            } else {
                0.0
            });
        }
    }
    DenoiseTopKOutput {
        positions: positions.to_vec(),
        token_ids,
        probabilities,
        confidence,
        vocab_size,
        top_k: k,
    }
}

/// Streaming top-k: project vocabulary rows in chunks and fold each chunk
/// directly into a bounded per-position heap and a running softmax denominator.
/// Peak logits memory is `positions × STREAM_TOPK_CHUNK_ROWS`, not
/// `positions × vocab_size`, and the large weight matrix is still streamed once.
fn projected_topk_streaming(
    gguf: &Gguf,
    file: &[u8],
    config: &DllmConfig,
    hidden: &[f32],
    positions: &[usize],
    top_k: usize,
) -> Result<(DenoiseTopKOutput, f64, f64), ModelError> {
    let width = config.n_embd;
    let output_norm = tensor(gguf, file, "output_norm.weight")?.vec()?;
    if output_norm.len() != width {
        return Err(ModelError::Shape("output_norm length".into()));
    }
    let mut selected = Vec::with_capacity(positions.len() * width);
    for position in positions {
        let start = position
            .checked_mul(width)
            .ok_or_else(|| ModelError::Shape("dllm hidden offset".into()))?;
        let row = hidden
            .get(start..start + width)
            .ok_or_else(|| ModelError::Shape("dllm hidden length".into()))?;
        selected.extend_from_slice(row);
    }
    let normed = rms_norm_batch(
        &selected,
        positions.len(),
        width,
        Some(&output_norm),
        config.eps,
    );
    let output = output_tensor(gguf, file, config)?;
    let vocab_size = config.vocab_size;
    let k = top_k.min(vocab_size);
    let mut stats: Vec<StreamStats> = (0..positions.len()).map(|_| StreamStats::new(k)).collect();
    let mut logits_ms = 0.0;
    let mut topk_ms = 0.0;

    for start in (0..vocab_size).step_by(STREAM_TOPK_CHUNK_ROWS) {
        let end = (start + STREAM_TOPK_CHUNK_ROWS).min(vocab_size);
        let chunk_rows = end - start;
        let started = now_ms();
        let chunk = output.matmul_range(&normed, positions.len(), start, end)?;
        logits_ms += now_ms() - started;
        let started = now_ms();
        for (row_index, row) in chunk.chunks_exact(chunk_rows).enumerate() {
            let accumulator = &mut stats[row_index];
            for (offset, value) in row.iter().copied().enumerate() {
                accumulator.push(value, start + offset);
            }
        }
        topk_ms += now_ms() - started;
    }

    let mut token_ids = Vec::with_capacity(positions.len() * k);
    let mut probabilities = Vec::with_capacity(positions.len() * k);
    let mut confidence = Vec::with_capacity(positions.len());
    for accumulator in &stats {
        let (max, sum) = (accumulator.max, accumulator.sum);
        confidence.push(if sum > 0.0 { 1.0 / sum } else { 0.0 });
        let mut entries: Vec<HeapEntry> = accumulator
            .heap
            .iter()
            .map(|Reverse(entry)| *entry)
            .collect();
        entries.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(Ordering::Equal)
                .then_with(|| a.index.cmp(&b.index))
        });
        for entry in entries {
            token_ids.push(entry.index as u32);
            probabilities.push(if sum > 0.0 {
                (entry.score - max).exp() / sum
            } else {
                0.0
            });
        }
    }

    Ok((
        DenoiseTopKOutput {
            positions: positions.to_vec(),
            token_ids,
            probabilities,
            confidence,
            vocab_size,
            top_k: k,
        },
        logits_ms,
        topk_ms,
    ))
}

/// Bounded top-k plus a running logsumexp for one position. Non-finite logits
/// are ignored, matching `softmax_stats`/`score` in the full-logits path.
struct StreamStats {
    k: usize,
    heap: BinaryHeap<Reverse<HeapEntry>>,
    max: f32,
    sum: f32,
}

impl StreamStats {
    fn new(k: usize) -> Self {
        Self {
            k,
            heap: BinaryHeap::with_capacity(k),
            max: f32::NEG_INFINITY,
            sum: 0.0,
        }
    }

    fn push(&mut self, value: f32, index: usize) {
        let quality = score_from_value(value);
        let entry = HeapEntry {
            score: quality,
            index,
        };
        if self.heap.len() < self.k {
            self.heap.push(Reverse(entry));
        } else if let Some(Reverse(worst)) = self.heap.peek() {
            if entry > *worst {
                self.heap.pop();
                self.heap.push(Reverse(entry));
            }
        }
        if value.is_finite() {
            if value > self.max {
                // Rescale the previous denominator before adopting the new max.
                self.sum = self.sum * (self.max - value).exp() + 1.0;
                self.max = value;
            } else if self.max.is_finite() {
                self.sum += (value - self.max).exp();
            }
        }
    }
}

fn score_from_value(value: f32) -> f32 {
    if value.is_finite() {
        value
    } else {
        f32::NEG_INFINITY
    }
}

fn projected_logits(
    gguf: &Gguf,
    file: &[u8],
    config: &DllmConfig,
    hidden: &[f32],
    positions: &[usize],
) -> Result<Vec<f32>, ModelError> {
    let width = config.n_embd;
    let output_norm = tensor(gguf, file, "output_norm.weight")?.vec()?;
    if output_norm.len() != width {
        return Err(ModelError::Shape("output_norm length".into()));
    }
    let mut selected = Vec::with_capacity(positions.len() * width);
    for position in positions {
        let start = position * width;
        selected.extend_from_slice(&hidden[start..start + width]);
    }
    let normed = rms_norm_batch(
        &selected,
        positions.len(),
        width,
        Some(&output_norm),
        config.eps,
    );
    let output = output_tensor(gguf, file, config)?;
    let logits = output.matmul(&normed, positions.len())?;
    if logits.len() != positions.len() * config.vocab_size {
        return Err(ModelError::Shape("dllm output projection".into()));
    }
    Ok(logits)
}

fn output_tensor<'a>(
    gguf: &'a Gguf,
    file: &'a [u8],
    config: &DllmConfig,
) -> Result<TensorView<'a>, ModelError> {
    let name = if gguf.tensor("output.weight").is_some() {
        "output.weight"
    } else {
        // Tied embeddings are common for small checkpoints.
        "token_embd.weight"
    };
    let output = tensor(gguf, file, name)?;
    if output.cols() != config.n_embd || output.rows() != config.vocab_size {
        return Err(ModelError::Shape("output projection shape".into()));
    }
    Ok(output)
}

struct Qkv {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

/// Output of a cached forward: the full hidden state plus the fresh K/V rows
/// that a successful step may commit as new prefix.
struct ForwardRows {
    hidden: Vec<f32>,
    fresh_k: Vec<Vec<f32>>,
    fresh_v: Vec<Vec<f32>>,
}

/// Shape-checked tensors for one decoder layer. Both the uncached and the
/// cached forward use these helpers, so a shape check cannot drift between them.
struct LayerTensors<'a> {
    index: usize,
    name: String,
    attn_norm: Vec<f32>,
    wq: TensorView<'a>,
    wk: TensorView<'a>,
    wv: TensorView<'a>,
    wo: TensorView<'a>,
    q_norm: Vec<f32>,
    k_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: TensorView<'a>,
    ffn_up: TensorView<'a>,
    ffn_down: TensorView<'a>,
}

fn load_layer_tensors<'a>(
    gguf: &'a Gguf,
    file: &'a [u8],
    config: &DllmConfig,
    layer: usize,
) -> Result<LayerTensors<'a>, ModelError> {
    let name = format!("blk.{layer}");
    let attn_norm = tensor(gguf, file, &format!("{name}.attn_norm.weight"))?.vec()?;
    let wq = tensor(gguf, file, &format!("{name}.attn_q.weight"))?;
    let wk = tensor(gguf, file, &format!("{name}.attn_k.weight"))?;
    let wv = tensor(gguf, file, &format!("{name}.attn_v.weight"))?;
    let wo = tensor(gguf, file, &format!("{name}.attn_output.weight"))?;
    let q_norm = tensor(gguf, file, &format!("{name}.attn_q_norm.weight"))?.vec()?;
    let k_norm = tensor(gguf, file, &format!("{name}.attn_k_norm.weight"))?.vec()?;
    let ffn_norm = tensor(gguf, file, &format!("{name}.ffn_norm.weight"))?.vec()?;
    let ffn_gate = tensor(gguf, file, &format!("{name}.ffn_gate.weight"))?;
    let ffn_up = tensor(gguf, file, &format!("{name}.ffn_up.weight"))?;
    let ffn_down = tensor(gguf, file, &format!("{name}.ffn_down.weight"))?;

    let width = config.n_embd;
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    if attn_norm.len() != width || ffn_norm.len() != width {
        return Err(ModelError::Shape(format!("{name} norm length")));
    }
    if q_norm.len() != config.head_dim || k_norm.len() != config.head_dim {
        return Err(ModelError::Shape(format!("{name} q/k norm length")));
    }
    if wq.rows() != q_dim
        || wq.cols() != width
        || wk.rows() != kv_dim
        || wk.cols() != width
        || wv.rows() != kv_dim
        || wv.cols() != width
        || wo.rows() != width
        || wo.cols() != q_dim
    {
        return Err(ModelError::Shape(format!("{name} attention shape")));
    }
    if ffn_gate.rows() != config.n_ff
        || ffn_gate.cols() != width
        || ffn_up.rows() != config.n_ff
        || ffn_up.cols() != width
        || ffn_down.rows() != width
        || ffn_down.cols() != config.n_ff
    {
        return Err(ModelError::Shape(format!("{name} ffn shape")));
    }

    Ok(LayerTensors {
        index: layer,
        name,
        attn_norm,
        wq,
        wk,
        wv,
        wo,
        q_norm,
        k_norm,
        ffn_norm,
        ffn_gate,
        ffn_up,
        ffn_down,
    })
}

/// The block-diffusion mask: queries in `[block.0, block.1)` see the whole
/// block; every earlier query is causal. Tokens at or after `block.1` are
/// outside the backbone and never reach this function.
#[inline]
fn block_key_end(query: usize, block: (usize, usize)) -> usize {
    if query >= block.0 && query < block.1 {
        block.1
    } else {
        query + 1
    }
}

/// q/k/v projections, LoRA adapters, per-head q/k norm and NeoX RoPE.
///
/// `normed` holds `batch` rows: the caller's real rows plus, in the cached
/// path, an optional unused padding row that keeps the matmul batch shape (and
/// therefore its arithmetic) identical to the uncached path.
fn project_qkv(
    layer: &LayerTensors<'_>,
    config: &DllmConfig,
    normed: &[f32],
    batch: usize,
    lora: Option<&LoraModel>,
) -> Result<Qkv, ModelError> {
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let mut q = layer.wq.matmul(normed, batch)?;
    let mut k = layer.wk.matmul(normed, batch)?;
    let mut v = layer.wv.matmul(normed, batch)?;
    if let Some(lora) = lora {
        lora.apply(layer.index, LoraModule::AttnQ, normed, batch, &mut q)?;
        lora.apply(layer.index, LoraModule::AttnK, normed, batch, &mut k)?;
        lora.apply(layer.index, LoraModule::AttnV, normed, batch, &mut v)?;
    }
    if q.len() != batch * q_dim || k.len() != batch * kv_dim || v.len() != batch * kv_dim {
        return Err(ModelError::Shape(format!(
            "{} projection length",
            layer.name
        )));
    }
    Ok(Qkv { q, k, v })
}

fn normalize_and_rope_qk(
    config: &DllmConfig,
    layer: &LayerTensors<'_>,
    q: &mut [f32],
    k: &mut [f32],
    first_position: usize,
    rows: usize,
) {
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    for local in 0..rows {
        let position = first_position + local;
        let q_row = &mut q[local * q_dim..(local + 1) * q_dim];
        for head in 0..config.n_head {
            let start = head * config.head_dim;
            let value = rms_norm(
                &q_row[start..start + config.head_dim],
                Some(&layer.q_norm),
                config.eps,
            );
            q_row[start..start + config.head_dim].copy_from_slice(&value);
        }
        rope_neox_inplace(
            q_row,
            config.n_head,
            config.head_dim,
            position,
            config.rope_freq_base,
        );

        let k_row = &mut k[local * kv_dim..(local + 1) * kv_dim];
        for head in 0..config.n_head_kv {
            let start = head * config.head_dim;
            let value = rms_norm(
                &k_row[start..start + config.head_dim],
                Some(&layer.k_norm),
                config.eps,
            );
            k_row[start..start + config.head_dim].copy_from_slice(&value);
        }
        rope_neox_inplace(
            k_row,
            config.n_head_kv,
            config.head_dim,
            position,
            config.rope_freq_base,
        );
    }
}

/// Range-reduced exponential with a short polynomial tail.
///
/// Attention evaluates millions of exponentials per denoise; on wasm the libm
/// call dominates. Reducing to `|r| <= ln(2)/2` and using a degree-5 polynomial
/// keeps the relative error around 1e-6, far below the model's tolerance, while
/// avoiding a libm call per score.
#[inline]
fn fast_exp(value: f32) -> f32 {
    let k = (value * core::f32::consts::LOG2_E).round();
    let r = value - k * core::f32::consts::LN_2;
    let poly = 1.0 + r * (1.0 + r * (0.5 + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r / 120.0))));
    let scale = f32::from_bits((((k as i32) + 127) as u32) << 23);
    // Beyond f32's exponent range fall back to the exact libm path.
    if k > 126.0 || k < -126.0 {
        value.exp()
    } else {
        poly * scale
    }
}

/// Attention softmax using [`fast_exp`].
fn attention_softmax(values: &mut [f32]) {
    if values.is_empty() {
        return;
    }
    let mut max = f32::NEG_INFINITY;
    for &value in values.iter() {
        if value > max {
            max = value;
        }
    }
    let mut sum = 0.0f32;
    for value in values.iter_mut() {
        let exp = if max.is_finite() {
            fast_exp(*value - max)
        } else {
            0.0
        };
        *value = exp;
        sum += exp;
    }
    if sum > 0.0 {
        for value in values.iter_mut() {
            *value /= sum;
        }
    }
}

/// One key/value head slice for an absolute position, from either the cached
/// prefix or the freshly projected rows.
fn kv_row<'a>(
    position: usize,
    fresh_start: usize,
    prefix: &'a [f32],
    fresh: &'a [f32],
    kv_dim: usize,
    kv_head: usize,
    head_dim: usize,
) -> &'a [f32] {
    let start = if position < fresh_start {
        position * kv_dim
    } else {
        (position - fresh_start) * kv_dim
    };
    let source = if position < fresh_start {
        prefix
    } else {
        fresh
    };
    &source[start + kv_head * head_dim..start + (kv_head + 1) * head_dim]
}

/// The one attention routine. `fresh_start` is the absolute position of row 0
/// in `q`/`k`/`v`; earlier keys/values come from the committed prefix cache.
/// Uncached calls pass `fresh_start = 0` and empty prefix slices.
#[allow(clippy::too_many_arguments)]
fn attention_round(
    config: &DllmConfig,
    q: &[f32],
    k: &[f32],
    v: &[f32],
    prefix_k: &[f32],
    prefix_v: &[f32],
    fresh_start: usize,
    query_start: usize,
    query_end: usize,
    block: (usize, usize),
    concat: &mut [f32],
    scores: &mut Vec<f32>,
) {
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let scale = 1.0 / (config.head_dim as f32).sqrt();
    concat.fill(0.0);
    for query in query_start..query_end {
        let local_query = query - fresh_start;
        // The active block is bidirectional; everything else is causal.
        let key_end = block_key_end(query, block);
        for head in 0..config.n_head {
            let kv_head = head / (config.n_head / config.n_head_kv);
            let q_head = &q[local_query * q_dim + head * config.head_dim
                ..local_query * q_dim + (head + 1) * config.head_dim];
            scores.clear();
            scores.reserve(key_end);
            let mut other = 0;
            while other + 8 <= key_end {
                let keys: [&[f32]; 8] = std::array::from_fn(|lane| {
                    kv_row(
                        other + lane,
                        fresh_start,
                        prefix_k,
                        k,
                        kv_dim,
                        kv_head,
                        config.head_dim,
                    )
                });
                let dots = crate::simd::dot8(q_head, &keys);
                for lane in 0..8 {
                    scores.push(dots[lane] * scale);
                }
                other += 8;
            }
            while other < key_end {
                let key = kv_row(
                    other,
                    fresh_start,
                    prefix_k,
                    k,
                    kv_dim,
                    kv_head,
                    config.head_dim,
                );
                scores.push(crate::simd::dot(q_head, key) * scale);
                other += 1;
            }
            attention_softmax(scores);
            let out = &mut concat[local_query * q_dim + head * config.head_dim
                ..local_query * q_dim + (head + 1) * config.head_dim];
            for (weight, other) in scores.iter().zip(0..key_end) {
                let value = if other < fresh_start {
                    &prefix_v[other * kv_dim + kv_head * config.head_dim
                        ..other * kv_dim + (kv_head + 1) * config.head_dim]
                } else {
                    let row = other - fresh_start;
                    &v[row * kv_dim + kv_head * config.head_dim
                        ..row * kv_dim + (kv_head + 1) * config.head_dim]
                };
                for (index, value) in value.iter().enumerate() {
                    out[index] += weight * value;
                }
            }
        }
    }
}

/// Attention projection, LoRA and residual add. `hidden` is the slice of rows
/// this call owns (all rows uncached, only the fresh rows cached).
fn apply_attention_output(
    layer: &LayerTensors<'_>,
    config: &DllmConfig,
    concat: &[f32],
    batch: usize,
    hidden: &mut [f32],
    lora: Option<&LoraModel>,
) -> Result<(), ModelError> {
    let mut projected = layer.wo.matmul(concat, batch)?;
    if let Some(lora) = lora {
        lora.apply(
            layer.index,
            LoraModule::AttnOutput,
            concat,
            batch,
            &mut projected,
        )?;
    }
    if projected.len() != hidden.len() {
        return Err(ModelError::Shape(format!(
            "{} attention output",
            layer.name
        )));
    }
    for (value, add) in hidden.iter_mut().zip(&projected) {
        *value += add;
    }
    debug_assert_eq!(batch * config.n_embd, hidden.len());
    Ok(())
}

/// SwiGLU FFN, LoRA and residual add, in the same order as the original pass.
fn apply_ffn(
    layer: &LayerTensors<'_>,
    config: &DllmConfig,
    hidden: &mut [f32],
    batch: usize,
    activated: &mut [f32],
    lora: Option<&LoraModel>,
) -> Result<(), ModelError> {
    let width = config.n_embd;
    let ffn_in = rms_norm_batch(hidden, batch, width, Some(&layer.ffn_norm), config.eps);
    let mut gate = layer.ffn_gate.matmul(&ffn_in, batch)?;
    let mut up = layer.ffn_up.matmul(&ffn_in, batch)?;
    if let Some(lora) = lora {
        lora.apply(layer.index, LoraModule::FfnGate, &ffn_in, batch, &mut gate)?;
        lora.apply(layer.index, LoraModule::FfnUp, &ffn_in, batch, &mut up)?;
    }
    for (index, (gate, up)) in gate.iter().zip(&up).enumerate() {
        activated[index] = silu(*gate) * up;
    }
    let mut down = layer.ffn_down.matmul(activated, batch)?;
    if let Some(lora) = lora {
        lora.apply(
            layer.index,
            LoraModule::FfnDown,
            activated,
            batch,
            &mut down,
        )?;
    }
    if down.len() != hidden.len() {
        return Err(ModelError::Shape(format!("{} ffn output", layer.name)));
    }
    for (value, add) in hidden.iter_mut().zip(&down) {
        *value += add;
    }
    debug_assert_eq!(batch * config.n_embd, hidden.len());
    Ok(())
}

/// Full block-masked forward, used by the original free functions. Its
/// arithmetic and output are unchanged by the cache work; all per-layer work
/// now goes through the helpers shared with `forward_hidden_cached`.
fn forward_hidden(
    gguf: &Gguf,
    file: &[u8],
    config: &DllmConfig,
    tokens: &[u32],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<Vec<f32>, ModelError> {
    let width = config.n_embd;
    let n = tokens.len();
    let q_dim = config.q_dim();
    let token_embd = tensor(gguf, file, "token_embd.weight")?;
    if token_embd.cols() != width {
        return Err(ModelError::Shape("token_embd columns".into()));
    }
    let mut hidden = Vec::with_capacity(n * width);
    for token in tokens {
        hidden.extend_from_slice(&token_embd.row_vec(*token as usize)?);
    }
    let mut concat = vec![0.0f32; n * q_dim];
    let mut activated = vec![0.0f32; n * config.n_ff];
    let mut scores: Vec<f32> = Vec::new();

    for layer in 0..config.n_layer {
        let tensors = load_layer_tensors(gguf, file, config, layer)?;
        let normed = rms_norm_batch(&hidden, n, width, Some(&tensors.attn_norm), config.eps);
        let Qkv { mut q, mut k, v } = project_qkv(&tensors, config, &normed, n, lora)?;
        normalize_and_rope_qk(config, &tensors, &mut q, &mut k, 0, n);
        attention_round(
            config,
            &q,
            &k,
            &v,
            &[],
            &[],
            0,
            0,
            n,
            block,
            &mut concat,
            &mut scores,
        );
        apply_attention_output(&tensors, config, &concat, n, &mut hidden, lora)?;
        apply_ffn(&tensors, config, &mut hidden, n, &mut activated, lora)?;
    }

    Ok(hidden)
}

/// Cached forward. Only rows `[prefix..block.1)` are projected and attended;
/// the committed prefix contributes its cached final hidden rows and its
/// per-layer post-RoPE K/V rows. Returns the full hidden state plus the fresh
/// K/V rows so the caller can commit the new prefix after all fallible work.
#[allow(clippy::too_many_arguments)]
fn forward_hidden_cached(
    gguf: &Gguf,
    file: &[u8],
    config: &DllmConfig,
    tokens: &[u32],
    block: (usize, usize),
    lora: Option<&LoraModel>,
    cache: &PrefixCache,
    prefix: usize,
) -> Result<ForwardRows, ModelError> {
    let width = config.n_embd;
    let n = block.1;
    let rows = n - prefix;
    // `TensorView::matmul(n_tokens == 1)` calls `matvec`, while larger batches
    // use the batched kernel. Q4_0's scalar paths accumulate in a different
    // order, so pad a single fresh row when the uncached pass would have used
    // a batch. The extra row is never read or committed; it only keeps both
    // paths bit-identical, including with SIMD disabled.
    let batch = if rows == 1 && n > 1 { 2 } else { rows };
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    let token_embd = tensor(gguf, file, "token_embd.weight")?;
    if token_embd.cols() != width {
        return Err(ModelError::Shape("token_embd columns".into()));
    }
    let mut hidden = Vec::with_capacity((prefix + batch) * width);
    hidden.extend_from_slice(&cache.hidden[..prefix * width]);
    for token in &tokens[prefix..n] {
        hidden.extend_from_slice(&token_embd.row_vec(*token as usize)?);
    }
    hidden.resize((prefix + batch) * width, 0.0);
    let mut concat = vec![0.0f32; batch * q_dim];
    let mut activated = vec![0.0f32; batch * config.n_ff];
    let mut scores: Vec<f32> = Vec::new();
    let mut fresh_k = vec![vec![0.0f32; rows * kv_dim]; config.n_layer];
    let mut fresh_v = vec![vec![0.0f32; rows * kv_dim]; config.n_layer];

    for layer in 0..config.n_layer {
        let tensors = load_layer_tensors(gguf, file, config, layer)?;
        let normed = rms_norm_batch(
            &hidden[prefix * width..],
            batch,
            width,
            Some(&tensors.attn_norm),
            config.eps,
        );
        let Qkv { mut q, mut k, v } = project_qkv(&tensors, config, &normed, batch, lora)?;
        normalize_and_rope_qk(config, &tensors, &mut q, &mut k, prefix, rows);
        fresh_k[layer].copy_from_slice(&k[..rows * kv_dim]);
        fresh_v[layer].copy_from_slice(&v[..rows * kv_dim]);
        attention_round(
            config,
            &q,
            &k,
            &v,
            &cache.k[layer][..prefix * kv_dim],
            &cache.v[layer][..prefix * kv_dim],
            prefix,
            prefix,
            n,
            block,
            &mut concat,
            &mut scores,
        );
        apply_attention_output(
            &tensors,
            config,
            &concat,
            batch,
            &mut hidden[prefix * width..],
            lora,
        )?;
        apply_ffn(
            &tensors,
            config,
            &mut hidden[prefix * width..],
            batch,
            &mut activated,
            lora,
        )?;
    }
    hidden.truncate(n * width);

    Ok(ForwardRows {
        hidden,
        fresh_k,
        fresh_v,
    })
}

/// Max logit and the softmax denominator. NaN logits are ignored; a row with
/// no finite value reports a zero denominator (and therefore zero confidence).
fn softmax_stats(row: &[f32]) -> (f32, f32) {
    let mut max = f32::NEG_INFINITY;
    for value in row {
        if value.is_finite() && *value > max {
            max = *value;
        }
    }
    if !max.is_finite() {
        return (f32::NEG_INFINITY, 0.0);
    }
    let mut sum = 0.0f32;
    for value in row {
        if value.is_finite() {
            sum += (value - max).exp();
        }
    }
    (max, sum)
}

/// A non-finite logit must never outrank or outweigh a real candidate.
fn score(row: &[f32], index: usize) -> f32 {
    score_from_value(row[index])
}

/// Indices of the `k` largest values, descending. Ties break by index.
fn top_k_indices(row: &[f32], k: usize) -> Vec<usize> {
    if k >= row.len() {
        let mut indices: Vec<usize> = (0..row.len()).collect();
        indices.sort_by(|a, b| compare_scores(row, *a, *b));
        return indices;
    }
    // Reverse turns BinaryHeap into a min-heap over quality: the worst of the
    // k kept candidates sits at the top and is the one we evict.
    let mut heap: BinaryHeap<Reverse<HeapEntry>> = BinaryHeap::with_capacity(k);
    for index in 0..row.len() {
        let entry = HeapEntry {
            score: score(row, index),
            index,
        };
        if heap.len() < k {
            heap.push(Reverse(entry));
        } else if let Some(Reverse(worst)) = heap.peek() {
            if entry > *worst {
                heap.pop();
                heap.push(Reverse(entry));
            }
        }
    }
    let mut indices: Vec<usize> = heap.into_iter().map(|Reverse(entry)| entry.index).collect();
    indices.sort_by(|a, b| compare_scores(row, *a, *b));
    indices
}

fn compare_scores(row: &[f32], a: usize, b: usize) -> Ordering {
    score(row, b)
        .partial_cmp(&score(row, a))
        .unwrap_or(Ordering::Equal)
        .then_with(|| a.cmp(&b))
}

#[derive(Debug, Clone, Copy)]
struct HeapEntry {
    score: f32,
    index: usize,
}

impl PartialEq for HeapEntry {
    fn eq(&self, other: &Self) -> bool {
        self.score == other.score && self.index == other.index
    }
}

impl Eq for HeapEntry {}

impl PartialOrd for HeapEntry {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

impl Ord for HeapEntry {
    fn cmp(&self, other: &Self) -> Ordering {
        self.score
            .partial_cmp(&other.score)
            .unwrap_or(Ordering::Equal)
            // Higher quality is "greater"; ties prefer the earlier index.
            .then_with(|| other.index.cmp(&self.index))
    }
}

#[cfg(test)]
mod tests {
    use super::{softmax_stats, top_k_indices};

    #[test]
    fn top_k_orders_by_score_then_index() {
        let row = [0.1, 0.9, 0.5, 0.9, 0.2];
        assert_eq!(top_k_indices(&row, 2), vec![1, 3]);
        assert_eq!(top_k_indices(&row, 5), vec![1, 3, 2, 4, 0]);
        assert_eq!(top_k_indices(&row, 9), vec![1, 3, 2, 4, 0]);
    }

    #[test]
    fn nan_scores_never_outrank_real_candidates() {
        let row = [f32::NAN, 0.1, f32::NAN, 0.2];
        assert_eq!(top_k_indices(&row, 1), vec![3]);
        assert_eq!(top_k_indices(&row, 4)[..2], [3, 1]);
    }

    #[test]
    fn infinite_scores_are_not_selected() {
        let row = [f32::INFINITY, 0.1, 0.2];
        assert_eq!(top_k_indices(&row, 1), vec![2]);
        let row = [f32::NEG_INFINITY, 0.1, 0.2];
        assert_eq!(top_k_indices(&row, 1), vec![2]);
    }

    #[test]
    fn confidence_is_the_max_softmax_probability() {
        let (_, sum) = softmax_stats(&[0.0, 0.0, 0.0, 0.0]);
        assert!((1.0 / sum - 0.25).abs() < 1e-6);
        let (_, sum) = softmax_stats(&[0.0, 10.0]);
        assert!(1.0 / sum > 0.999);
        assert_eq!(softmax_stats(&[]).1, 0.0);
        assert_eq!(softmax_stats(&[f32::NEG_INFINITY]).1, 0.0);
        assert_eq!(softmax_stats(&[f32::NAN]).1, 0.0);
    }
}
