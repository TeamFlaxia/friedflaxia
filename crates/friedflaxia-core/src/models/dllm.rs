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
use crate::ops::{rms_norm, rms_norm_batch, rope_neox_partial_inplace, softmax_in_place};
use crate::simd;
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

/// Drive a future that never yields. Native builds never install a GPU backend
/// so every awaited matmul resolves immediately; tests and examples keep using
/// the synchronous entry points.
#[cfg(not(target_arch = "wasm32"))]
fn block_on<F: core::future::Future>(future: F) -> F::Output {
    use core::task::{Context, Poll, Waker};
    let mut future = core::pin::pin!(future);
    let mut context = Context::from_waker(Waker::noop());
    match future.as_mut().poll(&mut context) {
        Poll::Ready(value) => value,
        Poll::Pending => panic!("a GPU backend is only available on wasm32"),
    }
}

/// One Q8 projection, on the GPU when a backend is installed.
async fn matmul(
    tensor: TensorView<'_>,
    input: &[f32],
    n_tokens: usize,
) -> Result<Vec<f32>, ModelError> {
    if let Some(out) = crate::gpu::matmul(tensor, input, n_tokens).await {
        return Ok(out);
    }
    tensor.matmul(input, n_tokens).map_err(ModelError::from)
}

/// Several projections of one activation matrix in a single GPU round trip,
/// falling back to the per-tensor kernel when the backend declines.
async fn matmul_group(
    tensors: &[TensorView<'_>],
    input: &[f32],
    n_tokens: usize,
) -> Result<Vec<Vec<f32>>, ModelError> {
    if let Some(outs) = crate::gpu::matmul_group(tensors, input, n_tokens).await {
        return Ok(outs);
    }
    let mut outs = Vec::with_capacity(tensors.len());
    for tensor in tensors {
        outs.push(matmul(*tensor, input, n_tokens).await?);
    }
    Ok(outs)
}

/// Architecture string used by Theia's pinned dLLM GGUFs.
pub const DLLM_ARCHITECTURE: &str = "qwen3-dllm";
/// Qwen3.5 hybrid dLLM (full attention + causal GatedDeltaNet layers).
pub const QWEN35_DLLM_ARCHITECTURE: &str = "qwen3.5-dllm";

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LayerKind {
    Full,
    Linear,
}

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
    pub layer_kinds: Vec<LayerKind>,
    pub linear_conv_kernel: usize,
    pub linear_k_head_dim: usize,
    pub linear_v_head_dim: usize,
    pub linear_k_heads: usize,
    pub linear_v_heads: usize,
    /// Number of rotary lanes per head (head_dim for Qwen3, 64 for Qwen3.5).
    pub rotary_dim: usize,
}

impl DllmConfig {
    pub fn from_gguf(gguf: &Gguf) -> Result<Self, ModelError> {
        let config = ModelConfig::from_gguf(gguf)?;
        let qwen35 = config.architecture() == QWEN35_DLLM_ARCHITECTURE;
        if config.architecture() != DLLM_ARCHITECTURE && !qwen35 {
            return Err(ModelError::Invalid(
                "expected qwen3-dllm or qwen3.5-dllm architecture",
            ));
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

        let (
            layer_kinds,
            linear_conv_kernel,
            linear_k_head_dim,
            linear_v_head_dim,
            linear_k_heads,
            linear_v_heads,
            rotary_dim,
        ) = if qwen35 {
            let mut kinds = Vec::with_capacity(n_layer);
            for layer in 0..n_layer {
                let key = format!("blk.{layer}.layer_type");
                let kind = match config.string(&key)? {
                    Some("linear") => LayerKind::Linear,
                    Some("full") | None => LayerKind::Full,
                    Some(_other) => {
                        return Err(ModelError::Invalid("unknown dllm layer_type"));
                    }
                };
                kinds.push(kind);
            }
            let conv = config.u32("linear.conv_kernel_dim")?.unwrap_or(4) as usize;
            let k_head_dim = config.u32("linear.key_head_dim")?.unwrap_or(128) as usize;
            let v_head_dim = config.u32("linear.value_head_dim")?.unwrap_or(128) as usize;
            let k_heads = config.u32("linear.num_key_heads")?.unwrap_or(16) as usize;
            let v_heads = config.u32("linear.num_value_heads")?.unwrap_or(16) as usize;
            let partial = config.u32("rope.partial_rotary_factor")?.unwrap_or(1000) as usize;
            let rotary = ((head_dim * partial / 1000) + 1) & !1;
            if conv == 0
                || conv > 8
                || k_head_dim == 0
                || v_head_dim == 0
                || k_heads == 0
                || v_heads == 0
                || rotary == 0
                || rotary > head_dim
            {
                return Err(ModelError::Shape("dllm linear attention config".into()));
            }
            (
                kinds, conv, k_head_dim, v_head_dim, k_heads, v_heads, rotary,
            )
        } else {
            (vec![LayerKind::Full; n_layer], 0, 0, 0, 0, 0, head_dim)
        };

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
            layer_kinds,
            linear_conv_kernel,
            linear_k_head_dim,
            linear_v_head_dim,
            linear_k_heads,
            linear_v_heads,
            rotary_dim,
        })
    }

    pub fn has_linear_layers(&self) -> bool {
        self.layer_kinds.contains(&LayerKind::Linear)
    }

    pub fn is_linear(&self, layer: usize) -> bool {
        self.layer_kinds
            .get(layer)
            .is_some_and(|kind| *kind == LayerKind::Linear)
    }

    pub fn q_dim(&self) -> usize {
        self.n_head * self.head_dim
    }

    pub fn kv_dim(&self) -> usize {
        self.n_head_kv * self.head_dim
    }

    /// Width of the mixed Q/K/V rows a GDN layer projects and convolves.
    pub fn linear_qkv_dim(&self) -> usize {
        self.linear_k_heads * self.linear_k_head_dim * 2
            + self.linear_v_heads * self.linear_v_head_dim
    }

    /// Width of the un-normalized gated output (`z`) of a GDN layer.
    pub fn linear_value_dim(&self) -> usize {
        self.linear_v_heads * self.linear_v_head_dim
    }

    /// Floats in one GDN recurrent state: `[v_heads][k_dim][v_dim]`.
    pub fn linear_state_len(&self) -> usize {
        self.linear_v_heads * self.linear_k_head_dim * self.linear_v_head_dim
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
    /// Per-stage slice of `forward_ms` (0 for uncached free functions).
    pub embedding_ms: f64,
    pub linear_ms: f64,
    pub full_attention_ms: f64,
    pub ffn_ms: f64,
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
async fn run_backbone(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<(DllmConfig, Vec<f32>), ModelError> {
    let config = DllmConfig::from_gguf(gguf)?;
    let hidden =
        run_backbone_with_config(gguf, file, &config, tokens, positions, block, lora).await?;
    Ok((config, hidden))
}

/// The same preamble, with an already parsed config (for reusable handles).
async fn run_backbone_with_config(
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
    forward_hidden(gguf, file, config, &tokens[..block.1], block, lora).await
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
    #[cfg(target_arch = "wasm32")]
    pub async fn hidden_at(
        &self,
        tokens: &[u32],
        block_start: usize,
        block_end: usize,
        position: usize,
    ) -> Result<Vec<f32>, ModelError> {
        self.hidden_at_impl(tokens, block_start, block_end, position)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn hidden_at(
        &self,
        tokens: &[u32],
        block_start: usize,
        block_end: usize,
        position: usize,
    ) -> Result<Vec<f32>, ModelError> {
        block_on(self.hidden_at_impl(tokens, block_start, block_end, position))
    }

    async fn hidden_at_impl(
        &self,
        tokens: &[u32],
        block_start: usize,
        block_end: usize,
        position: usize,
    ) -> Result<Vec<f32>, ModelError> {
        self.hidden_at_with_lora_impl(tokens, block_start, block_end, position, None)
            .await
    }

    /// Like [`DllmModel::hidden_at`], with an optional LoRA adapter.
    #[cfg(target_arch = "wasm32")]
    pub async fn hidden_at_with_lora(
        &self,
        tokens: &[u32],
        block_start: usize,
        block_end: usize,
        position: usize,
        lora: Option<&LoraModel>,
    ) -> Result<Vec<f32>, ModelError> {
        self.hidden_at_with_lora_impl(tokens, block_start, block_end, position, lora)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn hidden_at_with_lora(
        &self,
        tokens: &[u32],
        block_start: usize,
        block_end: usize,
        position: usize,
        lora: Option<&LoraModel>,
    ) -> Result<Vec<f32>, ModelError> {
        block_on(self.hidden_at_with_lora_impl(tokens, block_start, block_end, position, lora))
    }

    async fn hidden_at_with_lora_impl(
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
        )
        .await?;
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
/// post-RoPE rows of every full-attention layer for the same positions, and
/// `linear` holds each GDN layer's conv history and recurrent state at the
/// same boundary. Only positions that were computed causally (strictly before
/// their step's block start) are kept.
#[derive(Debug, Clone)]
pub struct PrefixCache {
    tokens: Vec<u32>,
    hidden: Vec<f32>,
    k: Vec<Vec<f32>>,
    v: Vec<Vec<f32>>,
    /// Per-layer GDN state. Only linear layers are populated; the vectors are
    /// valid exactly at `tokens.len()` (the committed prefix boundary).
    linear: Vec<GdnState>,
    /// Address of the adapter used for the committed rows. `None` means a
    /// base-model step. An adapter switch must invalidate the whole cache.
    lora: Option<usize>,
}

/// Committed causal state of one GatedDeltaNet layer.
#[derive(Debug, Clone, Default)]
struct GdnState {
    /// The last `conv_kernel - 1` pre-conv mixed-QKV rows, oldest first, each
    /// `linear_qkv_dim` wide. Earlier rows are zero (the conv's `src < 0` case).
    conv: Vec<f32>,
    /// Recurrent state, `[v_heads][k_head_dim][v_head_dim]`.
    state: Vec<f32>,
}

impl PrefixCache {
    fn new(config: &DllmConfig, lora: Option<usize>) -> Self {
        Self {
            tokens: Vec::new(),
            hidden: Vec::new(),
            k: vec![Vec::new(); config.n_layer],
            v: vec![Vec::new(); config.n_layer],
            linear: vec![GdnState::default(); config.n_layer],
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
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_step(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
    ) -> Result<DenoiseStepOutput, ModelError> {
        self.denoise_step_impl(tokens, positions, block).await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn denoise_step(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
    ) -> Result<DenoiseStepOutput, ModelError> {
        block_on(self.denoise_step_impl(tokens, positions, block))
    }

    async fn denoise_step_impl(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
    ) -> Result<DenoiseStepOutput, ModelError> {
        let lora = self.bound_lora;
        self.denoise_step_with_lora_impl(tokens, positions, block, lora)
            .await
    }

    /// Like [`denoise_step_with_lora`], but reuses the committed prefix.
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_step_with_lora(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        lora: Option<&LoraModel>,
    ) -> Result<DenoiseStepOutput, ModelError> {
        self.denoise_step_with_lora_impl(tokens, positions, block, lora)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn denoise_step_with_lora(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        lora: Option<&LoraModel>,
    ) -> Result<DenoiseStepOutput, ModelError> {
        block_on(self.denoise_step_with_lora_impl(tokens, positions, block, lora))
    }

    async fn denoise_step_with_lora_impl(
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
        )
        .await?;
        let score_positions: Vec<usize> = if self.config.has_linear_layers() {
            positions.iter().map(|p| p.saturating_sub(1)).collect()
        } else {
            positions.to_vec()
        };
        let logits = projected_logits(
            self.gguf,
            self.file,
            &self.config,
            &rows.hidden,
            &score_positions,
        )?;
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
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_topk(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        self.denoise_topk_impl(tokens, positions, block, top_k)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn denoise_topk(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        block_on(self.denoise_topk_impl(tokens, positions, block, top_k))
    }

    async fn denoise_topk_impl(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        let lora = self.bound_lora;
        self.denoise_topk_with_lora_impl(tokens, positions, block, top_k, lora)
            .await
    }

    /// Like [`denoise_topk_with_lora`], but reuses the committed prefix.
    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_topk_with_lora(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
        lora: Option<&LoraModel>,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        self.denoise_topk_with_lora_impl(tokens, positions, block, top_k, lora)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn denoise_topk_with_lora(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
        lora: Option<&LoraModel>,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        block_on(self.denoise_topk_with_lora_impl(tokens, positions, block, top_k, lora))
    }

    async fn denoise_topk_with_lora_impl(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
        lora: Option<&LoraModel>,
    ) -> Result<DenoiseTopKOutput, ModelError> {
        self.denoise_topk_with_lora_timed_impl(tokens, positions, block, top_k, lora)
            .await
            .map(|(output, _)| output)
    }

    /// [`DllmSession::denoise_topk_with_lora`] with per-stage timings.
    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_topk_with_lora_timed(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
        lora: Option<&LoraModel>,
    ) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
        self.denoise_topk_with_lora_timed_impl(tokens, positions, block, top_k, lora)
            .await
    }

    #[cfg(not(target_arch = "wasm32"))]
    pub fn denoise_topk_with_lora_timed(
        &mut self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
        lora: Option<&LoraModel>,
    ) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
        block_on(self.denoise_topk_with_lora_timed_impl(tokens, positions, block, top_k, lora))
    }

    async fn denoise_topk_with_lora_timed_impl(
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
        )
        .await?;
        let forward_ms = now_ms() - forward_started;
        let score_positions: Vec<usize> = if self.config.has_linear_layers() {
            positions.iter().map(|p| p.saturating_sub(1)).collect()
        } else {
            positions.to_vec()
        };
        let (mut output, logits_ms, topk_ms) = topk_from_hidden(
            self.gguf,
            self.file,
            &self.config,
            &rows.hidden,
            &score_positions,
            top_k,
        )
        .await?;
        output.positions = positions.to_vec();
        self.commit(tokens, block, lora, prefix, &rows);
        Ok((
            output,
            DenoiseTimings {
                forward_ms,
                logits_ms,
                topk_ms,
                embedding_ms: rows.profile.embedding_ms,
                linear_ms: rows.profile.linear_ms,
                full_attention_ms: rows.profile.full_attention_ms,
                ffn_ms: rows.profile.ffn_ms,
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
        let available = self.cache.prefix_len();
        let mut prefix = available.min(tokens.len());
        if let Some(changed) = (0..prefix).find(|&index| tokens[index] != self.cache.tokens[index])
        {
            prefix = changed;
        }
        prefix = prefix.min(block.0);
        // A GDN layer only stores its recurrent state at the exact committed
        // boundary. Any truncation inside the committed prefix (a changed token
        // or a backwards block) cannot resume from it, so recompute from zero.
        if self.config.has_linear_layers() && prefix != available {
            return 0;
        }
        prefix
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
            if self.config.is_linear(layer) {
                if let Some(state) = &rows.linear[layer] {
                    cache.linear[layer] = state.clone();
                }
                continue;
            }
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
#[cfg(target_arch = "wasm32")]
pub async fn hidden_at(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
) -> Result<Vec<f32>, ModelError> {
    hidden_at_impl(gguf, file, tokens, block_start, block_end, position).await
}

#[cfg(not(target_arch = "wasm32"))]
pub fn hidden_at(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
) -> Result<Vec<f32>, ModelError> {
    block_on(hidden_at_impl(
        gguf,
        file,
        tokens,
        block_start,
        block_end,
        position,
    ))
}

async fn hidden_at_impl(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
) -> Result<Vec<f32>, ModelError> {
    hidden_at_with_lora_impl(gguf, file, tokens, block_start, block_end, position, None).await
}

/// Like [`hidden_at`], with an optional LoRA adapter applied to projections.
#[cfg(target_arch = "wasm32")]
pub async fn hidden_at_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
    lora: Option<&LoraModel>,
) -> Result<Vec<f32>, ModelError> {
    hidden_at_with_lora_impl(gguf, file, tokens, block_start, block_end, position, lora).await
}

#[cfg(not(target_arch = "wasm32"))]
pub fn hidden_at_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
    lora: Option<&LoraModel>,
) -> Result<Vec<f32>, ModelError> {
    block_on(hidden_at_with_lora_impl(
        gguf,
        file,
        tokens,
        block_start,
        block_end,
        position,
        lora,
    ))
}

async fn hidden_at_with_lora_impl(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    block_start: usize,
    block_end: usize,
    position: usize,
    lora: Option<&LoraModel>,
) -> Result<Vec<f32>, ModelError> {
    DllmModel::new(gguf, file)?
        .hidden_at_with_lora_impl(tokens, block_start, block_end, position, lora)
        .await
}

/// One denoising step over `tokens`, returning full logits for `positions`.
#[cfg(target_arch = "wasm32")]
pub async fn denoise_step(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
) -> Result<DenoiseStepOutput, ModelError> {
    denoise_step_impl(gguf, file, tokens, positions, block).await
}

#[cfg(not(target_arch = "wasm32"))]
pub fn denoise_step(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
) -> Result<DenoiseStepOutput, ModelError> {
    block_on(denoise_step_impl(gguf, file, tokens, positions, block))
}

async fn denoise_step_impl(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
) -> Result<DenoiseStepOutput, ModelError> {
    denoise_step_with_lora_impl(gguf, file, tokens, positions, block, None).await
}

/// Like [`denoise_step`], with an optional LoRA adapter applied to projections.
#[cfg(target_arch = "wasm32")]
pub async fn denoise_step_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<DenoiseStepOutput, ModelError> {
    denoise_step_with_lora_impl(gguf, file, tokens, positions, block, lora).await
}

#[cfg(not(target_arch = "wasm32"))]
pub fn denoise_step_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<DenoiseStepOutput, ModelError> {
    block_on(denoise_step_with_lora_impl(
        gguf, file, tokens, positions, block, lora,
    ))
}

async fn denoise_step_with_lora_impl(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    lora: Option<&LoraModel>,
) -> Result<DenoiseStepOutput, ModelError> {
    let (config, hidden) = run_backbone(gguf, file, tokens, positions, block, lora).await?;
    let score_positions: Vec<usize> = if config.has_linear_layers() {
        positions.iter().map(|p| p.saturating_sub(1)).collect()
    } else {
        positions.to_vec()
    };
    let logits = projected_logits(gguf, file, &config, &hidden, &score_positions)?;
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
#[cfg(target_arch = "wasm32")]
pub async fn denoise_topk(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
) -> Result<DenoiseTopKOutput, ModelError> {
    denoise_topk_impl(gguf, file, tokens, positions, block, top_k).await
}

#[cfg(not(target_arch = "wasm32"))]
pub fn denoise_topk(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
) -> Result<DenoiseTopKOutput, ModelError> {
    block_on(denoise_topk_impl(
        gguf, file, tokens, positions, block, top_k,
    ))
}

async fn denoise_topk_impl(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
) -> Result<DenoiseTopKOutput, ModelError> {
    denoise_topk_with_lora_impl(gguf, file, tokens, positions, block, top_k, None).await
}

/// Like [`denoise_topk`], with an optional LoRA adapter applied to projections.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "wasm32")]
pub async fn denoise_topk_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
) -> Result<DenoiseTopKOutput, ModelError> {
    denoise_topk_with_lora_impl(gguf, file, tokens, positions, block, top_k, lora).await
}

#[cfg(not(target_arch = "wasm32"))]
pub fn denoise_topk_with_lora(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
) -> Result<DenoiseTopKOutput, ModelError> {
    block_on(denoise_topk_with_lora_impl(
        gguf, file, tokens, positions, block, top_k, lora,
    ))
}

async fn denoise_topk_with_lora_impl(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
) -> Result<DenoiseTopKOutput, ModelError> {
    denoise_topk_with_lora_timed_impl(gguf, file, tokens, positions, block, top_k, lora)
        .await
        .map(|(output, _)| output)
}

/// [`denoise_topk_with_lora`] plus per-stage timings for latency diagnostics.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "wasm32")]
pub async fn denoise_topk_with_lora_timed(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
    denoise_topk_with_lora_timed_impl(gguf, file, tokens, positions, block, top_k, lora).await
}

#[cfg(not(target_arch = "wasm32"))]
pub fn denoise_topk_with_lora_timed(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
    block_on(denoise_topk_with_lora_timed_impl(
        gguf, file, tokens, positions, block, top_k, lora,
    ))
}

async fn denoise_topk_with_lora_timed_impl(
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
    let (config, hidden) = run_backbone(gguf, file, tokens, positions, block, lora).await?;
    let score_positions: Vec<usize> = if config.has_linear_layers() {
        positions.iter().map(|p| p.saturating_sub(1)).collect()
    } else {
        positions.to_vec()
    };
    let forward_ms = now_ms() - forward_started;
    let (mut output, logits_ms, topk_ms) =
        topk_from_hidden(gguf, file, &config, &hidden, &score_positions, top_k).await?;
    output.positions = positions.to_vec();
    Ok((
        output,
        DenoiseTimings {
            forward_ms,
            logits_ms,
            topk_ms,
            embedding_ms: 0.0,
            linear_ms: 0.0,
            full_attention_ms: 0.0,
            ffn_ms: 0.0,
        },
    ))
}

/// Run one top-k step against a host-owned prefix cache. The cache is `None`
/// on a fresh session and is filled after a successful step, so consecutive
/// rounds on one canvas reuse the committed causal prefix.
#[allow(clippy::too_many_arguments)]
#[cfg(target_arch = "wasm32")]
pub async fn denoise_topk_with_session_cache_timed(
    gguf: &Gguf,
    file: &[u8],
    tokens: &[u32],
    positions: &[usize],
    block: (usize, usize),
    top_k: usize,
    lora: Option<&LoraModel>,
    cache: &mut Option<PrefixCache>,
) -> Result<(DenoiseTopKOutput, DenoiseTimings), ModelError> {
    denoise_topk_with_session_cache_timed_impl(
        gguf, file, tokens, positions, block, top_k, lora, cache,
    )
    .await
}

#[cfg(not(target_arch = "wasm32"))]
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
    block_on(denoise_topk_with_session_cache_timed_impl(
        gguf, file, tokens, positions, block, top_k, lora, cache,
    ))
}

#[allow(clippy::too_many_arguments)]
async fn denoise_topk_with_session_cache_timed_impl(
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
    let result = session
        .denoise_topk_with_lora_timed_impl(tokens, positions, block, top_k, lora)
        .await;
    *cache = Some(session.into_cache());
    result
}

/// Small `k` takes the streaming path; larger requests keep the original
/// full-logits path so their arithmetic is untouched.
const STREAM_TOPK_MAX_K: usize = 8;
/// Vocabulary rows projected per streaming chunk. 512 rows × 32 positions is
/// 64 KiB of logits, independent of a 150k-entry vocabulary.
const STREAM_TOPK_CHUNK_ROWS: usize = 4096;

/// Shared entry point for the free and cached top-k paths.
async fn topk_from_hidden(
    gguf: &Gguf,
    file: &[u8],
    config: &DllmConfig,
    hidden: &[f32],
    positions: &[usize],
    top_k: usize,
) -> Result<(DenoiseTopKOutput, f64, f64), ModelError> {
    if top_k <= STREAM_TOPK_MAX_K {
        projected_topk_streaming(gguf, file, config, hidden, positions, top_k).await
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

/// `TensorView::matmul_range`, but routed through the GPU backend first.
///
/// The vocabulary projection is the largest remaining CPU cost in a step
/// (~0.25 GMAC per position at vocab 248320); this sends each chunk through
/// `gpu::matmul`, which falls back to the CPU kernel per call.
async fn matmul_range_gpu(
    output: TensorView<'_>,
    inputs: &[f32],
    n_tokens: usize,
    row_start: usize,
    row_end: usize,
) -> Result<Vec<f32>, ModelError> {
    let rows = output.rows();
    let len = output
        .info
        .byte_len()
        .ok_or_else(|| ModelError::Shape("output byte_len".into()))?;
    let stride = len / rows;
    if stride == 0 || stride * rows != len {
        return Err(ModelError::Shape("output stride".into()));
    }
    let mut info = output.info.clone();
    info.dims[1] = (row_end - row_start) as u64;
    // distinct GPU cache key per row chunk; the sliced bytes differ
    info.name = format!("{}#{}-{}", info.name, row_start, row_end);
    let view = TensorView {
        info: &info,
        bytes: &output.bytes[row_start * stride..row_end * stride],
    };
    matmul(view, inputs, n_tokens).await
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
async fn projected_topk_streaming(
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
    // T3: GPU-resident logits + GPU top-k; CPU streaming kept as a fallback.
    if let Some(done) =
        projected_topk_streaming_gpu(config, output, &normed, positions, k, vocab_size).await
    {
        return Ok(done);
    }
    let mut stats: Vec<StreamStats> = (0..positions.len()).map(|_| StreamStats::new(k)).collect();
    let mut logits_ms = 0.0;
    let mut topk_ms = 0.0;

    for start in (0..vocab_size).step_by(STREAM_TOPK_CHUNK_ROWS) {
        let end = (start + STREAM_TOPK_CHUNK_ROWS).min(vocab_size);
        let chunk_rows = end - start;
        let started = now_ms();
        let chunk = matmul_range_gpu(output, &normed, positions.len(), start, end).await?;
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

/// GPU-resident vocabulary projection + `logits_topk.wgsl`, `None` on any doubt
/// so the caller keeps the verified CPU streaming path.
async fn projected_topk_streaming_gpu(
    config: &DllmConfig,
    output: TensorView<'_>,
    normed: &[f32],
    positions: &[usize],
    k: usize,
    vocab_size: usize,
) -> Option<(DenoiseTopKOutput, f64, f64)> {
    #[cfg(target_arch = "wasm32")]
    {
        if k == 0 || k > 8 || !crate::gpu::is_available() {
            return None;
        }
        let width = config.n_embd;
        let tokens = positions.len();
        if normed.len() != tokens * width {
            return None;
        }
        // The backend binds one [tokens][vocab] storage buffer. Stay below
        // the 512 MiB limit it requests, or a large window silently falls
        // back after a validation error.
        if tokens
            .checked_mul(vocab_size)
            .and_then(|n| n.checked_mul(4))
            .map_or(true, |bytes| bytes > 512 * 1024 * 1024)
        {
            return None;
        }
        let started = now_ms();
        let logits_handle = crate::gpu::handle_new(tokens * vocab_size * 4)?;
        let src_handle = crate::gpu::handle_new(tokens * width * 4)?;
        let ok =
            crate::gpu::upload_handle(normed.as_ptr() as usize, tokens * width * 4, src_handle);
        if !ok || !crate::gpu::matmul_into(output, src_handle, tokens, logits_handle, vocab_size, 0)
        {
            crate::gpu::handle_release(logits_handle);
            crate::gpu::handle_release(src_handle);
            return None;
        }
        let logits_ms = now_ms() - started;
        let started = now_ms();
        let mut ids = vec![0u32; tokens * 8];
        let mut scores = vec![0.0f32; tokens * 8];
        let mut stats = vec![0.0f32; tokens * 2];
        let ok = crate::gpu::topk(
            logits_handle,
            vocab_size,
            tokens,
            k,
            &mut ids,
            &mut scores,
            &mut stats,
        )
        .await;
        crate::gpu::handle_release(logits_handle);
        crate::gpu::handle_release(src_handle);
        if !ok {
            return None;
        }
        let topk_ms = now_ms() - started;
        let mut token_ids = Vec::with_capacity(tokens * k);
        let mut probabilities = Vec::with_capacity(tokens * k);
        let mut confidence = Vec::with_capacity(tokens);
        for t in 0..tokens {
            let max = stats[t * 2];
            let sum = stats[t * 2 + 1];
            confidence.push(if sum > 0.0 { 1.0 / sum } else { 0.0 });
            for j in 0..k {
                let score = scores[t * 8 + j];
                token_ids.push(ids[t * 8 + j]);
                probabilities.push(if sum > 0.0 {
                    (score - max).exp() / sum
                } else {
                    0.0
                });
            }
        }
        return Some((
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
        ));
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (config, output, normed, positions, k, vocab_size);
        None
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
    gate: Option<Vec<f32>>,
}

/// Stage breakdown of one forward, in milliseconds.
#[derive(Debug, Clone, Copy, Default)]
struct ForwardProfile {
    embedding_ms: f64,
    linear_ms: f64,
    full_attention_ms: f64,
    ffn_ms: f64,
}

/// Output of a cached forward: the full hidden state plus the fresh K/V rows
/// that a successful step may commit as new prefix.
struct ForwardRows {
    hidden: Vec<f32>,
    fresh_k: Vec<Vec<f32>>,
    fresh_v: Vec<Vec<f32>>,
    /// GDN state at `block.0` per layer; `None` for full-attention layers.
    linear: Vec<Option<GdnState>>,
    profile: ForwardProfile,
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
    q_gate: Option<TensorView<'a>>,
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
    let q_gate = if gguf.tensor(&format!("{name}.attn_gate.weight")).is_some() {
        Some(tensor(gguf, file, &format!("{name}.attn_gate.weight"))?)
    } else {
        None
    };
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
        || q_gate
            .as_ref()
            .is_some_and(|gate| gate.rows() != q_dim || gate.cols() != width)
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
        q_gate,
        q_norm,
        k_norm,
        ffn_norm,
        ffn_gate,
        ffn_up,
        ffn_down,
    })
}

/// Shape-checked tensors for one Qwen3.5 linear-attention layer.
struct LinearLayerTensors<'a> {
    name: String,
    attn_norm: Vec<f32>,
    ffn_norm: Vec<f32>,
    ffn_gate: TensorView<'a>,
    ffn_up: TensorView<'a>,
    ffn_down: TensorView<'a>,
    /// Row-major `[qkv_channels][conv_kernel]`.
    conv: Vec<f32>,
    w_qkv: TensorView<'a>,
    w_z: TensorView<'a>,
    w_a: TensorView<'a>,
    w_b: TensorView<'a>,
    a_log: Vec<f32>,
    dt_bias: Vec<f32>,
    out_norm: Vec<f32>,
    w_out: TensorView<'a>,
}

fn load_linear_layer_tensors<'a>(
    gguf: &'a Gguf,
    file: &'a [u8],
    config: &DllmConfig,
    layer: usize,
) -> Result<LinearLayerTensors<'a>, ModelError> {
    let name = format!("blk.{layer}");
    let la = format!("{name}.linear_attn");
    let width = config.n_embd;
    let conv_dim = config.linear_k_heads * config.linear_k_head_dim * 2
        + config.linear_v_heads * config.linear_v_head_dim;
    let value_dim = config.linear_v_heads * config.linear_v_head_dim;
    let conv = tensor(gguf, file, &format!("{la}.conv1d.weight"))?.vec()?;
    let w_qkv = tensor(gguf, file, &format!("{la}.in_proj_qkv.weight"))?;
    let w_z = tensor(gguf, file, &format!("{la}.in_proj_z.weight"))?;
    let w_a = tensor(gguf, file, &format!("{la}.in_proj_a.weight"))?;
    let w_b = tensor(gguf, file, &format!("{la}.in_proj_b.weight"))?;
    let a_log = tensor(gguf, file, &format!("{la}.A_log"))?.vec()?;
    let dt_bias = tensor(gguf, file, &format!("{la}.dt_bias"))?.vec()?;
    let out_norm = tensor(gguf, file, &format!("{la}.norm.weight"))?.vec()?;
    let w_out = tensor(gguf, file, &format!("{la}.out_proj.weight"))?;
    let attn_norm = tensor(gguf, file, &format!("{name}.attn_norm.weight"))?.vec()?;
    let ffn_norm = tensor(gguf, file, &format!("{name}.ffn_norm.weight"))?.vec()?;
    let ffn_gate = tensor(gguf, file, &format!("{name}.ffn_gate.weight"))?;
    let ffn_up = tensor(gguf, file, &format!("{name}.ffn_up.weight"))?;
    let ffn_down = tensor(gguf, file, &format!("{name}.ffn_down.weight"))?;

    if attn_norm.len() != width
        || ffn_norm.len() != width
        || conv.len() != conv_dim * config.linear_conv_kernel
        || w_qkv.rows() != conv_dim
        || w_qkv.cols() != width
        || w_z.rows() != value_dim
        || w_z.cols() != width
        || w_a.rows() != config.linear_v_heads
        || w_a.cols() != width
        || w_b.rows() != config.linear_v_heads
        || w_b.cols() != width
        || a_log.len() != config.linear_v_heads
        || dt_bias.len() != config.linear_v_heads
        || out_norm.len() != config.linear_v_head_dim
        || w_out.rows() != width
        || w_out.cols() != value_dim
        || ffn_gate.rows() != config.n_ff
        || ffn_gate.cols() != width
        || ffn_up.rows() != config.n_ff
        || ffn_up.cols() != width
        || ffn_down.rows() != width
        || ffn_down.cols() != config.n_ff
    {
        return Err(ModelError::Shape(format!("{name} linear attention shape")));
    }

    Ok(LinearLayerTensors {
        name,
        attn_norm,
        ffn_norm,
        ffn_gate,
        ffn_up,
        ffn_down,
        conv,
        w_qkv,
        w_z,
        w_a,
        w_b,
        a_log,
        dt_bias,
        out_norm,
        w_out,
    })
}

fn l2norm_into(x: &[f32], out: &mut [f32]) {
    let norm = x.iter().map(|v| v * v).sum::<f32>().sqrt().max(1e-6);
    for (out, value) in out.iter_mut().zip(x) {
        *out = value / norm;
    }
}

fn softplus(x: f32) -> f32 {
    if x > 20.0 { x } else { (1.0 + x.exp()).ln() }
}

/// Causal GatedDeltaNet layer (Qwen3.5 zero-shot prototype: rev_gate = 0).
///
/// S is `[v_head][k_dim][v_dim]`. Per token:
///   S *= exp(g)
///   v_new = v - S^T k
///   S += beta * k outer v_new
///   o = S^T q
/// The full-attention layers provide the bidirectional part under the block mask.
async fn gdn_forward(
    config: &DllmConfig,
    layer: &LinearLayerTensors<'_>,
    normed: &[f32],
    hidden: &mut [f32],
    n: usize,
) -> Result<(), ModelError> {
    gdn_forward_cached(config, layer, normed, hidden, n, 0, None, None)
        .await
        .map(|_| ())
}

/// One GDN layer over `batch` rows beginning at absolute position `first`.
///
/// `init` is the cached state at `first` (or zero state at position 0).
/// `capture_at` snapshots the conv history and recurrent state *before* that
/// absolute row so the caller can commit the new causal prefix after all
/// fallible work succeeds. Rows after `capture_at` are still evaluated (the
/// active block needs them) but never influence the returned snapshot.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(not(target_arch = "wasm32"), allow(unused_variables))]
async fn gdn_forward_cached(
    config: &DllmConfig,
    layer: &LinearLayerTensors<'_>,
    normed: &[f32],
    hidden: &mut [f32],
    batch: usize,
    first: usize,
    capture_at: Option<usize>,
    init: Option<&GdnState>,
) -> Result<Option<GdnState>, ModelError> {
    let kdim = config.linear_k_head_dim;
    let vdim = config.linear_v_head_dim;
    let k_heads = config.linear_k_heads;
    let v_heads = config.linear_v_heads;
    let q_len = k_heads * kdim;
    let v_len = v_heads * vdim;
    let qkv_dim = config.linear_qkv_dim();
    let kernel = config.linear_conv_kernel;
    let hist_len = kernel - 1;

    if hidden.len() != batch * config.n_embd {
        return Err(ModelError::Shape(format!("{} hidden length", layer.name)));
    }
    let mut grouped = matmul_group(
        &[layer.w_qkv, layer.w_z, layer.w_a, layer.w_b],
        normed,
        batch,
    )
    .await?
    .into_iter();
    let qkv = grouped.next().expect("qkv");
    let z = grouped.next().expect("z");
    let a_raw = grouped.next().expect("a");
    let beta_raw = grouped.next().expect("b");
    if qkv.len() != batch * qkv_dim {
        return Err(ModelError::Shape(format!("{} qkv length", layer.name)));
    }
    if beta_raw.len() != batch * v_heads
        || a_raw.len() != batch * v_heads
        || z.len() != batch * v_len
    {
        return Err(ModelError::Shape(format!("{} gate length", layer.name)));
    }

    let mut history = vec![0.0f32; hist_len * qkv_dim];
    let mut state = vec![0.0f32; config.linear_state_len()];
    let mut captured: Option<GdnState> = None;
    if let Some(init) = init {
        if init.conv.len() != history.len() || init.state.len() != state.len() {
            return Err(ModelError::Shape(format!(
                "{} linear cache shape",
                layer.name
            )));
        }
        history.copy_from_slice(&init.conv);
        state.copy_from_slice(&init.state);
    }
    // Snapshot the state at `first` for the prefix cache: the GPU path returns
    // only the state after the whole window.
    let initial_history = history.clone();
    let initial_state = state.clone();

    // Causal depthwise conv over q/k/v, then SiLU. `history` holds the
    // `kernel - 1` rows before `first`; row `t + 1` is appended after use.
    let mut conved = vec![0.0f32; batch * qkv_dim];
    let mut captured_conv: Option<Vec<f32>> = None;
    for t in 0..batch {
        let absolute = first + t;
        if capture_at == Some(absolute) {
            captured_conv = Some(history.clone());
        }
        for channel in 0..qkv_dim {
            let mut sum = 0.0f32;
            for j in 0..kernel {
                let src = absolute as isize + j as isize + 1 - kernel as isize;
                if src < 0 {
                    continue;
                }
                let src = src as usize;
                let value = if src < first {
                    history[(src + hist_len - absolute) * qkv_dim + channel]
                } else {
                    qkv[(src - first) * qkv_dim + channel]
                };
                sum += layer.conv[channel * kernel + j] * value;
            }
            conved[t * qkv_dim + channel] = sum;
        }
        if hist_len > 0 {
            history.copy_within(qkv_dim.., 0);
            history[(hist_len - 1) * qkv_dim..]
                .copy_from_slice(&qkv[t * qkv_dim..(t + 1) * qkv_dim]);
        }
    }

    simd::silu_in_place(&mut conved);

    // T2: GPU recurrence. The prefix cache only needs the state at `first`,
    // which is exactly the state we start from, so no mid-window snapshot is
    // required in that case.
    #[cfg(target_arch = "wasm32")]
    {
        let try_gpu = crate::gpu::is_available()
            && k_heads == v_heads
            && kdim == 128
            && vdim == 128
            && v_heads == 16
            && (capture_at.is_none() || capture_at == Some(first));
        if try_gpu {
            let mut q_gpu = vec![0.0f32; batch * v_heads * kdim];
            let mut k_gpu = vec![0.0f32; batch * v_heads * kdim];
            let mut v_gpu = vec![0.0f32; batch * v_heads * vdim];
            let mut g_gpu = vec![0.0f32; batch * v_heads];
            for t in 0..batch {
                let row = t * qkv_dim;
                for h in 0..v_heads {
                    let qd = (t * v_heads + h) * kdim;
                    let vd = (t * v_heads + h) * vdim;
                    q_gpu[qd..qd + kdim]
                        .copy_from_slice(&conved[row + h * kdim..row + (h + 1) * kdim]);
                    k_gpu[qd..qd + kdim].copy_from_slice(
                        &conved[row + q_len + h * kdim..row + q_len + (h + 1) * kdim],
                    );
                    v_gpu[vd..vd + vdim].copy_from_slice(
                        &conved
                            [row + q_len + q_len + h * vdim..row + q_len + q_len + (h + 1) * vdim],
                    );
                    g_gpu[t * v_heads + h] = -(layer.a_log[h].exp())
                        * softplus(a_raw[t * v_heads + h] + layer.dt_bias[h]);
                }
            }
            let mut out_gpu = vec![0.0f32; batch * v_len];
            let ok = crate::gpu::gdn(
                q_gpu.as_ptr(),
                k_gpu.as_ptr(),
                v_gpu.as_ptr(),
                beta_raw.as_ptr(),
                g_gpu.as_ptr(),
                z.as_ptr(),
                layer.out_norm.as_ptr(),
                state.as_ptr(),
                batch,
                v_heads,
                out_gpu.as_mut_ptr(),
                core::ptr::null_mut(),
            )
            .await;
            if ok {
                let projected = matmul(layer.w_out, &out_gpu, batch).await?;
                if projected.len() != hidden.len() {
                    return Err(ModelError::Shape(format!("{} linear output", layer.name)));
                }
                for (value, add) in hidden.iter_mut().zip(projected) {
                    *value += add;
                }
                if capture_at == Some(first) {
                    captured = Some(GdnState {
                        conv: initial_history.clone(),
                        state: initial_state.clone(),
                    });
                }
                if capture_at.is_some() && captured.is_none() {
                    return Err(ModelError::Shape(format!(
                        "{} linear cache capture out of range",
                        layer.name
                    )));
                }
                return Ok(captured);
            }
        }
    }

    let mut out = vec![0.0f32; batch * v_len];
    let mut q_norm = vec![0.0f32; kdim];
    let mut k_norm = vec![0.0f32; kdim];
    let mut v_new = vec![0.0f32; vdim];
    let mut predicted = vec![0.0f32; vdim];
    let mut readout = vec![0.0f32; vdim];
    for t in 0..batch {
        let absolute = first + t;
        if capture_at == Some(absolute) {
            let conv = captured_conv
                .clone()
                .ok_or_else(|| ModelError::Shape(format!("{} linear cache capture", layer.name)))?;
            captured = Some(GdnState {
                conv,
                state: state.clone(),
            });
        }
        let row = &conved[t * qkv_dim..(t + 1) * qkv_dim];
        for h in 0..v_heads {
            let kh = if k_heads == v_heads {
                h
            } else {
                h * k_heads / v_heads
            };
            l2norm_into(&row[kh * kdim..(kh + 1) * kdim], &mut q_norm);
            l2norm_into(
                &row[q_len + kh * kdim..q_len + (kh + 1) * kdim],
                &mut k_norm,
            );
            let v = &row[q_len + q_len + h * vdim..q_len + q_len + (h + 1) * vdim];
            let beta = 1.0 / (1.0 + (-beta_raw[t * v_heads + h]).exp());
            let g = -(layer.a_log[h].exp()) * softplus(a_raw[t * v_heads + h] + layer.dt_bias[h]);
            let decay = g.exp();
            let base = h * kdim * vdim;
            simd::scale_in_place(&mut state[base..base + kdim * vdim], decay);
            predicted.fill(0.0);
            for index in 0..kdim {
                simd::add_scaled(
                    &mut predicted,
                    &state[base + index * vdim..base + (index + 1) * vdim],
                    k_norm[index],
                );
            }
            for value in 0..vdim {
                v_new[value] = v[value] - predicted[value];
            }
            for index in 0..kdim {
                simd::add_scaled(
                    &mut state[base + index * vdim..base + (index + 1) * vdim],
                    &v_new,
                    beta * k_norm[index],
                );
            }
            readout.fill(0.0);
            for index in 0..kdim {
                simd::add_scaled(
                    &mut readout,
                    &state[base + index * vdim..base + (index + 1) * vdim],
                    q_norm[index],
                );
            }
            let scale = 1.0 / (kdim as f32).sqrt();
            for value in 0..vdim {
                out[t * v_len + h * vdim + value] = readout[value] * scale;
            }
        }
    }

    if capture_at.is_some() && captured.is_none() {
        return Err(ModelError::Shape(format!(
            "{} linear cache capture out of range",
            layer.name
        )));
    }

    // RMSNormGated (silu) then out_proj with residual.
    let mut gate_buf = vec![0.0f32; vdim];
    for t in 0..batch {
        for h in 0..v_heads {
            let start = t * v_len + h * vdim;
            let normed_head =
                rms_norm(&out[start..start + vdim], Some(&layer.out_norm), config.eps);
            gate_buf.copy_from_slice(&z[start..start + vdim]);
            simd::silu_in_place(&mut gate_buf);
            for value in 0..vdim {
                out[start + value] = normed_head[value] * gate_buf[value];
            }
        }
    }
    let projected = matmul(layer.w_out, &out, batch).await?;
    if projected.len() != hidden.len() {
        return Err(ModelError::Shape(format!("{} linear output", layer.name)));
    }
    for (value, add) in hidden.iter_mut().zip(projected) {
        *value += add;
    }
    Ok(captured)
}

async fn apply_linear_ffn(
    config: &DllmConfig,
    layer: &LinearLayerTensors<'_>,
    hidden: &mut [f32],
    n: usize,
) -> Result<(), ModelError> {
    let width = config.n_embd;
    let ffn_in = rms_norm_batch(hidden, n, width, Some(&layer.ffn_norm), config.eps);
    // Whole SwiGLU block on the GPU: one write, one readback.
    let mut down_buf = vec![0.0f32; n * width];
    if crate::gpu::ffn(
        layer.ffn_gate,
        layer.ffn_up,
        layer.ffn_down,
        &ffn_in,
        n,
        &mut down_buf,
    )
    .await
    {
        for (value, add) in hidden.iter_mut().zip(down_buf) {
            *value += add;
        }
        return Ok(());
    }
    let mut grouped = matmul_group(&[layer.ffn_gate, layer.ffn_up], &ffn_in, n)
        .await?
        .into_iter();
    let gate = grouped.next().expect("gate");
    let up = grouped.next().expect("up");
    let mut activated = gate;
    simd::silu_mul_in_place(&mut activated, &up);
    let down = matmul(layer.ffn_down, &activated, n).await?;
    for (value, add) in hidden.iter_mut().zip(down) {
        *value += add;
    }
    Ok(())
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
async fn project_qkv(
    layer: &LayerTensors<'_>,
    config: &DllmConfig,
    normed: &[f32],
    batch: usize,
    lora: Option<&LoraModel>,
) -> Result<Qkv, ModelError> {
    let q_dim = config.q_dim();
    let kv_dim = config.kv_dim();
    // q / k / v / attn_gate are independent projections of one activation:
    // one GPU round trip for the group, per-tensor CPU fallback.
    let mut q = Vec::new();
    let mut k = Vec::new();
    let mut v = Vec::new();
    let mut gate = None;
    if lora.is_none() {
        let mut tensors = vec![layer.wq, layer.wk, layer.wv];
        if let Some(wg) = layer.q_gate {
            tensors.push(wg);
        }
        if let Some(grouped) = crate::gpu::matmul_group(&tensors, normed, batch).await {
            let mut grouped = grouped.into_iter();
            q = grouped.next().unwrap_or_default();
            k = grouped.next().unwrap_or_default();
            v = grouped.next().unwrap_or_default();
            if layer.q_gate.is_some() {
                gate = grouped.next();
            }
        }
    }
    if q.is_empty() {
        q = matmul(layer.wq, normed, batch).await?;
    }
    if k.is_empty() {
        k = matmul(layer.wk, normed, batch).await?;
    }
    if v.is_empty() {
        v = matmul(layer.wv, normed, batch).await?;
    }
    if gate.is_none() {
        gate = match &layer.q_gate {
            Some(wg) => Some(matmul(*wg, normed, batch).await?),
            None => None,
        };
    }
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
    Ok(Qkv { q, k, v, gate })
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
        rope_neox_partial_inplace(
            q_row,
            config.n_head,
            config.head_dim,
            config.rotary_dim,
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
        rope_neox_partial_inplace(
            k_row,
            config.n_head_kv,
            config.head_dim,
            config.rotary_dim,
            position,
            config.rope_freq_base,
        );
    }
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
            scores.extend((0..key_end).map(|other| {
                let key = if other < fresh_start {
                    &prefix_k[other * kv_dim + kv_head * config.head_dim
                        ..other * kv_dim + (kv_head + 1) * config.head_dim]
                } else {
                    let row = other - fresh_start;
                    &k[row * kv_dim + kv_head * config.head_dim
                        ..row * kv_dim + (kv_head + 1) * config.head_dim]
                };
                crate::simd::dot(q_head, key) * scale
            }));
            softmax_in_place(scores);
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
async fn apply_attention_output(
    layer: &LayerTensors<'_>,
    config: &DllmConfig,
    concat: &[f32],
    gate: Option<&[f32]>,
    batch: usize,
    hidden: &mut [f32],
    lora: Option<&LoraModel>,
) -> Result<(), ModelError> {
    let owned;
    let concat = if let Some(gate) = gate {
        let mut gated = concat.to_vec();
        for (value, gate) in gated.iter_mut().zip(gate) {
            *value *= 1.0 / (1.0 + (-*gate).exp());
        }
        owned = gated;
        &owned[..]
    } else {
        concat
    };
    let mut projected = matmul(layer.wo, concat, batch).await?;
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
async fn apply_ffn(
    layer: &LayerTensors<'_>,
    config: &DllmConfig,
    hidden: &mut [f32],
    batch: usize,
    activated: &mut [f32],
    lora: Option<&LoraModel>,
) -> Result<(), ModelError> {
    let width = config.n_embd;
    let ffn_in = rms_norm_batch(hidden, batch, width, Some(&layer.ffn_norm), config.eps);
    // Full-attention layers share the same GPU-resident SwiGLU block.
    if lora.is_none() {
        let mut down_buf = vec![0.0f32; batch * width];
        if crate::gpu::ffn(
            layer.ffn_gate,
            layer.ffn_up,
            layer.ffn_down,
            &ffn_in,
            batch,
            &mut down_buf,
        )
        .await
        {
            let tail = hidden.len().saturating_sub(down_buf.len());
            for (value, add) in hidden.iter_mut().zip(down_buf) {
                *value += add;
            }
            let _ = tail;
            return Ok(());
        }
    }
    let mut grouped = matmul_group(&[layer.ffn_gate, layer.ffn_up], &ffn_in, batch)
        .await?
        .into_iter();
    let mut gate = grouped.next().expect("gate");
    let mut up = grouped.next().expect("up");
    if let Some(lora) = lora {
        lora.apply(layer.index, LoraModule::FfnGate, &ffn_in, batch, &mut gate)?;
        lora.apply(layer.index, LoraModule::FfnUp, &ffn_in, batch, &mut up)?;
    }
    activated.copy_from_slice(&gate);
    simd::silu_mul_in_place(activated, &up);
    let mut down = matmul(layer.ffn_down, activated, batch).await?;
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
async fn forward_hidden(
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
    let mask_id = gguf
        .metadata("qwen3.5-dllm.mask_token_id")
        .and_then(crate::gguf::Value::as_u32)
        .map(|id| id as usize);
    let mask_embedding = if mask_id.is_some() && gguf.tensor("mask_embd.weight").is_some() {
        Some(tensor(gguf, file, "mask_embd.weight")?.vec()?)
    } else {
        None
    };
    for token in tokens {
        if Some(*token as usize) == mask_id {
            if let Some(mask) = &mask_embedding {
                hidden.extend_from_slice(mask);
                continue;
            }
        }
        hidden.extend_from_slice(&token_embd.row_vec(*token as usize)?);
    }
    let mut concat = vec![0.0f32; n * q_dim];
    let mut activated = vec![0.0f32; n * config.n_ff];
    let mut scores: Vec<f32> = Vec::new();

    for layer in 0..config.n_layer {
        if config.is_linear(layer) {
            let tensors = load_linear_layer_tensors(gguf, file, config, layer)?;
            let normed = rms_norm_batch(&hidden, n, width, Some(&tensors.attn_norm), config.eps);
            gdn_forward(config, &tensors, &normed, &mut hidden, n).await?;
            apply_linear_ffn(config, &tensors, &mut hidden, n).await?;
            continue;
        }
        let tensors = load_layer_tensors(gguf, file, config, layer)?;
        let normed = rms_norm_batch(&hidden, n, width, Some(&tensors.attn_norm), config.eps);
        let Qkv {
            mut q,
            mut k,
            v,
            gate,
        } = project_qkv(&tensors, config, &normed, n, lora).await?;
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
        apply_attention_output(
            &tensors,
            config,
            &concat,
            gate.as_deref(),
            n,
            &mut hidden,
            lora,
        )
        .await?;
        apply_ffn(&tensors, config, &mut hidden, n, &mut activated, lora).await?;
    }

    Ok(hidden)
}

/// Cached forward. Only rows `[prefix..block.1)` are projected and attended;
/// the committed prefix contributes its cached final hidden rows, its
/// per-layer post-RoPE K/V rows, and each GDN layer's conv history plus
/// recurrent state. Returns the full hidden state, the fresh K/V rows and the
/// GDN state captured at `block.0` so the caller can commit the new prefix
/// after all fallible work.
#[allow(clippy::too_many_arguments)]
async fn forward_hidden_cached(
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
    let mut profile = ForwardProfile::default();
    let embedding_started = now_ms();
    let mask_id = gguf
        .metadata("qwen3.5-dllm.mask_token_id")
        .and_then(crate::gguf::Value::as_u32)
        .map(|id| id as usize);
    let mask_embedding = if mask_id.is_some() && gguf.tensor("mask_embd.weight").is_some() {
        Some(tensor(gguf, file, "mask_embd.weight")?.vec()?)
    } else {
        None
    };
    let mut hidden = Vec::with_capacity((prefix + batch) * width);
    hidden.extend_from_slice(&cache.hidden[..prefix * width]);
    for token in &tokens[prefix..n] {
        if Some(*token as usize) == mask_id {
            if let Some(mask) = &mask_embedding {
                hidden.extend_from_slice(mask);
                continue;
            }
        }
        hidden.extend_from_slice(&token_embd.row_vec(*token as usize)?);
    }
    profile.embedding_ms = now_ms() - embedding_started;
    hidden.resize((prefix + batch) * width, 0.0);
    let mut concat = vec![0.0f32; batch * q_dim];
    let mut activated = vec![0.0f32; batch * config.n_ff];
    let mut scores: Vec<f32> = Vec::new();
    let mut fresh_k = vec![vec![0.0f32; rows * kv_dim]; config.n_layer];
    let mut fresh_v = vec![vec![0.0f32; rows * kv_dim]; config.n_layer];
    let mut linear = vec![None; config.n_layer];

    for layer in 0..config.n_layer {
        if config.is_linear(layer) {
            let stage_started = now_ms();
            let tensors = load_linear_layer_tensors(gguf, file, config, layer)?;
            let normed = rms_norm_batch(
                &hidden[prefix * width..],
                batch,
                width,
                Some(&tensors.attn_norm),
                config.eps,
            );
            // Zero state from position 0; otherwise resume exactly at the
            // committed boundary. `effective_prefix_len` guarantees `prefix`
            // is either 0 or the cache's stored boundary.
            let init = (prefix > 0).then(|| &cache.linear[layer]);
            linear[layer] = gdn_forward_cached(
                config,
                &tensors,
                &normed,
                &mut hidden[prefix * width..],
                batch,
                prefix,
                Some(block.0),
                init,
            )
            .await?;
            let ffn_started = now_ms();
            profile.linear_ms += ffn_started - stage_started;
            apply_linear_ffn(config, &tensors, &mut hidden[prefix * width..], batch).await?;
            profile.ffn_ms += now_ms() - ffn_started;
            continue;
        }
        let stage_started = now_ms();
        let tensors = load_layer_tensors(gguf, file, config, layer)?;
        let normed = rms_norm_batch(
            &hidden[prefix * width..],
            batch,
            width,
            Some(&tensors.attn_norm),
            config.eps,
        );
        let Qkv {
            mut q,
            mut k,
            v,
            gate,
        } = project_qkv(&tensors, config, &normed, batch, lora).await?;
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
            gate.as_deref(),
            batch,
            &mut hidden[prefix * width..],
            lora,
        )
        .await?;
        let ffn_started = now_ms();
        profile.full_attention_ms += ffn_started - stage_started;
        apply_ffn(
            &tensors,
            config,
            &mut hidden[prefix * width..],
            batch,
            &mut activated,
            lora,
        )
        .await?;
        profile.ffn_ms += now_ms() - ffn_started;
    }
    hidden.truncate(n * width);

    Ok(ForwardRows {
        hidden,
        fresh_k,
        fresh_v,
        linear,
        profile,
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
    use super::{
        DllmSession, PrefixCache, denoise_step, denoise_topk,
        denoise_topk_with_session_cache_timed, softmax_stats, top_k_indices,
    };
    use crate::gguf::Gguf;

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

    fn vector(name: &str, len: usize, seed: u64) -> TensorSpec {
        TensorSpec {
            name: name.to_string(),
            dims: vec![len as u64],
            values: pseudo_weights(len, seed),
        }
    }

    fn write_gguf(specs: Vec<TensorSpec>, metadata: Vec<u8>, metadata_count: u64) -> Vec<u8> {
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

        for (spec, offset) in specs.iter().zip(&offsets) {
            put_string(&mut out, &spec.name);
            out.extend_from_slice(&(spec.dims.len() as u32).to_le_bytes());
            for dim in &spec.dims {
                out.extend_from_slice(&dim.to_le_bytes());
            }
            out.extend_from_slice(&F32_TYPE.to_le_bytes());
            out.extend_from_slice(&(*offset as u64).to_le_bytes());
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

    /// Three layers alternating `linear, full, linear` so every statistical
    /// path of the hybrid backbone is exercised by the differential test.
    fn build_hybrid_model() -> Vec<u8> {
        const WIDTH: usize = 8;
        const FF: usize = 16;
        const HEAD_DIM: usize = 4;
        const Q_DIM: usize = 8;
        const KV_DIM: usize = 4;
        const VOCAB: usize = 5;
        const KERNEL: usize = 3;
        const K_HEAD_DIM: usize = 2;
        const V_HEAD_DIM: usize = 2;
        const K_HEADS: usize = 2;
        const V_HEADS: usize = 2;
        const QKV_DIM: usize = K_HEADS * K_HEAD_DIM * 2 + V_HEADS * V_HEAD_DIM;
        const VALUE_DIM: usize = V_HEADS * V_HEAD_DIM;

        let mut metadata = Vec::new();
        put_kv_u32(&mut metadata, "general.alignment", ALIGNMENT as u32);
        put_kv_string(&mut metadata, "general.architecture", "qwen3.5-dllm");
        put_kv_u32(&mut metadata, "qwen3.5-dllm.block_count", 3);
        put_kv_u32(&mut metadata, "qwen3.5-dllm.embedding_length", WIDTH as u32);
        put_kv_u32(&mut metadata, "qwen3.5-dllm.feed_forward_length", FF as u32);
        put_kv_u32(&mut metadata, "qwen3.5-dllm.attention.head_count", 2);
        put_kv_u32(&mut metadata, "qwen3.5-dllm.attention.head_count_kv", 1);
        put_kv_u32(
            &mut metadata,
            "qwen3.5-dllm.attention.key_length",
            HEAD_DIM as u32,
        );
        put_kv_f32(
            &mut metadata,
            "qwen3.5-dllm.attention.layer_norm_rms_epsilon",
            1e-6,
        );
        put_kv_f32(&mut metadata, "qwen3.5-dllm.rope.freq_base", 10_000.0);
        put_kv_u32(
            &mut metadata,
            "qwen3.5-dllm.rope.partial_rotary_factor",
            1000,
        );
        put_kv_u32(
            &mut metadata,
            "qwen3.5-dllm.linear.conv_kernel_dim",
            KERNEL as u32,
        );
        put_kv_u32(
            &mut metadata,
            "qwen3.5-dllm.linear.key_head_dim",
            K_HEAD_DIM as u32,
        );
        put_kv_u32(
            &mut metadata,
            "qwen3.5-dllm.linear.value_head_dim",
            V_HEAD_DIM as u32,
        );
        put_kv_u32(
            &mut metadata,
            "qwen3.5-dllm.linear.num_key_heads",
            K_HEADS as u32,
        );
        put_kv_u32(
            &mut metadata,
            "qwen3.5-dllm.linear.num_value_heads",
            V_HEADS as u32,
        );
        put_kv_string(&mut metadata, "qwen3.5-dllm.blk.0.layer_type", "linear");
        put_kv_string(&mut metadata, "qwen3.5-dllm.blk.1.layer_type", "full");
        put_kv_string(&mut metadata, "qwen3.5-dllm.blk.2.layer_type", "linear");
        let metadata_count = 19u64;

        let mut specs = vec![
            matrix("token_embd.weight", WIDTH, VOCAB, 1),
            vector("output_norm.weight", WIDTH, 2),
            matrix("output.weight", WIDTH, VOCAB, 900),
        ];
        for layer in 0..3usize {
            let p = format!("blk.{layer}");
            let seed = 100 * (layer as u64 + 1);
            if layer == 1 {
                specs.push(vector(&format!("{p}.attn_norm.weight"), WIDTH, seed));
                specs.push(matrix(
                    &format!("{p}.attn_q.weight"),
                    WIDTH,
                    Q_DIM,
                    seed + 1,
                ));
                specs.push(matrix(
                    &format!("{p}.attn_k.weight"),
                    WIDTH,
                    KV_DIM,
                    seed + 2,
                ));
                specs.push(matrix(
                    &format!("{p}.attn_v.weight"),
                    WIDTH,
                    KV_DIM,
                    seed + 3,
                ));
                specs.push(matrix(
                    &format!("{p}.attn_output.weight"),
                    Q_DIM,
                    WIDTH,
                    seed + 4,
                ));
                specs.push(vector(
                    &format!("{p}.attn_q_norm.weight"),
                    HEAD_DIM,
                    seed + 5,
                ));
                specs.push(vector(
                    &format!("{p}.attn_k_norm.weight"),
                    HEAD_DIM,
                    seed + 6,
                ));
                specs.push(vector(&format!("{p}.ffn_norm.weight"), WIDTH, seed + 7));
                specs.push(matrix(&format!("{p}.ffn_gate.weight"), WIDTH, FF, seed + 8));
                specs.push(matrix(&format!("{p}.ffn_up.weight"), WIDTH, FF, seed + 9));
                specs.push(matrix(
                    &format!("{p}.ffn_down.weight"),
                    FF,
                    WIDTH,
                    seed + 10,
                ));
            } else {
                let la = format!("{p}.linear_attn");
                specs.push(vector(&format!("{p}.attn_norm.weight"), WIDTH, seed));
                specs.push(TensorSpec {
                    name: format!("{la}.conv1d.weight"),
                    dims: vec![QKV_DIM as u64, KERNEL as u64],
                    values: pseudo_weights(QKV_DIM * KERNEL, seed + 1),
                });
                specs.push(matrix(
                    &format!("{la}.in_proj_qkv.weight"),
                    WIDTH,
                    QKV_DIM,
                    seed + 2,
                ));
                specs.push(matrix(
                    &format!("{la}.in_proj_z.weight"),
                    WIDTH,
                    VALUE_DIM,
                    seed + 3,
                ));
                specs.push(matrix(
                    &format!("{la}.in_proj_a.weight"),
                    WIDTH,
                    V_HEADS,
                    seed + 4,
                ));
                specs.push(matrix(
                    &format!("{la}.in_proj_b.weight"),
                    WIDTH,
                    V_HEADS,
                    seed + 5,
                ));
                specs.push(vector(&format!("{la}.A_log"), V_HEADS, seed + 6));
                specs.push(vector(&format!("{la}.dt_bias"), V_HEADS, seed + 7));
                specs.push(vector(&format!("{la}.norm.weight"), V_HEAD_DIM, seed + 8));
                specs.push(matrix(
                    &format!("{la}.out_proj.weight"),
                    VALUE_DIM,
                    WIDTH,
                    seed + 9,
                ));
                specs.push(vector(&format!("{p}.ffn_norm.weight"), WIDTH, seed + 10));
                specs.push(matrix(
                    &format!("{p}.ffn_gate.weight"),
                    WIDTH,
                    FF,
                    seed + 11,
                ));
                specs.push(matrix(&format!("{p}.ffn_up.weight"), WIDTH, FF, seed + 12));
                specs.push(matrix(
                    &format!("{p}.ffn_down.weight"),
                    FF,
                    WIDTH,
                    seed + 13,
                ));
            }
        }
        write_gguf(specs, metadata, metadata_count)
    }

    fn assert_close(actual: &[f32], expected: &[f32]) {
        assert_eq!(actual.len(), expected.len());
        let max_diff = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_diff <= 2e-5,
            "cached/uncached mismatch: max |diff| = {max_diff:e}"
        );
    }

    #[test]
    fn gdn_prefix_cache_matches_uncached() {
        let bytes = build_hybrid_model();
        let gguf = Gguf::parse(&bytes).expect("parse hybrid GGUF");
        let tokens = [1u32, 2, 3, 4, 0, 1, 2, 3];
        let mut session = DllmSession::new(&gguf, &bytes).expect("session");

        // Cold step: prefix 0, commits the state at block.0.
        let block = (2, 6);
        let positions = [3usize, 4, 5];
        let cached = session.denoise_step(&tokens, &positions, block).unwrap();
        let oracle = denoise_step(&gguf, &bytes, &tokens, &positions, block).unwrap();
        assert_close(&cached.logits, &oracle.logits);
        assert_close(&cached.confidence, &oracle.confidence);
        assert_eq!(session.prefix_len(), 2);

        // Warm step on the same canvas: GDN resumes from the committed state.
        let cached = session.denoise_step(&tokens, &positions, block).unwrap();
        let oracle = denoise_step(&gguf, &bytes, &tokens, &positions, block).unwrap();
        assert_close(&cached.logits, &oracle.logits);

        // Advancing block: rows [2, 4) advance the GDN state and are committed.
        let block = (4, 8);
        let positions = [5usize, 6, 7];
        let cached = session.denoise_step(&tokens, &positions, block).unwrap();
        let oracle = denoise_step(&gguf, &bytes, &tokens, &positions, block).unwrap();
        assert_close(&cached.logits, &oracle.logits);

        // A changed committed token cannot resume the recurrent state: the
        // session recomputes from zero and still matches the oracle.
        let mut changed = tokens;
        changed[0] = 4;
        let cached = session.denoise_step(&changed, &positions, block).unwrap();
        let oracle = denoise_step(&gguf, &bytes, &changed, &positions, block).unwrap();
        assert_close(&cached.logits, &oracle.logits);

        // A backwards block is the same fallback.
        let block = (2, 6);
        let positions = [3usize, 4, 5];
        let cached = session.denoise_step(&tokens, &positions, block).unwrap();
        let oracle = denoise_step(&gguf, &bytes, &tokens, &positions, block).unwrap();
        assert_close(&cached.logits, &oracle.logits);
    }

    #[test]
    fn gdn_host_session_cache_reuses_state() {
        let bytes = build_hybrid_model();
        let gguf = Gguf::parse(&bytes).expect("parse hybrid GGUF");
        let tokens = [1u32, 2, 3, 4, 0, 1, 2, 3];
        let block = (2, 6);
        let positions = [3usize, 4, 5];
        let oracle = denoise_topk(&gguf, &bytes, &tokens, &positions, block, 8).unwrap();

        // Same move-in/move-out cache the wasm binding holds across rounds.
        let mut cache: Option<PrefixCache> = None;
        for step in 0..2 {
            let (output, _) = denoise_topk_with_session_cache_timed(
                &gguf, &bytes, &tokens, &positions, block, 8, None, &mut cache,
            )
            .expect("host cached step");
            assert_eq!(output.token_ids, oracle.token_ids, "step {step} diverged");
            assert_eq!(cache.as_ref().map(PrefixCache::prefix_len), Some(2));
        }
    }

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
