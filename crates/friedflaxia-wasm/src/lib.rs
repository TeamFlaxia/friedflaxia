//! Browser-facing WebAssembly API.
//!
//! `Engine` contains the testable, native logic. `Model` is the thin
//! wasm-bindgen wrapper that converts errors to `JsValue`.

use friedflaxia_core::gguf::tokenizer::{TokenizerError, TokenizerSpec};
use friedflaxia_core::gguf::{Gguf, ParseOptions};
use friedflaxia_core::models::d1_audio::encode_audio as encode_d1_audio;
use friedflaxia_core::models::d1_vision::encode_image as encode_d1_image;
use friedflaxia_core::models::d1omni::{decision_logits, decision_logits_with_prefix};
#[cfg(target_arch = "wasm32")]
use friedflaxia_core::models::dllm::{
    DenoiseStepOutput, DenoiseTimings, DenoiseTopKOutput,
    denoise_step_with_lora as dllm_denoise_step, denoise_topk_with_lora as dllm_denoise_topk,
    denoise_topk_with_lora_timed as dllm_denoise_topk_timed,
    denoise_topk_with_session_cache_timed as dllm_denoise_topk_session,
};
use friedflaxia_core::models::dllm::{DllmConfig, PrefixCache};
use friedflaxia_core::models::embeddinggemma::{
    embed_text, embed_text_compact, embed_text_with_features,
};
use friedflaxia_core::models::gemma_audio::encode_audio;
use friedflaxia_core::models::gemma_vision::encode_image;
use friedflaxia_core::models::lora::LoraModel;
use friedflaxia_core::models::nudenet::NudeNet;
use friedflaxia_core::models::plamo3::{PlamoSession, next_token};
use friedflaxia_core::quant::Int8Embedding;
use friedflaxia_core::tokenizer::{BpeTokenizer, UnigramTokenizer};
use std::fmt;
use std::future::Future;
use wasm_bindgen::prelude::*;
#[cfg(target_arch = "wasm32")]
use wasm_bindgen_futures::JsFuture;

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EngineError {
    message: String,
}

impl EngineError {
    fn new(message: impl Into<String>) -> Self {
        Self {
            message: message.into(),
        }
    }
}

impl fmt::Display for EngineError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl std::error::Error for EngineError {}

impl From<TokenizerError> for EngineError {
    fn from(error: TokenizerError) -> Self {
        Self::new(error.to_string())
    }
}

enum Tokenizer {
    Bpe(Box<BpeTokenizer>),
    Unigram(Box<UnigramTokenizer>),
}

impl Tokenizer {
    fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, TokenizerError> {
        match self {
            Self::Bpe(tokenizer) => tokenizer.encode(text, add_special_tokens),
            Self::Unigram(tokenizer) => tokenizer.encode(text, add_special_tokens),
        }
    }

    fn decode(&self, ids: &[u32]) -> Result<String, TokenizerError> {
        match self {
            Self::Bpe(tokenizer) => tokenizer.decode(ids),
            Self::Unigram(tokenizer) => tokenizer.decode(ids),
        }
    }

    fn token_id(&self, token: &str) -> Option<u32> {
        match self {
            Self::Bpe(tokenizer) => tokenizer.token_id(token),
            Self::Unigram(tokenizer) => tokenizer.token_id(token),
        }
    }

    fn is_control(&self, id: u32) -> bool {
        match self {
            Self::Bpe(tokenizer) => tokenizer.is_control(id),
            Self::Unigram(tokenizer) => tokenizer.is_control(id),
        }
    }

    fn bos_token_id(&self) -> u32 {
        match self {
            Self::Bpe(tokenizer) => tokenizer.bos_token_id(),
            Self::Unigram(tokenizer) => tokenizer.bos_token_id(),
        }
    }

    fn eos_token_id(&self) -> u32 {
        match self {
            Self::Bpe(tokenizer) => tokenizer.eos_token_id(),
            Self::Unigram(tokenizer) => tokenizer.eos_token_id(),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModelKind {
    EmbeddingGemma,
    D1Omni,
    Plamo3,
    NudeNet,
    Dllm,
}

impl ModelKind {
    fn from_architecture(architecture: &str) -> Option<Self> {
        match architecture {
            "gemma-embedding2" => Some(Self::EmbeddingGemma),
            "lfm2" => Some(Self::D1Omni),
            "plamo3" => Some(Self::Plamo3),
            "yolov8-nudenet" => Some(Self::NudeNet),
            "qwen3-dllm" | "qwen3.5-dllm" => Some(Self::Dllm),
            _ => None,
        }
    }
}

/// Native, testable engine handle.
pub struct Engine {
    bytes: Vec<u8>,
    gguf: Gguf,
    kind: ModelKind,
    tokenizer: Option<Tokenizer>,
    nudenet: Option<NudeNet>,
    lora: Option<LoraModel>,
}

impl Engine {
    pub fn new(bytes: Vec<u8>) -> Result<Self, EngineError> {
        let gguf = Gguf::parse_with_options(&bytes, ParseOptions::default())
            .map_err(|error| EngineError::new(error.to_string()))?;
        let architecture = gguf
            .metadata("general.architecture")
            .and_then(|value| value.as_str())
            .ok_or_else(|| EngineError::new("GGUF has no general.architecture"))?;
        let kind = ModelKind::from_architecture(architecture)
            .ok_or_else(|| EngineError::new(format!("unsupported architecture: {architecture}")))?;
        let tokenizer =
            TokenizerSpec::from_gguf(&gguf)
                .ok()
                .and_then(|spec| match spec.model.as_str() {
                    "gpt2" | "gemma4" | "qwen3" => BpeTokenizer::from_spec(&spec)
                        .ok()
                        .map(|tokenizer| Tokenizer::Bpe(Box::new(tokenizer))),
                    "plamo3" => UnigramTokenizer::from_spec(&spec)
                        .ok()
                        .map(|tokenizer| Tokenizer::Unigram(Box::new(tokenizer))),
                    _ => None,
                });
        let nudenet = if kind == ModelKind::NudeNet {
            Some(
                NudeNet::load(&gguf, &bytes)
                    .map_err(|error| EngineError::new(error.to_string()))?,
            )
        } else {
            None
        };
        Ok(Self {
            bytes,
            gguf,
            kind,
            tokenizer,
            nudenet,
            lora: None,
        })
    }

    /// Load a base dLLM plus a LoRA adapter.
    pub fn with_lora(bytes: Vec<u8>, lora_bytes: Vec<u8>) -> Result<Self, EngineError> {
        let mut engine = Self::new(bytes)?;
        if engine.kind != ModelKind::Dllm {
            return Err(EngineError::new("LoRA adapters require a qwen3-dllm model"));
        }
        let config = DllmConfig::from_gguf(&engine.gguf)
            .map_err(|error| EngineError::new(error.to_string()))?;
        let lora_gguf = Gguf::parse_with_options(&lora_bytes, ParseOptions::default())
            .map_err(|error| EngineError::new(error.to_string()))?;
        let lora = LoraModel::from_gguf(lora_gguf, lora_bytes, &config)
            .map_err(|error| EngineError::new(error.to_string()))?;
        engine.lora = Some(lora);
        Ok(engine)
    }

    pub fn lora_rank(&self) -> Option<usize> {
        self.lora.as_ref().map(LoraModel::rank)
    }

    pub fn lora_expert(&self) -> Option<String> {
        self.lora
            .as_ref()
            .and_then(LoraModel::expert)
            .map(str::to_owned)
    }

    pub fn architecture(&self) -> &str {
        self.gguf
            .metadata("general.architecture")
            .and_then(|value| value.as_str())
            .unwrap_or("unknown")
    }

    pub fn tensor_count(&self) -> usize {
        self.gguf.tensor_count()
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.gguf
            .metadata(key)
            .and_then(friedflaxia_core::gguf::Value::as_f32)
    }

    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.gguf
            .metadata(key)
            .and_then(friedflaxia_core::gguf::Value::as_u32)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, EngineError> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| EngineError::new("GGUF has no supported tokenizer"))?;
        Ok(tokenizer.encode(text, add_special_tokens)?)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, EngineError> {
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| EngineError::new("GGUF has no supported tokenizer"))?;
        Ok(tokenizer.decode(ids)?)
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.tokenizer.as_ref()?.token_id(token)
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.tokenizer.as_ref().map(Tokenizer::bos_token_id)
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.tokenizer.as_ref().map(Tokenizer::eos_token_id)
    }

    pub fn embed(&self, token_ids: &[u32]) -> Result<Vec<f32>, EngineError> {
        if self.kind != ModelKind::EmbeddingGemma {
            return Err(EngineError::new("model is not gemma-embedding2"));
        }
        embed_text(&self.gguf, &self.bytes, token_ids)
            .map_err(|error| EngineError::new(error.to_string()))
    }

    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>, EngineError> {
        let ids = self.encode(text, true)?;
        self.embed(&ids)
    }

    /// Matryoshka-truncated int8 embedding for compact on-device storage.
    pub fn embed_text_int8(&self, text: &str, dims: usize) -> Result<Int8Embedding, EngineError> {
        if self.kind != ModelKind::EmbeddingGemma {
            return Err(EngineError::new("model is not gemma-embedding2"));
        }
        let ids = self.encode(text, true)?;
        embed_text_compact(&self.gguf, &self.bytes, &ids, dims)
            .map_err(|error| EngineError::new(error.to_string()))
    }

    pub fn decision(
        &self,
        token_ids: &[u32],
        marker_positions: &[u32],
        qtype: u32,
    ) -> Result<Vec<f32>, EngineError> {
        if self.kind != ModelKind::D1Omni {
            return Err(EngineError::new("model is not lfm2"));
        }
        let markers: Vec<usize> = marker_positions
            .iter()
            .map(|value| *value as usize)
            .collect();
        decision_logits(&self.gguf, &self.bytes, token_ids, &markers, qtype as usize)
            .map_err(|error| EngineError::new(error.to_string()))
    }

    pub fn next_token(&self, token_ids: &[u32]) -> Result<u32, EngineError> {
        if self.kind != ModelKind::Plamo3 {
            return Err(EngineError::new("model is not plamo3"));
        }
        next_token(&self.gguf, &self.bytes, token_ids)
            .map_err(|error| EngineError::new(error.to_string()))
    }

    /// One masked-diffusion denoising step returning full per-position logits.
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_step(
        &self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
    ) -> Result<DenoiseStepOutput, EngineError> {
        if self.kind != ModelKind::Dllm {
            return Err(EngineError::new("model is not qwen3-dllm"));
        }
        dllm_denoise_step(
            &self.gguf,
            &self.bytes,
            tokens,
            positions,
            block,
            self.lora.as_ref(),
        )
        .await
        .map_err(|error| EngineError::new(error.to_string()))
    }

    /// One denoising step returning the top-k candidates per position.
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_topk(
        &self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
    ) -> Result<DenoiseTopKOutput, EngineError> {
        if self.kind != ModelKind::Dllm {
            return Err(EngineError::new("model is not qwen3-dllm"));
        }
        dllm_denoise_topk(
            &self.gguf,
            &self.bytes,
            tokens,
            positions,
            block,
            top_k,
            self.lora.as_ref(),
        )
        .await
        .map_err(|error| EngineError::new(error.to_string()))
    }

    /// One denoising step with per-stage timings (used by the host latency log).
    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_topk_timed(
        &self,
        tokens: &[u32],
        positions: &[usize],
        block: (usize, usize),
        top_k: usize,
    ) -> Result<(DenoiseTopKOutput, DenoiseTimings), EngineError> {
        if self.kind != ModelKind::Dllm {
            return Err(EngineError::new("model is not qwen3-dllm"));
        }
        dllm_denoise_topk_timed(
            &self.gguf,
            &self.bytes,
            tokens,
            positions,
            block,
            top_k,
            self.lora.as_ref(),
        )
        .await
        .map_err(|error| EngineError::new(error.to_string()))
    }

    /// NudeNet detections as flattened `[x1, y1, x2, y2, score, label]` rows.
    pub fn detect_nudenet(
        &self,
        input: &[f32],
        top_k: u32,
        iou_threshold: f32,
        score_threshold: f32,
    ) -> Result<Vec<f32>, EngineError> {
        if self.kind != ModelKind::NudeNet {
            return Err(EngineError::new("model is not yolov8-nudenet"));
        }
        let net = self
            .nudenet
            .as_ref()
            .ok_or_else(|| EngineError::new("NudeNet model was not loaded"))?;
        let detections = net
            .detect(input, top_k as usize, iou_threshold, score_threshold)
            .map_err(|error| EngineError::new(error.to_string()))?;
        let mut flat = Vec::with_capacity(detections.len() * 6);
        for detection in detections {
            flat.extend_from_slice(&detection.box_xyxy);
            flat.push(detection.score);
            flat.push(detection.label_index as f32);
        }
        Ok(flat)
    }

    /// Generate up to `max_tokens` greedy tokens with the PLaMO KV cache.
    /// Returns only newly generated ids (the prompt is not included).
    pub fn generate(&self, prompt_ids: &[u32], max_tokens: u32) -> Result<Vec<u32>, EngineError> {
        if self.kind != ModelKind::Plamo3 {
            return Err(EngineError::new("model is not plamo3"));
        }
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| EngineError::new("GGUF has no supported tokenizer"))?;
        let limit = max_tokens.min(4096);
        let mut session = PlamoSession::new(&self.gguf, &self.bytes)
            .map_err(|error| EngineError::new(error.to_string()))?;
        let mut logits = session
            .prefill(prompt_ids)
            .map_err(|error| EngineError::new(error.to_string()))?;
        let eos = tokenizer.eos_token_id();
        let mut generated = Vec::new();
        for _ in 0..limit {
            let next = argmax(&logits)?;
            if next == eos || tokenizer.is_control(next) {
                break;
            }
            generated.push(next);
            logits = session
                .decode(next)
                .map_err(|error| EngineError::new(error.to_string()))?;
        }
        Ok(generated)
    }

    /// Like [`Engine::generate`], but awaits `on_token` after every decoded
    /// token. The callback can therefore apply backpressure and cancellation
    /// from JS between steps instead of receiving one opaque buffer at the end.
    pub async fn generate_stream_async<F, Fut>(
        &self,
        prompt_ids: &[u32],
        max_tokens: u32,
        mut on_token: F,
    ) -> Result<Vec<u32>, EngineError>
    where
        F: FnMut(u32) -> Fut,
        Fut: Future<Output = Result<(), EngineError>>,
    {
        if self.kind != ModelKind::Plamo3 {
            return Err(EngineError::new("model is not plamo3"));
        }
        let tokenizer = self
            .tokenizer
            .as_ref()
            .ok_or_else(|| EngineError::new("GGUF has no supported tokenizer"))?;
        let limit = max_tokens.min(4096);
        let mut session = PlamoSession::new(&self.gguf, &self.bytes)
            .map_err(|error| EngineError::new(error.to_string()))?;
        let mut logits = session
            .prefill(prompt_ids)
            .map_err(|error| EngineError::new(error.to_string()))?;
        let eos = tokenizer.eos_token_id();
        let mut generated = Vec::new();
        for _ in 0..limit {
            let next = argmax(&logits)?;
            if next == eos || tokenizer.is_control(next) {
                break;
            }
            generated.push(next);
            on_token(next).await?;
            logits = session
                .decode(next)
                .map_err(|error| EngineError::new(error.to_string()))?;
        }
        Ok(generated)
    }
}

fn argmax(values: &[f32]) -> Result<u32, EngineError> {
    let (index, _) = values
        .iter()
        .enumerate()
        .max_by(|(_, left), (_, right)| {
            left.partial_cmp(right).unwrap_or(std::cmp::Ordering::Equal)
        })
        .ok_or_else(|| EngineError::new("model returned empty logits"))?;
    Ok(index as u32)
}

/// Install or clear the WebGPU matmul backend (see `core::gpu`).
///
/// The object must expose `matmul(key, wPtr, wBytes, rows, cols, actPtr,
/// tokens, outPtr) -> Promise<boolean>`. Passing `undefined` returns the
/// engine to the wasm SIMD kernels.
#[wasm_bindgen(js_name = setGpuBackend)]
pub fn set_gpu_backend(backend: Option<js_sys::Object>) {
    #[cfg(target_arch = "wasm32")]
    friedflaxia_core::gpu::set_backend(backend);
    #[cfg(not(target_arch = "wasm32"))]
    let _ = backend;
}

/// The module's `WebAssembly.Memory`, so the host can build zero-copy views.
#[wasm_bindgen(js_name = wasmMemory)]
pub fn wasm_memory() -> js_sys::Object {
    wasm_bindgen::memory().unchecked_into()
}

#[wasm_bindgen]
pub struct Model {
    engine: Engine,
}

#[wasm_bindgen]
impl Model {
    #[wasm_bindgen(constructor)]
    pub fn new(bytes: Vec<u8>) -> Result<Model, JsValue> {
        Engine::new(bytes)
            .map(|engine| Model { engine })
            .map_err(js_error)
    }

    /// Load a base dLLM and a LoRA adapter in one step.
    #[wasm_bindgen(js_name = withLora)]
    #[allow(non_snake_case)]
    pub fn with_lora(baseBytes: Vec<u8>, loraBytes: Vec<u8>) -> Result<Model, JsValue> {
        Engine::with_lora(baseBytes, loraBytes)
            .map(|engine| Model { engine })
            .map_err(js_error)
    }

    #[wasm_bindgen(js_name = loraRank)]
    pub fn lora_rank(&self) -> Option<usize> {
        self.engine.lora_rank()
    }

    #[wasm_bindgen(js_name = loraExpert)]
    pub fn lora_expert(&self) -> Option<String> {
        self.engine.lora_expert()
    }

    pub fn architecture(&self) -> String {
        self.engine.architecture().to_owned()
    }

    pub fn tensor_count(&self) -> usize {
        self.engine.tensor_count()
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.engine.metadata_f32(key)
    }

    pub fn metadata_u32(&self, key: &str) -> Option<u32> {
        self.engine.metadata_u32(key)
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, JsValue> {
        self.engine
            .encode(text, add_special_tokens)
            .map_err(js_error)
    }

    pub fn decode(&self, ids: &[u32]) -> Result<String, JsValue> {
        self.engine.decode(ids).map_err(js_error)
    }

    pub fn embed(&self, token_ids: &[u32]) -> Result<Vec<f32>, JsValue> {
        self.engine.embed(token_ids).map_err(js_error)
    }

    pub fn embed_text(&self, text: &str) -> Result<Vec<f32>, JsValue> {
        self.engine.embed_text(text).map_err(js_error)
    }

    /// Matryoshka-truncated int8 embedding.
    ///
    /// Returns `{ data: Int8Array, scale: number, norm: number, dims: number }`.
    #[wasm_bindgen(js_name = embedTextInt8)]
    pub fn embed_text_int8(&self, text: &str, dims: u32) -> Result<JsValue, JsValue> {
        let embedding = self
            .engine
            .embed_text_int8(text, dims as usize)
            .map_err(js_error)?;
        let object = js_sys::Object::new();
        let data = js_sys::Int8Array::from(embedding.data.as_slice());
        js_sys::Reflect::set(&object, &JsValue::from_str("data"), &JsValue::from(data))?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("scale"),
            &JsValue::from_f64(f64::from(embedding.scale)),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("norm"),
            &JsValue::from_f64(f64::from(embedding.norm)),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("dims"),
            &JsValue::from_f64(embedding.dims as f64),
        )?;
        Ok(object.into())
    }

    pub fn decision(
        &self,
        token_ids: &[u32],
        marker_positions: &[u32],
        qtype: u32,
    ) -> Result<Vec<f32>, JsValue> {
        self.engine
            .decision(token_ids, marker_positions, qtype)
            .map_err(js_error)
    }

    pub fn next_token(&self, token_ids: &[u32]) -> Result<u32, JsValue> {
        self.engine.next_token(token_ids).map_err(js_error)
    }

    /// Full-vocabulary logits for the requested positions of one denoise step.
    ///
    /// Returns `{ logits: Float32Array, positions: Uint32Array, confidence:
    /// Float32Array, vocabSize: number }`. `logits` is row-major
    /// `[positions.len()][vocabSize]`.
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_step(
        &self,
        tokens: &[u32],
        positions: &[u32],
        block_start: u32,
        block_end: u32,
    ) -> Result<JsValue, JsValue> {
        let positions_usize: Vec<usize> = positions.iter().map(|value| *value as usize).collect();
        let out = self
            .engine
            .denoise_step(
                tokens,
                &positions_usize,
                (block_start as usize, block_end as usize),
            )
            .await
            .map_err(js_error)?;
        let object = js_sys::Object::new();
        let logits = js_sys::Float32Array::from(out.logits.as_slice());
        let confidence = js_sys::Float32Array::from(out.confidence.as_slice());
        let positions = js_sys::Uint32Array::from(positions);
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("logits"),
            &JsValue::from(logits),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("confidence"),
            &JsValue::from(confidence),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("positions"),
            &JsValue::from(positions),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("vocabSize"),
            &JsValue::from_f64(out.vocab_size as f64),
        )?;
        Ok(object.into())
    }

    /// Top-k candidates for the requested positions of one denoise step.
    ///
    /// Returns `{ positions, tokenIds, probabilities, confidence, vocabSize,
    /// topK }`. `tokenIds`/`probabilities` are row-major
    /// `[positions.len()][topK]`.
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_topk(
        &self,
        tokens: &[u32],
        positions: &[u32],
        block_start: u32,
        block_end: u32,
        top_k: u32,
    ) -> Result<JsValue, JsValue> {
        let positions_usize: Vec<usize> = positions.iter().map(|value| *value as usize).collect();
        let (out, timings) = self
            .engine
            .denoise_topk_timed(
                tokens,
                &positions_usize,
                (block_start as usize, block_end as usize),
                top_k as usize,
            )
            .await
            .map_err(js_error)?;
        let k = out.top_k;
        let positions: Vec<u32> = out.positions.iter().map(|value| *value as u32).collect();
        let object = js_sys::Object::new();
        let position_array = js_sys::Uint32Array::from(positions.as_slice());
        let token_array = js_sys::Uint32Array::from(out.token_ids.as_slice());
        let probabilities = js_sys::Float32Array::from(out.probabilities.as_slice());
        let confidence = js_sys::Float32Array::from(out.confidence.as_slice());
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("positions"),
            &JsValue::from(position_array),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("tokenIds"),
            &JsValue::from(token_array),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("probabilities"),
            &JsValue::from(probabilities),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("confidence"),
            &JsValue::from(confidence),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("vocabSize"),
            &JsValue::from_f64(out.vocab_size as f64),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("topK"),
            &JsValue::from_f64(k as f64),
        )?;
        set_timings(&object, timings)?;
        Ok(object.into())
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.engine.token_id(token)
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.engine.bos_token_id()
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.engine.eos_token_id()
    }

    pub fn generate(&self, prompt_ids: &[u32], max_tokens: u32) -> Result<Vec<u32>, JsValue> {
        self.engine
            .generate(prompt_ids, max_tokens)
            .map_err(js_error)
    }

    /// Stream greedy tokens to `on_token(token_id)`. The callback may return a
    /// Promise; generation waits for it before decoding the next token, so the
    /// host can pause, cancel or throttle the stream.
    #[cfg(target_arch = "wasm32")]
    pub async fn generate_stream(
        &self,
        prompt_ids: &[u32],
        max_tokens: u32,
        on_token: &js_sys::Function,
    ) -> Result<Vec<u32>, JsValue> {
        self.engine
            .generate_stream_async(prompt_ids, max_tokens, |token| {
                let callback = on_token.call1(&JsValue::NULL, &JsValue::from_f64(token as f64));
                async move {
                    let value = callback.map_err(|error| EngineError::new(format!("{error:?}")))?;
                    // `Promise::resolve` adopts a real Promise and wraps a
                    // synchronous callback's return value, so a callback that
                    // returns `undefined` no longer breaks the stream.
                    let promise = js_sys::Promise::resolve(&value);
                    JsFuture::from(promise)
                        .await
                        .map_err(|error| EngineError::new(format!("{error:?}")))?;
                    Ok(())
                }
            })
            .await
            .map_err(js_error)
    }

    pub fn detect(
        &self,
        input: &[f32],
        top_k: u32,
        iou_threshold: f32,
        score_threshold: f32,
    ) -> Result<Vec<f32>, JsValue> {
        self.engine
            .detect_nudenet(input, top_k, iou_threshold, score_threshold)
            .map_err(js_error)
    }
}

/// Reusable dLLM denoise session.
///
/// The committed causal prefix/KV cache lives in this handle rather than in
/// the model, so a host can keep one session per canvas/baseVersion and reuse
/// it across denoise rounds instead of forwarding the whole 512-token context
/// on every step. Pass the same `Model` on every call; switching the model or
/// canvas version requires a fresh session (or `clear()`).
#[wasm_bindgen]
pub struct DllmSession {
    cache: Option<PrefixCache>,
}

#[wasm_bindgen]
impl DllmSession {
    #[wasm_bindgen(constructor)]
    pub fn new() -> DllmSession {
        Self { cache: None }
    }

    /// Drop every committed prefix row. Call this when the canvas version or
    /// base model changes.
    pub fn clear(&mut self) {
        self.cache = None;
    }

    /// Number of committed causal prefix positions (0 before the first step).
    #[wasm_bindgen(js_name = prefixLen)]
    pub fn prefix_len(&self) -> usize {
        self.cache.as_ref().map_or(0, PrefixCache::prefix_len)
    }

    /// Top-k candidates for one denoise step, reusing the committed prefix.
    ///
    /// Returns the same object shape as `Model.denoise_topk`, including the
    /// `timing` diagnostics used by the host latency log.
    #[wasm_bindgen(js_name = denoiseTopK)]
    #[allow(clippy::too_many_arguments)]
    #[cfg(target_arch = "wasm32")]
    pub async fn denoise_topk(
        &mut self,
        model: &Model,
        tokens: &[u32],
        positions: &[u32],
        block_start: u32,
        block_end: u32,
        top_k: u32,
    ) -> Result<JsValue, JsValue> {
        let model_kind = model.engine.kind;
        if model_kind != ModelKind::Dllm {
            return Err(js_error("model is not qwen3-dllm"));
        }
        let positions_usize: Vec<usize> = positions.iter().map(|value| *value as usize).collect();
        let (out, timings) = dllm_denoise_topk_session(
            &model.engine.gguf,
            &model.engine.bytes,
            tokens,
            &positions_usize,
            (block_start as usize, block_end as usize),
            top_k as usize,
            model.engine.lora.as_ref(),
            &mut self.cache,
        )
        .await
        .map_err(js_error)?;
        let k = out.top_k;
        let positions_out: Vec<u32> = out.positions.iter().map(|value| *value as u32).collect();
        let object = js_sys::Object::new();
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("positions"),
            &JsValue::from(js_sys::Uint32Array::from(positions_out.as_slice())),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("tokenIds"),
            &JsValue::from(js_sys::Uint32Array::from(out.token_ids.as_slice())),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("probabilities"),
            &JsValue::from(js_sys::Float32Array::from(out.probabilities.as_slice())),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("confidence"),
            &JsValue::from(js_sys::Float32Array::from(out.confidence.as_slice())),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("vocabSize"),
            &JsValue::from_f64(out.vocab_size as f64),
        )?;
        js_sys::Reflect::set(
            &object,
            &JsValue::from_str("topK"),
            &JsValue::from_f64(k as f64),
        )?;
        set_timings(&object, timings)?;
        Ok(object.into())
    }
}

impl Default for DllmSession {
    fn default() -> Self {
        Self::new()
    }
}

/// Multimodal EmbeddingGemma 2 model: text GGUF plus the vision/audio mmproj.
#[wasm_bindgen]
pub struct MultimodalModel {
    text_bytes: Vec<u8>,
    text_gguf: Gguf,
    mmproj_bytes: Vec<u8>,
    mmproj: Gguf,
    tokenizer: Option<Tokenizer>,
}

#[wasm_bindgen]
impl MultimodalModel {
    #[wasm_bindgen(constructor)]
    pub fn new(text_bytes: Vec<u8>, mmproj_bytes: Vec<u8>) -> Result<MultimodalModel, JsValue> {
        let text_gguf = Gguf::parse_with_options(&text_bytes, ParseOptions::default())
            .map_err(|error| js_error(error.to_string()))?;
        let architecture = text_gguf
            .metadata("general.architecture")
            .and_then(|value| value.as_str())
            .ok_or_else(|| js_error("text GGUF has no general.architecture"))?;
        if architecture != "gemma-embedding2" {
            return Err(js_error(format!(
                "expected gemma-embedding2 text GGUF, got {architecture}"
            )));
        }
        let mmproj = Gguf::parse_with_options(&mmproj_bytes, ParseOptions::default())
            .map_err(|error| js_error(error.to_string()))?;
        let mmproj_arch = mmproj
            .metadata("general.architecture")
            .and_then(|value| value.as_str())
            .ok_or_else(|| js_error("mmproj GGUF has no general.architecture"))?;
        if mmproj_arch != "clip" {
            return Err(js_error(format!(
                "expected clip mmproj GGUF, got {mmproj_arch}"
            )));
        }
        let tokenizer =
            TokenizerSpec::from_gguf(&text_gguf)
                .ok()
                .and_then(|spec| match spec.model.as_str() {
                    "gpt2" | "gemma4" | "qwen3" => BpeTokenizer::from_spec(&spec)
                        .ok()
                        .map(|tokenizer| Tokenizer::Bpe(Box::new(tokenizer))),
                    _ => None,
                });
        Ok(Self {
            text_bytes,
            text_gguf,
            mmproj_bytes,
            mmproj,
            tokenizer,
        })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, JsValue> {
        self.tokenizer
            .as_ref()
            .ok_or_else(|| js_error("text GGUF has no supported tokenizer"))?
            .encode(text, add_special_tokens)
            .map_err(js_error)
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.tokenizer.as_ref().map(Tokenizer::bos_token_id)
    }

    pub fn eos_token_id(&self) -> Option<u32> {
        self.tokenizer.as_ref().map(Tokenizer::eos_token_id)
    }

    pub fn encode_image(
        &self,
        patches: &[f32],
        grid_h: u32,
        grid_w: u32,
    ) -> Result<Vec<f32>, JsValue> {
        encode_image(
            &self.mmproj,
            &self.mmproj_bytes,
            patches,
            grid_h as usize,
            grid_w as usize,
        )
        .map_err(js_error)
    }

    pub fn encode_audio(&self, mel: &[f32], frames: u32) -> Result<Vec<f32>, JsValue> {
        encode_audio(&self.mmproj, &self.mmproj_bytes, mel, frames as usize).map_err(js_error)
    }

    pub fn embed(
        &self,
        token_ids: &[u32],
        image_features: &[f32],
        video_features: &[f32],
        audio_features: &[f32],
    ) -> Result<Vec<f32>, JsValue> {
        embed_text_with_features(
            &self.text_gguf,
            &self.text_bytes,
            token_ids,
            image_features,
            video_features,
            audio_features,
        )
        .map_err(js_error)
    }
}

/// d1-omni text model plus the SigLIP2/FastConformer mmproj.
#[wasm_bindgen]
pub struct D1MultimodalModel {
    text_bytes: Vec<u8>,
    text_gguf: Gguf,
    mmproj_bytes: Vec<u8>,
    mmproj: Gguf,
    tokenizer: Option<Tokenizer>,
}

#[wasm_bindgen]
impl D1MultimodalModel {
    #[wasm_bindgen(constructor)]
    pub fn new(text_bytes: Vec<u8>, mmproj_bytes: Vec<u8>) -> Result<D1MultimodalModel, JsValue> {
        let text_gguf = Gguf::parse_with_options(&text_bytes, ParseOptions::default())
            .map_err(|error| js_error(error.to_string()))?;
        let architecture = text_gguf
            .metadata("general.architecture")
            .and_then(|value| value.as_str())
            .ok_or_else(|| js_error("text GGUF has no general.architecture"))?;
        if architecture != "lfm2" {
            return Err(js_error(format!(
                "expected lfm2 text GGUF, got {architecture}"
            )));
        }
        let mmproj = Gguf::parse_with_options(&mmproj_bytes, ParseOptions::default())
            .map_err(|error| js_error(error.to_string()))?;
        let mmproj_arch = mmproj
            .metadata("general.architecture")
            .and_then(|value| value.as_str())
            .ok_or_else(|| js_error("mmproj GGUF has no general.architecture"))?;
        if mmproj_arch != "clip" {
            return Err(js_error(format!(
                "expected clip mmproj GGUF, got {mmproj_arch}"
            )));
        }
        let tokenizer =
            TokenizerSpec::from_gguf(&text_gguf)
                .ok()
                .and_then(|spec| match spec.model.as_str() {
                    "gpt2" | "gemma4" | "qwen3" => BpeTokenizer::from_spec(&spec)
                        .ok()
                        .map(|tokenizer| Tokenizer::Bpe(Box::new(tokenizer))),
                    "plamo3" => UnigramTokenizer::from_spec(&spec)
                        .ok()
                        .map(|tokenizer| Tokenizer::Unigram(Box::new(tokenizer))),
                    _ => None,
                });
        Ok(Self {
            text_bytes,
            text_gguf,
            mmproj_bytes,
            mmproj,
            tokenizer,
        })
    }

    pub fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<u32>, JsValue> {
        self.tokenizer
            .as_ref()
            .ok_or_else(|| js_error("text GGUF has no supported tokenizer"))?
            .encode(text, add_special_tokens)
            .map_err(js_error)
    }

    pub fn token_id(&self, token: &str) -> Option<u32> {
        self.tokenizer
            .as_ref()
            .and_then(|tokenizer| tokenizer.token_id(token))
    }

    pub fn bos_token_id(&self) -> Option<u32> {
        self.tokenizer.as_ref().map(Tokenizer::bos_token_id)
    }

    pub fn metadata_f32(&self, key: &str) -> Option<f32> {
        self.text_gguf
            .metadata(key)
            .and_then(|value| value.as_f32())
    }

    pub fn encode_image(
        &self,
        patches: &[f32],
        grid_h: u32,
        grid_w: u32,
    ) -> Result<Vec<f32>, JsValue> {
        encode_d1_image(
            &self.mmproj,
            &self.mmproj_bytes,
            patches,
            grid_h as usize,
            grid_w as usize,
        )
        .map_err(js_error)
    }

    pub fn encode_audio(&self, samples: &[f32]) -> Result<Vec<f32>, JsValue> {
        encode_d1_audio(&self.mmproj, &self.mmproj_bytes, samples).map_err(js_error)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn decision(
        &self,
        token_ids: &[u32],
        marker_positions: &[u32],
        qtype: u32,
        prefix: &[f32],
        prefix_rows: u32,
    ) -> Result<Vec<f32>, JsValue> {
        let positions: Vec<usize> = marker_positions
            .iter()
            .map(|value| *value as usize)
            .collect();
        decision_logits_with_prefix(
            &self.text_gguf,
            &self.text_bytes,
            token_ids,
            &positions,
            qtype as usize,
            prefix,
            prefix_rows as usize,
        )
        .map_err(js_error)
    }
}

/// Fall back to the scalar kernels when a device shows a parity regression.
/// The vendored wasm is built with SIMD enabled by default.
#[wasm_bindgen]
pub fn set_simd_enabled(enabled: bool) {
    friedflaxia_core::simd::set_enabled(enabled);
}

/// Attach `timing: { forwardMs, logitsMs, topkMs, totalMs }` to a denoise
/// result. Additive only: the existing output fields are untouched.
#[cfg(target_arch = "wasm32")]
fn set_timings(object: &js_sys::Object, timings: DenoiseTimings) -> Result<(), JsValue> {
    let timing = js_sys::Object::new();
    for (name, value) in [
        ("forwardMs", timings.forward_ms),
        ("logitsMs", timings.logits_ms),
        ("topkMs", timings.topk_ms),
        ("embeddingMs", timings.embedding_ms),
        ("linearMs", timings.linear_ms),
        ("fullAttentionMs", timings.full_attention_ms),
        ("ffnMs", timings.ffn_ms),
        ("totalMs", timings.total_ms()),
    ] {
        js_sys::Reflect::set(&timing, &JsValue::from_str(name), &JsValue::from_f64(value))?;
    }
    js_sys::Reflect::set(object, &JsValue::from_str("timing"), &JsValue::from(timing))?;
    Ok(())
}

fn js_error(error: impl fmt::Display) -> JsValue {
    JsValue::from_str(&error.to_string())
}
