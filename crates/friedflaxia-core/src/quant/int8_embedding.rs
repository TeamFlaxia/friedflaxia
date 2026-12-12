//! Compact int8 embedding output for on-device storage and ranking.
//!
//! Embeddings are quantized symmetrically to `i8` with one scale per vector.
//! A ranking score is recovered as `scale_a * scale_b * dot(a, b)`, so the
//! scale and the pre-quantization norm are stored next to the bytes.

/// One int8-quantized embedding vector.
#[derive(Debug, Clone, PartialEq)]
pub struct Int8Embedding {
    /// Quantized values in `[-127, 127]`.
    pub data: Vec<i8>,
    /// Value represented by one quantization step.
    pub scale: f32,
    /// L2 norm of the pre-quantization f32 vector.
    pub norm: f32,
    /// Number of dimensions in `data`.
    pub dims: usize,
}

/// Symmetrically quantize an f32 vector to int8.
///
/// An all-zero input keeps `scale = 1.0` so it stays representable.
pub fn quantize_int8(values: &[f32]) -> Int8Embedding {
    let max_abs = values
        .iter()
        .fold(0.0f32, |acc, value| acc.max(value.abs()));
    let scale = if max_abs == 0.0 { 1.0 } else { max_abs / 127.0 };
    let data: Vec<i8> = values
        .iter()
        .map(|value| (value / scale).round().clamp(-127.0, 127.0) as i8)
        .collect();
    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    Int8Embedding {
        data,
        scale,
        norm,
        dims: values.len(),
    }
}

/// Integer dot product over the common prefix of both slices.
///
/// Accumulates in `i64` so longer vectors cannot overflow.
pub fn dot_int8(a: &[i8], b: &[i8]) -> i64 {
    a.iter()
        .zip(b)
        .map(|(x, y)| i64::from(*x) * i64::from(*y))
        .sum()
}

/// Approximate dot-product score between two quantized embeddings.
pub fn score_int8(a: &Int8Embedding, b: &Int8Embedding) -> f32 {
    a.scale * b.scale * dot_int8(&a.data, &b.data) as f32
}

/// Dequantize back to f32, mainly for parity tests.
pub fn dequantize_int8(embedding: &Int8Embedding) -> Vec<f32> {
    embedding
        .data
        .iter()
        .map(|value| f32::from(*value) * embedding.scale)
        .collect()
}
