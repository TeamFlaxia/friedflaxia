//! Scalar quantized matrix-vector kernels.
//!
//! These are the first compute kernels: deterministic, allocation-free per row,
//! and portable to wasm32. SIMD backends can replace them without changing the
//! public API.

use super::{
    Q4_0_BLOCK_BYTES, Q4_1_BLOCK_BYTES, Q6_K_BLOCK_BYTES, Q8_0_BLOCK_BYTES, QK, QK_K, f16_to_f32,
};
use crate::simd;
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum MatvecError {
    InvalidShape(&'static str),
    InputLength { expected: usize, actual: usize },
    WeightLength { expected: usize, actual: usize },
    IntegerOverflow,
}

impl fmt::Display for MatvecError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidShape(what) => write!(f, "invalid matvec shape: {what}"),
            Self::InputLength { expected, actual } => {
                write!(f, "matvec input length is {actual}, expected {expected}")
            }
            Self::WeightLength { expected, actual } => {
                write!(f, "matvec weight length is {actual}, expected {expected}")
            }
            Self::IntegerOverflow => f.write_str("matvec size overflow"),
        }
    }
}

impl std::error::Error for MatvecError {}

/// Tokens processed per weight-block pass in the batched kernels.
///
/// The block is dequantized once and reused for this many input vectors, which
/// is what turns the per-token memory traffic into a single streaming pass.
pub const MATMUL_TILE_TOKENS: usize = 32;

fn validate_shape(
    weights: &[u8],
    rows: usize,
    cols: usize,
    elements_per_block: usize,
    bytes_per_block: usize,
) -> Result<usize, MatvecError> {
    if rows == 0 || cols == 0 {
        return Err(MatvecError::InvalidShape("rows and cols must be non-zero"));
    }
    if cols % elements_per_block != 0 {
        return Err(MatvecError::InvalidShape(
            "cols must be a whole number of quant blocks",
        ));
    }
    let blocks_per_row = cols / elements_per_block;
    let expected = rows
        .checked_mul(blocks_per_row)
        .and_then(|blocks| blocks.checked_mul(bytes_per_block))
        .ok_or(MatvecError::IntegerOverflow)?;
    if weights.len() != expected {
        return Err(MatvecError::WeightLength {
            expected,
            actual: weights.len(),
        });
    }
    Ok(blocks_per_row)
}

fn validate(
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
    elements_per_block: usize,
    bytes_per_block: usize,
) -> Result<usize, MatvecError> {
    let blocks_per_row = validate_shape(weights, rows, cols, elements_per_block, bytes_per_block)?;
    if input.len() != cols {
        return Err(MatvecError::InputLength {
            expected: cols,
            actual: input.len(),
        });
    }
    Ok(blocks_per_row)
}

/// Check the shapes shared by every batched kernel.
///
/// `inputs` is `[n_tokens][cols]` and `out` is `[n_tokens][rows]`, so a caller
/// can keep each token's projected vector contiguous.
#[allow(clippy::too_many_arguments)]
fn validate_matmul(
    weights: &[u8],
    rows: usize,
    cols: usize,
    inputs: &[f32],
    n_tokens: usize,
    out: &[f32],
    elements_per_block: usize,
    bytes_per_block: usize,
) -> Result<usize, MatvecError> {
    let blocks = validate_shape(weights, rows, cols, elements_per_block, bytes_per_block)?;
    if n_tokens == 0 {
        return Err(MatvecError::InvalidShape("n_tokens must be non-zero"));
    }
    let expected_inputs = n_tokens
        .checked_mul(cols)
        .ok_or(MatvecError::IntegerOverflow)?;
    if inputs.len() != expected_inputs {
        return Err(MatvecError::InputLength {
            expected: expected_inputs,
            actual: inputs.len(),
        });
    }
    let expected_out = n_tokens
        .checked_mul(rows)
        .ok_or(MatvecError::IntegerOverflow)?;
    if out.len() != expected_out {
        return Err(MatvecError::WeightLength {
            expected: expected_out,
            actual: out.len(),
        });
    }
    Ok(blocks)
}


/// Dequantize one Q8_0 block once; the f32 values are reused by every token
/// in the matmul tile.
#[inline]
fn dequantize_q8_block(q8: &[u8]) -> [f32; QK] {
    debug_assert_eq!(q8.len(), QK);
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if simd::is_enabled() {
            let mut out = [0.0f32; QK];
            unsafe { dequantize_q8_wasm(q8.as_ptr(), out.as_mut_ptr()) };
            return out;
        }
    }
    let mut out = [0.0f32; QK];
    for (index, value) in out.iter_mut().enumerate() {
        *value = (q8[index] as i8) as f32;
    }
    out
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn dequantize_q8_wasm(q8: *const u8, out: *mut f32) {
    use core::arch::wasm32::{
        f32x4_convert_i32x4, i16x8_extend_high_i8x16, i16x8_extend_low_i8x16,
        i32x4_extend_high_i16x8, i32x4_extend_low_i16x8, v128_load, v128_store,
    };
    unsafe {
        let mut index = 0;
        while index < QK {
            let packed = v128_load(q8.add(index).cast());
            let lo = i16x8_extend_low_i8x16(packed);
            let hi = i16x8_extend_high_i8x16(packed);
            v128_store(
                out.add(index).cast(),
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(lo)),
            );
            v128_store(
                out.add(index + 4).cast(),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(lo)),
            );
            v128_store(
                out.add(index + 8).cast(),
                f32x4_convert_i32x4(i32x4_extend_low_i16x8(hi)),
            );
            v128_store(
                out.add(index + 12).cast(),
                f32x4_convert_i32x4(i32x4_extend_high_i16x8(hi)),
            );
            index += 16;
        }
    }
}


/// Q8_0 weights × per-block i16 activations, using wasm `i32x4.dot_i16x8_s`.
///
/// Activation blocks are quantized once per matmul call and reused by every
/// row. The weight block is widened once per row/block and reused by every
/// token. The final scale is `weight_scale * activation_scale`.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
fn matmul_q8_i16(
    weights: &[u8],
    rows: usize,
    cols: usize,
    inputs: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) {
    use core::arch::wasm32::{
        f32x4, i16x8_extend_high_i8x16, i16x8_extend_low_i8x16, i32x4_add,
        i32x4_dot_i16x8, i32x4_extract_lane, v128_load,
    };
    let blocks = cols / QK;
    let mut quantized = vec![0i16; n_tokens * cols];
    let mut scales = vec![0.0f32; n_tokens * blocks];
    for token in 0..n_tokens {
        for block in 0..blocks {
            let source = &inputs[token * cols + block * QK..][..QK];
            let max = source.iter().fold(0.0f32, |max, value| max.max(value.abs()));
            let scale = if max > 0.0 { max / 32767.0 } else { 1.0 };
            let inv = if max > 0.0 { 32767.0 / max } else { 0.0 };
            scales[token * blocks + block] = scale;
            let dest = &mut quantized[token * cols + block * QK..][..QK];
            for (dest, value) in dest.iter_mut().zip(source) {
                *dest = (value * inv).round().clamp(-32767.0, 32767.0) as i16;
            }
        }
    }

    let zero = f32x4(0.0, 0.0, 0.0, 0.0);
    // Four rows share the same input vectors. The previous row-at-a-time
    // loop reloaded 4x more activation vectors than weights.
    for start_token in (0..n_tokens).step_by(MATMUL_TILE_TOKENS) {
    let tile = (n_tokens - start_token).min(MATMUL_TILE_TOKENS);
    for row_start in (0..rows).step_by(4) {
        let row_count = (rows - row_start).min(4);
        let mut acc = [[0.0f32; MATMUL_TILE_TOKENS]; 4];
        let mut weight_scale = [0.0f32; 4];
        for block in 0..blocks {
            let mut weight = [[zero; 4]; 4];
            for row in 0..row_count {
                let bytes = &weights
                    [(row_start + row) * blocks * Q8_0_BLOCK_BYTES + block * Q8_0_BLOCK_BYTES..]
                    [..Q8_0_BLOCK_BYTES];
                weight_scale[row] = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                let packed0 = unsafe { v128_load(bytes.as_ptr().add(2).cast()) };
                let packed1 = unsafe { v128_load(bytes.as_ptr().add(18).cast()) };
                weight[row] = [
                    i16x8_extend_low_i8x16(packed0),
                    i16x8_extend_high_i8x16(packed0),
                    i16x8_extend_low_i8x16(packed1),
                    i16x8_extend_high_i8x16(packed1),
                ];
            }
            for index in 0..tile {
                let token = start_token + index;
                let base = token * cols + block * QK;
                let x0 = unsafe { v128_load(quantized.as_ptr().add(base).cast()) };
                let x1 = unsafe { v128_load(quantized.as_ptr().add(base + 8).cast()) };
                let x2 = unsafe { v128_load(quantized.as_ptr().add(base + 16).cast()) };
                let x3 = unsafe { v128_load(quantized.as_ptr().add(base + 24).cast()) };
                for row in 0..row_count {
                    let mut dot = i32x4_dot_i16x8(weight[row][0], x0);
                    dot = i32x4_add(dot, i32x4_dot_i16x8(weight[row][1], x1));
                    dot = i32x4_add(dot, i32x4_dot_i16x8(weight[row][2], x2));
                    dot = i32x4_add(dot, i32x4_dot_i16x8(weight[row][3], x3));
                    let sum = i32x4_extract_lane::<0>(dot)
                        + i32x4_extract_lane::<1>(dot)
                        + i32x4_extract_lane::<2>(dot)
                        + i32x4_extract_lane::<3>(dot);
                    acc[row][index] += weight_scale[row]
                        * scales[token * blocks + block]
                        * sum as f32;
                }
            }
        }
        for row in 0..row_count {
            for index in 0..tile {
                let token = start_token + index;
                out[token * rows + row_start + row] = acc[row][index];
            }
        }
    }
    }
}

/// Batched Q8_0 matmul: `out[token * rows + row] = dot(weights[row], inputs[token])`.
///
/// The loop order is the whole point: one quantized weight block is dequantized
/// once and then reused for every token in the tile, so the weight traffic drops
/// by the tile width instead of streaming the matrix once per token. The matrix
/// is therefore streamed once per 16-token tile, not once per token.
pub fn matmul_q8_0(
    weights: &[u8],
    rows: usize,
    cols: usize,
    inputs: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> Result<(), MatvecError> {
    let blocks = validate_matmul(
        weights,
        rows,
        cols,
        inputs,
        n_tokens,
        out,
        QK,
        Q8_0_BLOCK_BYTES,
    )?;
    if n_tokens == 1 {
        let result = matvec_q8_0(weights, rows, cols, inputs)?;
        out.copy_from_slice(&result);
        return Ok(());
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if simd::is_enabled() {
            matmul_q8_i16(weights, rows, cols, inputs, n_tokens, out);
            return Ok(());
        }
    }
    // Every (token, row) is written exactly once below, so the output does not
    // need a separate zeroing pass.
    for start_token in (0..n_tokens).step_by(MATMUL_TILE_TOKENS) {
        let tile = (n_tokens - start_token).min(MATMUL_TILE_TOKENS);
        for row in 0..rows {
            let row_bytes = &weights[row * blocks * Q8_0_BLOCK_BYTES..];
            let mut acc = [0.0f32; MATMUL_TILE_TOKENS];
            for block in 0..blocks {
                let bytes = &row_bytes[block * Q8_0_BLOCK_BYTES..(block + 1) * Q8_0_BLOCK_BYTES];
                let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                let offset = block * QK;
                // Dequantize the block once, then reuse it for every token in
                // the tile (four at a time).
                let dequantized = dequantize_q8_block(&bytes[2..]);
                let mut index = 0;
                while index + 4 <= tile {
                    let i0 = (start_token + index) * cols + offset;
                    let i1 = i0 + cols;
                    let i2 = i1 + cols;
                    let i3 = i2 + cols;
                    let dots = simd::dot4(
                        &dequantized,
                        &inputs[i0..i0 + QK],
                        &inputs[i1..i1 + QK],
                        &inputs[i2..i2 + QK],
                        &inputs[i3..i3 + QK],
                    );
                    for lane in 0..4 {
                        acc[index + lane] += scale * dots[lane];
                    }
                    index += 4;
                }
                while index < tile {
                    let input_block = &inputs[(start_token + index) * cols + offset..][..QK];
                    acc[index] += scale * simd::dot(&dequantized, input_block);
                    index += 1;
                }
            }
            for index in 0..tile {
                out[(start_token + index) * rows + row] = acc[index];
            }
        }
    }
    Ok(())
}

/// Batched Q4_0 matmul. See [`matmul_q8_0`] for the loop-order rationale.
pub fn matmul_q4_0(
    weights: &[u8],
    rows: usize,
    cols: usize,
    inputs: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> Result<(), MatvecError> {
    let blocks = validate_matmul(
        weights,
        rows,
        cols,
        inputs,
        n_tokens,
        out,
        QK,
        Q4_0_BLOCK_BYTES,
    )?;
    if n_tokens == 1 {
        let result = matvec_q4_0(weights, rows, cols, inputs)?;
        out.copy_from_slice(&result);
        return Ok(());
    }
    // Every (token, row) is written exactly once below, so the output does not
    // need a separate zeroing pass.
    for start_token in (0..n_tokens).step_by(MATMUL_TILE_TOKENS) {
        let tile = (n_tokens - start_token).min(MATMUL_TILE_TOKENS);
        for row in 0..rows {
            let row_bytes = &weights[row * blocks * Q4_0_BLOCK_BYTES..];
            let mut acc = [0.0f32; MATMUL_TILE_TOKENS];
            for block in 0..blocks {
                let bytes = &row_bytes[block * Q4_0_BLOCK_BYTES..(block + 1) * Q4_0_BLOCK_BYTES];
                let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
                let offset = block * QK;
                let mut dequantized = [0.0f32; QK];
                for lane in 0..QK / 2 {
                    let packed = bytes[2 + lane];
                    dequantized[lane] = ((packed & 0x0f) as i8 - 8) as f32;
                    dequantized[QK / 2 + lane] = ((packed >> 4) as i8 - 8) as f32;
                }
                // Four tokens share one dequantized weight block and one SIMD
                // reduction pass; the tail keeps the ordinary dot kernel.
                let mut index = 0;
                while index + 4 <= tile {
                    let i0 = (start_token + index) * cols + offset;
                    let i1 = i0 + cols;
                    let i2 = i1 + cols;
                    let i3 = i2 + cols;
                    let dots = simd::dot4(
                        &dequantized,
                        &inputs[i0..i0 + QK],
                        &inputs[i1..i1 + QK],
                        &inputs[i2..i2 + QK],
                        &inputs[i3..i3 + QK],
                    );
                    for lane in 0..4 {
                        acc[index + lane] += scale * dots[lane];
                    }
                    index += 4;
                }
                while index < tile {
                    let input_block = &inputs[(start_token + index) * cols + offset..][..QK];
                    acc[index] += scale * simd::dot(&dequantized, input_block);
                    index += 1;
                }
            }
            for index in 0..tile {
                out[(start_token + index) * rows + row] = acc[index];
            }
        }
    }
    Ok(())
}

pub fn matvec_q8_0(
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, MatvecError> {
    let blocks = validate(weights, rows, cols, input, QK, Q8_0_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let row_bytes = &weights[row * blocks * Q8_0_BLOCK_BYTES..];
        let mut sum = 0.0f32;
        for block in 0..blocks {
            let bytes = &row_bytes[block * Q8_0_BLOCK_BYTES..(block + 1) * Q8_0_BLOCK_BYTES];
            let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
            let input_block = &input[block * QK..(block + 1) * QK];
            let dot = if simd::is_enabled() {
                let mut dequantized = [0.0f32; QK];
                for (index, value) in dequantized.iter_mut().enumerate() {
                    *value = (bytes[2 + index] as i8) as f32;
                }
                simd::dot(&dequantized, input_block)
            } else {
                let mut dot = 0.0f32;
                for index in 0..QK {
                    dot += (bytes[2 + index] as i8) as f32 * input_block[index];
                }
                dot
            };
            sum += scale * dot;
        }
        out.push(sum);
    }
    Ok(out)
}

pub fn matvec_q4_0(
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, MatvecError> {
    let blocks = validate(weights, rows, cols, input, QK, Q4_0_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let row_bytes = &weights[row * blocks * Q4_0_BLOCK_BYTES..];
        let mut sum = 0.0f32;
        for block in 0..blocks {
            let bytes = &row_bytes[block * Q4_0_BLOCK_BYTES..(block + 1) * Q4_0_BLOCK_BYTES];
            let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
            let input_block = &input[block * QK..(block + 1) * QK];
            let dot = if simd::is_enabled() {
                let mut dequantized = [0.0f32; QK];
                for j in 0..QK / 2 {
                    let packed = bytes[2 + j];
                    dequantized[j] = ((packed & 0x0f) as i8 - 8) as f32;
                    dequantized[QK / 2 + j] = ((packed >> 4) as i8 - 8) as f32;
                }
                simd::dot(&dequantized, input_block)
            } else {
                let mut dot = 0.0f32;
                for j in 0..QK / 2 {
                    let packed = bytes[2 + j];
                    dot += ((packed & 0x0f) as i8 - 8) as f32 * input_block[j];
                    dot += ((packed >> 4) as i8 - 8) as f32 * input_block[QK / 2 + j];
                }
                dot
            };
            sum += scale * dot;
        }
        out.push(sum);
    }
    Ok(out)
}

pub fn matvec_q4_1(
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, MatvecError> {
    let blocks = validate(weights, rows, cols, input, QK, Q4_1_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let row_bytes = &weights[row * blocks * Q4_1_BLOCK_BYTES..];
        let mut sum = 0.0f32;
        for block in 0..blocks {
            let bytes = &row_bytes[block * Q4_1_BLOCK_BYTES..(block + 1) * Q4_1_BLOCK_BYTES];
            let scale = f16_to_f32(u16::from_le_bytes([bytes[0], bytes[1]]));
            let min = f16_to_f32(u16::from_le_bytes([bytes[2], bytes[3]]));
            let input_block = &input[block * QK..(block + 1) * QK];
            let (dot, input_sum) = if simd::is_enabled() {
                let mut dequantized = [0.0f32; QK];
                for j in 0..QK / 2 {
                    let packed = bytes[4 + j];
                    dequantized[j] = (packed & 0x0f) as f32;
                    dequantized[QK / 2 + j] = (packed >> 4) as f32;
                }
                (simd::dot(&dequantized, input_block), simd::sum(input_block))
            } else {
                let mut dot = 0.0f32;
                let mut input_sum = 0.0f32;
                for j in 0..QK / 2 {
                    let packed = bytes[4 + j];
                    dot += (packed & 0x0f) as f32 * input_block[j];
                    dot += (packed >> 4) as f32 * input_block[QK / 2 + j];
                    input_sum += input_block[j] + input_block[QK / 2 + j];
                }
                (dot, input_sum)
            };
            sum += scale * dot + min * input_sum;
        }
        out.push(sum);
    }
    Ok(out)
}

pub fn matvec_q6_k(
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, MatvecError> {
    let blocks = validate(weights, rows, cols, input, QK_K, Q6_K_BLOCK_BYTES)?;
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let row_bytes = &weights[row * blocks * Q6_K_BLOCK_BYTES..];
        let mut sum = 0.0f32;
        for block in 0..blocks {
            let bytes = &row_bytes[block * Q6_K_BLOCK_BYTES..(block + 1) * Q6_K_BLOCK_BYTES];
            let d = f16_to_f32(u16::from_le_bytes([bytes[208], bytes[209]]));
            let ql = &bytes[..128];
            let qh = &bytes[128..192];
            let scales = &bytes[192..208];
            let input_base = block * QK_K;

            for n in 0..2usize {
                let ql = &ql[n * 64..n * 64 + 64];
                let qh = &qh[n * 32..n * 32 + 32];
                let scales = &scales[n * 8..n * 8 + 8];
                for l in 0..32usize {
                    let is = l / 16;
                    let qh_byte = qh[l];
                    let q1 = ((ql[l] & 0x0f) as i32 | ((qh_byte & 3) as i32) << 4) - 32;
                    let q2 = ((ql[l + 32] & 0x0f) as i32 | (((qh_byte >> 2) & 3) as i32) << 4) - 32;
                    let q3 = ((ql[l] >> 4) as i32 | (((qh_byte >> 4) & 3) as i32) << 4) - 32;
                    let q4 = ((ql[l + 32] >> 4) as i32 | (((qh_byte >> 6) & 3) as i32) << 4) - 32;

                    let offset = input_base + n * 128 + l;
                    sum += d * scales[is] as i8 as f32 * q1 as f32 * input[offset];
                    sum += d * scales[is + 2] as i8 as f32 * q2 as f32 * input[offset + 32];
                    sum += d * scales[is + 4] as i8 as f32 * q3 as f32 * input[offset + 64];
                    sum += d * scales[is + 6] as i8 as f32 * q4 as f32 * input[offset + 96];
                }
            }
        }
        out.push(sum);
    }
    Ok(out)
}

pub fn matvec_f32(
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, MatvecError> {
    if rows == 0 || cols == 0 {
        return Err(MatvecError::InvalidShape("rows and cols must be non-zero"));
    }
    if input.len() != cols {
        return Err(MatvecError::InputLength {
            expected: cols,
            actual: input.len(),
        });
    }
    let expected = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(4))
        .ok_or(MatvecError::IntegerOverflow)?;
    if weights.len() != expected {
        return Err(MatvecError::WeightLength {
            expected,
            actual: weights.len(),
        });
    }
    let mut out = Vec::with_capacity(rows);
    for row in 0..rows {
        let row_bytes = &weights[row * cols * 4..(row + 1) * cols * 4];
        let sum = if simd::is_enabled() {
            simd::dot_f32_le_bytes(row_bytes, input)
        } else {
            let mut sum = 0.0f32;
            for (col, input_value) in input.iter().copied().enumerate() {
                let offset = col * 4;
                let value = f32::from_le_bytes([
                    row_bytes[offset],
                    row_bytes[offset + 1],
                    row_bytes[offset + 2],
                    row_bytes[offset + 3],
                ]);
                sum += value * input_value;
            }
            sum
        };
        out.push(sum);
    }
    Ok(out)
}

pub fn matvec_bf16(
    weights: &[u8],
    rows: usize,
    cols: usize,
    input: &[f32],
) -> Result<Vec<f32>, MatvecError> {
    if rows == 0 || cols == 0 {
        return Err(MatvecError::InvalidShape("rows and cols must be non-zero"));
    }
    if input.len() != cols {
        return Err(MatvecError::InputLength {
            expected: cols,
            actual: input.len(),
        });
    }
    let expected = rows
        .checked_mul(cols)
        .and_then(|n| n.checked_mul(2))
        .ok_or(MatvecError::IntegerOverflow)?;
    if weights.len() != expected {
        return Err(MatvecError::WeightLength {
            expected,
            actual: weights.len(),
        });
    }
    let mut out = Vec::with_capacity(rows);
    let mut scratch = if simd::is_enabled() {
        vec![0.0f32; cols]
    } else {
        Vec::new()
    };
    for row in 0..rows {
        let sum = if simd::is_enabled() {
            for (col, value) in scratch.iter_mut().enumerate() {
                let offset = (row * cols + col) * 2;
                let bits = u16::from_le_bytes([weights[offset], weights[offset + 1]]);
                *value = f32::from_bits((bits as u32) << 16);
            }
            simd::dot(&scratch, input)
        } else {
            let mut sum = 0.0f32;
            for (col, input_value) in input.iter().copied().enumerate() {
                let offset = (row * cols + col) * 2;
                let bits = u16::from_le_bytes([weights[offset], weights[offset + 1]]);
                sum += f32::from_bits((bits as u32) << 16) * input_value;
            }
            sum
        };
        out.push(sum);
    }
    Ok(out)
}
