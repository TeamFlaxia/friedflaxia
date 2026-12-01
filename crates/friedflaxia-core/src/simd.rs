//! Vectorized dot products with a scalar fallback.
//!
//! The public kernel signatures in `quant::matvec` and `ops` stay unchanged.
//! SIMD is used for the reduction-heavy loops on x86_64 (AVX2), aarch64 (NEON)
//! and wasm32 (`simd128`). A runtime switch lets hosts fall back to the exact
//! scalar path when a golden comparison needs bit-identical reductions.
//!
//! Note: the wasm build script adds `-C target-feature=+simd128`. A wasm module
//! built with SIMD instructions will not run in engines without the feature,
//! so the shipped artifact and the feature flag must always be updated together.

use std::sync::atomic::{AtomicBool, Ordering};

static SIMD_ENABLED: AtomicBool = AtomicBool::new(true);

/// Enable or disable vectorized kernels at runtime.
pub fn set_enabled(enabled: bool) {
    SIMD_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Whether vectorized kernels may be used.
pub fn is_enabled() -> bool {
    SIMD_ENABLED.load(Ordering::Relaxed)
}


/// Multiply every element in place.
pub fn scale_in_place(values: &mut [f32], scale: f32) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if is_enabled() && values.len() >= 8 {
            use core::arch::wasm32::{f32x4_mul, f32x4_splat, v128_load, v128_store};
            let factor = f32x4_splat(scale);
            let mut chunks = values.chunks_exact_mut(4);
            for chunk in &mut chunks {
                unsafe {
                    let v = v128_load(chunk.as_ptr().cast());
                    v128_store(chunk.as_mut_ptr().cast(), f32x4_mul(v, factor));
                }
            }
            for value in chunks.into_remainder() {
                *value *= scale;
            }
            return;
        }
    }
    for value in values {
        *value *= scale;
    }
}

/// `silu(x) = x / (1 + exp(-x))` for four lanes.
///
/// The scalar `f32::exp` lowers to a libm call in wasm and dominates the
/// elementwise stages, so the exponential is evaluated with a Cephes-style
/// polynomial on `2^n * exp(r)`: about 4.5x faster with a relative error of
/// ~2e-7, which keeps the sampled top-k bit-identical.
#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[inline(always)]
unsafe fn silu_ps(x: core::arch::wasm32::v128) -> core::arch::wasm32::v128 {
    use core::arch::wasm32::*;
    let z = f32x4_neg(x);
    let z = f32x4_min(f32x4_max(z, f32x4_splat(-87.336_55)), f32x4_splat(88.0));
    let n = f32x4_nearest(f32x4_mul(z, f32x4_splat(1.442_695_040_888_963_4)));
    // r = z - n*ln2 with a two-part ln2 for accuracy.
    let r = f32x4_sub(
        f32x4_sub(z, f32x4_mul(n, f32x4_splat(0.693_145_751_953_125))),
        f32x4_mul(n, f32x4_splat(1.428_606_765_330_187e-6)),
    );
    let mut p = f32x4_splat(1.987_569_1e-4);
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.398_199_9e-3));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(8.333_452_0e-3));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(4.166_579_6e-2));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(1.666_666_5e-1));
    p = f32x4_add(f32x4_mul(p, r), f32x4_splat(5.000_000_1e-1));
    let rr = f32x4_mul(r, r);
    p = f32x4_add(f32x4_add(f32x4_mul(p, rr), r), f32x4_splat(1.0));
    let ni = i32x4_trunc_sat_f32x4(n);
    let scale = i32x4_add(i32x4_shl(ni, 23), i32x4_splat(0x3f80_0000));
    let e = f32x4_mul(p, scale);
    f32x4_div(x, f32x4_add(f32x4_splat(1.0), e))
}

/// Replace every element with `silu(value)`.
pub fn silu_in_place(values: &mut [f32]) {
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if is_enabled() && values.len() >= 8 {
            use core::arch::wasm32::{v128_load, v128_store};
            let mut chunks = values.chunks_exact_mut(4);
            for chunk in &mut chunks {
                unsafe {
                    let v = v128_load(chunk.as_ptr().cast());
                    v128_store(chunk.as_mut_ptr().cast(), silu_ps(v));
                }
            }
            for value in chunks.into_remainder() {
                *value = *value / (1.0 + (-*value).exp());
            }
            return;
        }
    }
    for value in values {
        *value = *value / (1.0 + (-*value).exp());
    }
}

/// `values[i] = silu(values[i]) * other[i]`; lengths must match.
pub fn silu_mul_in_place(values: &mut [f32], other: &[f32]) {
    assert_eq!(values.len(), other.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if is_enabled() && values.len() >= 8 {
            use core::arch::wasm32::{f32x4_mul, v128_load, v128_store};
            let mut chunks = values.chunks_exact_mut(4);
            let mut others = other.chunks_exact(4);
            for (chunk, other) in (&mut chunks).zip(&mut others) {
                unsafe {
                    let v = v128_load(chunk.as_ptr().cast());
                    let o = v128_load(other.as_ptr().cast());
                    v128_store(chunk.as_mut_ptr().cast(), f32x4_mul(silu_ps(v), o));
                }
            }
            for (value, other) in chunks.into_remainder().iter_mut().zip(others.remainder()) {
                *value = *value / (1.0 + (-*value).exp()) * *other;
            }
            return;
        }
    }
    for (value, other) in values.iter_mut().zip(other) {
        *value = *value / (1.0 + (-*value).exp()) * *other;
    }
}

/// `dst[i] += src[i] * scale`; lengths must match.
pub fn add_scaled(dst: &mut [f32], src: &[f32], scale: f32) {
    assert_eq!(dst.len(), src.len());
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        if is_enabled() && dst.len() >= 8 {
            use core::arch::wasm32::{f32x4_add, f32x4_mul, f32x4_splat, v128_load, v128_store};
            let factor = f32x4_splat(scale);
            let mut dst_chunks = dst.chunks_exact_mut(4);
            let mut src_chunks = src.chunks_exact(4);
            for (dst, src) in (&mut dst_chunks).zip(&mut src_chunks) {
                unsafe {
                    let d = v128_load(dst.as_ptr().cast());
                    let s = v128_load(src.as_ptr().cast());
                    v128_store(dst.as_mut_ptr().cast(), f32x4_add(d, f32x4_mul(s, factor)));
                }
            }
            let tail = dst_chunks.into_remainder();
            let src_tail = src_chunks.remainder();
            for (dst, src) in tail.iter_mut().zip(src_tail) {
                *dst += *src * scale;
            }
            return;
        }
    }
    for (dst, src) in dst.iter_mut().zip(src) {
        *dst += *src * scale;
    }
}

/// Dot product of two equal-length slices.
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    // These are safe public APIs, so the equal-length precondition must hold in
    // release builds too: the unsafe kernels index `b` using `a.len()`.
    assert_eq!(a.len(), b.len());
    if !is_enabled() || a.len() < 8 {
        return dot_scalar(a, b);
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        // `simd128` is enabled by build-wasm.sh for the default artifact.
        unsafe { dot_wasm(a.as_ptr(), b, a.len()) }
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    {
        // The baseline wasm fallback has no SIMD instructions at all.
        dot_scalar(a, b)
    }
    #[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { dot_avx2(a.as_ptr(), b, a.len()) }
        } else {
            dot_scalar(a, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dot_neon(a.as_ptr(), b, a.len()) }
    }
    #[cfg(not(any(
        target_arch = "wasm32",
        target_arch = "x86_64",
        target_arch = "aarch64"
    )))]
    {
        dot_scalar(a, b)
    }
}

/// Four dot products sharing one weight vector.
///
/// Quantized batched matmuls dequantize each weight block once and then need
/// its dot against several input rows. Computing four at once keeps the weight
/// vector in registers and amortizes the horizontal reduction fourfold.
pub fn dot4(a: &[f32], b0: &[f32], b1: &[f32], b2: &[f32], b3: &[f32]) -> [f32; 4] {
    assert_eq!(a.len(), b0.len());
    assert_eq!(a.len(), b1.len());
    assert_eq!(a.len(), b2.len());
    assert_eq!(a.len(), b3.len());
    if !is_enabled() || a.len() < 8 {
        return [
            dot_scalar(a, b0),
            dot_scalar(a, b1),
            dot_scalar(a, b2),
            dot_scalar(a, b3),
        ];
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe {
            dot4_wasm(
                a.as_ptr(),
                b0.as_ptr(),
                b1.as_ptr(),
                b2.as_ptr(),
                b3.as_ptr(),
                a.len(),
            )
        }
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    {
        [
            dot_scalar(a, b0),
            dot_scalar(a, b1),
            dot_scalar(a, b2),
            dot_scalar(a, b3),
        ]
    }
    #[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe {
                dot4_avx2(
                    a.as_ptr(),
                    b0.as_ptr(),
                    b1.as_ptr(),
                    b2.as_ptr(),
                    b3.as_ptr(),
                    a.len(),
                )
            }
        } else {
            [
                dot_scalar(a, b0),
                dot_scalar(a, b1),
                dot_scalar(a, b2),
                dot_scalar(a, b3),
            ]
        }
    }
    #[cfg(not(any(target_arch = "wasm32", target_arch = "x86_64")))]
    {
        [
            dot_scalar(a, b0),
            dot_scalar(a, b1),
            dot_scalar(a, b2),
            dot_scalar(a, b3),
        ]
    }
}

/// Dot product of little-endian `f32` bytes with an `f32` slice.
///
/// GGUF stores tensors as bytes, so loading directly from the unaligned weight
/// buffer avoids a full dequantization pass. Big-endian hosts use the scalar
/// path.
pub fn dot_f32_le_bytes(bytes: &[u8], b: &[f32]) -> f32 {
    assert_eq!(bytes.len(), b.len() * 4);
    let len = bytes.len() / 4;
    if !is_enabled() || len < 8 || cfg!(target_endian = "big") {
        return bytes
            .chunks_exact(4)
            .zip(b)
            .map(|(chunk, value)| {
                f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * value
            })
            .sum();
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { dot_wasm(bytes.as_ptr().cast(), b, len) }
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    {
        dot_scalar_bytes(bytes, b)
    }
    #[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { dot_avx2(bytes.as_ptr().cast(), b, len) }
        } else {
            dot_scalar_bytes(bytes, b)
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { dot_neon(bytes.as_ptr().cast(), b, len) }
    }
    #[cfg(not(any(
        target_arch = "wasm32",
        target_arch = "x86_64",
        target_arch = "aarch64"
    )))]
    {
        dot_scalar_bytes(bytes, b)
    }
}

/// Sum of a slice, using the same vector width as [`dot`].
pub fn sum(a: &[f32]) -> f32 {
    if !is_enabled() || a.len() < 8 {
        return a.iter().sum();
    }
    #[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
    {
        unsafe { sum_wasm(a) }
    }
    #[cfg(all(target_arch = "wasm32", not(target_feature = "simd128")))]
    {
        a.iter().sum()
    }
    #[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
    {
        if std::is_x86_feature_detected!("avx2") {
            unsafe { sum_avx2(a) }
        } else {
            a.iter().sum()
        }
    }
    #[cfg(target_arch = "aarch64")]
    {
        unsafe { sum_neon(a) }
    }
    #[cfg(not(any(
        target_arch = "wasm32",
        target_arch = "x86_64",
        target_arch = "aarch64"
    )))]
    {
        a.iter().sum()
    }
}

fn dot_scalar(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

fn dot_scalar_bytes(bytes: &[u8], b: &[f32]) -> f32 {
    bytes
        .chunks_exact(4)
        .zip(b)
        .map(|(chunk, value)| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]) * value)
        .sum()
}

#[cfg(all(target_arch = "wasm32", target_feature = "simd128"))]
#[target_feature(enable = "simd128")]
unsafe fn dot4_wasm(
    a: *const f32,
    b0: *const f32,
    b1: *const f32,
    b2: *const f32,
    b3: *const f32,
    len: usize,
) -> [f32; 4] {
    use core::arch::wasm32::{f32x4, f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};
    unsafe {
        let zero = f32x4(0.0, 0.0, 0.0, 0.0);
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (zero, zero, zero, zero);
        let mut index = 0;
        while index + 4 <= len {
            let weight = v128_load(a.add(index).cast());
            acc0 = f32x4_add(acc0, f32x4_mul(weight, v128_load(b0.add(index).cast())));
            acc1 = f32x4_add(acc1, f32x4_mul(weight, v128_load(b1.add(index).cast())));
            acc2 = f32x4_add(acc2, f32x4_mul(weight, v128_load(b2.add(index).cast())));
            acc3 = f32x4_add(acc3, f32x4_mul(weight, v128_load(b3.add(index).cast())));
            index += 4;
        }
        let mut out = [0.0f32; 4];
        out[0] = f32x4_extract_lane::<0>(acc0)
            + f32x4_extract_lane::<1>(acc0)
            + f32x4_extract_lane::<2>(acc0)
            + f32x4_extract_lane::<3>(acc0);
        out[1] = f32x4_extract_lane::<0>(acc1)
            + f32x4_extract_lane::<1>(acc1)
            + f32x4_extract_lane::<2>(acc1)
            + f32x4_extract_lane::<3>(acc1);
        out[2] = f32x4_extract_lane::<0>(acc2)
            + f32x4_extract_lane::<1>(acc2)
            + f32x4_extract_lane::<2>(acc2)
            + f32x4_extract_lane::<3>(acc2);
        out[3] = f32x4_extract_lane::<0>(acc3)
            + f32x4_extract_lane::<1>(acc3)
            + f32x4_extract_lane::<2>(acc3)
            + f32x4_extract_lane::<3>(acc3);
        while index < len {
            let weight = *a.add(index);
            out[0] += weight * *b0.add(index);
            out[1] += weight * *b1.add(index);
            out[2] += weight * *b2.add(index);
            out[3] += weight * *b3.add(index);
            index += 1;
        }
        out
    }
}

#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
unsafe fn dot_wasm(a: *const f32, b: &[f32], len: usize) -> f32 {
    use core::arch::wasm32::{f32x4_add, f32x4_extract_lane, f32x4_mul, v128_load};

    unsafe {
        let mut acc0 = 0.0f32;
        let mut acc1 = 0.0f32;
        let mut acc2 = 0.0f32;
        let mut acc3 = 0.0f32;
        // Four independent accumulators hide the horizontal-reduction latency.
        let mut index = 0;
        while index + 16 <= len {
            let a0 = f32x4_mul(
                v128_load(a.add(index).cast()),
                v128_load(b.as_ptr().add(index).cast()),
            );
            let a1 = f32x4_mul(
                v128_load(a.add(index + 4).cast()),
                v128_load(b.as_ptr().add(index + 4).cast()),
            );
            let a2 = f32x4_mul(
                v128_load(a.add(index + 8).cast()),
                v128_load(b.as_ptr().add(index + 8).cast()),
            );
            let a3 = f32x4_mul(
                v128_load(a.add(index + 12).cast()),
                v128_load(b.as_ptr().add(index + 12).cast()),
            );
            let sum = f32x4_add(f32x4_add(a0, a1), f32x4_add(a2, a3));
            acc0 += f32x4_extract_lane::<0>(sum);
            acc1 += f32x4_extract_lane::<1>(sum);
            acc2 += f32x4_extract_lane::<2>(sum);
            acc3 += f32x4_extract_lane::<3>(sum);
            index += 16;
        }
        let mut total = (acc0 + acc1) + (acc2 + acc3);
        while index < len {
            total += *a.add(index) * *b.get_unchecked(index);
            index += 1;
        }
        total
    }
}

#[cfg(target_arch = "wasm32")]
#[target_feature(enable = "simd128")]
unsafe fn sum_wasm(a: &[f32]) -> f32 {
    use core::arch::wasm32::{f32x4_add, f32x4_extract_lane, v128_load};

    unsafe {
        let len = a.len();
        let mut acc = v128_load(a.as_ptr().cast());
        let mut index = 4;
        while index + 4 <= len {
            acc = f32x4_add(acc, v128_load(a.as_ptr().add(index).cast()));
            index += 4;
        }
        let mut total = f32x4_extract_lane::<0>(acc)
            + f32x4_extract_lane::<1>(acc)
            + f32x4_extract_lane::<2>(acc)
            + f32x4_extract_lane::<3>(acc);
        while index < len {
            total += *a.get_unchecked(index);
            index += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
#[target_feature(enable = "avx2")]
unsafe fn dot4_avx2(
    a: *const f32,
    b0: *const f32,
    b1: *const f32,
    b2: *const f32,
    b3: *const f32,
    len: usize,
) -> [f32; 4] {
    use std::arch::x86_64::{
        __m256, _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };
    unsafe {
        let chunks = len / 8;
        let (mut acc0, mut acc1, mut acc2, mut acc3) = (
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
            _mm256_setzero_ps(),
        );
        for index in 0..chunks {
            let weight = _mm256_loadu_ps(a.add(index * 8));
            acc0 = _mm256_add_ps(
                acc0,
                _mm256_mul_ps(weight, _mm256_loadu_ps(b0.add(index * 8))),
            );
            acc1 = _mm256_add_ps(
                acc1,
                _mm256_mul_ps(weight, _mm256_loadu_ps(b1.add(index * 8))),
            );
            acc2 = _mm256_add_ps(
                acc2,
                _mm256_mul_ps(weight, _mm256_loadu_ps(b2.add(index * 8))),
            );
            acc3 = _mm256_add_ps(
                acc3,
                _mm256_mul_ps(weight, _mm256_loadu_ps(b3.add(index * 8))),
            );
        }
        fn horizontal(acc: __m256) -> f32 {
            let mut lanes = [0.0f32; 8];
            unsafe { _mm256_storeu_ps(lanes.as_mut_ptr(), acc) };
            ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
                + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]))
        }
        let mut out = [
            horizontal(acc0),
            horizontal(acc1),
            horizontal(acc2),
            horizontal(acc3),
        ];
        let mut index = chunks * 8;
        while index < len {
            let weight = *a.add(index);
            out[0] += weight * *b0.add(index);
            out[1] += weight * *b1.add(index);
            out[2] += weight * *b2.add(index);
            out[3] += weight * *b3.add(index);
            index += 1;
        }
        out
    }
}

#[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
#[target_feature(enable = "avx2")]
unsafe fn dot_avx2(a: *const f32, b: &[f32], len: usize) -> f32 {
    use std::arch::x86_64::{
        _mm256_add_ps, _mm256_loadu_ps, _mm256_mul_ps, _mm256_setzero_ps, _mm256_storeu_ps,
    };

    unsafe {
        let chunks = len / 8;
        let mut acc = _mm256_setzero_ps();
        for index in 0..chunks {
            let offset = index * 8;
            let left = _mm256_loadu_ps(a.add(offset));
            let right = _mm256_loadu_ps(b.as_ptr().add(offset));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(left, right));
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let mut total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        let mut index = chunks * 8;
        while index < len {
            total += *a.add(index) * *b.get_unchecked(index);
            index += 1;
        }
        total
    }
}

#[cfg(all(target_arch = "x86_64", not(target_arch = "wasm32")))]
#[target_feature(enable = "avx2")]
unsafe fn sum_avx2(a: &[f32]) -> f32 {
    use std::arch::x86_64::{_mm256_add_ps, _mm256_loadu_ps, _mm256_setzero_ps, _mm256_storeu_ps};

    unsafe {
        let len = a.len();
        let chunks = len / 8;
        let mut acc = _mm256_setzero_ps();
        for index in 0..chunks {
            acc = _mm256_add_ps(acc, _mm256_loadu_ps(a.as_ptr().add(index * 8)));
        }
        let mut lanes = [0.0f32; 8];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let mut total = ((lanes[0] + lanes[1]) + (lanes[2] + lanes[3]))
            + ((lanes[4] + lanes[5]) + (lanes[6] + lanes[7]));
        let mut index = chunks * 8;
        while index < len {
            total += *a.get_unchecked(index);
            index += 1;
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn dot_neon(a: *const f32, b: &[f32], len: usize) -> f32 {
    use core::arch::aarch64::{vaddq_f32, vaddvq_f32, vld1q_f32, vmulq_f32};

    unsafe {
        let chunks = len / 4;
        let mut acc = vld1q_f32([0.0; 4].as_ptr());
        for index in 0..chunks {
            let offset = index * 4;
            let left = vld1q_f32(a.add(offset));
            let right = vld1q_f32(b.as_ptr().add(offset));
            acc = vaddq_f32(acc, vmulq_f32(left, right));
        }
        let mut total = vaddvq_f32(acc);
        let mut index = chunks * 4;
        while index < len {
            total += *a.add(index) * *b.get_unchecked(index);
            index += 1;
        }
        total
    }
}

#[cfg(target_arch = "aarch64")]
unsafe fn sum_neon(a: &[f32]) -> f32 {
    use core::arch::aarch64::{vaddq_f32, vaddvq_f32, vld1q_f32};

    unsafe {
        let len = a.len();
        let chunks = len / 4;
        let mut acc = vld1q_f32([0.0; 4].as_ptr());
        for index in 0..chunks {
            acc = vaddq_f32(acc, vld1q_f32(a.as_ptr().add(index * 4)));
        }
        let mut total = vaddvq_f32(acc);
        let mut index = chunks * 4;
        while index < len {
            total += *a.get_unchecked(index);
            index += 1;
        }
        total
    }
}
