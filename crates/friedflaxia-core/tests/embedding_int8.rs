use friedflaxia_core::ops::matryoshka_truncate;
use friedflaxia_core::quant::{dequantize_int8, dot_int8, quantize_int8, score_int8};

fn assert_close(actual: f32, expected: f32, tolerance: f32) {
    assert!(
        (actual - expected).abs() <= tolerance,
        "expected {expected}, got {actual}"
    );
}

#[test]
fn quantize_uses_the_max_abs_scale_and_roundtrips() {
    let values = [0.5f32, -1.0, 0.25, 0.0];
    let q = quantize_int8(&values);

    assert_eq!(q.dims, 4);
    assert_eq!(q.data.len(), 4);
    assert_close(q.scale, 1.0 / 127.0, 1e-9);
    assert_eq!(q.data[1], -127);
    assert!(q.data.iter().all(|value| (-127..=127).contains(value)));

    let back = dequantize_int8(&q);
    for (actual, expected) in back.iter().zip(&values) {
        assert!((actual - expected).abs() <= q.scale / 2.0 + 1e-6);
    }

    let norm = values.iter().map(|value| value * value).sum::<f32>().sqrt();
    assert_close(q.norm, norm, 1e-6);
}

#[test]
fn zero_vector_stays_representable() {
    let q = quantize_int8(&[0.0, 0.0, 0.0]);
    assert_eq!(q.scale, 1.0);
    assert_eq!(q.data, vec![0i8, 0, 0]);
    assert_eq!(q.norm, 0.0);
}

#[test]
fn dot_product_accumulates_in_i64() {
    let a = [127i8, -127, 1];
    let b = [127i8, 127, 2];
    assert_eq!(dot_int8(&a, &b), 2);

    let long_a = vec![127i8; 512];
    let long_b = vec![127i8; 512];
    assert_eq!(dot_int8(&long_a, &long_b), 512 * 127 * 127);
}

#[test]
fn score_preserves_ranking_order() {
    let query = quantize_int8(&[1.0, 0.0, 0.0]);
    let near = quantize_int8(&[0.9, 0.1, 0.0]);
    let far = quantize_int8(&[0.0, 1.0, 0.0]);
    assert!(score_int8(&query, &near) > score_int8(&query, &far));
}

#[test]
fn matryoshka_truncate_keeps_the_prefix_and_renormalizes() {
    let values = [3.0f32, 4.0, 12.0];
    let out = matryoshka_truncate(&values, 2);

    assert_eq!(out.len(), 2);
    assert_close(out[0], 0.6, 1e-6);
    assert_close(out[1], 0.8, 1e-6);

    let norm = out.iter().map(|value| value * value).sum::<f32>().sqrt();
    assert_close(norm, 1.0, 1e-6);

    assert!(matryoshka_truncate(&values, 0).is_empty());
    assert!(matryoshka_truncate(&values, 4).is_empty());
}
