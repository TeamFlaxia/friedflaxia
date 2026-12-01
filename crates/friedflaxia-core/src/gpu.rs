//! Optional WebGPU acceleration for the Q8 matmuls.
//!
//! The forward pass is async so that a GPU backend can be awaited between
//! layers; when no backend is installed (every native build, and any browser
//! without WebGPU) the future resolves immediately and the caller keeps using
//! the wasm SIMD kernel. Correctness is preserved because the GPU kernel
//! accumulates in f32 from dequantized weights, which is at least as accurate
//! as the i16 activation path it replaces.

use crate::tensor::TensorView;

/// Whether a GPU backend has been installed by the host.
#[cfg(target_arch = "wasm32")]
pub fn is_available() -> bool {
    imp::is_available()
}

/// Native builds never install a backend.
#[cfg(not(target_arch = "wasm32"))]
pub fn is_available() -> bool {
    false
}

/// Install (or clear) the JS backend object.
///
/// The object must expose `matmul(key, wPtr, wBytes, rows, cols, actPtr,
/// tokens, outPtr) -> Promise<boolean>`, where the pointers are offsets into
/// the wasm linear memory and the promise resolves to whether the GPU handled
/// the call.
#[cfg(target_arch = "wasm32")]
pub fn set_backend(backend: Option<js_sys::Object>) {
    imp::set_backend(backend);
}

/// Try the GPU for one Q8 matmul.
///
/// Returns `None` when there is no backend, the tensor is not Q8_0, or the
/// backend declined (for example because the device ran out of memory), so
/// callers always fall back to the CPU kernel.
pub async fn matmul(
    tensor: TensorView<'_>,
    input: &[f32],
    n_tokens: usize,
) -> Option<Vec<f32>> {
    #[cfg(target_arch = "wasm32")]
    {
        if !imp::is_available() {
            return None;
        }
        if !matches!(tensor.info.tensor_type, crate::gguf::TensorType::Q8_0) {
            return None;
        }
        let rows = tensor.rows();
        let cols = tensor.cols();
        if rows == 0 || cols == 0 || n_tokens == 0 {
            return None;
        }
        if input.len() != n_tokens * cols {
            return None;
        }
        let mut out = vec![0.0f32; n_tokens * rows];
        let handled = imp::matmul(
            &tensor.info.name,
            tensor.bytes.as_ptr() as usize,
            tensor.bytes.len(),
            rows,
            cols,
            input.as_ptr() as usize,
            n_tokens,
            out.as_mut_ptr() as usize,
        )
        .await;
        if handled {
            return Some(out);
        }
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (tensor, input, n_tokens);
        None
    }
}

/// Try the GPU for several Q8 matmuls that share one activation matrix.
///
/// Independent projections of the same input (qkv/z/a/b, gate/up) are issued in
/// one submit with a single readback, which removes one full round trip per
/// extra tensor. Returns `None` when the group cannot run on the GPU, in which
/// case the caller falls back per tensor.
pub async fn matmul_group(
    tensors: &[TensorView<'_>],
    input: &[f32],
    n_tokens: usize,
) -> Option<Vec<Vec<f32>>> {
    #[cfg(target_arch = "wasm32")]
    {
        if !imp::is_available() || tensors.len() < 2 || n_tokens == 0 {
            return None;
        }
        let cols = tensors[0].cols();
        if input.len() != n_tokens * cols {
            return None;
        }
        let mut descriptors: Vec<(String, usize, usize, usize, usize, usize)> = Vec::new();
        let mut outs: Vec<Vec<f32>> = Vec::new();
        for tensor in tensors {
            if !matches!(tensor.info.tensor_type, crate::gguf::TensorType::Q8_0) {
                return None;
            }
            if tensor.cols() != cols {
                return None;
            }
            let rows = tensor.rows();
            if rows == 0 {
                return None;
            }
            outs.push(vec![0.0f32; n_tokens * rows]);
            descriptors.push((
                tensor.info.name.clone(),
                tensor.bytes.as_ptr() as usize,
                tensor.bytes.len(),
                rows,
                cols,
                0,
            ));
        }
        for (index, out) in outs.iter_mut().enumerate() {
            descriptors[index].5 = out.as_mut_ptr() as usize;
        }
        let handled = imp::matmul_group(
            &descriptors,
            input.as_ptr() as usize,
            input.len(),
            n_tokens,
        )
        .await;
        if handled {
            return Some(outs);
        }
        None
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (tensors, input, n_tokens);
        None
    }
}

#[cfg(target_arch = "wasm32")]
mod imp {
    use core::cell::RefCell;
    use js_sys::{Array, Function, Object, Promise, Reflect};
    use wasm_bindgen::JsCast;
    use wasm_bindgen::JsValue;
    use wasm_bindgen_futures::JsFuture;

    thread_local! {
        static BACKEND: RefCell<Option<Object>> = const { RefCell::new(None) };
    }

    pub fn is_available() -> bool {
        BACKEND.with(|slot| slot.borrow().is_some())
    }

    pub fn set_backend(backend: Option<Object>) {
        BACKEND.with(|slot| *slot.borrow_mut() = backend);
    }

    pub async fn matmul_group(
        items: &[(String, usize, usize, usize, usize, usize)],
        acts: usize,
        act_len: usize,
        tokens: usize,
    ) -> bool {
        let Some((backend, func)) = BACKEND.with(|slot| {
            let backend = slot.borrow().clone()?;
            let func = Reflect::get(&backend, &JsValue::from_str("matmulGroup"))
                .ok()?
                .dyn_into::<Function>()
                .ok()?;
            Some((backend, func))
        }) else {
            return false;
        };
        let array = Array::new();
        for (key, weights, weight_bytes, rows, cols, out) in items {
            let item = Array::new();
            item.push(&JsValue::from_str(key));
            item.push(&JsValue::from_f64(*weights as f64));
            item.push(&JsValue::from_f64(*weight_bytes as f64));
            item.push(&JsValue::from_f64(*rows as f64));
            item.push(&JsValue::from_f64(*cols as f64));
            item.push(&JsValue::from_f64(*out as f64));
            array.push(&item);
        }
        let args = Array::new();
        args.push(&array);
        args.push(&JsValue::from_f64(acts as f64));
        args.push(&JsValue::from_f64(act_len as f64));
        args.push(&JsValue::from_f64(tokens as f64));
        let Ok(result) = func.apply(&backend, &args) else {
            return false;
        };
        let direct = result.as_bool().unwrap_or(false);
        let Ok(promise) = result.dyn_into::<Promise>() else {
            return direct;
        };
        match JsFuture::from(promise).await {
            Ok(value) => value.as_bool().unwrap_or(false),
            Err(_) => false,
        }
    }

    pub async fn matmul(
        key: &str,
        weights: usize,
        weight_bytes: usize,
        rows: usize,
        cols: usize,
        acts: usize,
        tokens: usize,
        out: usize,
    ) -> bool {
        let Some((backend, func)) = BACKEND.with(|slot| {
            let backend = slot.borrow().clone()?;
            let func = Reflect::get(&backend, &JsValue::from_str("matmul"))
                .ok()?
                .dyn_into::<Function>()
                .ok()?;
            Some((backend, func))
        }) else {
            return false;
        };
        let args = Array::new();
        args.push(&JsValue::from_str(key));
        args.push(&JsValue::from_f64(weights as f64));
        args.push(&JsValue::from_f64(weight_bytes as f64));
        args.push(&JsValue::from_f64(rows as f64));
        args.push(&JsValue::from_f64(cols as f64));
        args.push(&JsValue::from_f64(acts as f64));
        args.push(&JsValue::from_f64(tokens as f64));
        args.push(&JsValue::from_f64(out as f64));
        // The call is synchronous up to the point it returns a promise; any
        // throw is treated as "declined" so the caller falls back.
        let Ok(result) = func.apply(&backend, &args) else {
            return false;
        };
        let direct = result.as_bool().unwrap_or(false);
        let Ok(promise) = result.dyn_into::<Promise>() else {
            return direct;
        };
        match JsFuture::from(promise).await {
            Ok(value) => value.as_bool().unwrap_or(false),
            Err(_) => false,
        }
    }
}
