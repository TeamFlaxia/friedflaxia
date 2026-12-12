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
pub async fn matmul(tensor: TensorView<'_>, input: &[f32], n_tokens: usize) -> Option<Vec<f32>> {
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
        let handled =
            imp::matmul_group(&descriptors, input.as_ptr() as usize, input.len(), n_tokens).await;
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

/// Run a whole SwiGLU feed-forward block on the GPU with one readback:
/// `gate`/`up` projections, `silu(gate) * up`, the `down` projection, and the
/// result copied back. Returns false when the backend cannot run it.
pub async fn ffn(
    gate: TensorView<'_>,
    up: TensorView<'_>,
    down: TensorView<'_>,
    input: &[f32],
    n_tokens: usize,
    out: &mut [f32],
) -> bool {
    #[cfg(target_arch = "wasm32")]
    {
        if !imp::is_available() || n_tokens == 0 {
            return false;
        }
        let cols = gate.cols();
        if input.len() != n_tokens * cols || up.cols() != cols || down.cols() != gate.rows() {
            return false;
        }
        if out.len() != n_tokens * down.rows() {
            return false;
        }
        for tensor in [gate, up, down] {
            if !matches!(tensor.info.tensor_type, crate::gguf::TensorType::Q8_0) {
                return false;
            }
        }
        let items = [
            (
                gate.info.name.clone(),
                gate.bytes.as_ptr() as usize,
                gate.bytes.len(),
                gate.rows(),
                cols,
            ),
            (
                up.info.name.clone(),
                up.bytes.as_ptr() as usize,
                up.bytes.len(),
                up.rows(),
                cols,
            ),
            (
                down.info.name.clone(),
                down.bytes.as_ptr() as usize,
                down.bytes.len(),
                down.rows(),
                down.cols(),
            ),
        ];
        imp::ffn(
            &items,
            input.as_ptr() as usize,
            n_tokens,
            out.as_mut_ptr() as usize,
            out.len(),
        )
        .await
    }
    #[cfg(not(target_arch = "wasm32"))]
    {
        let _ = (gate, up, down, input, n_tokens, out);
        false
    }
}

/// Create a GPU-resident buffer handle; `None` when no backend is installed.
#[cfg(target_arch = "wasm32")]
pub fn handle_new(bytes: usize) -> Option<u32> {
    imp::call0_u32("handleNew", bytes).map(|v| v as u32)
}
/// Release a GPU-resident handle.
#[cfg(target_arch = "wasm32")]
pub fn handle_release(id: u32) {
    let _ = imp::call0_bool("handleRelease", id as usize);
}
/// Copy wasm memory into a GPU-resident handle (no wait).
#[cfg(target_arch = "wasm32")]
pub fn upload_handle(src: usize, bytes: usize, id: u32) -> bool {
    imp::call3_bool("uploadHandle", src, bytes, id)
}
/// Read a GPU-resident handle back into wasm memory (one wait).
#[cfg(target_arch = "wasm32")]
pub async fn read_handle(id: u32, bytes: usize, dst: usize) -> bool {
    imp::read_handle(id, bytes, dst).await
}

/// `matmul` into a GPU-resident handle; no readback, no wait.
#[cfg(target_arch = "wasm32")]
pub fn matmul_into(
    tensor: TensorView<'_>,
    src_handle: u32,
    n_tokens: usize,
    dst_handle: u32,
    total_rows: usize,
    row_base: usize,
) -> bool {
    if !imp::is_available() {
        return false;
    }
    imp::matmul_into(
        &tensor.info.name,
        tensor.bytes.as_ptr() as usize,
        tensor.bytes.len(),
        tensor.rows(),
        tensor.cols(),
        src_handle,
        n_tokens,
        dst_handle,
        total_rows,
        row_base,
    )
}

/// GPU GatedDeltaNet recurrence over a full token window.
#[cfg(target_arch = "wasm32")]
#[allow(clippy::too_many_arguments)]
pub async fn gdn(
    q: *const f32,
    k: *const f32,
    v: *const f32,
    beta: *const f32,
    g: *const f32,
    z: *const f32,
    norm: *const f32,
    state: *const f32,
    tokens: usize,
    heads: usize,
    out: *mut f32,
    state_out: *mut f32,
) -> bool {
    imp::gdn(
        q as usize,
        k as usize,
        v as usize,
        beta as usize,
        g as usize,
        z as usize,
        norm as usize,
        state as usize,
        tokens,
        heads,
        out as usize,
        state_out as usize,
    )
    .await
}

/// GPU top-k over a GPU-resident `[tokens][vocab]` logits handle.
#[cfg(target_arch = "wasm32")]
pub async fn topk(
    logits_handle: u32,
    vocab: usize,
    tokens: usize,
    k: usize,
    ids: &mut [u32],
    scores: &mut [f32],
    stats: &mut [f32],
) -> bool {
    if k > 8 || ids.len() < tokens * 8 || scores.len() < tokens * 8 || stats.len() < tokens * 2 {
        return false;
    }
    imp::topk(
        logits_handle,
        vocab,
        tokens,
        k,
        ids.as_mut_ptr() as usize,
        scores.as_mut_ptr() as usize,
        stats.as_mut_ptr() as usize,
    )
    .await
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

    pub async fn ffn(
        items: &[(String, usize, usize, usize, usize)],
        acts: usize,
        tokens: usize,
        out: usize,
        out_len: usize,
    ) -> bool {
        let Some((backend, func)) = BACKEND.with(|slot| {
            let backend = slot.borrow().clone()?;
            let func = Reflect::get(&backend, &JsValue::from_str("ffnChain"))
                .ok()?
                .dyn_into::<Function>()
                .ok()?;
            Some((backend, func))
        }) else {
            return false;
        };
        let array = Array::new();
        for (key, weights, weight_bytes, rows, cols) in items {
            let item = Array::new();
            item.push(&JsValue::from_str(key));
            item.push(&JsValue::from_f64(*weights as f64));
            item.push(&JsValue::from_f64(*weight_bytes as f64));
            item.push(&JsValue::from_f64(*rows as f64));
            item.push(&JsValue::from_f64(*cols as f64));
            array.push(&item);
        }
        let args = Array::new();
        args.push(&array);
        args.push(&JsValue::from_f64(acts as f64));
        args.push(&JsValue::from_f64(tokens as f64));
        args.push(&JsValue::from_f64(out as f64));
        args.push(&JsValue::from_f64((out_len * 4) as f64));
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

    pub fn call0_u32(name: &str, arg: usize) -> Option<f64> {
        let backend = BACKEND.with(|slot| slot.borrow().clone())?;
        let func = Reflect::get(&backend, &JsValue::from_str(name))
            .ok()?
            .dyn_into::<Function>()
            .ok()?;
        let args = Array::new();
        args.push(&JsValue::from_f64(arg as f64));
        func.apply(&backend, &args).ok()?.as_f64()
    }

    pub fn call0_bool(name: &str, arg: usize) -> Option<bool> {
        let backend = BACKEND.with(|slot| slot.borrow().clone())?;
        let func = Reflect::get(&backend, &JsValue::from_str(name))
            .ok()?
            .dyn_into::<Function>()
            .ok()?;
        let args = Array::new();
        args.push(&JsValue::from_f64(arg as f64));
        func.apply(&backend, &args).ok()?.as_bool()
    }

    pub fn call3_bool(name: &str, a: usize, b: usize, c: u32) -> bool {
        let Some(backend) = BACKEND.with(|slot| slot.borrow().clone()) else {
            return false;
        };
        let func = match Reflect::get(&backend, &JsValue::from_str(name))
            .ok()
            .and_then(|f| f.dyn_into::<Function>().ok())
        {
            Some(f) => f,
            None => return false,
        };
        let args = Array::new();
        args.push(&JsValue::from_f64(a as f64));
        args.push(&JsValue::from_f64(b as f64));
        args.push(&JsValue::from_f64(c as f64));
        func.apply(&backend, &args)
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn matmul_into(
        key: &str,
        weights: usize,
        weight_bytes: usize,
        rows: usize,
        cols: usize,
        src: u32,
        tokens: usize,
        dst: u32,
        total_rows: usize,
        row_base: usize,
    ) -> bool {
        let Some(backend) = BACKEND.with(|slot| slot.borrow().clone()) else {
            return false;
        };
        let func = match Reflect::get(&backend, &JsValue::from_str("matmulInto"))
            .ok()
            .and_then(|f| f.dyn_into::<Function>().ok())
        {
            Some(f) => f,
            None => return false,
        };
        let args = Array::new();
        args.push(&JsValue::from_str(key));
        args.push(&JsValue::from_f64(weights as f64));
        args.push(&JsValue::from_f64(weight_bytes as f64));
        args.push(&JsValue::from_f64(rows as f64));
        args.push(&JsValue::from_f64(cols as f64));
        args.push(&JsValue::from_f64(src as f64));
        args.push(&JsValue::from_f64(tokens as f64));
        args.push(&JsValue::from_f64(dst as f64));
        args.push(&JsValue::from_f64(total_rows as f64));
        args.push(&JsValue::from_f64(row_base as f64));
        args.push(&JsValue::from_f64(0.0));
        func.apply(&backend, &args)
            .ok()
            .and_then(|v| v.as_bool())
            .unwrap_or(false)
    }

    #[allow(clippy::too_many_arguments)]
    pub async fn gdn(
        q: usize,
        k: usize,
        v: usize,
        beta: usize,
        g: usize,
        z: usize,
        norm: usize,
        state: usize,
        tokens: usize,
        heads: usize,
        out: usize,
        state_out: usize,
    ) -> bool {
        let Some((backend, func)) = BACKEND.with(|slot| {
            let backend = slot.borrow().clone()?;
            let func = Reflect::get(&backend, &JsValue::from_str("gdn"))
                .ok()?
                .dyn_into::<Function>()
                .ok()?;
            Some((backend, func))
        }) else {
            return false;
        };
        let args = Array::new();
        for value in [
            q as f64,
            k as f64,
            v as f64,
            beta as f64,
            g as f64,
            z as f64,
            norm as f64,
            state as f64,
            tokens as f64,
            heads as f64,
            out as f64,
            state_out as f64,
        ] {
            args.push(&JsValue::from_f64(value));
        }
        let Ok(result) = func.apply(&backend, &args) else {
            return false;
        };
        let Ok(promise) = result.dyn_into::<Promise>() else {
            return false;
        };
        matches!(JsFuture::from(promise).await, Ok(v) if v.as_bool().unwrap_or(false))
    }

    pub async fn topk(
        logits: u32,
        vocab: usize,
        tokens: usize,
        k: usize,
        ids: usize,
        scores: usize,
        stats: usize,
    ) -> bool {
        let Some((backend, func)) = BACKEND.with(|slot| {
            let backend = slot.borrow().clone()?;
            let func = Reflect::get(&backend, &JsValue::from_str("topk"))
                .ok()?
                .dyn_into::<Function>()
                .ok()?;
            Some((backend, func))
        }) else {
            return false;
        };
        let args = Array::new();
        for v in [
            logits as f64,
            vocab as f64,
            tokens as f64,
            k as f64,
            ids as f64,
            scores as f64,
            stats as f64,
        ] {
            args.push(&JsValue::from_f64(v));
        }
        let Ok(result) = func.apply(&backend, &args) else {
            return false;
        };
        let Ok(promise) = result.dyn_into::<Promise>() else {
            return false;
        };
        matches!(JsFuture::from(promise).await, Ok(v) if v.as_bool().unwrap_or(false))
    }

    pub async fn read_handle(id: u32, bytes: usize, dst: usize) -> bool {
        let Some((backend, func)) = BACKEND.with(|slot| {
            let backend = slot.borrow().clone()?;
            let func = Reflect::get(&backend, &JsValue::from_str("readHandle"))
                .ok()?
                .dyn_into::<Function>()
                .ok()?;
            Some((backend, func))
        }) else {
            return false;
        };
        let args = Array::new();
        args.push(&JsValue::from_f64(id as f64));
        args.push(&JsValue::from_f64(bytes as f64));
        args.push(&JsValue::from_f64(dst as f64));
        let Ok(result) = func.apply(&backend, &args) else {
            return false;
        };
        let Ok(promise) = result.dyn_into::<Promise>() else {
            return false;
        };
        matches!(JsFuture::from(promise).await, Ok(v) if v.as_bool().unwrap_or(false))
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
