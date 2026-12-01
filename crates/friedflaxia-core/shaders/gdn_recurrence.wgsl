// gdn.wgsl — Qwen3.5 causal GatedDeltaNet recurrence (RECURRENCE ONLY; no conv1d).
//
// Scope matches friedflaxia-core `gdn_forward_cached` minus the causal depthwise
// conv1d(kernel=4)+SiLU stage: inputs q/k/v are already-conved.
//
// Shapes (fixed): T=32, v_heads=16, kdim=vdim=128, k_heads==v_heads.
//   q_in:      T*H*KDIM       f32   (already-conved q; l2norm applied inside)
//   k_in:      T*H*KDIM       f32   (already-conved k; l2norm applied inside)
//   v_in:      T*H*VDIM       f32   (already-conved v)
//   beta_in:   T*H            f32   raw b; effective beta = 1/(1+exp(-b)) inside
//   g_in:      T*H            f32   already g=-exp(a_log)*softplus(...); decay=exp(g) inside
//   z_in:      T*H*VDIM       f32   gate for RMSNormGated silu
//   out_norm:  VDIM           f32   RMSNormGated weight (eps=1e-6)
//   state_init:H*KDIM*VDIM    f32   S[h][k_dim][v_dim]
//   out_buf:   T*H*VDIM       f32   output
//   state_out: H*KDIM*VDIM    f32   final state S_out[h][k_dim][v_dim] (also scratch)
//
// Per token t, per value head h (matching source order exactly):
//   l2norm q,k (x / max(sqrt(sum x^2),1e-6))
//   S *= exp(g)                                  [simd::scale_in_place]
//   predicted[v]  = sum_k S[k][v]*kn[k]          [simd::add_scaled, k ascending]
//   v_new[v]      = v[v] - predicted[v]
//   S[k][v]      += v_new[v] * (beta*kn[k])      [simd::add_scaled, k ascending]
//   readout[v]    = sum_k S[k][v]*qn[k] * 1/sqrt(kdim)   [k ascending]
//   out[v]        = rms_norm(readout, out_norm, 1e-6)[v] * silu(z[v])   [RMSNormGated]
//   silu(x)       = x / (1 + exp(-x))
//
// One invocation per value head (16 invocations). Sequential over t inside.
// No cross-invocation communication; each invocation owns disjoint regions of
// state_out[base..base+KDIM*VDIM] and out_buf[...h...]. No barriers required.
// Per-head state (128x128 f32 = 64 KiB) lives in global scratch, not registers.

const T: u32 = 32u;
const H: u32 = 16u;
const KDIM: u32 = 128u;
const VDIM: u32 = 128u;
const EPS: f32 = 1e-6;       // RMSNormGated eps
const L2_EPS: f32 = 1e-6;    // l2norm floor: max(norm, 1e-6)

@group(0) @binding(0) var<storage, read> q_in: array<f32>;
@group(0) @binding(1) var<storage, read> k_in: array<f32>;
@group(0) @binding(2) var<storage, read> v_in: array<f32>;
@group(0) @binding(3) var<storage, read> beta_in: array<f32>;
@group(0) @binding(4) var<storage, read> g_in: array<f32>;
@group(0) @binding(5) var<storage, read> z_in: array<f32>;
@group(0) @binding(6) var<storage, read> out_norm: array<f32>;
@group(0) @binding(7) var<storage, read> state_init: array<f32>;
@group(0) @binding(8) var<storage, read_write> out_buf: array<f32>;
@group(0) @binding(9) var<storage, read_write> state_out: array<f32>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

@compute @workgroup_size(1)
fn main(@builtin(global_invocation_id) gid: vec3<u32>) {
  let h = gid.x;
  if (h >= H) { return; }

  let base = h * KDIM * VDIM;     // state region for this head
  let state_len = KDIM * VDIM;    // 16384

  // Seed scratch state from state_init[h].
  for (var idx = 0u; idx < state_len; idx = idx + 1u) {
    state_out[base + idx] = state_init[base + idx];
  }

  let readout_scale = 1.0 / sqrt(f32(KDIM));   // 1/sqrt(kdim), NOT vdim

  // Per-invocation scratch vectors.
  var qn: array<f32, 128>;
  var kn: array<f32, 128>;
  var vnew: array<f32, 128>;
  var predicted: array<f32, 128>;
  var readout: array<f32, 128>;

  for (var t = 0u; t < T; t = t + 1u) {
    let q_base = (t * H + h) * KDIM;
    let k_base = (t * H + h) * KDIM;
    let v_base = (t * H + h) * VDIM;
    let z_base = (t * H + h) * VDIM;
    let out_base = (t * H + h) * VDIM;
    let scalar_base = t * H + h;

    // ---- l2norm_into(q) : x / max(sqrt(sum x^2), 1e-6) ----
    var q_ss = 0.0;
    for (var i = 0u; i < KDIM; i = i + 1u) { let x = q_in[q_base + i]; q_ss = q_ss + x * x; }
    let q_norm = max(sqrt(q_ss), L2_EPS);
    for (var i = 0u; i < KDIM; i = i + 1u) { qn[i] = q_in[q_base + i] / q_norm; }

    // ---- l2norm_into(k) ----
    var k_ss = 0.0;
    for (var i = 0u; i < KDIM; i = i + 1u) { let x = k_in[k_base + i]; k_ss = k_ss + x * x; }
    let k_norm = max(sqrt(k_ss), L2_EPS);
    for (var i = 0u; i < KDIM; i = i + 1u) { kn[i] = k_in[k_base + i] / k_norm; }

    // ---- S *= exp(g)  [simd::scale_in_place(state, decay)] ----
    let decay = exp(g_in[scalar_base]);
    for (var idx = 0u; idx < state_len; idx = idx + 1u) {
      state_out[base + idx] = state_out[base + idx] * decay;
    }

    // ---- predicted = S^T kn  [simd::add_scaled; k ascending] ----
    for (var j = 0u; j < VDIM; j = j + 1u) { predicted[j] = 0.0; }
    for (var kk = 0u; kk < KDIM; kk = kk + 1u) {
      let kv = kn[kk];
      let row = base + kk * VDIM;
      for (var j = 0u; j < VDIM; j = j + 1u) { predicted[j] = predicted[j] + state_out[row + j] * kv; }
    }

    // ---- v_new = v - predicted ----
    for (var j = 0u; j < VDIM; j = j + 1u) { vnew[j] = v_in[v_base + j] - predicted[j]; }

    // ---- beta = 1/(1+exp(-b)) ; S += beta * kn (x) v_new  [simd::add_scaled; k ascending] ----
    let b_raw = beta_in[scalar_base];
    let beta = 1.0 / (1.0 + exp(-b_raw));
    for (var kk = 0u; kk < KDIM; kk = kk + 1u) {
      let s = beta * kn[kk];
      let row = base + kk * VDIM;
      for (var j = 0u; j < VDIM; j = j + 1u) { state_out[row + j] = state_out[row + j] + vnew[j] * s; }
    }

    // ---- readout = S^T qn * 1/sqrt(kdim)  [k ascending] ----
    for (var j = 0u; j < VDIM; j = j + 1u) { readout[j] = 0.0; }
    for (var kk = 0u; kk < KDIM; kk = kk + 1u) {
      let kv = qn[kk];
      let row = base + kk * VDIM;
      for (var j = 0u; j < VDIM; j = j + 1u) { readout[j] = readout[j] + state_out[row + j] * kv; }
    }
    for (var j = 0u; j < VDIM; j = j + 1u) { readout[j] = readout[j] * readout_scale; }

    // ---- RMSNormGated(out_norm, eps=1e-6) * silu(z)  [rms_norm + silu_in_place] ----
    var rss = 0.0;
    for (var j = 0u; j < VDIM; j = j + 1u) { rss = rss + readout[j] * readout[j]; }
    let inv_rms = 1.0 / sqrt(rss / f32(VDIM) + EPS);
    for (var j = 0u; j < VDIM; j = j + 1u) {
      let normed = readout[j] * inv_rms * out_norm[j];
      out_buf[out_base + j] = normed * silu(z_in[z_base + j]);
    }
  }
}
