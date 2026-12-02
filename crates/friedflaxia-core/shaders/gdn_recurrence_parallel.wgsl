// Qwen3.5 GatedDeltaNet recurrence, parallel over value heads and columns.
// Scope: recurrence + RMSNormGated + silu, after the depthwise conv1d.
// Inputs are the already-conved q/k/v, raw beta, precomputed g, gate z, the
// per-head RMSNormGated weight and the initial recurrent state.
//
// Fixed head geometry (matches Qwen3.5-0.8B): 16 value heads, kdim=vdim=128.
// The token count is a runtime uniform, so one dispatch covers a whole window.
//
// One workgroup per head, 128 threads, one thread per value column j. Each
// thread owns S[k][j] for all k, so no barriers are needed for state updates.
// The RMSNormGated sum across j uses one workgroup reduction per token.

struct Params {
  tokens: u32,
  heads: u32,
  _p0: u32,
  _p1: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> q_in: array<f32>;
@group(0) @binding(2) var<storage, read> k_in: array<f32>;
@group(0) @binding(3) var<storage, read> v_in: array<f32>;
@group(0) @binding(4) var<storage, read> beta_in: array<f32>;
@group(0) @binding(5) var<storage, read> g_in: array<f32>;
@group(0) @binding(6) var<storage, read> z_in: array<f32>;
@group(0) @binding(7) var<storage, read> out_norm: array<f32>;
@group(0) @binding(8) var<storage, read> state_in: array<f32>;
@group(0) @binding(9) var<storage, read_write> state_out: array<f32>;
@group(0) @binding(10) var<storage, read_write> out_buf: array<f32>;

const K: u32 = 128u;
const V: u32 = 128u;
const EPS: f32 = 1e-6;
const L2_EPS: f32 = 1e-6;

var<workgroup> rms: array<f32, 128>;

fn silu(x: f32) -> f32 { return x / (1.0 + exp(-x)); }

@compute @workgroup_size(128)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) j: u32,
) {
  let h = wid.x;
  if (h >= p.heads) { return; }
  let base = h * K * V;
  let scale = 1.0 / sqrt(f32(K));

  // Seed this head's scratch state from the committed prefix state.
  for (var kk = 0u; kk < K; kk = kk + 1u) {
    state_out[base + kk * V + j] = state_in[base + kk * V + j];
  }

  var qn: array<f32, 128>;
  var kn: array<f32, 128>;

  for (var t = 0u; t < p.tokens; t = t + 1u) {
    let qbase = (t * p.heads + h) * K;
    let kbase = (t * p.heads + h) * K;
    let vbase = (t * p.heads + h) * V;
    let zbase = (t * p.heads + h) * V;
    let sbase = t * p.heads + h;

    // l2norm_into(q/k): x / max(sqrt(sum x^2), 1e-6).
    var qs = 0.0;
    var ks = 0.0;
    for (var i = 0u; i < K; i = i + 1u) {
      let qv = q_in[qbase + i];
      let kv = k_in[kbase + i];
      qs = qs + qv * qv;
      ks = ks + kv * kv;
    }
    let qnrm = max(sqrt(qs), L2_EPS);
    let knrm = max(sqrt(ks), L2_EPS);
    for (var i = 0u; i < K; i = i + 1u) {
      qn[i] = q_in[qbase + i] / qnrm;
      kn[i] = k_in[kbase + i] / knrm;
    }

    let decay = exp(g_in[sbase]);
    let beta = 1.0 / (1.0 + exp(-beta_in[sbase]));

    // Fuse decay+predicted and update+readout: each state cell is touched in
    // two loops instead of four, halving global state traffic per token.
    var predicted = 0.0;
    for (var kk = 0u; kk < K; kk = kk + 1u) {
      let idx = base + kk * V + j;
      let decayed = state_out[idx] * decay;
      state_out[idx] = decayed;
      predicted = predicted + decayed * kn[kk];
    }
    let vnew = v_in[vbase + j] - predicted;

    var readout = 0.0;
    for (var kk = 0u; kk < K; kk = kk + 1u) {
      let idx = base + kk * V + j;
      let updated = state_out[idx] + vnew * (beta * kn[kk]);
      state_out[idx] = updated;
      readout = readout + updated * qn[kk];
    }
    readout = readout * scale;

    rms[j] = readout * readout;
    workgroupBarrier();
    for (var stride = V / 2u; stride > 0u; stride = stride >> 1u) {
      if (j < stride) { rms[j] = rms[j] + rms[j + stride]; }
      workgroupBarrier();
    }
    let inv = 1.0 / sqrt(rms[0] / f32(V) + EPS);
    let normed = readout * inv * out_norm[j];
    out_buf[(t * p.heads + h) * V + j] = normed * silu(z_in[zbase + j]);
    workgroupBarrier();
  }
}
