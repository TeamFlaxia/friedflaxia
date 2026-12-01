// Fused residual_add + RMSNorm (the common transformer block tail):
//   summed = hidden[i] + delta[i]
//   mean   = (sum_j summed[j]^2) / width
//   inv    = 1 / sqrt(mean + eps)
//   out[i] = (summed[i] * inv) * weight[i]
// f32 throughout; no f16. One workgroup per row.

struct Params {
  rows  : u32,
  width : u32,
  eps   : f32,
  _pad  : f32,
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> hidden : array<f32>;
@group(0) @binding(2) var<storage, read> delta : array<f32>;
@group(0) @binding(3) var<storage, read> weight : array<f32>;
@group(0) @binding(4) var<storage, read_write> out : array<f32>;

var<workgroup> partials : array<f32, 256>;

@compute @workgroup_size(256)
fn main(
  @builtin(local_invocation_id) lid : vec3<u32>,
  @builtin(workgroup_id) wid : vec3<u32>,
) {
  let row = wid.x;
  let w = params.width;
  let base = row * w;
  let tid = lid.x;

  var sum = 0.0;
  var i = tid;
  loop {
    if (i >= w) { break; }
    let v = hidden[base + i] + delta[base + i];
    sum = sum + v * v;
    i = i + 256u;
  }
  partials[tid] = sum;
  workgroupBarrier();

  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      partials[tid] = partials[tid] + partials[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  let mean_square = partials[0] / f32(w);
  let inv_rms = 1.0 / sqrt(mean_square + params.eps);

  i = tid;
  loop {
    if (i >= w) { break; }
    let v = hidden[base + i] + delta[base + i];
    out[base + i] = (v * inv_rms) * weight[i];
    i = i + 256u;
  }
}
