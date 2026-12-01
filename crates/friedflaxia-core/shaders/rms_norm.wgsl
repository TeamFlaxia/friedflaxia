// RMSNorm over rows of a flat [rows, width] matrix.
// Mirrors `crate::ops::rms_norm` / `rms_norm_batch` in friedflaxia-core:
//   sum  = sum_j x_j*x_j                       (f32 accumulation)
//   mean = sum / width
//   inv  = 1 / sqrt(mean + eps)
//   out  = (x_j * inv) * weight_j              (same op order as Rust)
//
// One workgroup per row, 256 lanes, f32 workgroup tree reduction.
// No f16 anywhere.

struct Params {
  rows  : u32,
  width : u32,
  eps   : f32,
  _pad  : f32,
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> x : array<f32>;
@group(0) @binding(2) var<storage, read> weight : array<f32>;
@group(0) @binding(3) var<storage, read_write> out : array<f32>;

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

  // Per-lane f32 accumulation with a 256-stride.
  var sum = 0.0;
  var i = tid;
  loop {
    if (i >= w) { break; }
    let v = x[base + i];
    sum = sum + v * v;
    i = i + 256u;
  }
  partials[tid] = sum;
  workgroupBarrier();

  // In-workgroup tree reduction (all 256 lanes active).
  var stride = 128u;
  loop {
    if (stride == 0u) { break; }
    if (tid < stride) {
      partials[tid] = partials[tid] + partials[tid + stride];
    }
    workgroupBarrier();
    stride = stride >> 1u;
  }

  // Every lane recomputes invRms from the single reduced value.
  let mean_square = partials[0] / f32(w);
  let inv_rms = 1.0 / sqrt(mean_square + params.eps);

  i = tid;
  loop {
    if (i >= w) { break; }
    out[base + i] = (x[base + i] * inv_rms) * weight[i];
    i = i + 256u;
  }
}
