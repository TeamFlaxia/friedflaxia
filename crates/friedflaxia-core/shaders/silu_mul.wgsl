// silu_mul: out[i] = (x[i] / (1 + exp(-x[i]))) * y[i], all f32.
// Matches `crate::simd::silu_mul_in_place` on the scalar path.
// (The wasm SIMD path uses a ~2e-7-accurate exp polynomial; WGSL exp() is
//  at least as accurate on the validated range.)

struct Params {
  n    : u32,
  _p0  : u32,
  _p1  : u32,
  _p2  : u32,
};

@group(0) @binding(0) var<uniform> params : Params;
@group(0) @binding(1) var<storage, read> x : array<f32>;
@group(0) @binding(2) var<storage, read> y : array<f32>;
@group(0) @binding(3) var<storage, read_write> out : array<f32>;

@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid : vec3<u32>) {
  let i = gid.x;
  if (i >= params.n) { return; }
  let xv = x[i];
  let s = xv / (1.0 + exp(-xv));
  out[i] = s * y[i];
}
