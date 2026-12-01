// Per-position top-k + softmax denominator over a GPU-resident logits matrix.
// Layout mirrors the Q8 GEMM output in q8gemm.wgsl: logits[token * vocab + v].
// Only k ids/scores plus (max, sum) per token leave the GPU.
//
// Tie rule matches friedflaxia-core/src/models/dllm.rs::top_k_indices:
//   score = finite value else -inf; order by score descending, then index ascending.
// Non-finite logits are also excluded from the softmax denominator.

struct Params {
  vocab: u32,
  tokens: u32,
  k: u32,
  _pad: u32,
};

@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> logits: array<f32>;
@group(0) @binding(2) var<storage, read_write> outIds: array<u32>;
@group(0) @binding(3) var<storage, read_write> outScores: array<f32>;
@group(0) @binding(4) var<storage, read_write> outStats: array<vec2<f32>>;

const WG: u32 = 128u;      // 128 threads/row; 8 KiB of workgroup top-k slots
const KMAX: u32 = 8u;      // compile-time cap; p.k <= KMAX
const NEG_INF_BITS: u32 = 0xff800000u;
const POS_INF_BITS: u32 = 0x7f800000u;
const MAX_FINITE_BITS: u32 = 0x7f7fffffu;

var<workgroup> wgTop: array<vec2<u32>, WG * KMAX>; // (ordered score bits, index)
var<workgroup> wgMax: array<f32, WG>;
var<workgroup> wgSum: array<f32, WG>;

// Monotonic f32 -> u32, so unsigned compare == float compare for finite values.
fn f2ord(x: f32) -> u32 {
  let b = bitcast<u32>(x);
  return select(b | 0x80000000u, ~b, (b & 0x80000000u) != 0u);
}

// Inverse of f2ord.
fn ord2f(q: u32) -> f32 {
  return bitcast<f32>(select(~q, q & 0x7fffffffu, (q & 0x80000000u) != 0u));
}

fn is_finite(v: f32) -> bool {
  return v == v && abs(v) <= bitcast<f32>(MAX_FINITE_BITS);
}

// True when a should rank ahead of b (higher score, earlier index on ties).
fn better(a: vec2<u32>, b: vec2<u32>) -> bool {
  return (a.x > b.x) || (a.x == b.x && a.y < b.y);
}

// Insert into a sorted-descending private list of KMAX entries.
fn insert(local: ptr<function, array<vec2<u32>, KMAX>>, count: ptr<function, u32>, e: vec2<u32>) {
  if (*count < KMAX) {
    var pos = *count;
    loop {
      if (pos == 0u || !better(e, (*local)[pos - 1u])) { break; }
      (*local)[pos] = (*local)[pos - 1u];
      pos = pos - 1u;
    }
    (*local)[pos] = e;
    *count = *count + 1u;
  } else if (better(e, (*local)[KMAX - 1u])) {
    var pos = KMAX - 1u;
    loop {
      if (pos == 0u || !better(e, (*local)[pos - 1u])) { break; }
      (*local)[pos] = (*local)[pos - 1u];
      pos = pos - 1u;
    }
    (*local)[pos] = e;
  }
}

// Merge two sorted lists (b into a), keeping the best KMAX in a.
fn merge_into(baseA: u32, baseB: u32, tid: u32) {
  var tmp: array<vec2<u32>, KMAX>;
  var ia = 0u;
  var ib = 0u;
  for (var n = 0u; n < KMAX; n = n + 1u) {
    let a = wgTop[baseA + ia];
    let b = wgTop[baseB + ib];
    if (better(a, b)) {
      tmp[n] = a;
      ia = ia + 1u;
    } else {
      tmp[n] = b;
      ib = ib + 1u;
    }
  }
  for (var j = 0u; j < KMAX; j = j + 1u) {
    wgTop[baseA + j] = tmp[j];
  }
}

@compute @workgroup_size(WG)
fn main(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_index) tid: u32,
) {
  // Clamp instead of early-out: every invocation must reach each barrier.
  let row = min(wid.x, p.tokens - 1u);
  let vocab = p.vocab;
  // p._pad is a runtime uniform; the XOR keeps this out of the constant folder
  // (Dawn rejects a compile-time -inf initializer).
  let negInf = bitcast<f32>(NEG_INF_BITS ^ (p._pad & 0u));

  var local: array<vec2<u32>, KMAX>;
  var count = 0u;
  for (var j = 0u; j < KMAX; j = j + 1u) {
    local[j] = vec2<u32>(0u, 0xffffffffu); // worst possible entry
  }
  var localMax = negInf;
  var localSum = 0.0;

  // Strided scan: contiguous across the workgroup, one element per thread/step.
  var i = tid;
  loop {
    if (i >= vocab) { break; }
    let v = logits[row * vocab + i];
    if (is_finite(v)) {
      if (v > localMax) {
        localSum = localSum * exp(localMax - v) + 1.0;
        localMax = v;
      } else if (localMax == localMax && localMax > negInf) {
        localSum = localSum + exp(v - localMax);
      }
      // score_from_value: finite value, non-finite -> -inf (ordered bits).
      insert(&local, &count, vec2<u32>(f2ord(v), i));
    } else {
      insert(&local, &count, vec2<u32>(f2ord(negInf), i));
    }
    i = i + WG;
  }

  let base = tid * KMAX;
  for (var j = 0u; j < KMAX; j = j + 1u) {
    wgTop[base + j] = local[j];
  }
  wgMax[tid] = localMax;
  wgSum[tid] = localSum;
  workgroupBarrier();

  // Tree reduction: only the lower half of each stride is active.
  for (var stride = WG / 2u; stride > 0u; stride = stride >> 1u) {
    if (tid < stride) {
      merge_into(tid * KMAX, (tid + stride) * KMAX, tid);
      let ma = wgMax[tid];
      let mb = wgMax[tid + stride];
      let m = max(ma, mb);
      let sa = wgSum[tid];
      let sb = wgSum[tid + stride];
      wgMax[tid] = m;
      if (m > negInf) {
        wgSum[tid] = sa * exp(ma - m) + sb * exp(mb - m);
      } else {
        wgSum[tid] = 0.0;
      }
    }
    workgroupBarrier();
  }

  if (tid == 0u) {
    for (var j = 0u; j < p.k; j = j + 1u) {
      let e = wgTop[j];
      outIds[row * KMAX + j] = e.y;
      outScores[row * KMAX + j] = ord2f(e.x);
    }
    outStats[row] = vec2<f32>(wgMax[0], wgSum[0]);
  }
}
