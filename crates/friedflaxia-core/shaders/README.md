# WGSL kernels for the GPU-resident forward

Validated standalone prototypes; not yet wired into the forward.

| file | validated error | notes |
|---|---|---|
| `gdn_recurrence.wgsl` | max abs diff 9.0e-6 (out), 1.3e-7 (state) | Qwen3.5 causal GatedDeltaNet recurrence, T=32, 16 heads, kdim=vdim=128; 1 workgroup per head; conv1d/kernel=4 and projections are NOT included |
| `logits_topk.wgsl` | top-1 exact, top-k exact incl. ties; score err 0, prob rel err ~2e-7 | per-position top-k + softmax denominator, readback ~72 B/position |
| `rms_norm.wgsl` | rel err 2.1e-7 | f32 tree reduction, matches `ops::rms_norm` order |
| `silu_mul.wgsl` | rel err 3.3e-7 | `out = silu(a) * b` |
| `residual_add.wgsl` | rel err 6e-8 | `out = hidden + delta` |
| `fused_norm_add.wgsl` | rel err 2.9e-7 | `rms_norm(hidden + delta)` |

Quality gate: 76-position top-1 parity vs the wasm scalar path; do not use f16.
