#!/usr/bin/env python3
"""Export a Qwen3.5-0.8B diffusion prototype to a `qwen3.5-dllm` GGUF.

This is the first half of the Crowd/Theia distribution path. The runtime side
(FriedFlaxia `qwen3.5-dllm`) still has to implement the GatedDeltaNet forward;
the artifact is written now so the pin and tests can be developed against a
real file.

Layout (GGUF v3):
  general.architecture = qwen3.5-dllm
  qwen3.5-dllm.block_count / embedding_length / feed_forward_length / ...
  qwen3.5-dllm.attention.key_length = 256
  qwen3.5-dllm.rope.freq_base = 1e7
  qwen3.5-dllm.rope.partial_rotary_factor = 0.25
  qwen3.5-dllm.linear.* (GDN dimensions)
  blk.N.layer_type = full | linear
  token_embd.weight, output_norm.weight
  full:   blk.N.attn_{norm,q,k,v,output,q_norm,k_norm}.weight, ffn_*
  linear: blk.N.linear_attn.{conv1d,in_proj_qkv,in_proj_z,in_proj_a,in_proj_b,
                            A_log,dt_bias,norm,out_proj}

The zero-shot prototype has rev_gate = 0, so GDN is the original causal
recurrence; the bidirectional part comes from the full-attention layers under
the block mask.

Usage:
  python3 tools/convert_qwen35_dllm.py Qwen/Qwen3.5-0.8B-Base out.gguf --quant q4_0
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path

import numpy as np

QK = 32
Q8_0_BLOCK_BYTES = 2 + QK
Q4_0_BLOCK_BYTES = 2 + QK // 2

TOKEN_NORMAL = 1
TOKEN_CONTROL = 3
TOKEN_UNUSED = 5


def read_safetensors(path: Path) -> dict[str, np.ndarray]:
    raw = path.read_bytes()
    (header_len,) = struct.unpack_from("<Q", raw, 0)
    header = json.loads(raw[8 : 8 + header_len])
    data = memoryview(raw)[8 + header_len :]
    tensors: dict[str, np.ndarray] = {}
    for name, info in header.items():
        if name == "__metadata__":
            continue
        start, end = info["data_offsets"]
        dtype = info["dtype"]
        shape = tuple(info["shape"])
        chunk = data[start:end]
        if dtype == "BF16":
            bits = np.frombuffer(chunk, dtype="<u2").astype(np.uint32)
            values = (bits << 16).view(np.float32).astype(np.float32)
        elif dtype == "F16":
            values = np.frombuffer(chunk, dtype="<f2").astype(np.float32)
        elif dtype == "F32":
            values = np.frombuffer(chunk, dtype="<f4").astype(np.float32)
        else:
            raise SystemExit(f"unsupported safetensors dtype {dtype} for {name}")
        tensors[name] = values.reshape(shape)
    return tensors


def f16_bytes(values: np.ndarray) -> bytes:
    return values.astype("<f2").tobytes()


def quantize_q8_0(rows: np.ndarray) -> bytes:
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    if rows.shape[1] % QK != 0:
        raise SystemExit(f"Q8_0 needs cols%32==0, got {rows.shape}")
    blocks = rows.reshape(rows.shape[0], -1, QK)
    amax = np.max(np.abs(blocks), axis=2)
    scale = np.where(amax > 0, amax / 127.0, 1.0).astype(np.float32)
    quant = np.rint(blocks / scale[:, :, None])
    quant = np.clip(quant, -127, 127).astype(np.int8)
    out = np.empty((blocks.shape[0], blocks.shape[1], Q8_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :, 0:2] = np.frombuffer(f16_bytes(scale), dtype=np.uint8).reshape(scale.shape + (2,))
    out[:, :, 2:] = quant.view(np.uint8)
    return out.tobytes()


def quantize_q4_0(rows: np.ndarray) -> bytes:
    rows = np.ascontiguousarray(rows, dtype=np.float32)
    if rows.shape[1] % QK != 0:
        raise SystemExit(f"Q4_0 needs cols%32==0, got {rows.shape}")
    blocks = rows.reshape(rows.shape[0], -1, QK)
    extreme_index = np.argmax(np.abs(blocks), axis=2)
    extreme = np.take_along_axis(blocks, extreme_index[:, :, None], axis=2)[:, :, 0]
    scale = np.where(extreme != 0, extreme / -8.0, 0.0).astype(np.float32)
    divisor = np.where(scale != 0, scale, 1.0)
    quant = np.floor(blocks / divisor[:, :, None] + 8.5)
    quant = np.clip(quant, 0, 15).astype(np.uint8)
    low = quant[:, :, : QK // 2]
    high = quant[:, :, QK // 2 :]
    packed = (low | (high << 4)).astype(np.uint8)
    out = np.empty((blocks.shape[0], blocks.shape[1], Q4_0_BLOCK_BYTES), dtype=np.uint8)
    out[:, :, 0:2] = np.frombuffer(f16_bytes(scale), dtype=np.uint8).reshape(scale.shape + (2,))
    out[:, :, 2:] = packed
    return out.tobytes()


def build_tokens(model_dir: Path, vocab_size: int, mask_id: int) -> tuple[list[str], list[int]]:
    tokenizer = json.loads((model_dir / "tokenizer.json").read_text())
    tokens: dict[int, str] = {}
    types: dict[int, int] = {}
    for token, index in tokenizer["model"]["vocab"].items():
        tokens[index] = token
        types[index] = TOKEN_NORMAL
    for added in tokenizer.get("added_tokens", []):
        index = added["id"]
        tokens[index] = added["content"]
        types[index] = TOKEN_CONTROL if added.get("special") else TOKEN_NORMAL
    for index in range(vocab_size):
        if index not in tokens:
            tokens[index] = f"<|unused_{index}|>"
            types[index] = TOKEN_UNUSED
    tokens[mask_id] = "<|mask|>"
    types[mask_id] = TOKEN_CONTROL
    return [tokens[i] for i in range(vocab_size)], [types[i] for i in range(vocab_size)]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("model_dir", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--quant", choices=["q8_0", "q4_0"], default="q4_0")
    parser.add_argument(
        "--embed-quant",
        choices=["q8_0", "q4_0"],
        default=None,
        help="quantize token_embd (and the tied output) separately; default: --quant",
    )
    parser.add_argument("--name", default="Qwen3.5-0.8B-diffusion")
    parser.add_argument("--mask-id", type=int, default=248077)
    args = parser.parse_args()

    import gguf

    model_dir: Path = args.model_dir
    config = json.loads((model_dir / "config.json").read_text())
    text = config["text_config"]
    shards = sorted(model_dir.glob("model.safetensors-*-of-*.safetensors"))
    if not shards:
        shards = [model_dir / "model.safetensors"]
    tensors: dict[str, np.ndarray] = {}
    for shard in shards:
        tensors.update(read_safetensors(shard))

    n_layer = int(text["num_hidden_layers"])
    n_embd = int(text["hidden_size"])
    n_ff = int(text["intermediate_size"])
    n_head = int(text["num_attention_heads"])
    n_head_kv = int(text["num_key_value_heads"])
    head_dim = int(text["head_dim"])
    vocab_size = int(text["vocab_size"])
    layer_types = text["layer_types"]
    rope = text.get("rope_parameters", {})
    partial_rotary = float(rope.get("partial_rotary_factor", 1.0))
    linear_conv = int(text["linear_conv_kernel_dim"])
    linear_k_head_dim = int(text["linear_key_head_dim"])
    linear_v_head_dim = int(text["linear_value_head_dim"])
    linear_k_heads = int(text["linear_num_key_heads"])
    linear_v_heads = int(text["linear_num_value_heads"])
    mask_id = args.mask_id

    tokenizer = json.loads((model_dir / "tokenizer.json").read_text())
    merges = [" ".join(pair) for pair in tokenizer["model"]["merges"]]
    tokens, token_types = build_tokens(model_dir, vocab_size, mask_id)

    writer = gguf.GGUFWriter(args.out, "qwen3.5-dllm")
    writer.add_name(args.name)
    writer.add_block_count(n_layer)
    writer.add_embedding_length(n_embd)
    writer.add_feed_forward_length(n_ff)
    writer.add_head_count(n_head)
    writer.add_head_count_kv(n_head_kv)
    writer.add_key_length(head_dim)
    writer.add_layer_norm_rms_eps(float(text["rms_norm_eps"]))
    writer.add_rope_freq_base(float(rope.get("rope_theta", 10_000_000.0)))
    writer.add_uint32("qwen3.5-dllm.rope.partial_rotary_factor", int(partial_rotary * 1000))
    writer.add_uint32("qwen3.5-dllm.linear.conv_kernel_dim", linear_conv)
    writer.add_uint32("qwen3.5-dllm.linear.key_head_dim", linear_k_head_dim)
    writer.add_uint32("qwen3.5-dllm.linear.value_head_dim", linear_v_head_dim)
    writer.add_uint32("qwen3.5-dllm.linear.num_key_heads", linear_k_heads)
    writer.add_uint32("qwen3.5-dllm.linear.num_value_heads", linear_v_heads)
    writer.add_uint32("qwen3.5-dllm.mask_token_id", mask_id)
    writer.add_tokenizer_model("qwen3")
    writer.add_token_list(tokens)
    writer.add_token_scores([0.0] * vocab_size)
    writer.add_token_types(token_types)
    writer.add_token_merges(merges)
    writer.add_bos_token_id(int(text.get("bos_token_id") or text["eos_token_id"]))
    writer.add_eos_token_id(int(text["eos_token_id"]))
    writer.add_add_bos_token(False)
    writer.add_add_eos_token(False)

    def quantizer(kind: str):
        if kind == "q8_0":
            return quantize_q8_0, gguf.GGMLQuantizationType.Q8_0
        return quantize_q4_0, gguf.GGMLQuantizationType.Q4_0

    quantize, raw_type = quantizer(args.quant)
    embed_quant = args.embed_quant or args.quant
    quantize_embed, raw_type_embed = quantizer(embed_quant)

    def add_matrix_with(name: str, value: np.ndarray, fn, dtype) -> None:
        matrix = np.ascontiguousarray(value, dtype=np.float32)
        data = fn(matrix)
        raw = np.frombuffer(data, dtype=np.uint8).reshape(matrix.shape[0], -1)
        writer.add_tensor(name, raw, raw_dtype=dtype)

    def add_matrix(name: str, value: np.ndarray) -> None:
        add_matrix_with(name, value, quantize, raw_type)

    def add_vector(name: str, value: np.ndarray) -> None:
        writer.add_tensor(name, np.ascontiguousarray(value, dtype=np.float32))

    def add_norm(name: str, value: np.ndarray, centered: bool = True) -> None:
        # Qwen3.5 RMSNorm weights are zero-centred: (1 + w).
        add_vector(name, np.asarray(value, dtype=np.float32) + (1.0 if centered else 0.0))

    embed = tensors["model.language_model.embed_tokens.weight"].copy()
    add_matrix_with("token_embd.weight", embed, quantize_embed, raw_type_embed)
    add_vector("mask_embd.weight", embed[248063])
    add_norm("output_norm.weight", tensors["model.language_model.norm.weight"])

    for layer in range(n_layer):
        prefix = f"model.language_model.layers.{layer}"
        out = f"blk.{layer}"
        kind = "full" if layer_types[layer] == "full_attention" else "linear"
        writer.add_string(f"qwen3.5-dllm.{out}.layer_type", kind)
        add_norm(f"{out}.attn_norm.weight", tensors[f"{prefix}.input_layernorm.weight"])
        add_norm(f"{out}.ffn_norm.weight", tensors[f"{prefix}.post_attention_layernorm.weight"])
        add_matrix(f"{out}.ffn_gate.weight", tensors[f"{prefix}.mlp.gate_proj.weight"])
        add_matrix(f"{out}.ffn_up.weight", tensors[f"{prefix}.mlp.up_proj.weight"])
        add_matrix(f"{out}.ffn_down.weight", tensors[f"{prefix}.mlp.down_proj.weight"])
        if kind == "full":
            qg = tensors[f"{prefix}.self_attn.q_proj.weight"]
            q_parts, gate_parts = [], []
            for head in range(n_head):
                q_parts.append(qg[head * 2 * head_dim : head * 2 * head_dim + head_dim])
                gate_parts.append(qg[head * 2 * head_dim + head_dim : (head + 1) * 2 * head_dim])
            add_matrix(f"{out}.attn_q.weight", np.concatenate(q_parts, axis=0))
            add_matrix(f"{out}.attn_gate.weight", np.concatenate(gate_parts, axis=0))
            add_matrix(f"{out}.attn_k.weight", tensors[f"{prefix}.self_attn.k_proj.weight"])
            add_matrix(f"{out}.attn_v.weight", tensors[f"{prefix}.self_attn.v_proj.weight"])
            add_matrix(f"{out}.attn_output.weight", tensors[f"{prefix}.self_attn.o_proj.weight"])
            add_norm(f"{out}.attn_q_norm.weight", tensors[f"{prefix}.self_attn.q_norm.weight"])
            add_norm(f"{out}.attn_k_norm.weight", tensors[f"{prefix}.self_attn.k_norm.weight"])
        else:
            la = f"{prefix}.linear_attn"
            conv = tensors[f"{la}.conv1d.weight"]  # [channels, 1, kernel]
            conv = np.ascontiguousarray(conv[:, 0, :], dtype=np.float32)  # [channels, kernel]
            add_vector(f"{out}.linear_attn.conv1d.weight", conv.reshape(-1))
            add_matrix(f"{out}.linear_attn.in_proj_qkv.weight", tensors[f"{la}.in_proj_qkv.weight"])
            add_matrix(f"{out}.linear_attn.in_proj_z.weight", tensors[f"{la}.in_proj_z.weight"])
            add_matrix(f"{out}.linear_attn.in_proj_a.weight", tensors[f"{la}.in_proj_a.weight"])
            add_matrix(f"{out}.linear_attn.in_proj_b.weight", tensors[f"{la}.in_proj_b.weight"])
            add_vector(f"{out}.linear_attn.A_log", tensors[f"{la}.A_log"])
            add_vector(f"{out}.linear_attn.dt_bias", tensors[f"{la}.dt_bias"])
            add_norm(f"{out}.linear_attn.norm.weight", tensors[f"{la}.norm.weight"], centered=False)
            add_matrix(f"{out}.linear_attn.out_proj.weight", tensors[f"{la}.out_proj.weight"])

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    print(f"wrote {args.out} ({args.out.stat().st_size} bytes, {args.quant})")


if __name__ == "__main__":
    main()
