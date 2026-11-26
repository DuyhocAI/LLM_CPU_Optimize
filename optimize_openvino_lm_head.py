#!/usr/bin/env python3
"""Compress OpenVINO Qwen3.5 lm_head from U8 to U4 (and optional active-vocab shortlist)."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
from pathlib import Path

import numpy as np
import openvino as ov
import openvino.opset13 as ops


def bytes_to_unicode() -> dict[int, str]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return dict(zip(bs, [chr(x) for x in cs]))


def select_active_vocab(tokenizer_json: Path, vocab_rows: int, max_keep: int) -> np.ndarray:
    data = json.loads(tokenizer_json.read_text(encoding="utf-8"))
    vocab: dict[str, int] = data["model"]["vocab"]
    u2b = {v: k for k, v in bytes_to_unicode().items()}

    def decode_tok(t: str) -> str:
        try:
            return bytes([u2b[c] for c in t]).decode("utf-8", errors="ignore")
        except KeyError:
            return t

    allowed_re = re.compile(r"^[\x00-\x7f\u0080-\u024f\u1e00-\u1eff\u2000-\u27ff\s]+$")
    keep_ids: set[int] = set(range(256))  # byte fallback / basic ASCII
    for tok, idx in vocab.items():
        if idx < 40000 or allowed_re.match(decode_tok(tok)):
            keep_ids.add(idx)
    for item in data.get("added_tokens", []):
        keep_ids.add(int(item["id"]))
    # Always preserve special control token tail >= 248040
    for idx in range(248040, vocab_rows):
        keep_ids.add(idx)

    sorted_ids = sorted(i for i in keep_ids if 0 <= i < vocab_rows)
    if max_keep > 0 and len(sorted_ids) > max_keep:
        # Keep special tokens >= 248040, Vietnamese/Latin tokens, and lowest BPE IDs
        tail = [i for i in sorted_ids if i >= 248040]
        vn_re = re.compile(r"[\u00c0-\u024f\u1e00-\u1eff]")
        id_to_tok = {idx: decode_tok(tok) for tok, idx in vocab.items()}
        vn_ids = [i for i in sorted_ids if i < 248040 and vn_re.search(id_to_tok.get(i, ""))]
        must_keep = set(tail) | set(vn_ids) | set(range(256))
        rem_budget = max(0, max_keep - len(must_keep))
        others = [i for i in sorted_ids if i not in must_keep][:rem_budget]
        sorted_ids = sorted(must_keep | set(others))
    return np.array(sorted_ids, dtype=np.int64)


def pack_u4_tensor(vals: np.ndarray) -> ov.Tensor:
    """Pack uint8 array with values in [0..15] into OpenVINO u4 Tensor."""
    shape = list(vals.shape)
    flat = vals.reshape(-1)
    if flat.size % 2 != 0:
        flat = np.pad(flat, (0, 1))
    packed = (flat[0::2] & 0x0F) | ((flat[1::2] & 0x0F) << 4)
    tensor = ov.Tensor(ov.Type.u4, shape)
    np.frombuffer(tensor.data, dtype=np.uint8)[:] = packed
    return tensor


def quantize_group_u4(weights_f16: np.ndarray, group_size: int = 128) -> tuple[ov.Tensor, ov.Tensor, np.ndarray]:
    rows, cols = weights_f16.shape
    assert cols % group_size == 0
    groups = cols // group_size
    w = weights_f16.astype(np.float32).reshape(rows, groups, group_size)
    w_min = w.min(axis=2, keepdims=True)
    w_max = w.max(axis=2, keepdims=True)
    scale = np.maximum((w_max - w_min) / 15.0, 1e-8)
    zp = np.clip(np.round(-w_min / scale), 0, 15).astype(np.uint8)
    q = np.clip(np.round(w / scale) + zp, 0, 15).astype(np.uint8)
    return pack_u4_tensor(q), pack_u4_tensor(zp), scale.astype(np.float16)


def make_u4_dequant_node(
    w_u4: ov.Tensor, zp_u4: ov.Tensor, scale_f16: np.ndarray, out_shape: tuple[int, int], prefix: str
) -> ov.Node:
    c_w = ops.constant(w_u4, shared_memory=True)
    c_w.set_friendly_name(f"{prefix}/w_u4")
    conv_w = ops.convert(c_w, ov.Type.f16)

    c_zp = ops.constant(zp_u4, shared_memory=True)
    c_zp.set_friendly_name(f"{prefix}/zp_u4")
    conv_zp = ops.convert(c_zp, ov.Type.f16)

    sub = ops.subtract(conv_w, conv_zp)
    c_scale = ops.constant(scale_f16)
    c_scale.set_friendly_name(f"{prefix}/scale")
    mul = ops.multiply(sub, c_scale)

    c_shape = ops.constant(np.array(out_shape, dtype=np.int64))
    reshaped = ops.reshape(mul, c_shape, special_zero=False)
    conv_f32 = ops.convert(reshaped, ov.Type.f32)
    conv_f32.get_rt_info()["decompression"] = ""
    return conv_f32


def build_variant(src_dir: Path, dst_dir: Path, active_vocab_max: int) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)

    for item in src_dir.iterdir():
        if item.name in ("openvino_language_model.xml", "openvino_language_model.bin", ".cache"):
            continue
        target = dst_dir / item.name
        os.symlink(item.resolve(), target)

    core = ov.Core()
    model = core.read_model(str(src_dir / "openvino_language_model.xml"))

    op_map = {op.get_friendly_name(): op for op in model.get_ops()}
    w_node = op_map["self.model.model.language_model.embed_tokens._openvino_orig_weight"]
    zp_node = op_map["self.model.model.language_model.embed_tokens._openvino_orig_weight/zero_point"]
    scale_node = op_map["self.model.model.language_model.embed_tokens._openvino_orig_weight/scale"]
    mm_node = op_map["__module.model.lm_head/ov_ext::linear/MatMul"]

    w_u8 = w_node.get_data().astype(np.float16)
    zp_u8 = zp_node.get_data().astype(np.float16)
    scale_f16 = scale_node.get_data().astype(np.float16)
    w_full = (w_u8 - zp_u8) * scale_f16
    vocab_rows, hidden_dim = w_full.shape

    if active_vocab_max > 0:
        keep_ids = select_active_vocab(src_dir / "tokenizer.json", vocab_rows, active_vocab_max)
        w_target = w_full[keep_ids]
        print(f"[{dst_dir.name}] Active vocab: {len(keep_ids)} / {vocab_rows} rows", flush=True)
    else:
        keep_ids = None
        w_target = w_full
        print(f"[{dst_dir.name}] Lossless vocab: {vocab_rows} rows (U8 -> U4)", flush=True)

    w_u4, zp_u4, sc_f16 = quantize_group_u4(w_target, group_size=128)
    dequant_node = make_u4_dequant_node(
        w_u4, zp_u4, sc_f16, (w_target.shape[0], hidden_dim), "lm_head_u4"
    )

    hidden_in = mm_node.input(0).get_source_output()
    new_mm = ops.matmul(hidden_in, dequant_node.output(0), transpose_a=False, transpose_b=True)
    new_mm.set_friendly_name("__module.model.lm_head/ov_ext::linear/MatMul")

    if keep_ids is not None:
        # Map active logits [..., K] + dummy -1e4 column [..., K+1] -> full [..., 248320] via Gather
        k = len(keep_ids)
        idx_map = np.full(vocab_rows, k, dtype=np.int64)
        idx_map[keep_ids] = np.arange(k, dtype=np.int64)

        hidden_shape = ops.shape_of(hidden_in, ov.Type.i64)
        batch_seq = ops.slice(
            hidden_shape,
            ops.constant(np.array([0], dtype=np.int64)),
            ops.constant(np.array([2], dtype=np.int64)),
            ops.constant(np.array([1], dtype=np.int64)),
        )
        dummy_shape = ops.concat(
            [batch_seq, ops.constant(np.array([1], dtype=np.int64))], axis=0
        )
        dummy_val = ops.broadcast(ops.constant(np.array(-1e4, dtype=np.float32)), dummy_shape)
        extended = ops.concat([new_mm.output(0), dummy_val.output(0)], axis=-1)
        final_logits = ops.gather(extended.output(0), ops.constant(idx_map), ops.constant(np.array(-1, dtype=np.int64)))
        out_tensor_node = final_logits
    else:
        out_tensor_node = new_mm

    for consumer in list(mm_node.output(0).get_target_inputs()):
        consumer.replace_source_output(out_tensor_node.output(0))
    out_tensor_node.output(0).set_names({"logits"})

    model.validate_nodes_and_infer_types()
    out_xml = dst_dir / "openvino_language_model.xml"
    ov.save_model(model, str(out_xml), compress_to_fp16=False)
    print(
        f"[{dst_dir.name}] Saved openvino_language_model.bin = {out_xml.with_suffix('.bin').stat().st_size / (1024**2):.1f} MiB",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("/home/duynab/Opt/models/openvino-qwen35-4b-int4"))
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--active-vocab", type=int, default=0, help="0 for full vocab, >0 for shortlist size")
    args = parser.parse_args()
    build_variant(args.src, args.dst, args.active_vocab)


if __name__ == "__main__":
    main()
