#!/usr/bin/env python3
"""Build a compact-vocabulary OpenVINO Qwen3.5 model with U4 lm_head and native MTP support."""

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
import openvino_tokenizers  # noqa: F401  # registers BPETokenizer / VocabDecoder ops

from optimize_openvino_lm_head import make_u4_dequant_node, quantize_group_u4


def pack_string_list(strings_bytes: list[bytes]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    begins = np.zeros(len(strings_bytes), dtype=np.int32)
    ends = np.zeros(len(strings_bytes), dtype=np.int32)
    chunks: list[bytes] = []
    offset = 0
    for i, b in enumerate(strings_bytes):
        begins[i] = offset
        offset += len(b)
        ends[i] = offset
        chunks.append(b)
    chars = np.frombuffer(b"".join(chunks), dtype=np.uint8).copy()
    return begins, ends, chars


def extract_string_list(begins: np.ndarray, ends: np.ndarray, chars: np.ndarray) -> list[bytes]:
    raw = chars.tobytes()
    return [raw[int(b) : int(e)] for b, e in zip(begins, ends)]


def replace_const_op(old_op: ov.Node, value: np.ndarray, name: str | None = None) -> ov.Node:
    new_op = ops.constant(value)
    new_op.set_friendly_name(name or old_op.get_friendly_name())
    for consumer in list(old_op.output(0).get_target_inputs()):
        consumer.replace_source_output(new_op.output(0))
    return new_op


def select_bpe_closed_vocab(
    vocab_bytes: list[bytes],
    merges_left: list[bytes],
    merges_right: list[bytes],
    added_ids: list[int],
    max_vocab: int,
) -> tuple[list[int], list[int], dict[int, int]]:
    """Select <= max_vocab token IDs prioritizing 100% Vietnamese + top ASCII/Code tokens with full BPE ancestor closure."""
    n_bpe = min(added_ids)
    added_set = set(added_ids)
    budget = max_vocab - len(added_ids)

    str_to_id: dict[bytes, int] = {}
    for i in range(n_bpe):
        if vocab_bytes[i] not in str_to_id:
            str_to_id[vocab_bytes[i]] = i

    parents: dict[bytes, tuple[bytes, bytes]] = {}
    for lb, rb in zip(merges_left, merges_right):
        m = lb + rb
        if m in str_to_id and m not in parents:
            parents[m] = (lb, rb)

    vn_chars = "àáảãạăằắẳẵặâầấẩẫậèéẻẽẹêềếểễệìíỉĩịòóỏõọôồốổỗộơờớởỡợùúủũụưừứửữựỳýỷỹỵđ"
    vn_chars += vn_chars.upper()
    vn_ascii_re = re.compile(rf"^[\x00-\x7f{vn_chars}\u2000-\u206f]+$")
    vn_only_re = re.compile(rf"[{vn_chars}]")

    kept_bytes: set[bytes] = set()

    def add_with_ancestors(tb: bytes) -> None:
        stack = [tb]
        pending: list[bytes] = []
        seen: set[bytes] = set()
        while stack:
            cur = stack.pop()
            if cur in kept_bytes or cur in seen:
                continue
            seen.add(cur)
            pending.append(cur)
            if cur in parents:
                l, r = parents[cur]
                stack.append(l)
                stack.append(r)
        if len(kept_bytes) + len(pending) <= budget:
            kept_bytes.update(pending)

    # Priority 1: all single-byte / single-char base tokens
    for i in range(n_bpe):
        s = vocab_bytes[i].decode("utf-8", errors="ignore")
        if len(s) == 1 or i < 256:
            add_with_ancestors(vocab_bytes[i])

    # Priority 2: all Vietnamese-accented tokens + all ASCII/Code tokens by BPE rank
    for i in range(n_bpe):
        s = vocab_bytes[i].decode("utf-8", errors="ignore")
        if vn_only_re.search(s) and vn_ascii_re.match(s):
            add_with_ancestors(vocab_bytes[i])

    for i in range(n_bpe):
        if len(kept_bytes) >= budget:
            break
        s = vocab_bytes[i].decode("utf-8", errors="ignore")
        if vn_ascii_re.match(s):
            add_with_ancestors(vocab_bytes[i])

    kept_bpe_ids = {str_to_id[b] for b in kept_bytes}
    kept_merge_indices = [
        m_idx
        for m_idx, (lb, rb) in enumerate(zip(merges_left, merges_right))
        if lb in kept_bytes and rb in kept_bytes and (lb + rb) in kept_bytes
    ]

    keep_orig_ids = sorted(kept_bpe_ids) + sorted(added_set)
    orig_to_compact = {orig: new for new, orig in enumerate(keep_orig_ids)}
    return keep_orig_ids, kept_merge_indices, orig_to_compact


def find_single_op(model: ov.Model, type_name: str) -> ov.Node:
    matches = [op for op in model.get_ops() if op.get_type_name() == type_name]
    if len(matches) != 1:
        raise RuntimeError(f"Expected 1 {type_name}, found {len(matches)}")
    return matches[0]


def trace_u8_linear_weights(mm_node: ov.Node) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Reconstruct FP16 weights [out, in] from the dequantize chain feeding MatMul input 1."""
    # Pattern: Const(u8) -> Convert(f16) -> Subtract(Const(zp_u8)->Convert(f16)) -> Multiply(Const(scale_f16)) -> Convert(f32) -> MatMul
    conv_f32 = mm_node.input(1).get_source_output().get_node()
    mul_node = conv_f32.input(0).get_source_output().get_node()
    sub_node = mul_node.input(0).get_source_output().get_node()
    scale_node = mul_node.input(1).get_source_output().get_node()
    w_conv = sub_node.input(0).get_source_output().get_node()
    zp_conv = sub_node.input(1).get_source_output().get_node()
    w_const = w_conv.input(0).get_source_output().get_node()
    zp_const = zp_conv.input(0).get_source_output().get_node()
    return (
        w_const.get_data(),
        zp_const.get_data(),
        scale_node.get_data(),
    )


def build_compact_model(src_dir: Path, dst_dir: Path, max_vocab: int, compress_mtp_u8: bool = True) -> None:
    if dst_dir.exists():
        shutil.rmtree(dst_dir)
    dst_dir.mkdir(parents=True)

    skip_copy = {
        "openvino_language_model.xml",
        "openvino_language_model.bin",
        "openvino_text_embeddings_model.xml",
        "openvino_text_embeddings_model.bin",
        "openvino_tokenizer.xml",
        "openvino_tokenizer.bin",
        "openvino_detokenizer.xml",
        "openvino_detokenizer.bin",
        "config.json",
        "generation_config.json",
        "tokenizer.json",
        ".cache",
    }
    if compress_mtp_u8:
        skip_copy.update({"openvino_mtp_model.xml", "openvino_mtp_model.bin"})

    for item in src_dir.iterdir():
        if item.name in skip_copy:
            continue
        os.symlink(item.resolve(), dst_dir / item.name)

    core = ov.Core()

    # 1. Tokenizer IR (traverse dynamically from BPETokenizer inputs)
    tok_m = core.read_model(str(src_dir / "openvino_tokenizer.xml"))
    bpe = find_single_op(tok_m, "BPETokenizer")
    c_vb, c_ve, c_vc = (bpe.input(i).get_source_output().get_node() for i in (5, 6, 7))
    c_mlb, c_mle, c_mlc = (bpe.input(i).get_source_output().get_node() for i in (8, 9, 10))
    c_mrb, c_mre, c_mrc = (bpe.input(i).get_source_output().get_node() for i in (11, 12, 13))
    c_added_ids = bpe.input(17).get_source_output().get_node()

    vocab_bytes = extract_string_list(c_vb.get_data(), c_ve.get_data(), c_vc.get_data())
    merges_left = extract_string_list(c_mlb.get_data(), c_mle.get_data(), c_mlc.get_data())
    merges_right = extract_string_list(c_mrb.get_data(), c_mre.get_data(), c_mrc.get_data())
    added_ids = [int(x) for x in c_added_ids.get_data()]

    keep_orig_ids, kept_merge_indices, orig_to_compact = select_bpe_closed_vocab(
        vocab_bytes, merges_left, merges_right, added_ids, max_vocab
    )
    compact_k = len(keep_orig_ids)
    print(f"[{dst_dir.name}] Compact vocab K={compact_k}, merges={len(kept_merge_indices)}", flush=True)

    vb, ve, vc = pack_string_list([vocab_bytes[i] for i in keep_orig_ids])
    replace_const_op(c_vb, vb)
    replace_const_op(c_ve, ve)
    replace_const_op(c_vc, vc)

    mlb, mle, mlc = pack_string_list([merges_left[i] for i in kept_merge_indices])
    mrb, mre, mrc = pack_string_list([merges_right[i] for i in kept_merge_indices])
    replace_const_op(c_mlb, mlb)
    replace_const_op(c_mle, mle)
    replace_const_op(c_mlc, mlc)
    replace_const_op(c_mrb, mrb)
    replace_const_op(c_mre, mre)
    replace_const_op(c_mrc, mrc)
    replace_const_op(c_added_ids, np.array([orig_to_compact[i] for i in added_ids], dtype=np.int32))
    tok_m.validate_nodes_and_infer_types()
    ov.save_model(tok_m, str(dst_dir / "openvino_tokenizer.xml"), compress_to_fp16=False)
    del tok_m

    # 2. Detokenizer IR
    detok_m = core.read_model(str(src_dir / "openvino_detokenizer.xml"))
    vdec = find_single_op(detok_m, "VocabDecoder")
    d_vb, d_ve, d_vc, d_skip = (vdec.input(i).get_source_output().get_node() for i in (1, 2, 3, 4))
    replace_const_op(d_vb, vb)
    replace_const_op(d_ve, ve)
    replace_const_op(d_vc, vc)
    old_skip = [int(x) for x in d_skip.get_data()]
    new_skip = np.array([orig_to_compact[i] for i in old_skip if i in orig_to_compact], dtype=np.int32)
    replace_const_op(d_skip, new_skip)
    detok_m.validate_nodes_and_infer_types()
    ov.save_model(detok_m, str(dst_dir / "openvino_detokenizer.xml"), compress_to_fp16=False)
    del detok_m

    # 3. Text Embeddings IR
    emb_m = core.read_model(str(src_dir / "openvino_text_embeddings_model.xml"))
    eops = {o.get_friendly_name(): o for o in emb_m.get_ops()}
    w_emb = eops["self._openvino_orig_weight"].get_data()[keep_orig_ids]
    s_emb = eops["self._openvino_orig_weight/scale"].get_data()[keep_orig_ids]
    replace_const_op(eops["self._openvino_orig_weight"], w_emb)
    replace_const_op(eops["self._openvino_orig_weight/scale"], s_emb)
    emb_m.validate_nodes_and_infer_types()
    ov.save_model(emb_m, str(dst_dir / "openvino_text_embeddings_model.xml"), compress_to_fp16=False)
    print(
        f"[{dst_dir.name}] text_embeddings.bin = {(dst_dir / 'openvino_text_embeddings_model.bin').stat().st_size / (1024**2):.1f} MiB",
        flush=True,
    )
    del emb_m

    # 4. Language Model IR (lm_head [K, H] in U4, MatMul remains final node!)
    lm_m = core.read_model(str(src_dir / "openvino_language_model.xml"))
    mm_node = next(
        o for o in lm_m.get_ops() if o.get_type_name() == "MatMul" and "lm_head" in o.get_friendly_name()
    )
    w_u8, zp_u8, sc_f16 = trace_u8_linear_weights(mm_node)
    w_target = (w_u8[keep_orig_ids].astype(np.float16) - zp_u8[keep_orig_ids].astype(np.float16)) * sc_f16[keep_orig_ids].astype(np.float16)
    hidden_dim = w_target.shape[1]

    w_u4, zp_u4, sc_u4 = quantize_group_u4(w_target, group_size=128)
    dequant_node = make_u4_dequant_node(w_u4, zp_u4, sc_u4, (compact_k, hidden_dim), "lm_head_u4")

    hidden_in = mm_node.input(0).get_source_output()
    new_mm = ops.matmul(hidden_in, dequant_node.output(0), transpose_a=False, transpose_b=True)
    new_mm.set_friendly_name(mm_node.get_friendly_name())
    for consumer in list(mm_node.output(0).get_target_inputs()):
        consumer.replace_source_output(new_mm.output(0))
    new_mm.output(0).set_names({"logits"})

    lm_m.validate_nodes_and_infer_types()
    ov.save_model(lm_m, str(dst_dir / "openvino_language_model.xml"), compress_to_fp16=False)
    print(
        f"[{dst_dir.name}] language_model.bin = {(dst_dir / 'openvino_language_model.bin').stat().st_size / (1024**2):.1f} MiB",
        flush=True,
    )
    del lm_m

    # 5. Optional: compress MTP down_proj from U8 -> U4
    if compress_mtp_u8 and (src_dir / "openvino_mtp_model.xml").exists():
        mtp_m = core.read_model(str(src_dir / "openvino_mtp_model.xml"))
        for op in list(mtp_m.get_ops()):
            if op.get_type_name() == "MatMul" and "down_proj" in op.get_friendly_name():
                w_u8, zp_u8, sc_f16 = trace_u8_linear_weights(op)
                if w_u8.dtype == np.uint8:
                    w_f16 = (w_u8.astype(np.float16) - zp_u8.astype(np.float16)) * sc_f16.astype(np.float16)
                    wu4, zpu4, scu4 = quantize_group_u4(w_f16, group_size=128)
                    dq = make_u4_dequant_node(wu4, zpu4, scu4, w_f16.shape, "mtp_down_u4")
                    new_mtp_mm = ops.matmul(op.input(0).get_source_output(), dq.output(0), transpose_a=False, transpose_b=True)
                    new_mtp_mm.set_friendly_name(op.get_friendly_name())
                    for c in list(op.output(0).get_target_inputs()):
                        c.replace_source_output(new_mtp_mm.output(0))
        mtp_m.validate_nodes_and_infer_types()
        ov.save_model(mtp_m, str(dst_dir / "openvino_mtp_model.xml"), compress_to_fp16=False)
        print(
            f"[{dst_dir.name}] mtp_model.bin = {(dst_dir / 'openvino_mtp_model.bin').stat().st_size / (1024**2):.1f} MiB",
            flush=True,
        )
        del mtp_m

    del core

    # 6. Metadata JSONs
    cfg = json.loads((src_dir / "config.json").read_text(encoding="utf-8"))
    for key in ("image_token_id", "video_token_id", "vision_start_token_id", "vision_end_token_id"):
        if key in cfg and cfg[key] in orig_to_compact:
            cfg[key] = orig_to_compact[cfg[key]]
    tcfg = cfg.get("text_config", {})
    if tcfg.get("eos_token_id") in orig_to_compact:
        tcfg["eos_token_id"] = orig_to_compact[tcfg["eos_token_id"]]
    tcfg["vocab_size"] = compact_k
    (dst_dir / "config.json").write_text(json.dumps(cfg, indent=2) + "\n", encoding="utf-8")

    gcfg = json.loads((src_dir / "generation_config.json").read_text(encoding="utf-8"))
    if gcfg.get("eos_token_id") in orig_to_compact:
        gcfg["eos_token_id"] = orig_to_compact[gcfg["eos_token_id"]]
    (dst_dir / "generation_config.json").write_text(json.dumps(gcfg, indent=2) + "\n", encoding="utf-8")

    tj = json.loads((src_dir / "tokenizer.json").read_text(encoding="utf-8"))
    old_vocab = tj["model"]["vocab"]
    tj["model"]["vocab"] = {tok: orig_to_compact[idx] for tok, idx in old_vocab.items() if idx in orig_to_compact}
    old_merges = tj["model"]["merges"]
    tj["model"]["merges"] = [old_merges[i] for i in kept_merge_indices]
    for item in tj.get("added_tokens", []):
        if item["id"] in orig_to_compact:
            item["id"] = orig_to_compact[item["id"]]
    (dst_dir / "tokenizer.json").write_text(json.dumps(tj, ensure_ascii=False) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--src", type=Path, default=Path("/home/duynab/Opt/models/openvino-qwen35-4b-int4"))
    parser.add_argument("--dst", type=Path, required=True)
    parser.add_argument("--max-vocab", type=int, default=65536)
    parser.add_argument("--no-compress-mtp", action="store_true")
    args = parser.parse_args()
    build_compact_model(args.src, args.dst, args.max_vocab, compress_mtp_u8=not args.no_compress_mtp)


if __name__ == "__main__":
    main()
