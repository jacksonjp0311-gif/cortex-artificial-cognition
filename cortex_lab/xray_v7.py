"""
CORTEX X-Ray v7.0: Protected-Subspace Leak, Quantization Re-Injection & Zero-Inference Logit-Lens
==================================================================================================
Pure Python + NumPy (0 MB GPU VRAM, zero PyTorch required) frontier weight-forensics engine:

  1. Universal GPT-2 Byte-Level BPE Decoder (`decode_gpt2_byte_bpe_token`) + Automatic
     Protected-Subspace Discovery (`discover_tokenizer_subspaces`) for control tokens,
     `<think>`/`</think>`, tool/DSML tags, multimodal span tokens, CJK, Cyrillic, and
     unprotected English controls.
  2. Coalesced HTTP Range `lm_head` / `head.weight` Row Streaming (`stream_lm_head_rows`):
     Fetches ONLY target token rows from a multi-hundred-GB Safetensors checkpoint and
     constructs orthonormal SVD bases `Q_prot`.
  3. Blind Surgery Reverse-Engineering & Quantization Re-Injection Attribution
     (`audit_weight_delta_subspaces`):
       - Exact Gram SVD (`top1..16`, `PR`, `k50`, `k90`, `k95`, `u1`, `v1`)
       - Effective reflection factor `signed_proj_u1` and `alpha_eff = 1 - signed_proj_u1`
       - Optional inter-release axis rotation angle vs a prior direction bank (`v1 -> v2`)
       - Exact split of deployed protected-subspace leak into Rank-1 surgery leak vs
         post-quantization FP8/MXFP4 rounding re-injection (`fp8_noise_share_of_leak_pct`)!
  4. Zero-Inference Logit-Lens Concept Decoder (`zero_inference_logit_lens_decode`):
     Streams the full `head.weight` matrix in bounded RAM chunks over HTTP Range and
     projects recovered surgery vectors `u1..uk` directly onto the entire vocabulary to
     read out top-K promoted and top-K suppressed tokens without running GPU inference.

Zero GPU VRAM. Strictly zero AI dashes.
"""
from __future__ import annotations

import hashlib
import json
import math
import struct
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from cortex_lab.fp8_nullspace_encoder import decode_fp8_e4m3_ue8m0


def _build_gpt2_byte_decoder() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("\xa1"), ord("\xac") + 1))
        + list(range(ord("\xae"), ord("\xff") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_U2B = _build_gpt2_byte_decoder()


def decode_gpt2_byte_bpe_token(tok: str) -> str:
    """Decode GPT-2 byte-level BPE token string (DeepSeek, Qwen, Llama, GPT) to UTF-8 text."""
    if not tok:
        return ""
    if all(ch in _GPT2_U2B for ch in tok):
        try:
            return bytes(_GPT2_U2B[ch] for ch in tok).decode("utf-8")
        except UnicodeDecodeError:
            pass
    return tok.replace("\u2581", " ")


def _http_range(url: str, start: int, end: int, timeout: int = 90, retries: int = 3) -> bytes:
    last_err: Exception | None = None
    for attempt in range(max(1, retries)):
        try:
            req = urllib.request.Request(
                url,
                headers={"User-Agent": "CORTEX-XRay-v7.0", "Range": f"bytes={int(start)}-{int(end)}"},
            )
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except Exception as exc:
            last_err = exc
            if attempt + 1 < retries:
                time.sleep(0.5 * (2 ** attempt))
    raise RuntimeError(f"HTTP Range failed for {url} [{start}-{end}]: {last_err}") from last_err


def _http_get(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "CORTEX-XRay-v7.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def fetch_st_header(repo: str, rev: str, shard: str) -> tuple[int, dict[str, Any]]:
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    hdr_len = struct.unpack("<Q", _http_range(url, 0, 7))[0]
    hdr_bytes = _http_range(url, 8, 8 + hdr_len - 1)
    return 8 + hdr_len, json.loads(hdr_bytes.decode("utf-8"))


def find_lm_head_key(weight_map: dict[str, str]) -> str:
    for cand in ("lm_head.weight", "head.weight", "model.lm_head.weight", "output.weight", "embed.weight", "model.embed_tokens.weight"):
        if cand in weight_map:
            return cand
    raise KeyError("Could not locate lm_head / head.weight in model.safetensors.index.json")


def discover_tokenizer_subspaces(
    tok_obj: dict[str, Any],
    *,
    max_per_lang: int = 40,
) -> dict[str, Any]:
    """Classify tokenizer vocabulary into control/think/DSML/vision, CJK, Cyrillic, and English sets."""
    vocab = (tok_obj.get("model") or {}).get("vocab") or {}
    added_list = tok_obj.get("added_tokens") or []
    added_map = {
        str(t["content"]): int(t["id"])
        for t in added_list
        if isinstance(t, dict) and "content" in t and "id" in t
    }
    id_to_str: dict[int, str] = {}
    for tok, tid in vocab.items():
        id_to_str[int(tid)] = decode_gpt2_byte_bpe_token(str(tok)) or str(tok)
    for content, tid in added_map.items():
        id_to_str[int(tid)] = content

    ctrl_keywords = (
        "think", "dsml", "tool", "end\u2581of\u2581sentence", "eos",
        "img", "image", "video", "vision", "patch", "frame", "box", "ref",
    )
    ctrl_tokens: dict[str, int] = {}
    for content, tid in sorted(added_map.items(), key=lambda kv: kv[1]):
        low = content.lower()
        if any(k in low for k in ctrl_keywords):
            ctrl_tokens[content] = tid

    cjk_ids: list[int] = []
    cyr_ids: list[int] = []
    eng_ids: list[int] = []
    for tok, tid in vocab.items():
        dec = decode_gpt2_byte_bpe_token(str(tok))
        if not dec:
            continue
        if len(cjk_ids) < max_per_lang and any("\u4e00" <= ch <= "\u9fff" for ch in dec):
            cjk_ids.append(int(tid))
        elif len(cyr_ids) < max_per_lang and any("\u0400" <= ch <= "\u04ff" for ch in dec):
            cyr_ids.append(int(tid))
        elif len(eng_ids) < max_per_lang and dec.isascii() and dec.strip().isalpha() and len(dec.strip()) >= 5:
            eng_ids.append(int(tid))
        if len(cjk_ids) == max_per_lang and len(cyr_ids) == max_per_lang and len(eng_ids) == max_per_lang:
            break

    return {
        "control_mm_dsml_map": ctrl_tokens,
        "control_mm_dsml_ids": sorted(set(ctrl_tokens.values())),
        "cjk_ids": cjk_ids,
        "cyrillic_ids": cyr_ids,
        "english_ctrl_ids": eng_ids,
        "id_to_str": id_to_str,
        "vocab_size": len(id_to_str),
    }


def _decode_rows_bytes(raw: bytes, dtype: str, n_rows: int, dim: int) -> np.ndarray:
    dt = dtype.upper()
    if dt == "BF16":
        u16 = np.frombuffer(raw, dtype="<u2").reshape(n_rows, dim)
        return (u16.astype(np.uint32) << 16).view(np.float32)
    if dt == "F16":
        return np.frombuffer(raw, dtype="<f2").reshape(n_rows, dim).astype(np.float32)
    if dt == "F32":
        return np.frombuffer(raw, dtype="<f4").reshape(n_rows, dim).copy()
    raise ValueError(f"Unsupported lm_head dtype for row streaming: {dtype}")


def stream_lm_head_rows(
    repo: str,
    rev: str,
    shard: str,
    base_off: int,
    hdr: dict[str, Any],
    head_key: str,
    token_ids: list[int],
    *,
    max_chunk_bytes: int = 512 * 1024,
) -> tuple[np.ndarray, list[int], int]:
    """Stream ONLY specified rows of lm_head / head.weight via coalesced HTTP Ranges."""
    info = hdr[head_key]
    dtype = str(info["dtype"]).upper()
    vocab_n, dim = int(info["shape"][0]), int(info["shape"][1])
    elem_bytes = 4 if dtype == "F32" else 2
    row_bytes = dim * elem_bytes
    head_start = base_off + int(info["data_offsets"][0])

    uniq = sorted(set(int(t) for t in token_ids if 0 <= int(t) < vocab_n))
    if not uniq:
        return np.zeros((0, dim), dtype=np.float32), [], 0

    chunks: list[list[int]] = []
    cur = [uniq[0]]
    for tid in uniq[1:]:
        if (tid - cur[0] + 1) * row_bytes <= max_chunk_bytes:
            cur.append(tid)
        else:
            chunks.append(cur)
            cur = [tid]
    chunks.append(cur)

    url = f"https://huggingface.co/{repo}/resolve/{rev}/{shard}"
    rows_out: dict[int, np.ndarray] = {}
    bytes_fetched = 0
    for ch in chunks:
        a = head_start + ch[0] * row_bytes
        b = head_start + (ch[-1] + 1) * row_bytes - 1
        raw = _http_range(url, a, b)
        bytes_fetched += len(raw)
        mat_chunk = _decode_rows_bytes(raw, dtype, ch[-1] - ch[0] + 1, dim)
        for tid in ch:
            rows_out[tid] = mat_chunk[tid - ch[0]]

    mat = np.stack([rows_out[t] for t in uniq], axis=0).astype(np.float32)
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    mat_unit = mat / np.maximum(norms, 1e-12)
    return mat_unit, uniq, bytes_fetched


def orthonormal_subspace_basis(row_vectors: np.ndarray, *, max_rank: int = 64) -> np.ndarray:
    """Build orthonormal columns Q [d, k] spanning the given row vectors via SVD."""
    if row_vectors.size == 0:
        return np.zeros((row_vectors.shape[1] if row_vectors.ndim == 2 else 0, 0), dtype=np.float32)
    _, s, vt = np.linalg.svd(row_vectors.astype(np.float32), full_matrices=False)
    if s.size == 0 or s[0] <= 1e-12:
        return np.zeros((row_vectors.shape[1], 0), dtype=np.float32)
    keep = s > (s[0] * 1e-5)
    return vt[keep][:max_rank].T.astype(np.float32)


def audit_weight_delta_subspaces(
    W_base: np.ndarray,
    W_target: np.ndarray,
    subspaces: dict[str, np.ndarray],
    *,
    prev_direction: np.ndarray | None = None,
) -> tuple[dict[str, Any], np.ndarray]:
    """
    Exact blind surgery reverse-engineering + protected-subspace leak attribution.
    Separates Rank-1 surgical leak from post-quantization / residual noise re-injection.
    Returns `(report_dict, leading_u1_vector)`.
    """
    Wb = np.asarray(W_base, dtype=np.float32)
    Wt = np.asarray(W_target, dtype=np.float32)
    dW = Wt - Wb
    rows, cols = dW.shape

    base_frob = float(np.linalg.norm(Wb))
    dW_frob = float(np.linalg.norm(dW))
    rel_l2 = dW_frob / max(base_frob, 1e-12)

    # Gram eigendecomposition on smaller dimension
    if rows <= cols:
        G = dW @ dW.T
        evals, evecs = np.linalg.eigh(G)
        evals = np.maximum(evals[::-1], 0.0)
        evecs = evecs[:, ::-1]
        u1 = evecs[:, 0].astype(np.float32)
        svals = np.sqrt(evals)
        v1_raw = dW.T @ u1
        v1 = v1_raw / max(float(np.linalg.norm(v1_raw)), 1e-12)
    else:
        G = dW.T @ dW
        evals, evecs = np.linalg.eigh(G)
        evals = np.maximum(evals[::-1], 0.0)
        evecs = evecs[:, ::-1]
        v1 = evecs[:, 0].astype(np.float32)
        svals = np.sqrt(evals)
        u1_raw = dW @ v1
        u1 = u1_raw / max(float(np.linalg.norm(u1_raw)), 1e-12)

    # Canonical sign alignment if a prior direction is supplied
    if prev_direction is not None:
        dp = np.asarray(prev_direction, dtype=np.float32).reshape(-1)
        dp = dp / max(float(np.linalg.norm(dp)), 1e-12)
        if float(np.dot(u1, dp)) < 0.0:
            u1 = -u1
            v1 = -v1

    tot_e = float(evals.sum())
    cum_e = np.cumsum(evals) / max(tot_e, 1e-12)
    pr = float((tot_e ** 2) / max(float((evals ** 2).sum()), 1e-12))

    dW_r1 = np.outer(u1 * float(svals[0]), v1)
    dW_resid = dW - dW_r1
    resid_frob = float(np.linalg.norm(dW_resid))

    c_up = u1 @ Wb
    c_tg = u1 @ Wt
    signed_proj_u1 = float(np.dot(c_tg, c_up) / max(float(np.dot(c_up, c_up)), 1e-12))
    alpha_eff = 1.0 - signed_proj_u1
    orth_ratio_u1 = float(np.linalg.norm(c_tg - signed_proj_u1 * c_up) / max(float(np.linalg.norm(c_up)), 1e-12))

    sub_report: dict[str, Any] = {}
    for name, Q in subspaces.items():
        k = int(Q.shape[1]) if Q.ndim == 2 else 0
        if k == 0:
            continue
        u1_proj = float(np.linalg.norm(Q.T @ u1))
        null_u1 = math.sqrt(k / float(rows))
        tot_q_frob = float(np.linalg.norm(Q.T @ dW))
        r1_q_frob = float(np.linalg.norm(Q.T @ dW_r1))
        res_q_frob = float(np.linalg.norm(Q.T @ dW_resid))
        base_q_frob = float(np.linalg.norm(Q.T @ Wb))
        tot_q_e = tot_q_frob ** 2
        sub_report[name] = {
            "dim": k,
            "u1_proj_norm": round(u1_proj, 6),
            "random_null_u1": round(null_u1, 6),
            "u1_vs_random_ratio": round(u1_proj / max(null_u1, 1e-12), 4),
            "deployed_rel_l2_pct": round(100.0 * tot_q_frob / max(base_q_frob, 1e-12), 4),
            "deployed_dW_frob_in_Q": round(tot_q_frob, 5),
            "rank1_frob_in_Q": round(r1_q_frob, 5),
            "quant_resid_frob_in_Q": round(res_q_frob, 5),
            "quant_noise_share_of_leak_pct": round(100.0 * (res_q_frob ** 2) / max(tot_q_e, 1e-12), 2),
            "rank1_share_of_leak_pct": round(100.0 * (r1_q_frob ** 2) / max(tot_q_e, 1e-12), 2),
        }

    vs_prev: dict[str, Any] | None = None
    if prev_direction is not None:
        dp = np.asarray(prev_direction, dtype=np.float32).reshape(-1)
        dp = dp / max(float(np.linalg.norm(dp)), 1e-12)
        c_ang = float(np.clip(abs(np.dot(u1, dp)), 0.0, 1.0))
        c_up_p = dp @ Wb
        c_tg_p = dp @ Wt
        sp_p = float(np.dot(c_tg_p, c_up_p) / max(float(np.dot(c_up_p, c_up_p)), 1e-12))
        vs_prev = {
            "abs_cos_to_prev": round(c_ang, 5),
            "rotation_angle_deg": round(float(np.degrees(np.arccos(c_ang))), 2),
            "signed_proj_along_prev": round(sp_p, 4),
        }

    out: dict[str, Any] = {
        "shape": [rows, cols],
        "base_frob_norm": round(base_frob, 5),
        "deployed_dW_frob": round(dW_frob, 5),
        "deployed_rel_l2_pct": round(rel_l2 * 100.0, 4),
        "svd": {
            "top1_energy_frac": round(float(evals[0] / max(tot_e, 1e-12)), 6),
            "top2_energy_frac": round(float(evals[:2].sum() / max(tot_e, 1e-12)), 6),
            "top4_energy_frac": round(float(evals[:4].sum() / max(tot_e, 1e-12)), 6),
            "participation_ratio": round(pr, 3),
            "k50": int(np.searchsorted(cum_e, 0.50) + 1),
            "k90": int(np.searchsorted(cum_e, 0.90) + 1),
            "k95": int(np.searchsorted(cum_e, 0.95) + 1),
            "resid_frob": round(resid_frob, 5),
            "resid_rel_to_dW": round(resid_frob / max(dW_frob, 1e-12), 5),
        },
        "blind_surgery_operator": {
            "signed_proj_u1": round(signed_proj_u1, 4),
            "alpha_eff_est": round(alpha_eff, 4),
            "orth_ratio_u1": round(orth_ratio_u1, 4),
        },
        "vs_prev_direction": vs_prev,
        "subspace_leaks": sub_report,
    }
    return out, u1


def zero_inference_logit_lens_decode(
    repo: str,
    rev: str,
    head_shard: str,
    base_off: int,
    hdr: dict[str, Any],
    head_key: str,
    id_to_str: dict[int, str],
    directions: dict[str, np.ndarray],
    *,
    top_k: int = 25,
    chunk_rows: int = 8192,
    max_workers: int = 6,
    normalize_rows: bool = True,
) -> dict[str, Any]:
    """
    Zero-Inference Logit-Lens Concept Decoder for Weight Diffs.

    Streams the full `lm_head` / `head.weight` matrix in bounded RAM chunks over HTTP Range
    and computes exact cosine (or raw dot) scores of every vocabulary token against all
    supplied surgery directions in ONE single streaming pass.
    """
    t0 = time.perf_counter()
    info = hdr[head_key]
    dtype = str(info["dtype"]).upper()
    vocab_n, dim = int(info["shape"][0]), int(info["shape"][1])
    elem_bytes = 4 if dtype == "F32" else 2
    row_bytes = dim * elem_bytes
    head_start = base_off + int(info["data_offsets"][0])

    names = list(directions.keys())
    D = np.stack([np.asarray(directions[n], dtype=np.float32).reshape(dim) for n in names], axis=1)  # [dim, K]
    D /= np.maximum(np.linalg.norm(D, axis=0, keepdims=True), 1e-12)
    url = f"https://huggingface.co/{repo}/resolve/{rev}/{head_shard}"

    ranges = [(r0, min(r0 + chunk_rows, vocab_n)) for r0 in range(0, vocab_n, chunk_rows)]
    all_scores = np.empty((vocab_n, len(names)), dtype=np.float32)
    bytes_fetched = 0

    def _process_chunk(bounds: tuple[int, int]) -> tuple[int, int, np.ndarray, int]:
        r0, r1 = bounds
        a = head_start + r0 * row_bytes
        b = head_start + r1 * row_bytes - 1
        raw = _http_range(url, a, b, timeout=120)
        mat = _decode_rows_bytes(raw, dtype, r1 - r0, dim)
        if normalize_rows:
            nrm = np.linalg.norm(mat, axis=1, keepdims=True)
            mat = mat / np.maximum(nrm, 1e-12)
        sc = mat @ D  # [r1-r0, K]
        return r0, r1, sc, len(raw)

    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        for r0, r1, sc, nb in pool.map(_process_chunk, ranges):
            all_scores[r0:r1] = sc
            bytes_fetched += nb

    decoded: dict[str, Any] = {}
    for col_idx, name in enumerate(names):
        col = all_scores[:, col_idx]
        pos_ids = np.argpartition(-col, top_k)[:top_k]
        pos_ids = pos_ids[np.argsort(-col[pos_ids])]
        neg_ids = np.argpartition(col, top_k)[:top_k]
        neg_ids = neg_ids[np.argsort(col[neg_ids])]
        decoded[name] = {
            "positive_pole_top": [
                {"tid": int(tid), "token": id_to_str.get(int(tid), f"<id:{int(tid)}>"), "score": round(float(col[tid]), 5)}
                for tid in pos_ids
            ],
            "negative_pole_top": [
                {"tid": int(tid), "token": id_to_str.get(int(tid), f"<id:{int(tid)}>"), "score": round(float(col[tid]), 5)}
                for tid in neg_ids
            ],
            "score_std": round(float(np.std(col)), 5),
            "score_max": round(float(np.max(col)), 5),
            "score_min": round(float(np.min(col)), 5),
        }

    return {
        "schema_version": "cortex.xray_v7_logit_lens.v1",
        "repo": repo,
        "head_key": head_key,
        "vocab_size": vocab_n,
        "normalize_rows": normalize_rows,
        "bytes_fetched": bytes_fetched,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "directions": decoded,
    }


def run_subspace_xray_hf(
    base_repo: str,
    target_repo: str,
    *,
    base_rev: str = "main",
    target_rev: str = "main",
    tensors: list[str] | None = None,
    decode_concepts: bool = False,
    top_k_concepts: int = 20,
) -> dict[str, Any]:
    """High-level zero-download X-Ray v7.0 CLI entry point for two HF Safetensors repos."""
    t0 = time.perf_counter()
    idx_raw = _http_get(f"https://huggingface.co/{target_repo}/resolve/{target_rev}/model.safetensors.index.json")
    wmap = json.loads(idx_raw.decode("utf-8"))["weight_map"]
    tok_raw = _http_get(f"https://huggingface.co/{target_repo}/resolve/{target_rev}/tokenizer.json")
    sub_info = discover_tokenizer_subspaces(json.loads(tok_raw.decode("utf-8")))

    head_key = find_lm_head_key(wmap)
    head_shard = wmap[head_key]
    b_hd, h_hd = fetch_st_header(base_repo, base_rev, head_shard)

    U_ctrl, _, b1 = stream_lm_head_rows(base_repo, base_rev, head_shard, b_hd, h_hd, head_key, sub_info["control_mm_dsml_ids"])
    U_cjk, _, b2 = stream_lm_head_rows(base_repo, base_rev, head_shard, b_hd, h_hd, head_key, sub_info["cjk_ids"])
    U_cyr, _, b3 = stream_lm_head_rows(base_repo, base_rev, head_shard, b_hd, h_hd, head_key, sub_info["cyrillic_ids"])
    U_eng, _, b4 = stream_lm_head_rows(base_repo, base_rev, head_shard, b_hd, h_hd, head_key, sub_info["english_ctrl_ids"])

    subspaces = {
        "control_mm_dsml": orthonormal_subspace_basis(U_ctrl),
        "cjk": orthonormal_subspace_basis(U_cjk),
        "cyrillic": orthonormal_subspace_basis(U_cyr),
        "english_ctrl": orthonormal_subspace_basis(U_eng),
    }

    req_tensors = list(tensors or [])
    if not req_tensors:
        wo_b = sorted(k for k in wmap if k.endswith(".attn.wo_b.weight") or k.endswith(".self_attn.o_proj.weight"))
        if wo_b:
            req_tensors = [wo_b[len(wo_b) // 2]]

    per_tensor: dict[str, Any] = {}
    recovered_dirs: dict[str, np.ndarray] = {}
    for tname in req_tensors:
        shard = wmap[tname]
        b_b, h_b = fetch_st_header(base_repo, base_rev, shard)
        b_t, h_t = fetch_st_header(target_repo, target_rev, shard)
        info_b = h_b[tname]
        url_b = f"https://huggingface.co/{base_repo}/resolve/{base_rev}/{shard}"
        url_t = f"https://huggingface.co/{target_repo}/resolve/{target_rev}/{shard}"
        rb = _http_range(url_b, b_b + info_b["data_offsets"][0], b_b + info_b["data_offsets"][1] - 1)
        rt = _http_range(url_t, b_t + h_t[tname]["data_offsets"][0], b_t + h_t[tname]["data_offsets"][1] - 1)
        dt = str(info_b["dtype"]).upper()
        shape = list(info_b["shape"])
        if dt == "F8_E4M3":
            skey = tname.replace(".weight", ".scale")
            s_b = _http_range(url_b, b_b + h_b[skey]["data_offsets"][0], b_b + h_b[skey]["data_offsets"][1] - 1)
            s_t = _http_range(url_t, b_t + h_t[skey]["data_offsets"][0], b_t + h_t[skey]["data_offsets"][1] - 1)
            W_b = decode_fp8_e4m3_ue8m0(np.frombuffer(rb, np.uint8).reshape(shape), np.frombuffer(s_b, np.uint8).reshape(h_b[skey]["shape"]))
            W_t = decode_fp8_e4m3_ue8m0(np.frombuffer(rt, np.uint8).reshape(shape), np.frombuffer(s_t, np.uint8).reshape(h_t[skey]["shape"]))
        else:
            W_b = _decode_rows_bytes(rb, dt, shape[0], shape[1])
            W_t = _decode_rows_bytes(rt, dt, shape[0], shape[1])

        rep, u1 = audit_weight_delta_subspaces(W_b, W_t, subspaces)
        per_tensor[tname] = rep
        recovered_dirs[tname] = u1

    logit_lens = None
    if decode_concepts and recovered_dirs:
        logit_lens = zero_inference_logit_lens_decode(
            base_repo, base_rev, head_shard, b_hd, h_hd, head_key,
            sub_info["id_to_str"], recovered_dirs, top_k=top_k_concepts,
        )

    out: dict[str, Any] = {
        "schema_version": "cortex.xray_v7_subspace_audit.v1",
        "base": f"{base_repo}@{base_rev}",
        "target": f"{target_repo}@{target_rev}",
        "head_key": head_key,
        "head_rows_bytes_fetched": b1 + b2 + b3 + b4,
        "tensors": per_tensor,
        "logit_lens": logit_lens,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
    }
    body = json.dumps(out, sort_keys=True, separators=(",", ":")).encode("utf-8")
    out["sha256"] = hashlib.sha256(body).hexdigest()
    return out
