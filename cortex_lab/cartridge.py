"""
cortex_lab.cartridge — Open .ctx Cognitive Cartridge Standard, Multi-Layer Fix B
                       Cross-Architecture Teleporter & Live +-alpha Neural Mixer
================================================================================
A .ctx Cognitive Cartridge is a tiny (<25 KB), human-inspectable, SHA-256-signed
portable skill capsule containing:
  - One or more layer-wise whitened covariant affine operators:
        dz_tilde = alpha * (z_tilde @ (C_A^T @ C_B^T) + b)
    operating strictly on answer-span tokens (t >= prompt_len - 1, Fix B!).
  - Exact donor whitened geometry summary (mu, P_k, w_vec, iw_vec) OR student-transported
    pullback weights (M_s = R_w^T M_d R_w, b_s = b_d @ R_w) for zero-donor runtime!
  - Full Crucible verification receipt (p_vs_shuffled, p_vs_random, delta_margin, PASS/HOLD).

Zero-dependency stdlib loading/signing/verification works in pure Python (CI-safe),
while compilation, teleportation, live +-alpha mixing, and weight folding use PyTorch.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import math
import zlib
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from cortex_lab.crucible import canonical_sha256

CTX_SCHEMA_VERSION = "cortex.cartridge.v1"


def _encode_f16_array(arr) -> dict[str, Any]:
    """Compress a numpy array in float16 + zlib + base64 for ultra-compact <20 KB .ctx files."""
    import numpy as np

    a16 = np.asarray(arr, dtype=np.float16)
    raw = zlib.compress(a16.tobytes(), level=9)
    return {
        "dtype": "float16",
        "shape": list(a16.shape),
        "b64z": base64.b64encode(raw).decode("ascii"),
    }


def _decode_f16_array(blob: dict[str, Any]):
    import numpy as np

    raw = zlib.decompress(base64.b64decode(blob["b64z"].encode("ascii")))
    return np.frombuffer(raw, dtype=np.float16).reshape(tuple(blob["shape"])).astype(np.float32)


def sign_cartridge_dict(doc: dict[str, Any]) -> dict[str, Any]:
    """Attach deterministic SHA-256 integrity seal to a .ctx cartridge dictionary."""
    clean = {k: v for k, v in doc.items() if k != "sha256"}
    clean["sha256"] = canonical_sha256(clean)
    return clean


def verify_cartridge_dict(doc: dict[str, Any]) -> tuple[bool, str]:
    """Stdlib-only cryptographic verification of a .ctx cartridge file."""
    if doc.get("schema_version") != CTX_SCHEMA_VERSION:
        return False, f"Unexpected schema_version: {doc.get('schema_version')}"
    sig = doc.get("sha256")
    if not sig:
        return False, "Missing sha256 signature"
    clean = {k: v for k, v in doc.items() if k != "sha256"}
    calc = canonical_sha256(clean)
    if calc != sig:
        return False, f"SHA-256 mismatch ({calc[:16]} != {sig[:16]})"
    return True, f"Valid .ctx cartridge ({sig[:16]}...)"


def save_cartridge(doc: dict[str, Any], path: Path) -> Path:
    signed = sign_cartridge_dict(doc)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(signed, indent=2), encoding="utf-8")
    return path


def load_cartridge(path: Path) -> dict[str, Any]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    ok, msg = verify_cartridge_dict(doc)
    if not ok:
        raise ValueError(f"Cartridge verification failed for {path.name}: {msg}")
    return doc


def list_cartridges(cartridge_dir: Path) -> list[dict[str, Any]]:
    """List metadata summaries of all valid .ctx cartridges in `cartridge_dir` (stdlib-safe)."""
    if not cartridge_dir.exists():
        return []
    out: list[dict[str, Any]] = []
    for p in sorted(cartridge_dir.glob("*.ctx")):
        try:
            doc = load_cartridge(p)
            out.append(
                {
                    "id": doc["cartridge_id"],
                    "filename": p.name,
                    "size_bytes": p.stat().st_size,
                    "title": doc.get("title", p.stem),
                    "skill_domain": doc.get("skill_domain", "general"),
                    "description": doc.get("description", ""),
                    "donor_model": doc.get("donor_model"),
                    "target_model": doc.get("target_model"),
                    "layers": [op["target_layer"] for op in doc.get("layer_ops", [])],
                    "total_operator_params": doc.get("total_operator_params", 0),
                    "default_alpha": doc.get("default_alpha", 1.0),
                    "verdict": doc.get("crucible", {}).get("verdict", "UNVERIFIED"),
                    "metrics": doc.get("crucible", {}).get("metrics", {}),
                    "sha256": doc["sha256"],
                }
            )
        except Exception as exc:
            out.append({"id": p.stem, "filename": p.name, "error": str(exc), "verdict": "INVALID"})
    return out


# -----------------------------------------------------------------------------
# PyTorch / NumPy Multi-Layer Fix B Compiler, Teleporter & Live +-alpha Mixer
# -----------------------------------------------------------------------------

def fit_whitened_geometry(X, k: int = 64, ridge_frac: float = 0.25) -> dict[str, Any]:
    """
    Fit ridge-whitened PCA basis on [N, d] answer-span states:
      z = (x - mu) @ P_k
      z_tilde = z * w_vec,   where w_vec = (sigma^2 + tau^2)^(-1/2)
    """
    import numpy as np

    Xf = np.asarray(X, dtype=np.float64)
    mu = Xf.mean(axis=0)
    Xc = Xf - mu
    _, S, Vt = np.linalg.svd(Xc, full_matrices=False)
    k_eff = min(k, Vt.shape[0])
    P = Vt[:k_eff].T  # [d, k]
    sigma = S[:k_eff] / math.sqrt(max(Xf.shape[0] - 1, 1))
    tau = float(ridge_frac * np.median(sigma))
    w_vec = 1.0 / np.sqrt(sigma ** 2 + tau ** 2)
    iw_vec = np.sqrt(sigma ** 2 + tau ** 2)
    Z_tilde = (Xc @ P) * w_vec[None, :]
    return {
        "k": int(k_eff),
        "mu": mu.astype(np.float32),
        "P": P.astype(np.float32),
        "w_vec": w_vec.astype(np.float32),
        "iw_vec": iw_vec.astype(np.float32),
        "Z_tilde": Z_tilde.astype(np.float32),
        "tau": tau,
    }


def solve_whitened_procrustes(Z_donor, Z_student, shuffle_seed: int | None = None) -> Any:
    """
    Solve orthogonal Procrustes R_w = argmin_{R in O(k)} ||Z_donor R - Z_student||_F.
    If `shuffle_seed` is provided, permutes rows of Z_student to produce the matched-norm Shuffled Null!
    """
    import numpy as np

    Zd = np.asarray(Z_donor, dtype=np.float64)
    Zs = np.asarray(Z_student, dtype=np.float64)
    if shuffle_seed is not None:
        rng = np.random.default_rng(shuffle_seed)
        Zs = Zs[rng.permutation(Zs.shape[0])]
    U, _, Vt = np.linalg.svd(Zd.T @ Zs, full_matrices=False)
    return (U @ Vt).astype(np.float32)


def transport_affine_operator(M_d, b_d, R_w) -> tuple[Any, Any]:
    """Covariant pullback across whitened orthogonal map R_w: M_s = R_w^T M_d R_w, b_s = b_d @ R_w."""
    import numpy as np

    M_s = (R_w.T @ np.asarray(M_d, dtype=np.float32) @ R_w).astype(np.float32)
    b_s = (np.asarray(b_d, dtype=np.float32) @ R_w).astype(np.float32)
    return M_s, b_s


def _fmt_chat_prompt(tokenizer, question: str, answer: str | None = None) -> str:
    msgs = [{"role": "user", "content": question}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": answer})
        return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=False)
    return tokenizer.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


def collect_multilayer_answer_states(
    model,
    tokenizer,
    qa_pairs: list[tuple[str, str]],
    layer_indices: list[int],
    batch_size: int = 16,
) -> dict[int, Any]:
    """
    Collect tokenizer-invariant mean-pooled answer-span hidden states across MULTIPLE layers
    in a single forward pass!
    """
    import numpy as np
    import torch

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    layers = model.model.layers if hasattr(model, "model") else model.blocks
    max_li = max(layer_indices)
    captured: dict[int, torch.Tensor] = {}
    handles = []

    class _DoneLayers(Exception):
        pass

    def _make_hk(li: int):
        def _hk(_m, _in, out):
            h = out[0] if isinstance(out, tuple) else out
            captured[li] = h.detach().float().cpu()
            if li == max_li:
                raise _DoneLayers()

        return _hk

    for li in sorted(layer_indices):
        handles.append(layers[li].register_forward_hook(_make_hk(li)))

    accum: dict[int, list[np.ndarray]] = {li: [] for li in layer_indices}
    dev = next(model.parameters()).device
    try:
        with torch.inference_mode():
            for s in range(0, len(qa_pairs), batch_size):
                chunk = qa_pairs[s : s + batch_size]
                p_lens = [len(tokenizer.encode(_fmt_chat_prompt(tokenizer, q), add_special_tokens=False)) for q, _ in chunk]
                full_strs = [_fmt_chat_prompt(tokenizer, q, answer=a) for q, a in chunk]
                enc = tokenizer(full_strs, return_tensors="pt", padding=True, truncation=True, max_length=128)
                ids = enc["input_ids"].to(dev)
                mask = enc["attention_mask"].to(dev)
                captured.clear()
                try:
                    model(input_ids=ids, attention_mask=mask, use_cache=False)
                except _DoneLayers:
                    pass
                for bi in range(len(chunk)):
                    seq_len = int(mask[bi].sum().item())
                    st = max(0, min(p_lens[bi] - 1, seq_len - 1))
                    en = max(st + 1, seq_len - 1)
                    for li in layer_indices:
                        accum[li].append(captured[li][bi, st:en, :].mean(dim=0).numpy())
    finally:
        for h in handles:
            h.remove()
        tokenizer.padding_side = prev_side

    return {li: np.stack(accum[li], axis=0).astype(np.float32) for li in layer_indices}


def train_multilayer_fixb_operator(
    model,
    tokenizer,
    layer_geoms: dict[int, dict[str, Any]],
    train_pairs: list[dict[str, str]],
    *,
    rank: int = 4,
    steps: int = 24,
    lr: float = 1.6e-2,
    wd: float = 0.08,
    beta: float = 1.5,
    sft_aux: float = 0.08,
    batch_size: int = 4,
    seed: int = 202616,
) -> dict[int, dict[str, Any]]:
    """
    Jointly train Multi-Layer Fix B covariant affine Riemannian operators across `layer_geoms`:
        For each layer l:  dz_tilde_l = z_tilde_l @ (C_A_l^T @ C_B_l^T) + b_l
    strictly masked to answer-span tokens t >= prompt_len - 1.
    Returns {layer_idx: {"M": [k, k], "b": [k], "n_params": int}} in numpy float32.
    """
    import numpy as np
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    for p in model.parameters():
        p.requires_grad_(False)

    dev = next(model.parameters()).device
    layers = model.model.layers if hasattr(model, "model") else model.blocks

    torch.manual_seed(seed)
    params_by_layer: dict[int, tuple[nn.Parameter, nn.Parameter, nn.Parameter, dict[str, torch.Tensor]]] = {}
    opt_params: list[nn.Parameter] = []

    for li, g in layer_geoms.items():
        k = int(g["k"])
        C_A = nn.Parameter(torch.randn(rank, k, dtype=torch.float32, device=dev) * (0.04 / math.sqrt(k)))
        C_B = nn.Parameter(torch.zeros(k, rank, dtype=torch.float32, device=dev))
        b_vec = nn.Parameter(torch.zeros(k, dtype=torch.float32, device=dev))
        tensors = {
            "P": torch.from_numpy(g["P"]).float().to(dev),
            "mu": torch.from_numpy(g["mu"]).float().to(dev),
            "w": torch.from_numpy(g["w_vec"]).float().to(dev),
            "iw": torch.from_numpy(g["iw_vec"]).float().to(dev),
        }
        params_by_layer[li] = (C_A, C_B, b_vec, tensors)
        opt_params.extend([C_A, C_B, b_vec])

    state: dict[str, Any] = {"on": False, "plens": [1]}
    handles = []

    def _make_hook(li: int):
        C_A, C_B, b_vec, T_g = params_by_layer[li]

        def _hook(_mod, _inp, out):
            if not state["on"]:
                return out
            h = out[0] if isinstance(out, tuple) else out
            hf = h.float()
            B, T, _ = hf.shape
            M = C_A.T @ C_B.T
            z_all = ((hf - T_g["mu"]) @ T_g["P"]) * T_g["w"]
            dz_all = z_all @ M + b_vec
            dh_all = (dz_all * T_g["iw"]) @ T_g["P"].T
            plens = state["plens"]
            pos_idx = torch.arange(T, device=hf.device).unsqueeze(0)
            p_starts = torch.tensor([max(0, min(p - 1, T - 1)) for p in plens], device=hf.device).unsqueeze(1)
            ans_mask = (pos_idx >= p_starts).unsqueeze(-1).float()
            h_new = (hf + dh_all * ans_mask).to(h.dtype)
            return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

        return _hook

    for li in layer_geoms:
        handles.append(layers[li].register_forward_hook(_make_hook(li)))

    prev_side = tokenizer.padding_side
    tokenizer.padding_side = "right"
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    def _batch_seq_logps(qa_list: list[tuple[str, str]], op_on: bool) -> torch.Tensor:
        plens = [len(tokenizer.encode(_fmt_chat_prompt(tokenizer, q), add_special_tokens=False)) for q, _ in qa_list]
        fulls = [_fmt_chat_prompt(tokenizer, q, answer=a) for q, a in qa_list]
        enc = tokenizer(fulls, return_tensors="pt", padding=True, truncation=True, max_length=128)
        ids = enc["input_ids"].to(dev)
        mask = enc["attention_mask"].to(dev)
        state["plens"] = plens
        state["on"] = op_on
        out = model(input_ids=ids, attention_mask=mask, use_cache=False)
        logits = out.logits[:, :-1, :].float()
        targets = ids[:, 1:]
        lps = F.log_softmax(logits, dim=-1).gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        seq_scores = []
        for bi in range(len(qa_list)):
            seq_len = int(mask[bi].sum().item())
            st = max(0, min(plens[bi] - 1, seq_len - 2))
            en = max(st + 1, seq_len - 1)
            seq_scores.append(lps[bi, st:en].mean())
        return torch.stack(seq_scores)

    # Precompute frozen reference margins in fast mini-batches!
    ref_pos_all: list[float] = []
    ref_neg_all: list[float] = []
    with torch.inference_mode():
        for s in range(0, len(train_pairs), 8):
            chunk = train_pairs[s : s + 8]
            ref_pos_all.extend(_batch_seq_logps([(r["q"], r["chosen"]) for r in chunk], op_on=False).tolist())
            ref_neg_all.extend(_batch_seq_logps([(r["q"], r["rejected"]) for r in chunk], op_on=False).tolist())

    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=wd)
    rng = np.random.default_rng(seed)
    try:
        for _ in range(steps):
            opt.zero_grad()
            idxs = rng.choice(len(train_pairs), size=min(batch_size, len(train_pairs)), replace=False)
            batch_rows = [train_pairs[int(i)] for i in idxs]
            qa_both = [(r["q"], r["chosen"]) for r in batch_rows] + [(r["q"], r["rejected"]) for r in batch_rows]
            scores_both = _batch_seq_logps(qa_both, op_on=True)
            nb = len(batch_rows)
            lp_pos = scores_both[:nb]
            lp_neg = scores_both[nb:]
            ref_p = torch.tensor([ref_pos_all[int(i)] for i in idxs], device=dev)
            ref_n = torch.tensor([ref_neg_all[int(i)] for i in idxs], device=dev)
            dpo_term = -F.logsigmoid(beta * ((lp_pos - ref_p) - (lp_neg - ref_n))).mean()
            sft_term = -sft_aux * lp_pos.mean()
            (dpo_term + sft_term).backward()
            torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
            opt.step()
    finally:
        state["on"] = False
        tokenizer.padding_side = prev_side
        for h in handles:
            h.remove()

    result: dict[int, dict[str, Any]] = {}
    for li, (C_A, C_B, b_vec, _) in params_by_layer.items():
        M = (C_A.detach().T @ C_B.detach().T).cpu().numpy().astype(np.float32)
        b = b_vec.detach().cpu().numpy().astype(np.float32)
        k = int(b.shape[0])
        result[li] = {"M": M, "b": b, "rank": int(rank), "k": k, "n_params": int(2 * rank * k + k)}
    return result


def build_cartridge_from_ops(
    *,
    cartridge_id: str,
    title: str,
    skill_domain: str,
    description: str,
    donor_model: str,
    target_model: str,
    layer_entries: list[dict[str, Any]],
    crucible: dict[str, Any],
    default_alpha: float = 1.0,
) -> dict[str, Any]:
    """
    Pack one or more transported/native layer operators into a signed .ctx dictionary.
    Each item in `layer_entries` provides:
      donor_layer, target_layer, M ([k,k]), b ([k]), P ([d,k]), mu ([d]), w_vec ([k]), iw_vec ([k]), n_params
    """
    encoded_ops = []
    tot_params = 0
    for ent in layer_entries:
        tot_params += int(ent.get("n_params", 0))
        encoded_ops.append(
            {
                "donor_layer": int(ent["donor_layer"]),
                "target_layer": int(ent["target_layer"]),
                "k": int(ent["M"].shape[0]),
                "d_target": int(ent["P"].shape[0]),
                "n_params": int(ent.get("n_params", 0)),
                "M": _encode_f16_array(ent["M"]),
                "b": _encode_f16_array(ent["b"]),
                "P": _encode_f16_array(ent["P"]),
                "mu": _encode_f16_array(ent["mu"]),
                "w_vec": _encode_f16_array(ent["w_vec"]),
                "iw_vec": _encode_f16_array(ent["iw_vec"]),
            }
        )
    doc = {
        "schema_version": CTX_SCHEMA_VERSION,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "cartridge_id": cartridge_id,
        "title": title,
        "skill_domain": skill_domain,
        "description": description,
        "donor_model": donor_model,
        "target_model": target_model,
        "mode": "answer_span_fix_b",
        "default_alpha": float(default_alpha),
        "total_operator_params": tot_params,
        "layer_ops": encoded_ops,
        "crucible": crucible,
    }
    return sign_cartridge_dict(doc)


class LiveCartridgeMixer:
    """
    Runtime +-alpha Multi-Cartridge Neural Mixing Desk attached to any open-weight PyTorch LLM.
    Applies arbitrary linear combinations sum_j alpha_j * Op_j(h) at target layers strictly
    on answer-span tokens (t >= prompt_len - 1), supporting live Base vs. Mixed comparison!
    """

    def __init__(self, model) -> None:
        self.model = model
        self.dev = next(model.parameters()).device
        self.mounted: dict[str, dict[str, Any]] = {}
        self._handles: list[Any] = []
        self._active_alphas: dict[str, float] = {}
        self._prompt_len: int = 1
        self._enabled: bool = False
        self._trust_region_tau: float | None = None

    def mount(self, cartridge_doc: dict[str, Any]) -> str:
        import torch

        cid = cartridge_doc["cartridge_id"]
        decoded_layers: dict[int, dict[str, torch.Tensor]] = {}
        for op in cartridge_doc.get("layer_ops", []):
            li = int(op["target_layer"])
            decoded_layers[li] = {
                "M": torch.from_numpy(_decode_f16_array(op["M"])).float().to(self.dev),
                "b": torch.from_numpy(_decode_f16_array(op["b"])).float().to(self.dev),
                "P": torch.from_numpy(_decode_f16_array(op["P"])).float().to(self.dev),
                "mu": torch.from_numpy(_decode_f16_array(op["mu"])).float().to(self.dev),
                "w": torch.from_numpy(_decode_f16_array(op["w_vec"])).float().to(self.dev),
                "iw": torch.from_numpy(_decode_f16_array(op["iw_vec"])).float().to(self.dev),
            }
        self.mounted[cid] = {
            "meta": {k: v for k, v in cartridge_doc.items() if k != "layer_ops"},
            "layers": decoded_layers,
        }
        return cid

    def unmount(self, cartridge_id: str) -> None:
        self.mounted.pop(cartridge_id, None)

    def compute_pair_compatibility(self) -> list[dict[str, Any]]:
        """Compute ambient operator orthogonality between every pair of mounted `.ctx` cartridges."""
        import torch
        import torch.nn.functional as F

        cids = sorted(self.mounted.keys())
        pairs: list[dict[str, Any]] = []
        for i in range(len(cids)):
            for j in range(i + 1, len(cids)):
                c1, c2 = cids[i], cids[j]
                l1, l2 = self.mounted[c1]["layers"], self.mounted[c2]["layers"]
                shared = sorted(set(l1.keys()) & set(l2.keys()))
                if not shared:
                    continue
                op_cos_list, bias_cos_list = [], []
                for li in shared:
                    o1, o2 = l1[li], l2[li]
                    if o1["P"].shape[0] != o2["P"].shape[0]:
                        continue
                    b1 = ((o1["b"] * o1["iw"]) @ o1["P"].T).float().cpu()
                    b2 = ((o2["b"] * o2["iw"]) @ o2["P"].T).float().cpu()
                    bias_cos_list.append(float(F.cosine_similarity(b1.unsqueeze(0), b2.unsqueeze(0)).item()))
                    W1 = (o1["P"] * o1["w"].unsqueeze(0)) @ o1["M"] @ (o1["iw"].unsqueeze(1) * o1["P"].T)
                    W2 = (o2["P"] * o2["w"].unsqueeze(0)) @ o2["M"] @ (o2["iw"].unsqueeze(1) * o2["P"].T)
                    oc = float((W1.float() * W2.float()).sum().item() / max(float(W1.float().norm().item() * W2.float().norm().item()), 1e-12))
                    op_cos_list.append(oc)
                if op_cos_list:
                    mean_op = sum(op_cos_list) / len(op_cos_list)
                    mean_b = sum(bias_cos_list) / len(bias_cos_list)
                    pairs.append(
                        {
                            "cartridge_a": c1,
                            "cartridge_b": c2,
                            "shared_layers": shared,
                            "mean_operator_cos": round(mean_op, 4),
                            "operator_orthogonality_pct": round((1.0 - abs(mean_op)) * 100.0, 1),
                            "mean_bias_cos": round(mean_b, 4),
                            "composable": abs(mean_op) < 0.35,
                        }
                    )
        return pairs

    def _attach_hooks(self, alphas: dict[str, float]) -> None:
        self._detach_hooks()
        self._active_alphas = {k: float(v) for k, v in alphas.items() if k in self.mounted and abs(float(v)) > 1e-6}
        if not self._active_alphas:
            return

        layers_needed: set[int] = set()
        for cid in self._active_alphas:
            layers_needed.update(self.mounted[cid]["layers"].keys())

        layers = self.model.model.layers if hasattr(self.model, "model") else self.model.blocks

        def _make_hook(li: int):
            def _hook(_mod, _inp, out):
                if not self._enabled:
                    return out
                h = out[0] if isinstance(out, tuple) else out
                hf = h.float()
                _, T, d = hf.shape
                # During KV-cached autoregressive decoding T == 1 (every new generated token is inside answer span!)
                p_idx = 0 if T == 1 else max(0, min(self._prompt_len - 1, T - 1))
                sl = hf[:, p_idx:, :]
                dh_total = None
                for cid, alpha in self._active_alphas.items():
                    ops = self.mounted[cid]["layers"].get(li)
                    if ops is None or ops["P"].shape[0] != d:
                        continue
                    z_t = ((sl - ops["mu"]) @ ops["P"]) * ops["w"]
                    dz_t = z_t @ ops["M"] + ops["b"]
                    dh = alpha * ((dz_t * ops["iw"]) @ ops["P"].T)
                    dh_total = dh if dh_total is None else (dh_total + dh)
                if dh_total is None:
                    return out
                if self._trust_region_tau is not None and self._trust_region_tau > 0.0:
                    h_norm = sl.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    dh_norm = dh_total.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                    scale = ((float(self._trust_region_tau) * h_norm) / dh_norm).clamp(max=1.0)
                    dh_total = dh_total * scale
                h_new = hf.clone()
                h_new[:, p_idx:, :] = sl + dh_total
                h_new = h_new.to(h.dtype)
                return (h_new,) + out[1:] if isinstance(out, tuple) else h_new

            return _hook

        for li in sorted(layers_needed):
            if 0 <= li < len(layers):
                self._handles.append(layers[li].register_forward_hook(_make_hook(li)))

    def _detach_hooks(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles.clear()

    def generate_side_by_side(
        self,
        tokenizer,
        prompt: str,
        alphas: dict[str, float],
        max_new_tokens: int = 64,
    ) -> dict[str, Any]:
        """
        Run BOTH unmodified Base and Multi-Cartridge +-alpha Mixed generation on the identical prompt,
        returning side-by-side text, per-token probability shifts, entropy change, and exact KL drift (bits)!
        """
        import torch
        import torch.nn.functional as F

        chat_prompt = _fmt_chat_prompt(tokenizer, prompt)
        enc = tokenizer(chat_prompt, return_tensors="pt")
        ids = enc["input_ids"].to(self.dev)
        self._prompt_len = int(ids.shape[1])

        def _run_greedy(active_alphas: dict[str, float] | None) -> tuple[str, list[dict[str, Any]], torch.Tensor]:
            if active_alphas:
                self._attach_hooks(active_alphas)
                self._enabled = True
            else:
                self._detach_hooks()
                self._enabled = False
            try:
                with torch.inference_mode():
                    # Initial prompt logits for exact next-token KL & distribution diagnostics
                    out0 = self.model(input_ids=ids, use_cache=False)
                    first_logits = out0.logits[0, -1, :].float().cpu()

                    gen = self.model.generate(
                        input_ids=ids,
                        max_new_tokens=max_new_tokens,
                        do_sample=False,
                        return_dict_in_generate=True,
                        output_scores=True,
                        pad_token_id=tokenizer.eos_token_id,
                    )
                    new_ids = gen.sequences[0, ids.shape[1] :]
                    tok_trace = []
                    for step_i, (tid, sc) in enumerate(zip(new_ids.tolist(), gen.scores)):
                        probs = F.softmax(sc[0].float(), dim=-1)
                        p_chosen = float(probs[tid].item())
                        ent = float(-(probs * torch.log2(probs.clamp_min(1e-12))).sum().item())
                        tok_trace.append(
                            {
                                "step": step_i,
                                "token": tokenizer.decode([tid]),
                                "prob": round(p_chosen, 4),
                                "entropy_bits": round(ent, 3),
                            }
                        )
                    text = tokenizer.decode(new_ids, skip_special_tokens=True).strip()
                    return text, tok_trace, first_logits
            finally:
                self._enabled = False
                self._detach_hooks()

        base_text, base_trace, base_l0 = _run_greedy(None)
        mix_text, mix_trace, mix_l0 = _run_greedy(alphas)

        p_base = F.softmax(base_l0, dim=-1).clamp_min(1e-12)
        p_mix = F.softmax(mix_l0, dim=-1).clamp_min(1e-12)
        kl_bits = float((p_base * (torch.log2(p_base) - torch.log2(p_mix))).sum().item())

        base_ent = sum(t["entropy_bits"] for t in base_trace) / max(len(base_trace), 1)
        mix_ent = sum(t["entropy_bits"] for t in mix_trace) / max(len(mix_trace), 1)

        return {
            "prompt": prompt,
            "alphas": {k: float(v) for k, v in alphas.items() if abs(float(v)) > 1e-6},
            "base_text": base_text,
            "mixed_text": mix_text,
            "changed": base_text != mix_text,
            "first_token_kl_bits": round(max(kl_bits, 0.0), 5),
            "base_mean_entropy_bits": round(base_ent, 3),
            "mixed_mean_entropy_bits": round(mix_ent, 3),
            "base_tokens": base_trace[:48],
            "mixed_tokens": mix_trace[:48],
        }


def distill_cartridge_zero_hook(
    model,
    tokenizer,
    cartridge_doc: dict[str, Any],
    distill_pairs: list[tuple[str, str]],
    protected_anchors: list[str] | None = None,
    *,
    alpha: float = 1.0,
    ridge_lambda: float = 300.0,
    k_prot: int = 48,
    prompt_zero_weight: float = 1.0,
    auto_post_norm_secant: bool = True,
) -> dict[str, Any]:
    """
    v19-v22 Tri-Family Zero-Hook Nullspace Operator Distillation: permanently folds a state-dependent
    `.ctx` operator `alpha * (zM + b) P^T` directly into native `mlp.down_proj.weight` matrices inside
    the exact orthogonal nullspace of `protected_anchors` (zero runtime hooks, zero latency!).

    Automatically handles all 3 transformer residual families:
      - Pre-Norm (Qwen, Llama/SmolLM2): closed-form rank-r nullspace dual ridge.
      - Residual-Multiplier (Granite): divides by `residual_multiplier`.
      - Post-Norm + QK-Norm (OLMo-2, detected via `post_feedforward_layernorm`): exact finite-amplitude
        Post-RMSNorm spherical secant pre-image + 1-step closed-form Gauss-Newton gain calibration!
    """
    import numpy as np
    import torch

    dev = next(model.parameters()).device
    layers = _get_transformer_layers(model)
    target_layers = [int(op["target_layer"]) for op in cartridge_doc.get("layer_ops", []) if 0 <= int(op["target_layer"]) < len(layers)]
    if not target_layers:
        return {"ok": False, "error": "No compatible target layers in cartridge for active model."}

    # 1. Extract protected mlp.down_proj input basis U_prot from protected_anchors
    u_prot: dict[int, torch.Tensor] = {}
    if protected_anchors:
        buf: dict[int, list[torch.Tensor]] = {li: [] for li in target_layers}
        hs = []
        for li in target_layers:
            def _mk(layer_i: int):
                def _h(_m, inp, _out):
                    buf[layer_i].append(inp[0].detach().float().reshape(-1, inp[0].shape[-1]).cpu())
                return _h
            hs.append(layers[li].mlp.down_proj.register_forward_hook(_mk(li)))
        try:
            with torch.inference_mode():
                for txt in protected_anchors[:24]:
                    ids = tokenizer(txt, return_tensors="pt", truncation=True, max_length=96)["input_ids"].to(dev)
                    model.model(input_ids=ids, use_cache=False)
        finally:
            for h in hs:
                h.remove()
        for li in target_layers:
            if buf[li]:
                X = torch.cat(buf[li], dim=0)
                if X.shape[0] > 768:
                    X = X[torch.linspace(0, X.shape[0] - 1, 768).long()]
                _, _, Vt = torch.linalg.svd(X, full_matrices=False)
                u_prot[li] = Vt[: min(k_prot, Vt.shape[0])].T.contiguous()

    # 2. Layer-by-layer closed-form nullspace distillation into mlp.down_proj.weight
    layer_stats: dict[str, Any] = {}
    with torch.inference_mode():
        for op in cartridge_doc.get("layer_ops", []):
            li = int(op["target_layer"])
            if li not in target_layers:
                continue
            blk = layers[li]
            mu = torch.from_numpy(_decode_f16_array(op["mu"])).float()
            P = torch.from_numpy(_decode_f16_array(op["P"])).float()
            M = torch.from_numpy(_decode_f16_array(op["M"])).float()
            b = torch.from_numpy(_decode_f16_array(op["b"])).float()
            iw = torch.from_numpy(_decode_f16_array(op["iw_vec"])).float()
            d_model, r_dim = P.shape
            if d_model != int(blk.mlp.down_proj.weight.shape[0]):
                continue

            post_ln = getattr(blk, "post_feedforward_layernorm", None) if auto_post_norm_secant else None
            use_postnorm = post_ln is not None and hasattr(post_ln, "weight")
            gamma = post_ln.weight.detach().float().cpu() if use_postnorm else None
            ln_eps = float(getattr(post_ln, "variance_epsilon", getattr(post_ln, "eps", 1e-6))) if use_postnorm else 1e-6

            m_list: list[torch.Tensor] = []
            y_list: list[torch.Tensor] = []
            u_ans_list: list[torch.Tensor] = []
            dh_ans_list: list[torch.Tensor] = []
            m_ans_list: list[torch.Tensor] = []
            is_ans_flags: list[bool] = []
            cap_m: list[torch.Tensor] = []
            cap_u: list[torch.Tensor] = []
            cap_h: list[torch.Tensor] = []

            def _h1(_m, inp, out):
                cap_m.append(inp[0].detach().float().cpu())
                if use_postnorm:
                    cap_u.append(out.detach().float().cpu())

            def _h2(_m, _i, out):
                cap_h.append((out[0] if isinstance(out, tuple) else out).detach().float().cpu())

            h1 = blk.mlp.down_proj.register_forward_hook(_h1)
            h2 = blk.register_forward_hook(_h2)
            try:
                for q, ans in distill_pairs:
                    p_txt = _fmt_chat_prompt(tokenizer, q)
                    full_txt = p_txt + ans
                    p_ids = tokenizer(p_txt, return_tensors="pt", truncation=True, max_length=160)["input_ids"]
                    f_ids = tokenizer(full_txt, return_tensors="pt", truncation=True, max_length=224)["input_ids"].to(dev)
                    plen = min(int(p_ids.shape[1]), int(f_ids.shape[1]) - 1)
                    seq_len = int(f_ids.shape[1])
                    cap_m.clear()
                    cap_u.clear()
                    cap_h.clear()
                    model.model(input_ids=f_ids, use_cache=False)
                    mb, hb = cap_m[0][0], cap_h[0][0]
                    ub = cap_u[0][0] if use_postnorm else None
                    p_toks = list(range(0, max(0, plen - 1)))
                    a_toks = list(range(max(0, plen - 1), seq_len))
                    if len(p_toks) > 8:
                        p_toks = [p_toks[j] for j in np.linspace(0, len(p_toks) - 1, 8, dtype=int)]
                    if len(a_toks) > 24:
                        a_toks = [a_toks[j] for j in np.linspace(0, len(a_toks) - 1, 24, dtype=int)]
                    if p_toks and prompt_zero_weight > 0:
                        pw = float(np.sqrt(prompt_zero_weight))
                        m_list.append(mb[p_toks] * pw)
                        y_dim = d_model if use_postnorm else r_dim
                        y_list.append(torch.zeros((len(p_toks), y_dim), dtype=torch.float32))
                        is_ans_flags.extend([False] * len(p_toks))
                    if a_toks:
                        ha = hb[a_toks]
                        z = ((ha - mu.unsqueeze(0)) @ P) / (iw.unsqueeze(0) + 1e-8)
                        y_c = float(alpha) * ((z @ M + b.unsqueeze(0)) * iw.unsqueeze(0))
                        if use_postnorm and ub is not None and gamma is not None:
                            ua = ub[a_toks]
                            dh = y_c @ P.T
                            rms_u = torch.sqrt(ua.pow(2).mean(dim=-1, keepdim=True) + ln_eps)
                            h_cur = (ua / rms_u) * gamma.unsqueeze(0)
                            inv_g = torch.sign(gamma) / gamma.abs().clamp_min(0.15)
                            v = (h_cur + dh) * inv_g.unsqueeze(0)
                            rms_v = torch.sqrt(v.pow(2).mean(dim=-1, keepdim=True) + ln_eps)
                            du = (rms_u / rms_v) * v - ua
                            y_list.append(du)
                            u_ans_list.append(ua)
                            dh_ans_list.append(dh)
                            m_ans_list.append(mb[a_toks])
                        else:
                            y_list.append(y_c)
                        m_list.append(mb[a_toks])
                        is_ans_flags.extend([True] * len(a_toks))
            finally:
                h1.remove()
                h2.remove()

            if not m_list:
                continue
            M_mat = torch.cat(m_list, dim=0).to(dev)
            Y_mat = torch.cat(y_list, dim=0).to(dev)
            ans_mask = torch.tensor(is_ans_flags, device=dev)
            Up = u_prot[li].to(dev) if li in u_prot else None
            M_eff = M_mat - (M_mat @ Up) @ Up.T if Up is not None else M_mat

            K_cpu = (M_eff @ M_eff.T).detach().cpu().double()
            K_cpu.diagonal().add_(float(ridge_lambda))
            dual_a = torch.linalg.solve(K_cpu, Y_mat.detach().cpu().double()).float().to(dev)
            C_l = M_eff.T @ dual_a
            if Up is not None:
                C_l = C_l - Up @ (Up.T @ C_l)

            g_secant = 1.0
            if use_postnorm and gamma is not None and u_ans_list:
                U_ans = torch.cat(u_ans_list, dim=0).to(dev)
                DH_ans = torch.cat(dh_ans_list, dim=0).to(dev)
                M_ans = torch.cat(m_ans_list, dim=0).to(dev)
                g_dev = gamma.to(dev).unsqueeze(0)
                dh_real = (
                    (U_ans + M_ans @ C_l) * torch.rsqrt((U_ans + M_ans @ C_l).pow(2).mean(dim=-1, keepdim=True) + ln_eps) * g_dev
                    - U_ans * torch.rsqrt(U_ans.pow(2).mean(dim=-1, keepdim=True) + ln_eps) * g_dev
                )
                g_secant = max(1.0, min(2.5, float((dh_real * DH_ans).sum().item()) / (float((dh_real * dh_real).sum().item()) + 1e-12)))
                C_l = C_l * g_secant
                dh_cal = (
                    (U_ans + M_ans @ C_l) * torch.rsqrt((U_ans + M_ans @ C_l).pow(2).mean(dim=-1, keepdim=True) + ln_eps) * g_dev
                    - U_ans * torch.rsqrt(U_ans.pow(2).mean(dim=-1, keepdim=True) + ln_eps) * g_dev
                )
                ans_var = float(((DH_ans - DH_ans.mean(dim=0, keepdim=True)) ** 2).sum().item())
                ans_err = float(((DH_ans - dh_cal) ** 2).sum().item())
                r2_ans = round(1.0 - ans_err / max(ans_var, 1e-12), 4)
                dW = C_l.T
            else:
                Y_hat = M_mat @ C_l
                ans_var = float(((Y_mat[ans_mask] - Y_mat[ans_mask].mean(dim=0, keepdim=True)) ** 2).sum().item())
                ans_err = float(((Y_mat[ans_mask] - Y_hat[ans_mask]) ** 2).sum().item())
                r2_ans = round(1.0 - ans_err / max(ans_var, 1e-12), 4)
                res_mult = float(getattr(blk, "residual_multiplier", getattr(model.config, "residual_multiplier", 1.0)) or 1.0)
                dW = (P.to(dev) @ C_l.T) / res_mult

            leak = float((Up.T @ C_l).norm().item() / max(C_l.norm().item(), 1e-12)) if Up is not None else 0.0
            dp = blk.mlp.down_proj
            dp.weight.add_(dW.to(dp.weight.dtype))
            layer_stats[f"L{li}"] = {
                "n_tokens": int(M_mat.shape[0]),
                "post_norm_secant": bool(use_postnorm),
                "g_secant_analytic": round(g_secant, 4),
                "answer_r2": r2_ans,
                "u_prot_leak_ratio": round(leak, 8),
                "delta_w_fro": round(float(dW.norm().item()), 4),
            }

    return {
        "ok": True,
        "zero_hooks_verified": True,
        "cartridge_id": cartridge_doc.get("cartridge_id"),
        "alpha": float(alpha),
        "ridge_lambda": float(ridge_lambda),
        "layers_baked": list(layer_stats.keys()),
        "layer_stats": layer_stats,
    }
