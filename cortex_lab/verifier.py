"""
cortex_lab.verifier — Mid-Layer Tri-Domain Validity Probes & Prefix-Shared Step-Beam Decoding
=============================================================================================
Foundational CORTEX SDK module (v22.0.0) graduating the v19-v21 Mid-Layer Consistency Axis
(L19/L20: Language <-> Math <-> Code) and the Within-Prompt / Prefix-Shared Baseline
Cancellation Law:

    s(Q, A) = c(Q) + c_path(P_t) + validity(Q, P_t -> step_k)

into a reusable, serializable verification & decoding engine:

  1. `MidLayerValidityProbe`
       Closed-form dual-ridge linear probe with within-prefix cancellation, z-scored
       softmax branch weights, and SHA-256-sealed JSON serialization.
  2. `score_prefix_shared_continuations`
       Batched single-forward-pass scorer that evaluates K candidate continuations sharing
       an exact prefix `P_t`, scoring STRICTLY over the newly forked continuation tokens
       (canceling both prompt bias `c(Q)` and shared-path phrasing bias `c_path(P_t)`!).
"""

from __future__ import annotations

import base64
import json
import zlib
from pathlib import Path
from typing import Any

from cortex_lab.crucible import canonical_sha256


class MidLayerValidityProbe:
    """Reusable linear mid-layer validity probe with prefix-shared baseline cancellation."""

    SCHEMA_VERSION = "cortex.validity_probe.v1"

    def __init__(
        self,
        mu,
        w,
        y_mean: float,
        layer_idx: int = 19,
        model_id: str = "",
        train_domains: list[str] | None = None,
        lam: float = 10.0,
    ) -> None:
        import numpy as np

        self.mu = np.asarray(mu, dtype=np.float64)
        self.w = np.asarray(w, dtype=np.float64)
        self.y_mean = float(y_mean)
        self.layer_idx = int(layer_idx)
        self.model_id = str(model_id)
        self.train_domains = list(train_domains or [])
        self.lam = float(lam)

    @classmethod
    def fit(
        cls,
        X,
        y,
        layer_idx: int = 19,
        lam: float = 10.0,
        model_id: str = "",
        train_domains: list[str] | None = None,
    ) -> "MidLayerValidityProbe":
        """Exact dual-ridge fit (fast even when d >> N)."""
        import numpy as np

        Xf = np.asarray(X, dtype=np.float64)
        yf = np.asarray(y, dtype=np.float64)
        mu = Xf.mean(axis=0)
        Xc = Xf - mu
        y_mean = float(yf.mean())
        yc = yf - y_mean
        K = Xc @ Xc.T
        K[np.diag_indices_from(K)] += float(lam)
        alpha = np.linalg.solve(K, yc)
        w = Xc.T @ alpha
        return cls(mu=mu, w=w, y_mean=y_mean, layer_idx=layer_idx, model_id=model_id, train_domains=train_domains, lam=lam)

    @property
    def unit_direction(self):
        import numpy as np

        return self.w / (np.linalg.norm(self.w) + 1e-12)

    def score(self, H):
        import numpy as np

        Hf = np.asarray(H, dtype=np.float64)
        return (Hf - self.mu) @ self.w + self.y_mean

    def score_within_prefix(self, H_candidates, h_prefix=None):
        """
        Prefix-shared baseline cancellation:
          - If `h_prefix` is provided, returns `s(P_t + step_k) - s(P_t)`.
          - Always returns sibling-centered contrast `s_k - mean_j(s_j)` too.
        """
        import numpy as np

        s_raw = self.score(H_candidates)
        if h_prefix is not None:
            s_ref = float(self.score(np.asarray(h_prefix, dtype=np.float64).reshape(1, -1))[0])
            s_delta = s_raw - s_ref
        else:
            s_delta = s_raw - float(s_raw.mean())
        return s_delta, s_raw

    def softmax_weights(self, scores, temp: float = 1.0):
        import numpy as np

        sc = np.asarray(scores, dtype=np.float64)
        std = float(sc.std())
        z = (sc - float(sc.mean())) / (std + 1e-8) if std > 1e-8 else np.zeros_like(sc)
        logits = z / max(float(temp), 1e-4)
        logits = logits - logits.max()
        ex = np.exp(logits)
        return ex / ex.sum()

    def to_dict(self) -> dict[str, Any]:
        import numpy as np

        def _pack(v):
            raw = zlib.compress(np.asarray(v, dtype=np.float32).tobytes(), level=9)
            return base64.b64encode(raw).decode("ascii")

        doc: dict[str, Any] = {
            "schema_version": self.SCHEMA_VERSION,
            "layer_idx": self.layer_idx,
            "dim": int(len(self.w)),
            "y_mean": self.y_mean,
            "lam": self.lam,
            "model_id": self.model_id,
            "train_domains": self.train_domains,
            "mu_f32_b64z": _pack(self.mu),
            "w_f32_b64z": _pack(self.w),
        }
        doc["sha256"] = canonical_sha256(doc)
        return doc

    def save(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: Path) -> "MidLayerValidityProbe":
        import numpy as np

        doc = json.loads(path.read_text(encoding="utf-8"))
        sig = doc.get("sha256", "")
        calc = canonical_sha256({k: v for k, v in doc.items() if k != "sha256"})
        if sig != calc:
            raise ValueError(f"ValidityProbe SHA-256 mismatch for {path.name}")
        mu = np.frombuffer(zlib.decompress(base64.b64decode(doc["mu_f32_b64z"])), dtype=np.float32).astype(np.float64)
        w = np.frombuffer(zlib.decompress(base64.b64decode(doc["w_f32_b64z"])), dtype=np.float32).astype(np.float64)
        return cls(
            mu=mu,
            w=w,
            y_mean=doc["y_mean"],
            layer_idx=doc["layer_idx"],
            model_id=doc.get("model_id", ""),
            train_domains=doc.get("train_domains", []),
            lam=doc.get("lam", 10.0),
        )


def score_prefix_shared_continuations(
    model,
    tok,
    prefix_text: str,
    continuations: list[str],
    probe: MidLayerValidityProbe,
    device: str = "cpu",
    max_len: int = 768,
) -> dict[str, Any]:
    """
    Single batched forward pass scoring K candidate continuations from an IDENTICAL `prefix_text`.

    Because all K candidates share the exact token prefix `prefix_ids` (length P), scoring
    STRICTLY over the continuation span `t in [P, T_k)` cancels both prompt baseline `c(Q)`
    and shared-path phrasing bias `c_path(P_t)`!

    Returns dict with arrays [K]:
      - `step_mean_l19`  : probe score averaged ONLY over the new continuation tokens
      - `step_last_l19`  : probe score at the final token of each continuation
      - `step_delta_l19` : `step_mean_l19 - prefix_end_l19` (exact gain over prefix state)
      - `step_logprob`   : mean native log-probability over the continuation tokens
      - `full_mean_l19`  : probe score averaged over full sequence (diagnostic comparison)
    """
    import numpy as np
    import torch

    pref_ids = tok.encode(prefix_text, add_special_tokens=False)
    seqs: list[list[int]] = []
    pref_lens: list[int] = []
    for c in continuations:
        c_ids = tok.encode(c if c else " ", add_special_tokens=False)
        if not c_ids:
            c_ids = [tok.eos_token_id if tok.eos_token_id is not None else 0]
        full = pref_ids + c_ids
        p_len = len(pref_ids)
        if len(full) > max_len:
            overflow = len(full) - max_len
            full = full[overflow:]
            p_len = max(1, p_len - overflow)
        seqs.append(full)
        pref_lens.append(p_len)

    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    max_t = max(len(s) for s in seqs)
    bsz = len(seqs)
    inp = torch.full((bsz, max_t), pad_id, dtype=torch.long, device=device)
    attn = torch.zeros((bsz, max_t), dtype=torch.long, device=device)
    for bi, s in enumerate(seqs):
        inp[bi, : len(s)] = torch.tensor(s, dtype=torch.long, device=device)
        attn[bi, : len(s)] = 1

    with torch.inference_mode():
        out = model(input_ids=inp, attention_mask=attn, output_hidden_states=True, use_cache=False)
        h_layer = out.hidden_states[probe.layer_idx + 1]  # post-layer_idx residual stream [K, T, d]
        logits = out.logits[:, :-1, :].float()
        targets = inp[:, 1:]

        h_step_mean = []
        h_step_last = []
        h_pref_end = []
        h_full_mean = []
        s_min_list = []
        s_q10_list = []
        step_lps = []
        for bi, s in enumerate(seqs):
            t_len = len(s)
            p_len = min(pref_lens[bi], t_len - 1)
            # Continuation states: positions [p_len .. t_len-1]
            h_cont = h_layer[bi, p_len:t_len].float()
            h_cont_np = h_cont.cpu().numpy()
            tok_sc = probe.score(h_cont_np)
            s_min_list.append(float(np.min(tok_sc)))
            s_q10_list.append(float(np.quantile(tok_sc, 0.10)))
            h_step_mean.append(h_cont_np.mean(axis=0))
            h_step_last.append(h_layer[bi, t_len - 1].float().cpu().numpy())
            h_pref_end.append(h_layer[bi, max(0, p_len - 1)].float().cpu().numpy())
            h_full_mean.append(h_layer[bi, :t_len].float().mean(dim=0).cpu().numpy())

            # Native logprob strictly over continuation tokens: predict token j from logits[j-1] for j in [p_len..t_len-1]
            lp_pos = torch.arange(max(0, p_len - 1), t_len - 1, device=device)
            if len(lp_pos) > 0:
                logp = torch.log_softmax(logits[bi, lp_pos], dim=-1)
                tok_lp = logp.gather(1, targets[bi, lp_pos].unsqueeze(1)).squeeze(1)
                step_lps.append(float(tok_lp.mean().item()))
            else:
                step_lps.append(-10.0)

    s_mean = probe.score(np.stack(h_step_mean, axis=0))
    s_last = probe.score(np.stack(h_step_last, axis=0))
    s_pref = probe.score(np.stack(h_pref_end, axis=0))
    s_full = probe.score(np.stack(h_full_mean, axis=0))

    return {
        "step_mean_l19": s_mean,
        "step_last_l19": s_last,
        "step_min_l19": np.asarray(s_min_list, dtype=np.float64),
        "step_q10_l19": np.asarray(s_q10_list, dtype=np.float64),
        "step_delta_l19": s_mean - s_pref,
        "step_logprob": np.asarray(step_lps, dtype=np.float64),
        "full_mean_l19": s_full,
    }


def fit_truth_polarity_2d(H_aff_true, H_aff_false, H_neg_true, H_neg_false) -> dict[str, Any]:
    """
    Crack #1 Guard (Buerger et al., NeurIPS 2024 "Truth is Universal"):
    Decomposes internal truth geometry into a 2D Truth-Polarity plane:
      - `t_G` (general polarity-invariant truth axis): 0.5 * ((mu_aff_T - mu_aff_F) + (mu_neg_T - mu_neg_F))
      - `t_P` (polarity/negation-sensitive axis):      0.5 * ((mu_aff_T - mu_aff_F) - (mu_neg_T - mu_neg_F))
    Returns unit axes `(t_G_unit, t_P_orth_unit)`, center `mu_all`, cosine angle between
    affirmative and negated truth directions, and variance ratios.
    """
    import numpy as np

    aT = np.asarray(H_aff_true, dtype=np.float64)
    aF = np.asarray(H_aff_false, dtype=np.float64)
    nT = np.asarray(H_neg_true, dtype=np.float64)
    nF = np.asarray(H_neg_false, dtype=np.float64)

    d_aff = aT.mean(axis=0) - aF.mean(axis=0)
    d_neg = nT.mean(axis=0) - nF.mean(axis=0)
    cos_aff_neg = float(np.dot(d_aff, d_neg) / ((np.linalg.norm(d_aff) * np.linalg.norm(d_neg)) + 1e-12))

    t_G = 0.5 * (d_aff + d_neg)
    t_P = 0.5 * (d_aff - d_neg)
    t_G_u = t_G / (np.linalg.norm(t_G) + 1e-12)
    t_P_orth = t_P - np.dot(t_P, t_G_u) * t_G_u
    t_P_u = t_P_orth / (np.linalg.norm(t_P_orth) + 1e-12)
    mu_all = np.concatenate([aT, aF, nT, nF], axis=0).mean(axis=0)

    return {
        "mu": mu_all,
        "t_G_unit": t_G_u,
        "t_P_unit": t_P_u,
        "d_aff_unit": d_aff / (np.linalg.norm(d_aff) + 1e-12),
        "d_neg_unit": d_neg / (np.linalg.norm(d_neg) + 1e-12),
        "cos_aff_vs_neg": round(cos_aff_neg, 4),
        "norm_t_G": round(float(np.linalg.norm(t_G)), 4),
        "norm_t_P": round(float(np.linalg.norm(t_P)), 4),
    }
