"""
CORTEX P0/P1 Observatory Comparison Metrics & Strict Validation Guards
(`cortex_lab/observatory_metrics.py`).

100% pure Python stdlib (zero numpy/torch requirement) — single canonical source of
truth shared across server API, unit tests, and exact JavaScript parity checks:
  - M(A, B, L)      = ||c_A - c_B||_2 + 0.35 |n_A - n_B| + 2.5 RMSE(b_A, b_B)
  - M_norm(A, B, L) = M(A, B, L) / (n_A + n_B)          [scale-normalized!]
  - D(A, B, L)      = 1 - cosine(b_A, b_B)              [scale-invariant angular!]
  - X(A, B, L)      = D(A, B, L) - mean_{153 ref pairs excluding A,B} D(i, j, L)

Also implements P0 strict validation & seal-tamper refusal:
  - Never silently substitutes unknown prompt IDs, out-of-range layers, or
    cross-model interventions (35B vs 7B scenes strictly separated!).
  - Refuses execution if a pre-locked manifest SHA-256 seal has been altered.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

from cortex_lab.crucible import canonical_sha256

VALID_SCENES = {
    "qwen4_35b": {
        "label": "Qwen4-35B-A3B (40L Hybrid SSM-MoE)",
        "n_layers": 40,
        "interventions": ("none", "steer_35b", "knockout_c3"),
    },
    "qwen25_7b": {
        "label": "Qwen2.5-7B-Instruct (28L Dense Transformer)",
        "n_layers": 28,
        "interventions": ("none", "patch_l24_27", "kfac_fp32", "remainder_l20_27"),
    },
}

VALID_METRICS = ("M", "M_norm", "D", "X")


def verify_locked_manifest_seal(manifest_path: Path) -> dict[str, Any]:
    """
    P0 Seal Integrity Guard: verify an existing manifest's `manifest_sha256` BEFORE
    any runner executes. Raises `ValueError` immediately if the seal was altered.
    """
    if not manifest_path.exists():
        raise FileNotFoundError(f"Locked manifest missing: {manifest_path}")
    doc = json.loads(manifest_path.read_text(encoding="utf-8"))
    recorded = str(doc.get("manifest_sha256", ""))
    if not recorded:
        raise ValueError(f"Manifest {manifest_path.name} has no manifest_sha256 seal.")
    recomputed = canonical_sha256({k: v for k, v in doc.items() if k != "manifest_sha256"})
    if recorded != recomputed:
        raise ValueError(
            f"MANIFEST SEAL TAMPERED ({manifest_path.name}): recorded={recorded[:16]} != recomputed={recomputed[:16]}. Execution refused."
        )
    return doc


def _vec_cosine(a: list[float], b: list[float]) -> float:
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    denom = math.sqrt(na) * math.sqrt(nb)
    if denom <= 1e-15:
        return 1.0
    return max(-1.0, min(1.0, dot / denom))


def layer_metric_M(la: dict[str, Any], lb: dict[str, Any], ha: list[float], hb: list[float]) -> float:
    """Unnormalized magnitude divergence M = ||c_A - c_B||_2 + 0.35|n_A - n_B| + 2.5*RMSE(b_A, b_B)."""
    ca = la.get("channel_l2") or [0.0, 0.0, 0.0, 0.0]
    cb = lb.get("channel_l2") or [0.0, 0.0, 0.0, 0.0]
    ch_d = math.sqrt(sum((float(ca[c]) - float(cb[c])) ** 2 for c in range(4)))
    l2_d = abs(float(la.get("l2_norm", 0.0)) - float(lb.get("l2_norm", 0.0)))
    n_bins = min(len(ha), len(hb))
    hm_d = math.sqrt(sum((float(ha[k]) - float(hb[k])) ** 2 for k in range(n_bins)) / n_bins) if n_bins > 0 else 0.0
    return ch_d + 0.35 * l2_d + 2.5 * hm_d


def layer_metric_M_norm(la: dict[str, Any], lb: dict[str, Any], ha: list[float], hb: list[float]) -> float:
    """Scale-normalized magnitude divergence M_norm = M / (n_A + n_B)."""
    m_val = layer_metric_M(la, lb, ha, hb)
    denom = float(la.get("l2_norm", 0.0)) + float(lb.get("l2_norm", 0.0))
    return m_val / denom if denom > 1e-12 else 0.0


def layer_metric_D(ha: list[float], hb: list[float]) -> float:
    """Scale-invariant directional dissimilarity D = 1 - cosine(b_A, b_B)."""
    if not ha or not hb:
        return 0.0
    return 1.0 - _vec_cosine(ha, hb)


def compute_pair_comparison(
    runs: list[dict[str, Any]],
    run_a_id: str,
    run_b_id: str,
    metric: str = "M_norm",
) -> dict[str, Any]:
    """
    Compute all 4 exact per-layer divergence profiles (`M`, `M_norm`, `D`, `X`)
    between two validated prompt runs. Raises `ValueError` on ANY unknown prompt ID,
    identical prompt IDs (when comparing), or invalid metric — ZERO silent substitution!
    """
    if metric not in VALID_METRICS:
        raise ValueError(f"Unknown metric '{metric}'. Valid metrics: {', '.join(VALID_METRICS)}")
    id_to_idx = {str(r.get("prompt_id", "")).lower(): i for i, r in enumerate(runs)}
    ka = str(run_a_id).strip().lower()
    kb = str(run_b_id).strip().lower()
    if ka not in id_to_idx:
        raise ValueError(f"Unknown prompt_id '{run_a_id}'. Valid IDs: {', '.join(sorted(id_to_idx.keys()))}")
    if kb not in id_to_idx:
        raise ValueError(f"Unknown prompt_id '{run_b_id}'. Valid IDs: {', '.join(sorted(id_to_idx.keys()))}")
    ia, ib = id_to_idx[ka], id_to_idx[kb]
    if ia == ib:
        raise ValueError(f"Cannot compute prompt divergence for identical runs ('{run_a_id}' == '{run_b_id}').")

    ra, rb = runs[ia], runs[ib]
    n_layers = min(len(ra.get("layers", [])), len(rb.get("layers", [])))
    if n_layers == 0:
        raise ValueError("Selected runs contain zero recorded layers.")

    # Reference indices excluding both A and B (18 prompts -> C(18,2) = 153 reference pairs!)
    ref_idxs = [k for k in range(len(runs)) if k != ia and k != ib]
    n_ref_pairs = (len(ref_idxs) * (len(ref_idxs) - 1)) // 2

    m_prof: list[float] = []
    mn_prof: list[float] = []
    d_prof: list[float] = []
    x_prof: list[float] = []
    per_layer_rows: list[dict[str, Any]] = []

    for l in range(n_layers):
        la, lb = ra["layers"][l], rb["layers"][l]
        ha = ra.get("heatmap_64", [[]])[l] if l < len(ra.get("heatmap_64", [])) else []
        hb = rb.get("heatmap_64", [[]])[l] if l < len(rb.get("heatmap_64", [])) else []

        mv = layer_metric_M(la, lb, ha, hb)
        mnv = layer_metric_M_norm(la, lb, ha, hb)
        dv = layer_metric_D(ha, hb)

        # Exact reference mean over all C(N-2, 2) = 153 pairs excluding A and B!
        if n_ref_pairs > 0:
            ref_sum = 0.0
            for p_i in range(len(ref_idxs)):
                ri = runs[ref_idxs[p_i]]
                hi = ri.get("heatmap_64", [[]])[l] if l < len(ri.get("heatmap_64", [])) else []
                for p_j in range(p_i + 1, len(ref_idxs)):
                    rj = runs[ref_idxs[p_j]]
                    hj = rj.get("heatmap_64", [[]])[l] if l < len(rj.get("heatmap_64", [])) else []
                    ref_sum += layer_metric_D(hi, hj)
            bg_d = ref_sum / n_ref_pairs
        else:
            bg_d = 0.0
        xv = dv - bg_d

        m_prof.append(mv)
        mn_prof.append(mnv)
        d_prof.append(dv)
        x_prof.append(xv)
        per_layer_rows.append(
            {
                "layer": l,
                "M": round(mv, 8),
                "M_norm": round(mnv, 8),
                "D": round(dv, 8),
                "X": round(xv, 8),
                "l2_a": round(float(la.get("l2_norm", 0.0)), 5),
                "l2_b": round(float(lb.get("l2_norm", 0.0)), 5),
                "sha_a": str(la.get("sha256", ""))[:12],
                "sha_b": str(lb.get("sha256", ""))[:12],
            }
        )

    profiles = {"M": m_prof, "M_norm": mn_prof, "D": d_prof, "X": x_prof}
    peaks = {k: int(max(range(n_layers), key=lambda idx: vals[idx])) for k, vals in profiles.items()}

    return {
        "status": "ok",
        "scene": "qwen4_35b",
        "run_a_id": ra["prompt_id"],
        "run_b_id": rb["prompt_id"],
        "run_a_index": ia,
        "run_b_index": ib,
        "run_a_domain": ra.get("domain", ""),
        "run_b_domain": rb.get("domain", ""),
        "selected_metric": metric,
        "n_layers": n_layers,
        "n_reference_pairs_for_X": n_ref_pairs,
        "peaks": peaks,
        "peak_layer": peaks[metric],
        "peak_value": round(profiles[metric][peaks[metric]], 8),
        "profiles": {k: [round(v, 10) for v in vals] for k, vals in profiles.items()},
        "layers": per_layer_rows,
    }


def compute_all_190_pair_peaks(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute peak layer across ALL C(N, 2) = 190 prompt pairs for M, M_norm, and D."""
    n = len(runs)
    n_layers = len(runs[0]["layers"]) if n > 0 else 0
    peaks_M: dict[str, int] = {}
    peaks_Mn: dict[str, int] = {}
    peaks_D: dict[str, int] = {}
    for i in range(n):
        ra = runs[i]
        for j in range(i + 1, n):
            rb = runs[j]
            key = f"{ra['prompt_id']}__{rb['prompt_id']}"
            best_m, best_mn, best_d = (-1.0, 0), (-1.0, 0), (-1.0, 0)
            for l in range(n_layers):
                la, lb = ra["layers"][l], rb["layers"][l]
                ha, hb = ra["heatmap_64"][l], rb["heatmap_64"][l]
                mv = layer_metric_M(la, lb, ha, hb)
                mnv = layer_metric_M_norm(la, lb, ha, hb)
                dv = layer_metric_D(ha, hb)
                if mv > best_m[0]:
                    best_m = (mv, l)
                if mnv > best_mn[0]:
                    best_mn = (mnv, l)
                if dv > best_d[0]:
                    best_d = (dv, l)
            peaks_M[key] = best_m[1]
            peaks_Mn[key] = best_mn[1]
            peaks_D[key] = best_d[1]

    def _median(vals: list[int]) -> float:
        s = sorted(vals)
        m = len(s)
        return float(s[m // 2]) if m % 2 == 1 else 0.5 * (s[m // 2 - 1] + s[m // 2])

    return {
        "n_pairs": len(peaks_M),
        "median_peak_M": _median(list(peaks_M.values())),
        "median_peak_M_norm": _median(list(peaks_Mn.values())),
        "median_peak_D": _median(list(peaks_D.values())),
        "peaks_M": peaks_M,
        "peaks_M_norm": peaks_Mn,
        "peaks_D": peaks_D,
    }


def validate_observatory_request(
    *,
    scene: str,
    layer: int | None = None,
    intervention: str | None = None,
) -> tuple[bool, str]:
    """
    P0 Strict Validation Guard:
    Rejects unknown scenes, out-of-bounds layers, and cross-model interventions
    (e.g., applying a 7B MLP edit onto the 40L 35B scene) with explicit error text!
    """
    if scene not in VALID_SCENES:
        return False, f"Unknown model scene '{scene}'. Valid scenes: {', '.join(VALID_SCENES.keys())}."
    spec = VALID_SCENES[scene]
    if layer is not None:
        if layer < 0 or layer >= spec["n_layers"]:
            return False, (
                f"Layer L{layer} out of bounds for {spec['label']} (valid range: 0..{spec['n_layers'] - 1})."
            )
    if intervention is not None and intervention != "":
        if intervention not in spec["interventions"]:
            return False, (
                f"Model mismatch refused: intervention '{intervention}' is NOT measured on {spec['label']}. "
                f"Allowed on this scene: {', '.join(spec['interventions'])}. Switch scenes to inspect the other model."
            )
    return True, "ok"
