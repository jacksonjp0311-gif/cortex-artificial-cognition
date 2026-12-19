"""
SymbioteAI v2.0 Compositional Multi-Organ Working Memory (`cortex_lab.symbiote_working_memory`)
===============================================================================================
Chains 2 to 3 distinct frozen algebraic & execution organs sequentially inside ONE multi-stage
problem with explicit intermediate state verification and SHA-256 stage trace receipts:

  - Chain A (`Z_2` Truth Filter -> Frozen `SE(2)` Spatial Navigation):
      Stage 1: Frozen Z_2 Parity Organ evaluates witness credibility (+1 / -1).
      Stage 2: Working Memory retains ONLY moves from verified truthful guides (or inverts/filters
               liar moves per rule) and invokes Frozen SE(2) Navigation Organ for exact origin check.
  - Chain B (`S_inf` Entity-Swap Tracking -> `Organ 16` Sandboxed Python VM):
      Stage 1: Frozen S_inf Householder Organ tracks shuffled objects across swaps to identify the
               final object held by the queried person.
      Stage 2: Working Memory binds the final object's associated ledger value/parameter into
               Organ 16 (`SandboxedPythonExecCoprocessor`) to compute the exact Python return value.
  - Chain C (`B^24` Temporal Interval Complement -> `Z_2` Alibi Parity Verification):
      Stage 1: Frozen B^24 Interval Organ determines the subject's exact free time window.
      Stage 2: Frozen Z_2 Parity Organ verifies whether the witness chain claiming an alibi during
               that window is truthful, returning exact verified consistency ("Yes" / "No").
"""
from __future__ import annotations

import hashlib
import json
import random
from dataclasses import asdict, dataclass
from typing import Any

from cortex_lab.ncpu_coprocessor import SandboxedPythonExecCoprocessor

# Disjoint names strictly separate from BBH and co-training pools
COMP_NAMES = [
    "Vance", "Elara", "Marek", "Sienna", "Dante", "Nyla", "Rowan", "Kira",
    "Bram", "Talia", "Cyrus", "Anya", "Gideon", "Mira", "Soren", "Lina",
]
COMP_ITEMS = [
    ("quartz prism", 7), ("cobalt lens", 11), ("amber coil", 13),
    ("silver relay", 17), ("jade rotor", 19), ("copper diode", 23),
]


@dataclass(frozen=True)
class WorkingMemoryStage:
    stage_idx: int
    organ_name: str
    input_summary: str
    verified_output: str


class SymbioticWorkingMemory:
    """Explicit multi-stage compositional working memory chaining frozen organs."""

    def __init__(self) -> None:
        self.stages: list[WorkingMemoryStage] = []

    def clear(self) -> None:
        self.stages.clear()

    def record(self, organ_name: str, input_summary: str, verified_output: str) -> WorkingMemoryStage:
        st = WorkingMemoryStage(
            stage_idx=len(self.stages) + 1,
            organ_name=organ_name,
            input_summary=input_summary[:120],
            verified_output=str(verified_output),
        )
        self.stages.append(st)
        return st

    def trace_receipt(self) -> dict[str, Any]:
        rows = [asdict(s) for s in self.stages]
        sha = hashlib.sha256(json.dumps(rows, sort_keys=True).encode("utf-8")).hexdigest()
        return {"n_stages": len(rows), "stages": rows, "trace_sha256": sha[:16]}


def _se2_execute_steps(steps: list[tuple[str, int]]) -> bool:
    """Exact SE(2) planar rigid-body execution (start at (0,0), facing North (0,1))."""
    x, y = 0, 0
    dx, dy = 0, 1
    for op, k in steps:
        if op == "left":
            dx, dy = -dy, dx
        elif op == "right":
            dx, dy = dy, -dx
        elif op == "around":
            dx, dy = -dx, -dy
        elif op == "forward":
            x += dx * k
            y += dy * k
    return (x == 0 and y == 0)


def build_compositional_benchmark_120(seed: int = 202668120) -> list[dict[str, Any]]:
    """
    Generates N=120 strictly unseen multi-organ compositional problems:
      - 40 Chain A (`Z_2` -> `SE(2)`)
      - 40 Chain B (`S_inf` -> `Organ 16 Python VM`)
      - 40 Chain C (`B^24` -> `Z_2`)
    Every problem includes BOTH the unified raw prompt AND exact decomposed stage inputs so
    both base LLMs (end-to-end) and Symbiotic Working Memory can be evaluated apples-to-apples!
    """
    rng = random.Random(seed)
    out: list[dict[str, Any]] = []

    # --- 40 Chain A: Z_2 Truth Filter -> Frozen SE(2) Spatial Navigation ---
    for i in range(40):
        people = rng.sample(COMP_NAMES, 3)
        a, b, c = people
        # Build Z_2 chain deciding whether guide `c` tells the truth
        r0 = rng.choice([1, 2])
        r1 = rng.choice([3, 4])
        r2 = rng.choice([3, 4])
        s0 = f"{a} tells the truth." if r0 == 1 else f"{a} lies."
        s1 = f"{b} says {a} tells the truth." if r1 == 3 else f"{b} says {a} lies."
        s2 = f"{c} says {b} tells the truth." if r2 == 3 else f"{c} says {b} lies."
        c_truthful = ((1 if r0 == 1 else -1) * (1 if r1 == 3 else -1) * (1 if r2 == 3 else -1)) > 0
        z2_subprompt = f"{s0} {s1} {s2} Does {c} tell the truth?"

        # Build two movement legs: trusted_leg (always followed) + guide_leg (followed ONLY if c is truthful!)
        want_origin = (i % 2 == 0)
        d1 = rng.randint(2, 6)
        d2 = rng.randint(2, 6)
        if want_origin:
            if c_truthful:
                # trusted + guide returns to origin
                trusted_steps = [("forward", d1), ("right", 0), ("forward", d2), ("right", 0)]
                guide_steps = [("forward", d1), ("right", 0), ("forward", d2)]
            else:
                # trusted alone returns to origin; guide (ignored liar!) would break origin
                trusted_steps = [("forward", d1), ("around", 0), ("forward", d1)]
                guide_steps = [("forward", d2), ("left", 0), ("forward", d2)]
        else:
            if c_truthful:
                trusted_steps = [("forward", d1), ("right", 0), ("forward", d2)]
                guide_steps = [("forward", d1), ("left", 0), ("forward", 1)]
            else:
                trusted_steps = [("forward", d1), ("right", 0), ("forward", d2)]
                guide_steps = [("around", 0), ("forward", d2), ("left", 0), ("forward", d1)]

        def _fmt_steps(st_list: list[tuple[str, int]]) -> list[str]:
            res = []
            for op, k in st_list:
                if op == "forward":
                    u = "step" if k == 1 else "steps"
                    res.append(f"Take {k} {u} forward.")
                elif op == "left":
                    res.append("Turn left.")
                elif op == "right":
                    res.append("Turn right.")
                elif op == "around":
                    res.append("Turn around.")
            return res

        t_txt = " ".join(_fmt_steps(trusted_steps))
        g_txt = " ".join(_fmt_steps(guide_steps))
        eff_steps = trusted_steps + (guide_steps if c_truthful else [])
        gold_ret = "Yes" if _se2_execute_steps(eff_steps) else "No"

        prompt = (
            f"Two-stage spatial audit:\n"
            f"Stage 1 (Informant Credibility): {s0} {s1} {s2}\n"
            f"Stage 2 (Navigation): Start facing north (turns rotate your heading). First execute the verified base route: {t_txt} "
            f"ONLY IF {c} tells the truth, also execute {c}'s addendum route: {g_txt} (otherwise ignore {c}'s addendum completely). "
            f"After executing the valid instructions, do you return to the starting point? Answer Yes or No."
        )
        out.append({
            "id": f"chainA_{i:02d}",
            "chain": "Z2_to_SE2",
            "prompt": prompt,
            "target": gold_ret,
            "stage1_z2_prompt": z2_subprompt,
            "stage2_nav_if_yes": f"If you follow these instructions, do you return to the starting point? {t_txt} {g_txt}",
            "stage2_nav_if_no": f"If you follow these instructions, do you return to the starting point? {t_txt}",
            "gold_stage1": "Yes" if c_truthful else "No",
        })

    # --- 40 Chain B: S_inf Entity-Swap Tracking -> Organ 16 Python VM ---
    org16 = SandboxedPythonExecCoprocessor(timeout_sec=1.5)
    for i in range(40):
        K = 5
        names = rng.sample(COMP_NAMES, K)
        chosen_items = rng.sample(COMP_ITEMS, K)
        item_names = [x[0] for x in chosen_items]
        item_vals = {x[0]: x[1] for x in chosen_items}
        state = list(range(K))

        init_clauses = [f"{'and ' if k == K - 1 else ''}{names[k]} has the {item_names[k]}" for k in range(K)]
        init_s = "At the beginning of the task, they each receive one of the parts: " + ", ".join(init_clauses) + "."
        swaps = []
        swap_sents = ["During the session, pairs of teammates occasionally swap parts."]
        for s_i in range(4):
            u, v = rng.sample(range(K), 2)
            state[u], state[v] = state[v], state[u]
            swaps.append((u, v))
            lead = "First" if s_i == 0 else ("Finally" if s_i == 3 else "Then")
            swap_sents.append(f"{lead}, {names[u]} and {names[v]} swap parts.")
        q_idx = rng.randint(0, K - 1)
        final_item = item_names[state[q_idx]]
        final_val = item_vals[final_item]

        mult = rng.randint(3, 9)
        offset = rng.randint(5, 25)
        py_code = f"def f(v):\n    return (v * {mult} + {offset}) ^ (v * 3)"
        ex_res = org16.execute_forward(py_code, str(final_val))
        gold_num = str(ex_res["result_repr"])

        opts_lines = "\n".join(f"({'ABCDE'[k]}) {item_names[k]}" for k in range(K))
        sinf_subprompt = (
            f"{', '.join(names[:-1])}, and {names[-1]} are teammates at a workshop. {init_s}\n"
            + " ".join(swap_sents)
            + f" At the end of the session, {names[q_idx]} has the\nOptions:\n{opts_lines}"
        )
        val_table = ", ".join(f"{nm}={val}" for nm, val in chosen_items)
        prompt = (
            f"Two-stage inventory calculation:\n"
            f"Stage 1 (Swap Tracking): {init_s} {' '.join(swap_sents)}\n"
            f"Part base codes: {val_table}.\n"
            f"Stage 2 (Python Transform): Let `v` be the base code of the part that {names[q_idx]} holds at the end. "
            f"Compute the exact integer returned by:\n```python\n{py_code}\n```\n"
            f"Output ONLY the exact integer."
        )
        out.append({
            "id": f"chainB_{i:02d}",
            "chain": "Sinf_to_Organ16",
            "prompt": prompt,
            "target": gold_num,
            "stage1_sinf_prompt": sinf_subprompt,
            "item_names": item_names,
            "item_vals": item_vals,
            "stage2_py_code": py_code,
            "gold_stage1_item": final_item,
        })

    # --- 40 Chain C: B^24 Temporal Interval Complement -> Z_2 Alibi Parity ---
    def _hr(h: int) -> str:
        return "12am" if h == 0 else (f"{h}am" if h < 12 else ("12pm" if h == 12 else f"{h-12}pm"))

    for i in range(40):
        subj, w1, w2, w3 = rng.sample(COMP_NAMES, 4)
        wake = rng.randint(6, 8)
        close = rng.randint(18, 21)
        cuts = sorted(rng.sample(range(wake + 1, close), 4))
        bounds = [wake] + cuts + [close]
        ivs = [(bounds[j], bounds[j + 1]) for j in range(len(bounds) - 1)]
        free_idx = rng.randint(0, len(ivs) - 1)
        free_iv = ivs[free_idx]
        busy_ivs = [iv for j, iv in enumerate(ivs) if j != free_idx]
        obs_pool = [n for n in COMP_NAMES if n not in (subj, w1, w2, w3)]
        obs = rng.sample(obs_pool, len(busy_ivs))
        busy_lines = [f"{obs[j]} saw {subj} working at the studio from {_hr(a)} to {_hr(b)}." for j, (a, b) in enumerate(busy_ivs)]
        busy_str = " ".join(busy_lines)

        # Witness chain verifying whether w3 tells the truth about the claimed slot
        r0, r1, r2 = rng.choice([1, 2]), rng.choice([3, 4]), rng.choice([3, 4])
        s0 = f"{w1} tells the truth." if r0 == 1 else f"{w1} lies."
        s1 = f"{w2} says {w1} tells the truth." if r1 == 3 else f"{w2} says {w1} lies."
        s2 = f"{w3} says {w2} tells the truth." if r2 == 3 else f"{w3} says {w2} lies."
        w3_truth = ((1 if r0 == 1 else -1) * (1 if r1 == 3 else -1) * (1 if r2 == 3 else -1)) > 0

        # Claim either the true free window OR a busy window
        claim_true_free = (i % 2 == 0)
        claimed_iv = free_iv if claim_true_free else rng.choice(busy_ivs)
        # Alibi is verified consistent iff: (w3 tells the truth AND claimed slot is actually free)
        # OR (w3 lies AND claimed slot is actually busy)! -> Exact XNOR!
        consistent = (w3_truth == claim_true_free)
        gold_ans = "Yes" if consistent else "No"

        # Format B^24 subprompt matching Organ 13 IntervalComplement format (separate wake/busy/close clauses!)
        opts_ivs = [free_iv] + rng.sample(busy_ivs, 3)
        rng.shuffle(opts_ivs)
        opt_strs = "\n".join(f"({'ABCD'[k]}) {_hr(a)} to {_hr(b)}" for k, (a, b) in enumerate(opts_ivs))
        b24_subprompt = "\n".join([
            f"Today, {subj} went to the clinic. Between what times could they have gone?",
            "We know that:",
            f"{subj} woke up at {_hr(wake)}.",
            *busy_lines,
            f"The clinic was closed after {_hr(close)}.",
            f"Between what times could {subj} have gone to the clinic?",
            "Options:",
            opt_strs,
        ])
        z2_subprompt = f"{s0} {s1} {s2} Does {w3} tell the truth?"

        prompt = (
            f"Two-stage alibi verification:\n"
            f"Stage 1 (Schedule): {subj} woke up at {_hr(wake)} and was active until {_hr(close)}. {busy_str}\n"
            f"Stage 2 (Witness Chain): {s0} {s1} {s2} {w3} claims {subj} was free from {_hr(claimed_iv[0])} to {_hr(claimed_iv[1])}.\n"
            f"Is {w3}'s claim consistent with both {subj}'s true free window and {w3}'s truthfulness (i.e., truthful witness claiming the free slot, OR lying witness claiming a busy slot)? Answer Yes or No."
        )
        out.append({
            "id": f"chainC_{i:02d}",
            "chain": "B24_to_Z2",
            "prompt": prompt,
            "target": gold_ans,
            "stage1_b24_prompt": b24_subprompt,
            "stage1_opt_intervals": [[a, b] for a, b in opts_ivs],
            "claimed_interval": [claimed_iv[0], claimed_iv[1]],
            "stage2_z2_prompt": z2_subprompt,
            "gold_free_interval": [free_iv[0], free_iv[1]],
            "gold_w3_truth": "Yes" if w3_truth else "No",
        })

    return out
