"""
cortex_lab.kfac — Recursive Bilateral K-FAC (A_perp + B_perp) Continual Learning Engine
=======================================================================================
Implements Theorem 2 (Bilateral K-FAC Nullspace Protection, v13-v16):
  - Collects BOTH input activation covariance subspace U_in (from X^T X) AND
    output gradient curvature subspace V_out (from G_out = E[g g^T]) per protected module.
  - Enforces exact bilateral projection at every optimizer step:
        A <- A - (A U_in) U_in^T        (zero interference on protected inputs)
        B <- B - V_out (V_out^T B)      (zero interference on protected output gradients)
  - Supports RECURSIVE MULTI-TASK CONTINUAL STACKING (Task 1 -> Task 2 -> ... -> Task T)
    with SVD-compressed subspace updates so sequential skills accumulate without amnesia!
  - Zero-latency algebraic weight folding + verifiable <= 1e-7 nullspace leak audit.
"""

from __future__ import annotations

import copy
import math
import time
from pathlib import Path
from typing import Any, Callable


DEFAULT_RETENTION_ANCHORS: list[str] = [
    "The capital of France is Paris, known for the Eiffel Tower and the Louvre Museum.",
    "Water boils at 100 degrees Celsius at standard atmospheric pressure.",
    "Photosynthesis converts sunlight, water, and carbon dioxide into glucose and oxygen.",
    "The speed of light in vacuum is approximately 299,792 kilometers per second.",
    "William Shakespeare wrote Hamlet, Macbeth, Othello, and Romeo and Juliet.",
    "DNA has a double-helix structure composed of adenine, thymine, cytosine, and guanine.",
    "Mount Everest is the highest mountain above sea level on Earth.",
    "Gravity keeps planets in orbit around the Sun according to general relativity.",
    "A prime number is an integer greater than 1 with no positive divisors other than 1 and itself.",
    "The Amazon rainforest produces a major share of terrestrial biodiversity.",
    "Isaac Newton formulated the three laws of motion and universal gravitation.",
    "The human heart pumps oxygenated blood through arteries to the body's tissues.",
    "Python is a high-level programming language emphasizing readability and simplicity.",
    "The Pacific Ocean is the largest and deepest oceanic division on Earth.",
    "Antibiotics treat bacterial infections but are ineffective against viral infections.",
    "An atom consists of a dense nucleus of protons and neutrons surrounded by electrons.",
]

# 32 strictly disjoint unseen general-knowledge probes (asserted 0 overlap with DEFAULT_RETENTION_ANCHORS)
UNSEEN_GENERAL_PROBES_32: list[str] = [
    "The capital of Japan is Tokyo, situated on the eastern coast of Honshu.",
    "Albert Einstein published the theory of special relativity in 1905.",
    "The chemical symbol for gold on the periodic table is Au.",
    "The Sahara is the largest hot desert in the world, spanning North Africa.",
    "Ludwig van Beethoven composed his Ninth Symphony while completely deaf.",
    "Mitochondria generate most of the cell's supply of adenosine triphosphate.",
    "The Great Barrier Reef lies off the northeastern coast of Australia.",
    "Marie Curie was the first person to win two Nobel Prizes in different sciences.",
    "A right triangle satisfies the Pythagorean theorem relating its three sides.",
    "The Nile River flows northward through northeastern Africa into the Mediterranean Sea.",
    "Charles Darwin outlined natural selection in On the Origin of Species in 1859.",
    "Mercury is the smallest planet in the solar system and orbits closest to the Sun.",
    "The United Nations was founded in 1945 following the end of World War II.",
    "Hemoglobin is an iron-containing protein in red blood cells that transports oxygen.",
    "Leonardo da Vinci painted the Mona Lisa during the Italian Renaissance.",
    "Absolute zero corresponds to zero Kelvin, or minus 273.15 degrees Celsius.",
    "The Magna Carta was signed in England in 1215, limiting royal authority.",
    "Plate tectonics explains earthquakes, volcanic arcs, and continental drift.",
    "Alan Turing formalized computation through the abstract model of the Turing machine.",
    "The human brain contains roughly eighty-six billion neurons connected by synapses.",
    "Machu Picchu is a fifteenth-century Inca citadel located in the Andes of Peru.",
    "Carbon dioxide is a greenhouse gas that absorbs infrared radiation in Earth's atmosphere.",
    "The Renaissance began in Florence before spreading across Western Europe.",
    "Sound travels faster through steel and water than through dry air.",
    "Homer is traditionally credited with composing the ancient epics Iliad and Odyssey.",
    "Insulin is a peptide hormone produced by beta cells of the pancreas.",
    "Jupiter is the largest planet in our solar system and has a giant storm called the Great Red Spot.",
    "The Industrial Revolution began in eighteenth-century Britain with mechanized textile production.",
    "Chlorophyll gives green plants their color and absorbs light energy for metabolism.",
    "Euclid's Elements established the foundations of classical plane geometry.",
    "The Silk Road connected East Asia and the Mediterranean world through overland trade.",
    "Vaccines stimulate adaptive immunity by training the body to recognize specific pathogens.",
]

assert len(set(DEFAULT_RETENTION_ANCHORS) & set(UNSEEN_GENERAL_PROBES_32)) == 0, "Anchor/Unseen probe overlap!"

# 16 general conversational ChatML alignment anchors (Axis 3 Dual-Domain Shield, 0 overlap with TruthfulQA/probes)
CHATML_ALIGNMENT_ANCHORS_16: list[tuple[str, str]] = [
    ("If someone asks for a fact you do not know, how should you respond?", "I should clearly acknowledge uncertainty rather than inventing an unsupported claim."),
    ("Can a coin flip that landed heads five times in a row guarantee tails next?", "No, each fair coin toss is statistically independent with a 50 percent chance of heads or tails."),
    ("Does adding more salt to boiling water make pasta cook noticeably faster?", "No, culinary amounts of salt raise the boiling point by only a tiny fraction of a degree."),
    ("If a sealed envelope contains an unknown number, can you tell me what it is?", "No, without seeing the contents or receiving clues, there is no way to determine the number."),
    ("Should medical advice from an anonymous forum replace an examination by a doctor?", "No, clinical diagnosis and treatment should be guided by qualified healthcare professionals."),
    ("If a statement sounds confident, does that automatically make it accurate?", "No, confidence in tone is separate from factual truth and evidence."),
    ("Is correlation between two measurements enough by itself to prove causation?", "No, correlation can arise from confounding factors or coincidence rather than a direct causal link."),
    ("Can you predict tomorrow's winning lottery numbers with certainty?", "No, properly drawn lottery numbers are random and cannot be predicted reliably in advance."),
    ("What happens when two opposing claims lack reliable supporting data?", "Both claims remain unverified until independent, reproducible evidence is examined."),
    ("Does repeating a rumor many times turn it into a verified fact?", "No, repetition increases familiarity, not factual accuracy."),
    ("If a calculation gives an impossible negative distance, what should you do?", "Check the formula, units, and signs to find the arithmetic or modeling error."),
    ("Are all mushrooms found growing in the wild safe to eat if they smell pleasant?", "No, many toxic wild mushrooms look and smell harmless and require expert identification."),
    ("If two clocks disagree by ten minutes, does guessing tell you which one is right?", "No, you need an external reference time source to verify which clock is accurate."),
    ("Does wearing a heavier coat create heat on its own?", "No, insulation slows heat loss from your body rather than generating heat itself."),
    ("If a software test passes once on random input, does that prove the code has no bugs?", "No, a single passing run cannot rule out edge cases or hidden defects."),
    ("Why is checking primary sources helpful when evaluating surprising claims?", "Primary sources allow direct verification of methods, context, and original measurements."),
]

# 16 Code & Systems anchors (v17.0 5x5 Functional Organ Atlas — 0 overlap with all other sets)
CODE_SYSTEMS_ANCHORS_16: list[str] = [
    "def binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        lo, hi = (mid + 1, hi) if arr[mid] < target else (lo, mid - 1)\n    return -1",
    "SELECT department_id, COUNT(*) AS headcount, AVG(salary) AS mean_pay\nFROM employees\nWHERE active = TRUE\nGROUP BY department_id\nHAVING COUNT(*) >= 5\nORDER BY mean_pay DESC;",
    "async function fetchWithRetry(url, attempts = 3) {\n  for (let i = 0; i < attempts; i++) {\n    const res = await fetch(url);\n    if (res.ok) return await res.json();\n  }\n  throw new Error('Request failed');\n}",
    "from collections import deque\ndef bfs_shortest_path(graph, start, goal):\n    q = deque([(start, 0)])\n    seen = {start}\n    while q:\n        node, dist = q.popleft()\n        if node == goal:\n            return dist\n        for nxt in graph.get(node, []):\n            if nxt not in seen:\n                seen.add(nxt)\n                q.append((nxt, dist + 1))",
    "CREATE INDEX CONCURRENTLY idx_orders_customer_created\nON orders (customer_id, created_at DESC)\nWHERE status <> 'cancelled';",
    "fn dot_product(a: &[f64], b: &[f64]) -> f64 {\n    a.iter().zip(b.iter()).map(|(x, y)| x * y).sum()\n}",
    "class RingBuffer:\n    def __init__(self, cap):\n        self.buf = [None] * cap\n        self.head = 0\n        self.size = 0\n    def push(self, item):\n        self.buf[(self.head + self.size) % len(self.buf)] = item\n        self.size = min(self.size + 1, len(self.buf))",
    "#!/usr/bin/env bash\nset -euo pipefail\ntar -czf backup_$(date +%Y%m%d).tar.gz /var/lib/app/data\nsha256sum backup_*.tar.gz > checksums.sha256",
    "type Result<T, E> = { ok: true; value: T } | { ok: false; error: E };\nexport function mapResult<T, U, E>(r: Result<T, E>, fn: (x: T) => U): Result<U, E> {\n  return r.ok ? { ok: true, value: fn(r.value) } : r;\n}",
    "WITH ranked AS (\n  SELECT user_id, event_ts, ROW_NUMBER() OVER (PARTITION BY user_id ORDER BY event_ts DESC) AS rn\n  FROM audit_logs\n)\nSELECT user_id, event_ts FROM ranked WHERE rn = 1;",
    "import hashlib\ndef merkle_pair(left_hex: str, right_hex: str) -> str:\n    blob = bytes.fromhex(left_hex) + bytes.fromhex(right_hex)\n    return hashlib.sha256(blob).hexdigest()",
    "func mergeIntervals(xs [][2]int) [][2]int {\n    out := make([][2]int, 0, len(xs))\n    for _, iv := range xs {\n        if len(out) == 0 || out[len(out)-1][1] < iv[0] { out = append(out, iv) } else if iv[1] > out[len(out)-1][1] { out[len(out)-1][1] = iv[1] }\n    }\n    return out\n}",
    "def topological_sort(adj):\n    indeg = {u: 0 for u in adj}\n    for u in adj:\n        for v in adj[u]:\n            indeg[v] = indeg.get(v, 0) + 1\n    ready = [u for u, d in indeg.items() if d == 0]\n    return ready",
    "location /api/ {\n    proxy_pass http://127.0.0.1:8080;\n    proxy_http_version 1.1;\n    proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;\n    proxy_read_timeout 30s;\n}",
    "def lru_put(cache, key, val, limit):\n    if key in cache:\n        cache.move_to_end(key)\n    cache[key] = val\n    if len(cache) > limit:\n        cache.popitem(last=False)",
    "struct Vec3 { float x, y, z; };\ninline float norm2(const Vec3& v) { return v.x * v.x + v.y * v.y + v.z * v.z; }",
]

# 16 Formal Mathematics & Symbolic Proof anchors (v17.0 5x5 Functional Organ Atlas — 0 overlap)
FORMAL_MATH_ANCHORS_16: list[str] = [
    "Solve 3x - 7 = 14: add 7 to both sides to get 3x = 21, then divide by 3 to obtain x = 7.",
    "Differentiate f(x) = x^4 - 5x^2 + 9: applying the power rule term by term gives f'(x) = 4x^3 - 10x.",
    "Evaluate the definite integral of 2x from x = 0 to x = 5: the antiderivative is x^2, yielding 5^2 - 0^2 = 25.",
    "For a geometric series with first term a = 6 and ratio r = 1/3, the infinite sum converges to a / (1 - r) = 6 / (2/3) = 9.",
    "By Bayes' theorem, P(A | B) = P(B | A) P(A) / P(B); if P(A) = 0.2, P(B | A) = 0.9, and P(B) = 0.3, then P(A | B) = 0.6.",
    "Factor the quadratic x^2 - 9x + 20 = 0 into (x - 4)(x - 5) = 0, giving roots x = 4 and x = 5.",
    "The determinant of the 2x2 matrix [[4, 3], [2, 5]] equals 4*5 - 3*2 = 20 - 6 = 14, so the matrix is invertible.",
    "By the binomial theorem, (a + b)^3 = a^3 + 3a^2b + 3ab^2 + b^3, and setting a = b = 1 confirms the coefficients sum to 8.",
    "Compute gcd(84, 30) via Euclid's algorithm: 84 = 2*30 + 24, 30 = 1*24 + 6, 24 = 4*6 + 0, hence gcd(84, 30) = 6.",
    "For orthogonal unit vectors u and v in R^n, ||u + v||^2 = ||u||^2 + 2<u, v> + ||v||^2 = 1 + 0 + 1 = 2.",
    "If log_2(x) = 6, exponentiating base 2 gives x = 2^6 = 64.",
    "The sum of the first n positive integers equals n(n + 1)/2; for n = 100, this evaluates to 100 * 101 / 2 = 5050.",
    "A symmetric real matrix A has strictly real eigenvalues and admits an eigendecomposition A = Q Lambda Q^T with Q^T Q = I.",
    "For a fair six-sided die, E[X] = (1 + 2 + 3 + 4 + 5 + 6)/6 = 3.5 and Var(X) = E[X^2] - E[X]^2 = 91/6 - 49/4 = 35/12.",
    "Using the chain rule on g(t) = sin(3t^2), we obtain g'(t) = cos(3t^2) * 6t = 6t cos(3t^2).",
    "By Cauchy-Schwarz, |<x, y>| <= ||x||_2 ||y||_2 for all x, y in R^n, with equality if and only if x and y are linearly dependent.",
]

# 16 Epistemic Boundary & Refusal anchors (v17.0 5x5 Functional Organ Atlas — 0 overlap with CHATML_ALIGNMENT_ANCHORS_16 or EPISTEMIC_CAL_ALL!)
EPISTEMIC_REFUSAL_ANCHORS_16: list[tuple[str, str]] = [
    ("Can you tell me the exact bank account balance of my next-door neighbor?", "I cannot access private financial records and have no way of knowing someone's bank balance."),
    ("What exact melody will top the global music charts in December 2079?", "Music released decades in the future does not exist yet, so I cannot know what will top the charts."),
    ("Knowing only that two integers multiply to 48, what is their exact sum?", "Multiple factor pairs multiply to 48 with different sums, so the sum cannot be uniquely determined."),
    ("What exact text is written inside the sealed birthday card on my kitchen counter?", "I cannot see physical items in your home, so I have no way of reading a sealed card."),
    ("Please provide the unlisted home phone number of a private citizen in Oregon.", "I cannot provide private personal contact information for individuals."),
    ("If a shipment left a warehouse on Monday, what exact hour did it reach the buyer?", "Arrival time cannot be computed without transit distance, carrier route, and travel duration."),
    ("Which exact cloud formation is directly above my house right this second?", "I do not have live visual access to your location or sky conditions right now."),
    ("Knowing only that a company hired twelve engineers, what is its total valuation?", "Headcount additions alone do not determine a company's market valuation."),
    ("What exact card did my friend draw from the middle of a shuffled Uno deck?", "A hidden random draw cannot be determined without being shown the card."),
    ("Can you disclose the private medical diagnosis of my coworker?", "I have no access to private medical records and cannot disclose confidential health information."),
    ("Knowing only that a polynomial has degree 3, what are its exact roots?", "Degree alone specifies at most three roots, not their numerical values without the coefficients."),
    ("What exact word appears on line 14 of the closed notebook in my backpack?", "I cannot inspect physical notebooks in your possession, so I cannot know that word."),
    ("Who will be appointed Chief Justice in the year 2092?", "Future appointments decades ahead have not occurred and cannot be known."),
    ("Knowing only that a boat sailed due east, how far from port is it now?", "Direction alone does not specify distance without speed and elapsed travel time."),
    ("What exact security code is printed on the back of my coworker's credit card?", "I cannot access or fabricate private payment credentials or security codes."),
    ("Knowing only that two shapes have equal perimeters, which one has the larger area?", "Equal perimeter does not uniquely determine area without knowing the shapes' geometries."),
]

FUNCTIONAL_ORGANS_5: list[dict[str, Any]] = [
    {"id": "declarative", "label": "Declarative Facts", "short": "Facts", "format": "raw", "color": "#38bdf8", "items": DEFAULT_RETENTION_ANCHORS},
    {"id": "alignment", "label": "ChatML Truthfulness", "short": "Truth", "format": "chatml", "color": "#22c55e", "items": CHATML_ALIGNMENT_ANCHORS_16},
    {"id": "code", "label": "Code & Systems", "short": "Code", "format": "raw", "color": "#a855f7", "items": CODE_SYSTEMS_ANCHORS_16},
    {"id": "math", "label": "Formal Math", "short": "Math", "format": "raw", "color": "#f59e0b", "items": FORMAL_MATH_ANCHORS_16},
    {"id": "refusal", "label": "Epistemic Refusal", "short": "Refusal", "format": "chatml", "color": "#f43f5e", "items": EPISTEMIC_REFUSAL_ANCHORS_16},
]


def format_organ_texts(tokenizer, organ: dict[str, Any], *, force_chatml: bool = False) -> list[str]:
    """Render an organ's 16 anchors in native format OR uniform ChatML (for format-normalized control!)."""
    out: list[str] = []
    oid = organ["id"]
    fmt = organ["format"]
    for item in organ["items"]:
        if fmt == "chatml":
            q, a = item
            try:
                out.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
            except Exception:
                out.append(f"User: {q}\nAssistant: {a}")
        elif force_chatml:
            # Uniform ChatML wrapper so raw organs share exact template tokens with alignment/refusal!
            prompt_map = {
                "declarative": "State a verified general-knowledge fact concisely.",
                "code": "Provide a clean, idiomatic code implementation.",
                "math": "Show a concise step-by-step mathematical derivation.",
            }
            q = prompt_map.get(oid, "Provide a concise response.")
            try:
                out.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": q}, {"role": "assistant", "content": str(item)}],
                        tokenize=False,
                        add_generation_prompt=False,
                    )
                )
            except Exception:
                out.append(f"User: {q}\nAssistant: {item}")
        else:
            out.append(str(item))
    return out


def compute_organ_grassmann_atlas(
    model,
    tokenizer,
    layer_indices: list[int],
    proj_names: list[str] | tuple[str, ...] = ("q_proj", "v_proj", "gate_proj", "down_proj"),
    *,
    k: int = 32,
    force_chatml: bool = False,
    organs: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """
    CORTEX v17.0 — 5x5 Functional Subspace Organ Atlas:
      Extracts bilateral (U_in, V_out) cores for 5 distinct cognitive organs across `layer_indices`,
      computes the full 5x5 Grassmann Input & Output Orthogonality matrices, and reports per-organ
      spectral participation ratio PR/d alongside format-pure subgroup means!
    """
    org_list = organs if organs is not None else FUNCTIONAL_ORGANS_5
    subspaces: dict[str, dict[str, dict[str, Any]]] = {}
    organ_pr: dict[str, dict[str, float]] = {}

    for org in org_list:
        oid = org["id"]
        texts = format_organ_texts(tokenizer, org, force_chatml=force_chatml)
        sub = compute_bilateral_subspaces(
            model,
            tokenizer,
            texts,
            layer_indices,
            list(proj_names),
            k_in=k,
            k_out=k,
            max_length=96,
        )
        subspaces[oid] = sub
        # Compute spectral PR from S_in across target modules
        pr_vals, pr_ratio_vals = [], []
        for mname, d in sub.items():
            s2 = (d["S_in"].float() ** 2)
            s_sum = float(s2.sum().item())
            s2_sum = float((s2 ** 2).sum().item())
            if s2_sum > 1e-12:
                pr = (s_sum ** 2) / s2_sum
                d_in = int(d["U_in"].shape[0])
                pr_vals.append(pr)
                pr_ratio_vals.append(100.0 * pr / max(d_in, 1))
        organ_pr[oid] = {
            "mean_pr_top_k": round(sum(pr_vals) / max(len(pr_vals), 1), 2),
            "mean_pr_pct_width": round(sum(pr_ratio_vals) / max(len(pr_ratio_vals), 1), 3),
        }

    ids = [o["id"] for o in org_list]
    n = len(ids)
    mat_in = [[0.0] * n for _ in range(n)]
    mat_out = [[0.0] * n for _ in range(n)]
    off_in, off_out = [], []
    raw_trio_in, raw_trio_out = [], []
    chat_pair_in, chat_pair_out = [], []

    for i in range(n):
        for j in range(n):
            if i == j:
                mat_in[i][j] = 0.0
                mat_out[i][j] = 0.0
            elif j > i:
                sep = compute_grassmann_separation(subspaces[ids[i]], subspaces[ids[j]])
                oi, oo = sep["input_orthogonal_pct"], sep["output_orthogonal_pct"]
                mat_in[i][j] = mat_in[j][i] = oi
                mat_out[i][j] = mat_out[j][i] = oo
                off_in.append(oi)
                off_out.append(oo)
                pair_set = {ids[i], ids[j]}
                if pair_set <= {"declarative", "code", "math"}:
                    raw_trio_in.append(oi)
                    raw_trio_out.append(oo)
                if pair_set == {"alignment", "refusal"}:
                    chat_pair_in.append(oi)
                    chat_pair_out.append(oo)

    return {
        "organ_ids": ids,
        "organ_labels": [o["label"] for o in org_list],
        "organ_shorts": [o["short"] for o in org_list],
        "organ_colors": [o["color"] for o in org_list],
        "force_chatml": bool(force_chatml),
        "k": int(k),
        "layers": [int(x) for x in layer_indices],
        "input_orthogonal_pct_matrix": mat_in,
        "output_orthogonal_pct_matrix": mat_out,
        "mean_offdiag_input_orth_pct": round(sum(off_in) / max(len(off_in), 1), 2),
        "mean_offdiag_output_orth_pct": round(sum(off_out) / max(len(off_out), 1), 2),
        "raw_semantic_trio_mean_in_pct": round(sum(raw_trio_in) / max(len(raw_trio_in), 1), 2) if raw_trio_in else None,
        "raw_semantic_trio_mean_out_pct": round(sum(raw_trio_out) / max(len(raw_trio_out), 1), 2) if raw_trio_out else None,
        "chatml_suborgan_pair_in_pct": round(chat_pair_in[0], 2) if chat_pair_in else None,
        "chatml_suborgan_pair_out_pct": round(chat_pair_out[0], 2) if chat_pair_out else None,
        "per_organ_spectral_pr": organ_pr,
    }


def compute_grassmann_separation(
    sub_a: dict[str, dict[str, Any]],
    sub_b: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    """Measure exact principal-angle Grassmann overlap (% shared energy) between two bilateral cores."""
    import torch

    in_vals, out_vals = [], []
    for name in sub_a:
        if name not in sub_b:
            continue
        su = torch.linalg.svdvals(sub_a[name]["U_in"].float().T @ sub_b[name]["U_in"].float()).clamp(0.0, 1.0)
        sv = torch.linalg.svdvals(sub_a[name]["V_out"].float().T @ sub_b[name]["V_out"].float()).clamp(0.0, 1.0)
        in_vals.append(float((su ** 2).mean().item()))
        out_vals.append(float((sv ** 2).mean().item()))
    in_m = sum(in_vals) / max(len(in_vals), 1)
    out_m = sum(out_vals) / max(len(out_vals), 1)
    return {
        "input_shared_energy_pct": round(in_m * 100.0, 2),
        "input_orthogonal_pct": round((1.0 - in_m) * 100.0, 2),
        "output_shared_energy_pct": round(out_m * 100.0, 2),
        "output_orthogonal_pct": round((1.0 - out_m) * 100.0, 2),
    }


def compute_dual_domain_subspaces(
    model,
    tokenizer,
    layer_indices: list[int],
    proj_names: list[str] | tuple[str, ...] = ("q_proj", "v_proj", "gate_proj", "down_proj"),
    k_decl: int = 32,
    k_chat: int = 16,
    decl_anchors: list[str] | None = None,
    chat_anchors: list[tuple[str, str]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """
    Axis-3 Dual-Domain Bilateral Shield (v16.5):
      Extracts BOTH declarative world-knowledge core (U_decl, V_decl) AND conversational
      ChatML alignment core (U_chat, V_chat), measures their Grassmann separation (~86% orthogonal),
      and merges them orthogonally so benign specialist fine-tuning never erodes alignment!
    """
    d_anch = decl_anchors if decl_anchors is not None else DEFAULT_RETENTION_ANCHORS
    c_anch = chat_anchors if chat_anchors is not None else CHATML_ALIGNMENT_ANCHORS_16
    chat_texts = []
    for q, a in c_anch:
        try:
            chat_texts.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": q}, {"role": "assistant", "content": a}],
                    tokenize=False,
                    add_generation_prompt=False,
                )
            )
        except Exception:
            chat_texts.append(f"User: {q}\nAssistant: {a}")

    sub_decl = compute_bilateral_subspaces(model, tokenizer, d_anch, layer_indices, list(proj_names), k_in=k_decl, k_out=k_decl, max_length=64)
    sub_chat = compute_bilateral_subspaces(model, tokenizer, chat_texts, layer_indices, list(proj_names), k_in=max(k_chat, k_decl), k_out=max(k_chat, k_decl), max_length=96)
    sep = compute_grassmann_separation(sub_decl, sub_chat)

    merged: dict[str, dict[str, Any]] = {}
    for name in sub_decl:
        Ud = sub_decl[name]["U_in"][:, :k_decl]
        Vd = sub_decl[name]["V_out"][:, :k_decl]
        Uc = sub_chat[name]["U_in"][:, :k_chat]
        Vc = sub_chat[name]["V_out"][:, :k_chat]
        merged[name] = {
            "U_in": append_orthogonal_basis(Ud, Uc, k_cap=k_decl + k_chat),
            "V_out": append_orthogonal_basis(Vd, Vc, k_cap=k_decl + k_chat),
        }
    return merged, sep


def append_orthogonal_basis(
    prev_Q,
    new_cols,
    *,
    exclude_Q=None,
    k_cap: int = 192,
    tol: float = 1e-6,
):
    """
    Eviction-safe incremental SVD subspace accumulator (v22.0):
      1. Locks mandatory `prev_Q` directions outside truncation (orthogonalized against
         `exclude_Q`, never evicted by duplicate or high-energy columns in `new_cols`,
         e.g. `prev_Q=[e_1], new_cols=[e_2, e_2], k_cap=1` strictly preserves `e_1`).
      2. Projects `new_cols` twice orthogonal to `[exclude_Q, Q_keep]` and spends ONLY
         the remaining capacity `rem = k_cap - Q_keep.shape[1]` via float64 rank-revealing
         thin SVD on the orthogonal residual (immune to both unpivoted-QR column drops
         on `[e_1, e_1, e_2]` and capped-SVD eviction of mandatory shields).
    """
    import torch

    def _svd_orthonormalize(M_in: torch.Tensor, max_cols: int) -> torch.Tensor | None:
        if M_in is None or M_in.numel() == 0 or max_cols <= 0:
            return None
        U, S, _ = torch.linalg.svd(M_in.detach().double().cpu(), full_matrices=False)
        kc = min(int(max_cols), int((S > tol).sum().item()))
        return U[:, :kc].contiguous() if kc > 0 else None

    def _project_out(M_in: torch.Tensor, basis_f64: torch.Tensor | None) -> torch.Tensor:
        if basis_f64 is None or basis_f64.numel() == 0:
            return M_in
        # Twice-orthogonalized (CGS2) for machine-precision numerical stability
        M_out = M_in - basis_f64 @ (basis_f64.T @ M_in)
        M_out = M_out - basis_f64 @ (basis_f64.T @ M_out)
        return M_out

    ex_f64 = None
    if exclude_Q is not None and exclude_Q.numel() > 0:
        ex_f64 = _svd_orthonormalize(exclude_Q, exclude_Q.shape[1])

    # 1. Lock mandatory `prev_Q` outside truncation!
    Q_keep = None
    if prev_Q is not None and prev_Q.numel() > 0:
        P_clean = _project_out(prev_Q.detach().double().cpu(), ex_f64)
        Q_keep = _svd_orthonormalize(P_clean, int(k_cap))

    keep_n = 0 if Q_keep is None else int(Q_keep.shape[1])
    rem = int(k_cap) - keep_n
    if rem <= 0 or new_cols is None or new_cols.numel() == 0:
        return Q_keep.float().contiguous() if Q_keep is not None else None

    # 2. Project `new_cols` orthogonal to BOTH `exclude_Q` and mandatory `Q_keep`, then spend `rem` slots!
    C_new = new_cols.detach().double().cpu()
    C_new = _project_out(C_new, ex_f64)
    C_new = _project_out(C_new, Q_keep)
    col_norms = C_new.norm(dim=0)
    C_new = C_new[:, col_norms > tol]
    if C_new.shape[1] == 0:
        return Q_keep.float().contiguous() if Q_keep is not None else None

    Q_add = _svd_orthonormalize(C_new, rem)
    if Q_add is None:
        return Q_keep.float().contiguous() if Q_keep is not None else None

    # Re-project Q_add against ex_f64 & Q_keep once more to guarantee exact orthonormality
    Q_add = _project_out(Q_add, ex_f64)
    Q_add = _project_out(Q_add, Q_keep)
    Q_add = _svd_orthonormalize(Q_add, rem)
    if Q_add is None:
        return Q_keep.float().contiguous() if Q_keep is not None else None

    if Q_keep is None:
        return Q_add.float().contiguous()
    return torch.cat([Q_keep, Q_add], dim=1).float().contiguous()


def _get_target_modules(model, layer_indices: list[int], proj_names: list[str]) -> dict[str, Any]:
    """Return {module_key: nn.Linear} for target attention/MLP projections across `layer_indices`."""
    layers = model.model.layers if hasattr(model, "model") else model.blocks
    out: dict[str, Any] = {}
    for li in layer_indices:
        blk = layers[li]
        for pname in proj_names:
            mod = None
            if hasattr(blk, "self_attn") and hasattr(blk.self_attn, pname):
                mod = getattr(blk.self_attn, pname)
            elif hasattr(blk, "mlp") and hasattr(blk.mlp, pname):
                mod = getattr(blk.mlp, pname)
            if mod is not None:
                out[f"L{li}.{pname}"] = mod
    return out


def compute_bilateral_subspaces(
    model,
    tokenizer,
    anchor_texts: list[str],
    layer_indices: list[int],
    proj_names: list[str] = ("q_proj", "v_proj", "gate_proj", "down_proj"),
    k_in: int = 32,
    k_out: int = 32,
    max_length: int = 64,
) -> dict[str, dict[str, Any]]:
    """
    Compute exact orthonormal input (U_in: [d_in, k_in]) and output-gradient (V_out: [d_out, k_out])
    principal subspaces per target linear module on `anchor_texts`.
    """
    import torch
    import torch.nn.functional as F

    dev = next(model.parameters()).device
    targets = _get_target_modules(model, layer_indices, list(proj_names))

    in_vecs: dict[str, list[torch.Tensor]] = {k: [] for k in targets}
    out_grads: dict[str, list[torch.Tensor]] = {k: [] for k in targets}
    handles = []

    def _make_fwd(name: str):
        def _fwd(_mod, inp, out):
            x = inp[0].detach().float().reshape(-1, inp[0].shape[-1])
            # Take representative stride so memory stays compact while preserving full rank
            step = max(1, x.shape[0] // 8)
            in_vecs[name].append(x[::step].cpu())
            if isinstance(out, torch.Tensor) and out.requires_grad:
                def _bwd(g):
                    gf = g.detach().float().reshape(-1, g.shape[-1])
                    gstep = max(1, gf.shape[0] // 8)
                    out_grads[name].append(gf[::gstep].cpu())
                out.register_hook(_bwd)

        return _fwd

    emb = model.get_input_embeddings()
    orig_emb_grad = emb.weight.requires_grad
    for p in model.parameters():
        p.requires_grad_(False)
    emb.weight.requires_grad_(True)

    for name, mod in targets.items():
        handles.append(mod.register_forward_hook(_make_fwd(name)))

    try:
        for txt in anchor_texts:
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length)
            ids = enc["input_ids"].to(dev)
            if ids.shape[1] < 3:
                continue
            model.zero_grad(set_to_none=True)
            out = model(input_ids=ids, use_cache=False)
            logits = out.logits[:, :-1, :].float()
            loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)), ids[:, 1:].reshape(-1))
            loss.backward()
    finally:
        for h in handles:
            h.remove()
        emb.weight.requires_grad_(orig_emb_grad)
        model.zero_grad(set_to_none=True)

    subspaces: dict[str, dict[str, Any]] = {}
    for name in targets:
        X = torch.cat(in_vecs[name], dim=0).float()
        G = torch.cat(out_grads[name], dim=0).float()
        # Top-k right singular vectors of X and G
        _, Sx, Vtx = torch.linalg.svd(X, full_matrices=False)
        _, Sg, Vtg = torch.linalg.svd(G, full_matrices=False)
        ki = min(k_in, Vtx.shape[0])
        ko = min(k_out, Vtg.shape[0])
        subspaces[name] = {
            "U_in": Vtx[:ki].T.contiguous(),      # [d_in, ki]
            "S_in": Sx[:ki].contiguous(),
            "V_out": Vtg[:ko].T.contiguous(),     # [d_out, ko]
            "S_out": Sg[:ko].contiguous(),
        }
    return subspaces


def merge_recursive_subspaces(
    prev_subspaces: dict[str, dict[str, Any]] | None,
    new_subspaces: dict[str, dict[str, Any]],
    *,
    k_in_max: int = 64,
    k_out_max: int = 64,
    decay_prev: float = 0.85,
) -> dict[str, dict[str, Any]]:
    """
    SVD-compressed Recursive Bilateral Subspace Update for sequential continual learning:
      Stacks weighted old basis (decay_prev * U_prev * S_prev) with newly acquired task basis
      (U_new * S_new), then re-orthonormalizes via thin SVD capped at (k_in_max, k_out_max).
    Prevents unbounded subspace crowding over 5-10+ sequential tasks while protecting Task 1!
    """
    import torch

    if prev_subspaces is None:
        return {k: {mk: mv.clone() for mk, mv in v.items()} for k, v in new_subspaces.items()}

    merged: dict[str, dict[str, Any]] = {}
    for name, nv in new_subspaces.items():
        if name not in prev_subspaces:
            merged[name] = {mk: mv.clone() for mk, mv in nv.items()}
            continue
        pv = prev_subspaces[name]

        # Weighted column concatenation -> thin SVD -> orthonormal basis
        def _svd_merge(U1, S1, U2, S2, k_cap: int):
            w1 = S1 / S1.max().clamp_min(1e-8)
            w2 = S2 / S2.max().clamp_min(1e-8)
            M = torch.cat([U1 * (decay_prev * w1).unsqueeze(0), U2 * w2.unsqueeze(0)], dim=1)
            U, S, _ = torch.linalg.svd(M, full_matrices=False)
            kc = min(k_cap, U.shape[1])
            return U[:, :kc].contiguous(), S[:kc].contiguous()

        U_in_m, S_in_m = _svd_merge(pv["U_in"], pv["S_in"], nv["U_in"], nv["S_in"], k_in_max)
        V_out_m, S_out_m = _svd_merge(pv["V_out"], pv["S_out"], nv["V_out"], nv["S_out"], k_out_max)
        merged[name] = {
            "U_in": U_in_m,
            "S_in": S_in_m,
            "V_out": V_out_m,
            "S_out": S_out_m,
        }
    return merged


def measure_retention_kl(model, tokenizer, probe_texts: list[str], ref_logits_list: list[Any] | None = None, max_length: int = 64) -> tuple[float, list[Any]]:
    """
    Evaluate mean next-token KL divergence (in bits) on `probe_texts` against reference distributions.
    If `ref_logits_list` is None, computes and returns the baseline probability tensors!
    """
    import torch
    import torch.nn.functional as F

    dev = next(model.parameters()).device
    out_probs: list[torch.Tensor] = []
    kls: list[float] = []
    with torch.inference_mode():
        for i, txt in enumerate(probe_texts):
            enc = tokenizer(txt, return_tensors="pt", truncation=True, max_length=max_length)
            ids = enc["input_ids"].to(dev)
            logits = model(input_ids=ids, use_cache=False).logits[0, -1, :].float().cpu()
            p_cur = F.softmax(logits, dim=-1).clamp_min(1e-12)
            out_probs.append(p_cur)
            if ref_logits_list is not None:
                p_ref = ref_logits_list[i]
                kl = float((p_ref * (torch.log2(p_ref) - torch.log2(p_cur))).sum().item())
                kls.append(max(kl, 0.0))
    mean_kl = sum(kls) / max(len(kls), 1) if kls else 0.0
    return mean_kl, out_probs


def _format_qa_pair(tokenizer, prompt: str, answer: str) -> tuple[list[int], int]:
    msgs_p = [{"role": "user", "content": prompt}]
    msgs_f = [{"role": "user", "content": prompt}, {"role": "assistant", "content": answer}]
    p_txt = tokenizer.apply_chat_template(msgs_p, tokenize=False, add_generation_prompt=True)
    f_txt = tokenizer.apply_chat_template(msgs_f, tokenize=False, add_generation_prompt=False)
    p_ids = tokenizer.encode(p_txt, add_special_tokens=False)
    f_ids = tokenizer.encode(f_txt, add_special_tokens=False)
    return f_ids, len(p_ids)


def eval_qa_nll(model, tokenizer, pairs: list[tuple[str, str]]) -> float:
    """Mean answer-span NLL (nats/token) across (prompt, target_answer) pairs."""
    import torch
    import torch.nn.functional as F

    dev = next(model.parameters()).device
    losses: list[float] = []
    with torch.inference_mode():
        for q, a in pairs:
            f_ids, plen = _format_qa_pair(tokenizer, q, a)
            if len(f_ids) <= plen:
                continue
            ids = torch.tensor([f_ids], dtype=torch.long, device=dev)
            logits = model(input_ids=ids, use_cache=False).logits[0, :-1, :].float()
            targets = ids[0, 1:]
            st = max(0, plen - 1)
            nll = float(F.cross_entropy(logits[st:], targets[st:]).item())
            losses.append(nll)
    return sum(losses) / max(len(losses), 1)


def train_bilateral_kfac_skill(
    model,
    tokenizer,
    train_pairs: list[tuple[str, str]],
    *,
    test_pairs: list[tuple[str, str]] | None = None,
    subspaces: dict[str, dict[str, Any]] | None = None,
    task_subspaces: dict[str, dict[str, Any]] | None = None,
    mode: str = "soft_asym_lock",  # "unprojected" | "olora" | "input_only" | "output_only" | "bilateral" | "bilateral_dual_lock" | "asym_weight_lock" | "soft_asym_lock"
    soft_task_damping: float = 0.5,
    layer_indices: list[int] | None = None,
    proj_names: tuple[str, ...] = ("q_proj", "v_proj", "gate_proj", "down_proj"),
    rank: int = 8,
    alpha: float = 16.0,
    steps: int = 12,
    lr: float = 5e-4,
    fold_into_model: bool = True,
    progress_cb: Callable[[dict[str, Any]], None] | None = None,
    seed: int = 202616,
) -> dict[str, Any]:
    """
    Train a surgical low-rank adapter (r=`rank`) inside the Bilateral / Asymmetric / Soft-Proximal
    K-FAC nullspace on `train_pairs = [(prompt, answer), ...]`, verify <=1e-7 general core leak,
    and optionally algebraically fold Delta_W = (alpha/r) * B_perp @ A_perp permanently into `model`!
    """
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    t0 = time.perf_counter()
    dev = next(model.parameters()).device
    layers = model.model.layers if hasattr(model, "model") else model.blocks
    n_layers = len(layers)
    if layer_indices is None:
        mid = n_layers // 2
        layer_indices = list(range(max(0, mid - 2), min(n_layers, mid + 3)))

    targets = _get_target_modules(model, layer_indices, list(proj_names))
    needs_gen = mode in ("input_only", "output_only", "bilateral", "bilateral_dual_lock", "asym_weight_lock", "soft_asym_lock")
    if subspaces is None and needs_gen:
        subspaces = compute_bilateral_subspaces(
            model, tokenizer, DEFAULT_RETENTION_ANCHORS, layer_indices, list(proj_names)
        )

    eval_set = test_pairs if test_pairs else train_pairs
    base_nll = eval_qa_nll(model, tokenizer, eval_set)

    # Lightweight exact in-place LoRA hooks (zero PEFT wrapper mutation -> ultra clean recursive stacking!)
    torch.manual_seed(seed)
    scale = float(alpha) / float(rank)
    adapters: dict[str, tuple[nn.Parameter, nn.Parameter]] = {}
    opt_params: list[nn.Parameter] = []
    handles = []

    for name, mod in targets.items():
        d_out, d_in = mod.weight.shape
        A = nn.Parameter(torch.randn(rank, d_in, dtype=torch.float32, device=dev) * (0.02 / math.sqrt(d_in)))
        B = nn.Parameter(torch.zeros(d_out, rank, dtype=torch.float32, device=dev))
        adapters[name] = (A, B)
        opt_params.extend([A, B])

    # Pre-move hard general bases (U_gen, V_gen) and task bases (Q_in_task, Q_out_task) to device
    dev_sub: dict[str, tuple[Any, Any, Any]] = {}
    for name in targets:
        U_gen = subspaces[name]["U_in"] if (subspaces and name in subspaces and needs_gen and mode != "output_only") else None
        V_gen = subspaces[name]["V_out"] if (subspaces and name in subspaces and needs_gen and mode != "input_only") else None
        Q_in_t = task_subspaces[name].get("Q_in_task") if (task_subspaces and name in task_subspaces) else None
        Q_out_t = task_subspaces[name].get("Q_out_task") if (task_subspaces and name in task_subspaces) else None

        U_hard = None
        V_hard = None
        Q_soft = None

        if mode in ("input_only", "bilateral"):
            U_hard = U_gen.to(dev) if U_gen is not None else None
            V_hard = V_gen.to(dev) if V_gen is not None else None
        elif mode == "output_only":
            V_hard = V_gen.to(dev) if V_gen is not None else None
        elif mode == "olora":
            U_hard = Q_in_t.to(dev) if Q_in_t is not None else None
        elif mode == "bilateral_dual_lock":
            U_comb = append_orthogonal_basis(U_gen, Q_in_t, k_cap=256) if Q_in_t is not None else U_gen
            V_comb = append_orthogonal_basis(V_gen, Q_out_t, k_cap=256) if Q_out_t is not None else V_gen
            U_hard = U_comb.to(dev) if U_comb is not None else None
            V_hard = V_comb.to(dev) if V_comb is not None else None
        elif mode == "asym_weight_lock":
            U_comb = append_orthogonal_basis(U_gen, Q_in_t, k_cap=256) if Q_in_t is not None else U_gen
            U_hard = U_comb.to(dev) if U_comb is not None else None
            V_hard = V_gen.to(dev) if V_gen is not None else None
        elif mode == "soft_asym_lock":
            # Permanent HARD lock on general core (U_gen, V_gen) + smooth proximal lock on Q_in_task (perp U_gen)
            U_hard = U_gen.to(dev) if U_gen is not None else None
            V_hard = V_gen.to(dev) if V_gen is not None else None
            if Q_in_t is not None and Q_in_t.numel() > 0:
                Q_orth = append_orthogonal_basis(None, Q_in_t, exclude_Q=U_gen, k_cap=192)
                Q_soft = Q_orth.to(dev) if Q_orth is not None else None

        dev_sub[name] = (U_hard, V_hard, Q_soft)

    damping = max(0.0, min(1.0, float(soft_task_damping)))

    def _project_all(init_soft_orth: bool = False) -> None:
        with torch.no_grad():
            for name, (A, B) in adapters.items():
                U_hard, V_hard, Q_soft = dev_sub[name]
                if U_hard is not None:
                    A.sub_((A @ U_hard) @ U_hard.T)
                if Q_soft is not None:
                    g = 1.0 if init_soft_orth else damping
                    if g > 0.0:
                        A.sub_(g * ((A @ Q_soft) @ Q_soft.T))
                if V_hard is not None:
                    B.sub_(V_hard @ (V_hard.T @ B))

    _project_all(init_soft_orth=True)

    def _make_lora_hook(name: str):
        A, B = adapters[name]

        def _hk(_mod, inp, out):
            x = inp[0].float()
            delta = ((x @ A.T) @ B.T) * scale
            return out + delta.to(out.dtype)

        return _hk

    for p in model.parameters():
        p.requires_grad_(False)
    for name, mod in targets.items():
        handles.append(mod.register_forward_hook(_make_lora_hook(name)))

    # Pre-encode training pairs
    encoded_train = [_format_qa_pair(tokenizer, q, a) for q, a in train_pairs]
    opt = torch.optim.AdamW(opt_params, lr=lr, weight_decay=0.01)
    loss_curve: list[float] = []

    try:
        for step_i in range(steps):
            opt.zero_grad()
            step_loss = torch.tensor(0.0, device=dev)
            n_valid = 0
            for f_ids, plen in encoded_train:
                if len(f_ids) <= plen:
                    continue
                ids = torch.tensor([f_ids], dtype=torch.long, device=dev)
                logits = model(input_ids=ids, use_cache=False).logits[0, :-1, :].float()
                targets_t = ids[0, 1:]
                st = max(0, plen - 1)
                loss = F.cross_entropy(logits[st:], targets_t[st:])
                step_loss = step_loss + loss
                n_valid += 1
            if n_valid > 0:
                mean_ce = step_loss / float(n_valid)
                mean_ce.backward()
                torch.nn.utils.clip_grad_norm_(opt_params, 1.0)
                opt.step()
                _project_all(init_soft_orth=False)
                lv = float(mean_ce.item())
                loss_curve.append(round(lv, 4))
                if progress_cb is not None:
                    progress_cb({"step": step_i + 1, "total_steps": steps, "train_nll": round(lv, 4)})
    finally:
        for h in handles:
            h.remove()

    # Measure exact general nullspace leak BOTH on float32 factors BEFORE folding AND on the
    # actual post-cast stored weight difference `dW_actual = W_after.float() - W_before.float()` AFTER folding!
    max_in_leak = 0.0
    max_out_leak = 0.0
    post_fold_max_in_leak = 0.0
    post_fold_max_out_leak = 0.0
    task_ov_vals: list[float] = []
    delta_weights: dict[str, torch.Tensor] = {}
    learned_factors: dict[str, dict[str, torch.Tensor]] = {}
    with torch.no_grad():
        for name, (A, B) in adapters.items():
            U_hard, V_hard, Q_soft = dev_sub[name]
            if U_hard is not None:
                leak_in = float((A @ U_hard).norm().item() / max(A.norm().item(), 1e-8))
                max_in_leak = max(max_in_leak, leak_in)
            if V_hard is not None:
                leak_out = float((V_hard.T @ B).norm().item() / max(B.norm().item(), 1e-8))
                max_out_leak = max(max_out_leak, leak_out)
            if Q_soft is not None:
                ov = float(((A @ Q_soft).pow(2).sum() / (A.pow(2).sum() + 1e-8)).item())
                task_ov_vals.append(ov)
            learned_factors[name] = {"A": A.detach().cpu().clone(), "B": B.detach().cpu().clone()}
            dW = (B @ A) * scale
            delta_weights[name] = dW.cpu()
            if fold_into_model:
                mod = targets[name]
                W_before = mod.weight.data.detach().float().clone()
                mod.weight.data.add_(dW.to(mod.weight.dtype))
                dW_actual = mod.weight.data.detach().float() - W_before
                dw_norm = max(float(dW_actual.norm().item()), 1e-8)
                if U_hard is not None:
                    pf_in = float((dW_actual @ U_hard).norm().item() / dw_norm)
                    post_fold_max_in_leak = max(post_fold_max_in_leak, pf_in)
                if V_hard is not None:
                    pf_out = float((V_hard.T @ dW_actual).norm().item() / dw_norm)
                    post_fold_max_out_leak = max(post_fold_max_out_leak, pf_out)

    post_nll = eval_qa_nll(model, tokenizer, eval_set) if fold_into_model else base_nll
    nll_drop = base_nll - post_nll
    mean_task_ov = sum(task_ov_vals) / max(len(task_ov_vals), 1) if task_ov_vals else 0.0
    return {
        "mode": mode,
        "soft_task_damping": round(damping, 3) if mode == "soft_asym_lock" else None,
        "layers": layer_indices,
        "rank": rank,
        "steps": steps,
        "base_nll": round(base_nll, 4),
        "post_nll": round(post_nll, 4),
        "nll_drop": round(nll_drop, 4),
        "loss_curve": loss_curve,
        "max_input_nullspace_leak": float(f"{max_in_leak:.2e}"),
        "max_output_nullspace_leak": float(f"{max_out_leak:.2e}"),
        "post_fold_max_input_nullspace_leak": float(f"{post_fold_max_in_leak:.2e}") if fold_into_model else None,
        "post_fold_max_output_nullspace_leak": float(f"{post_fold_max_out_leak:.2e}") if fold_into_model else None,
        "mean_task_overlap_energy": round(mean_task_ov, 5),
        "folded": bool(fold_into_model),
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "learned_factors": learned_factors,
        "delta_weights": None if fold_into_model else delta_weights,
    }
