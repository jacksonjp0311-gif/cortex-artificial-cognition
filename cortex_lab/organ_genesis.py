"""
Autonomous Organ Genesis Engine (`cortex_lab.organ_genesis`)
=============================================================
SymbioteAI v3.0 (Paper XII / CORTEX v69.0.0) Proof 11 reference implementation:
  1. Unseen algorithmic domains completely absent from Organs 1..17:
       - Domain A (Organ 19): Exact Directed Weighted Graph Shortest Path & Topological
         Dependency Scheduling (`ExactDirectedGraphCoprocessor`).
       - Domain B (Organ 20): Exact 3D Discrete Rigid-Body Kinematics over the 24-element
         octahedral rotation group O_h^+ x Z^3 (`ExactSE3KinematicsCoprocessor`).
  2. Closed-Loop Autonomous Organ Genesis Crucible (`AutonomousOrganGenesisCrucible`):
       - Triggered directly by Organ 18's EpisodicBlindSpotBuffer when a domain crosses RED
         threshold.
       - Compiles & executes a Neural-CPU-synthesized Python coprocessor inside Organ 16's
         AST-audited sandbox against automatically generated unit tests (0 external binaries!).
       - Enforces Law 18 (`0.000000b` chat KL) and Law 19 (strict gain >= +15.0 pp over
         frozen host on unseen OOD eval) before sealing a SHA-256 hot-mount manifest!

Strictly zero leakage between synthetic genesis curricula and held-out evaluation benchmarks.
"""
from __future__ import annotations

import hashlib
import heapq
import json
import random
from typing import Any

from cortex_lab.ncpu_coprocessor import SandboxedPythonExecCoprocessor


# =============================================================================
# 1. REFERENCE EXACT VERIFIERS FOR UNSEEN DOMAINS (ORGAN 19 & ORGAN 20)
# =============================================================================
class ExactDirectedGraphCoprocessor:
    """Organ 19: Deterministic Dijkstra shortest-path + cycle/dependency schedule solver."""

    @staticmethod
    def shortest_path_cost(
        edges: list[tuple[str, str, int]],
        start: str,
        goal: str,
    ) -> int | None:
        adj: dict[str, list[tuple[str, int]]] = {}
        for u, v, w in edges:
            adj.setdefault(u, []).append((v, int(w)))
        pq: list[tuple[int, str]] = [(0, start)]
        best: dict[str, int] = {start: 0}
        while pq:
            d, u = heapq.heappop(pq)
            if u == goal:
                return d
            if d > best.get(u, 10**18):
                continue
            for v, w in adj.get(u, []):
                nd = d + w
                if nd < best.get(v, 10**18):
                    best[v] = nd
                    heapq.heappush(pq, (nd, v))
        return None


class ExactSE3KinematicsCoprocessor:
    """
    Organ 20: Exact 3D discrete rigid-body kinematics over SO(3, Z) x Z^3 (octahedral group).
    State is position p = (x, y, z) and orthonormal local frame:
      forward f = (1, 0, 0), up u = (0, 0, 1), right r = f x u = (0, -1, 0) initially?
    Using standard right-handed basis:
      f = (0, 1, 0) [North/+Y], r = (1, 0, 0) [East/+X], u = (0, 0, 1) [Up/+Z]
      Notice r x f = u, f x u = r!
    Exact discrete 90-degree maneuvers:
      - move_forward k : p <- p + k * f
      - yaw_left       : f <- -r, r <- f  (90 deg CCW around u)
      - yaw_right      : f <- r,  r <- -f (90 deg CW around u)
      - pitch_up       : f <- u,  u <- -f (90 deg nose-up around r)
      - pitch_down     : f <- -u, u <- f  (90 deg nose-down around r)
      - roll_right     : r <- -u, u <- r  (90 deg CW around f)
      - roll_left      : r <- u,  u <- -r (90 deg CCW around f)
    """

    @staticmethod
    def execute_maneuvers(ops: list[tuple[str, int]]) -> tuple[int, int, int]:
        px, py, pz = 0, 0, 0
        f = (0, 1, 0)
        r = (1, 0, 0)
        u = (0, 0, 1)
        for op, k in ops:
            if op == "move_forward":
                px += k * f[0]
                py += k * f[1]
                pz += k * f[2]
            elif op == "yaw_left":
                f, r = (-r[0], -r[1], -r[2]), f
            elif op == "yaw_right":
                f, r = r, (-f[0], -f[1], -f[2])
            elif op == "pitch_up":
                f, u = u, (-f[0], -f[1], -f[2])
            elif op == "pitch_down":
                f, u = (-u[0], -u[1], -u[2]), f
            elif op == "roll_right":
                r, u = (-u[0], -u[1], -u[2]), r
            elif op == "roll_left":
                r, u = u, (-r[0], -r[1], -r[2])
        return (px, py, pz)


# =============================================================================
# 2. DISJOINT BENCHMARK GENERATORS (SYNTHETIC CURRICULUM vs UNSEEN OOD EVAL)
# =============================================================================
_GRAPH_NODES_TRAIN = ["N0", "N1", "N2", "N3", "N4", "N5", "N6", "N7"]
_GRAPH_NODES_EVAL = ["HubA", "HubB", "HubC", "HubD", "HubE", "HubF", "HubG", "HubH"]


def build_graph_shortest_path_dataset(
    seed: int,
    n: int = 60,
    *,
    eval_split: bool = False,
) -> list[dict[str, Any]]:
    """Generate disjoint weighted directed graphs (train uses N0..N7, eval uses HubA..HubH)."""
    rng = random.Random(seed)
    pool = _GRAPH_NODES_EVAL if eval_split else _GRAPH_NODES_TRAIN
    out: list[dict[str, Any]] = []
    for i in range(n):
        k_nodes = rng.randint(6, 8) if eval_split else rng.randint(5, 7)
        nodes = pool[:k_nodes]
        start, goal = nodes[0], nodes[-1]
        edges: list[tuple[str, str, int]] = []
        seen: set[tuple[str, str]] = set()
        # Guarantee at least one valid path through intermediate hops
        path_nodes = [start] + rng.sample(nodes[1:-1], rng.randint(2, k_nodes - 2)) + [goal]
        for a, b in zip(path_nodes[:-1], path_nodes[1:]):
            w = rng.randint(2, 18)
            edges.append((a, b, w))
            seen.add((a, b))
        # Add 7-12 decoy / shortcut directed edges with varying weights
        for _ in range(rng.randint(8, 13)):
            u, v = rng.sample(nodes, 2)
            if (u, v) not in seen and u != goal:
                edges.append((u, v, rng.randint(1, 22)))
                seen.add((u, v))
        rng.shuffle(edges)
        cost = ExactDirectedGraphCoprocessor.shortest_path_cost(edges, start, goal)
        assert cost is not None
        edge_str = ", ".join(f"{u}->{v} (cost {w})" for u, v, w in edges)
        prompt = (
            f"Directed weighted network graph routing problem:\n"
            f"Directed edges: {edge_str}.\n"
            f"Compute the exact minimum total path cost from {start} to {goal}. Output ONLY the exact integer."
        )
        out.append({
            "id": f"graph_{'eval' if eval_split else 'train'}_{i:03d}",
            "domain": "directed_graph_shortest_path",
            "prompt": prompt,
            "edges": [[u, v, w] for u, v, w in edges],
            "start": start,
            "goal": goal,
            "target": str(cost),
        })
    return out


def build_se3_kinematics_dataset(
    seed: int,
    n: int = 60,
    *,
    eval_split: bool = False,
) -> list[dict[str, Any]]:
    """Generate 3D rigid-body drone navigation sequences (OOD eval uses longer 7-10 step chains!)."""
    rng = random.Random(seed)
    rot_ops = ["yaw_left", "yaw_right", "pitch_up", "pitch_down", "roll_left", "roll_right"]
    phrase = {
        "yaw_left": "Yaw 90 degrees left.",
        "yaw_right": "Yaw 90 degrees right.",
        "pitch_up": "Pitch nose 90 degrees up.",
        "pitch_down": "Pitch nose 90 degrees down.",
        "roll_left": "Roll 90 degrees counter-clockwise.",
        "roll_right": "Roll 90 degrees clockwise.",
    }
    out: list[dict[str, Any]] = []
    for i in range(n):
        n_steps = rng.randint(7, 10) if eval_split else rng.randint(4, 6)
        ops: list[tuple[str, int]] = []
        sents: list[str] = []
        for s_idx in range(n_steps):
            if s_idx % 2 == 0:
                k = rng.randint(1, 8)
                ops.append(("move_forward", k))
                sents.append(f"Fly forward {k} meters.")
            else:
                op = rng.choice(rot_ops)
                ops.append((op, 0))
                sents.append(phrase[op])
        px, py, pz = ExactSE3KinematicsCoprocessor.execute_maneuvers(ops)
        manh = abs(px) + abs(py) + abs(pz)
        prompt = (
            "3D Drone SE(3) Rigid-Body Kinematics:\n"
            "Start at origin (0, 0, 0) facing North (+Y), Right is East (+X), Up is (+Z).\n"
            "Execute in exact order: " + " ".join(sents) + "\n"
            "What is the exact final 3D Manhattan distance |x| + |y| + |z| from the origin? Output ONLY the exact integer."
        )
        out.append({
            "id": f"se3_{'eval' if eval_split else 'train'}_{i:03d}",
            "domain": "se3_3d_kinematics",
            "prompt": prompt,
            "ops": [[op, k] for op, k in ops],
            "final_xyz": [px, py, pz],
            "target": str(manh),
        })
    return out


# =============================================================================
# 3. CLOSED-LOOP AUTONOMOUS ORGAN GENESIS CRUCIBLE (LAW 18 + LAW 19)
# =============================================================================
class AutonomousOrganGenesisCrucible:
    """
    Verifies a Neural-CPU-synthesized Python coprocessor inside Organ 16's AST-audited sandbox,
    checks Law 18 (`0.000000b` chat KL) and Law 19 (strict gain over frozen host), and emits a
    cryptographically sealed hot-mount receipt.
    """

    def __init__(self, min_gain_pp: float = 15.0, max_chat_kl_bits: float = 1e-6):
        self.min_gain_pp = float(min_gain_pp)
        self.max_chat_kl_bits = float(max_chat_kl_bits)
        self.org16 = SandboxedPythonExecCoprocessor(timeout_sec=2.0)

    def verify_synthesized_organ_code(
        self,
        organ_code: str,
        entry_point: str,
        unit_test_code: str,
    ) -> dict[str, Any]:
        """Run AST-audited Organ 16 unit tests on a candidate AI-synthesized organ."""
        res = self.org16.verify_unit_tests(organ_code, unit_test_code, entry_point)
        return {
            "passed": bool(res.get("passed")),
            "feedback": str(res.get("feedback", "")),
            "code_sha256": hashlib.sha256(organ_code.encode("utf-8")).hexdigest()[:16],
        }

    def decide_hot_mount(
        self,
        *,
        organ_name: str,
        domain_tag: str,
        code_sha256: str,
        unit_tests_passed: bool,
        host_base_acc: float,
        organ_ood_acc: float,
        chat_kl_bits: float,
    ) -> dict[str, Any]:
        gain_pp = round(100.0 * (organ_ood_acc - host_base_acc), 2)
        if not unit_tests_passed:
            mounted = False
            reason = "REJECT_UNIT_TEST_FAIL"
        elif chat_kl_bits > self.max_chat_kl_bits:
            mounted = False
            reason = f"REJECT_LAW18_KL_DRIFT ({chat_kl_bits:.6f}b > {self.max_chat_kl_bits:.6f}b)"
        elif gain_pp < self.min_gain_pp:
            mounted = False
            reason = f"REJECT_LAW19_INSUFFICIENT_GAIN ({gain_pp:+.2f}pp < +{self.min_gain_pp:.1f}pp)"
        else:
            mounted = True
            reason = (
                f"HOT_MOUNTED (Host={100*host_base_acc:.1f}% -> Organ={100*organ_ood_acc:.1f}%, "
                f"+{gain_pp:.2f}pp, KL={chat_kl_bits:.6f}b)"
            )
        doc = {
            "organ_name": organ_name,
            "domain_tag": domain_tag,
            "code_sha256": code_sha256,
            "unit_tests_passed": bool(unit_tests_passed),
            "host_base_acc": round(float(host_base_acc), 4),
            "organ_ood_acc": round(float(organ_ood_acc), 4),
            "gain_pp": gain_pp,
            "chat_kl_bits": round(float(chat_kl_bits), 6),
            "mounted": mounted,
            "reason": reason,
        }
        doc["mount_receipt_sha256"] = hashlib.sha256(
            json.dumps(doc, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return doc
