"""
CORTEX NCPU-1.0: The Neural CPU + Algebraic Coprocessor Reference Architecture
==============================================================================
Formal, reproducible reference implementation for CORTEX Paper IX (v66.0.0).

Five hardware-analog subsystems unifying Papers I through IX:
  1. Frozen Neural CPU Host (`NeuralCPUSpec`)       : 0 base weight edits, 0.000000b chat KL
  2. Algebraic Coprocessor Bus (Organs 1 to 16)     : Frozen host-agnostic exact algebraic/VM cores
  3. Law 18 Memory Protection Unit (`Law18OODHypersphereMPU`):
       Two-stage discriminative softmax + synthetic-only centroid cosine hypersphere gate.
       Forces QUIET_HOST passthrough whenever a prompt falls outside known slot manifolds.
  4. Law 19 Deficit-Gated BIOS (`Law19DeficitGatedBIOS`):
       Host-adaptive mount controller that audits every candidate coprocessor against the
       frozen host and automatically unmounts any slot that does not strictly beat the host.
  5. Organ 16 (`SandboxedPythonExecCoprocessor`) & `SemanticTrajectoryLens`:
       - Organ 16 breaks out of closed algebraic families into open-ended arbitrary Python
         execution and closed-loop inverse synthesis (CRUXEval-O and CRUXEval-I).
       - `SemanticTrajectoryLens` performs layer-by-layer Glass-Box MRI and tests mid-layer
         suppressed-truth recovery on non-algebraic semantic tasks.
"""
from __future__ import annotations

import ast
import json
import os
import subprocess
import sys
import tempfile
import textwrap
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - stdlib-only CI fallback
    torch = None
    nn = None
    F = None


# =============================================================================
# 1. NCPU-1.0 FORMAL ARCHITECTURE SPECIFICATION & INVARIANT CONTRACT
# =============================================================================

@dataclass(frozen=True)
class NeuralCPUSpec:
    """Formal specification for a Neural CPU + Algebraic Coprocessor system."""

    spec_version: str = "NCPU-1.0"
    host_name: str = ""
    host_params_millions: float = 0.0
    host_hidden_dim: int = 0
    num_coprocessor_slots: int = 16
    law18_ood_mpu_enabled: bool = True
    law19_deficit_bios_enabled: bool = True
    base_weight_mutation_l2: float = 0.0
    max_quiet_chat_kl_bits: float = 0.0

    def verify_invariants(self) -> dict[str, bool]:
        return {
            "zero_base_weight_mutation": self.base_weight_mutation_l2 == 0.0,
            "zero_collateral_chat_kl": self.max_quiet_chat_kl_bits <= 1e-6,
            "law18_ood_mpu_enabled": bool(self.law18_ood_mpu_enabled),
            "law19_deficit_bios_enabled": bool(self.law19_deficit_bios_enabled),
        }


# =============================================================================
# 2. LAW 18 MEMORY PROTECTION UNIT (TWO-STAGE OOD HYPERSPHERE GATE)
# =============================================================================

if nn is not None:

    class Law18OODHypersphereMPU(nn.Module):
        """
        Law 18 Memory Protection Unit (MPU) for blind zero-mode coprocessor routing.

        Stage 1 (Discriminative Proposal):
            P(s | h_last) = softmax(W_2 * GELU(W_1 * LayerNorm(h_last)))
            Candidate slot s* = argmax_s P(s | h_last), confidence p* = P(s* | h_last).

        Stage 2 (Generative Hypersphere Verification, strictly synthetic centroids):
            During synthetic training alone (0 external benchmark examples), each active
            coprocessor slot s in {1..K-1} fits an L2-normalized centroid mu_s and an
            empirical lower-quantile cosine radius tau_s (minus optional slack margin).
            At inference, slot s* is allowed to fire if and only if:
                (s* != 0) AND (p* >= min_prob) AND (cos(h_last, mu_s*) >= tau_s*)
                AND (mounted_mask[s*] == True from Law 19 BIOS).
            Otherwise the MPU forces slot 0 (QUIET_HOST) with exact 0.000000 bits KL.
        """

        def __init__(
            self,
            d_in: int,
            n_slots: int = 10,
            hidden: int = 256,
            min_prob: float = 0.85,
        ):
            super().__init__()
            self.d_in = int(d_in)
            self.n_slots = int(n_slots)
            self.min_prob = float(min_prob)
            self.net = nn.Sequential(
                nn.LayerNorm(d_in),
                nn.Linear(d_in, hidden),
                nn.GELU(),
                nn.Linear(hidden, n_slots),
            )
            self.register_buffer("centroids", torch.zeros(n_slots, d_in))
            self.register_buffer("radii_tau", torch.full((n_slots,), -1.0))
            self.register_buffer("mounted_mask", torch.ones(n_slots, dtype=torch.bool))
            self.register_buffer("ood_calibrated", torch.tensor(False))

        def forward(self, h_last: torch.Tensor) -> torch.Tensor:
            return self.net(h_last)

        @torch.no_grad()
        def calibrate_hyperspheres(
            self,
            h_train: torch.Tensor,
            y_train: torch.Tensor,
            quantile: float = 0.05,
            slack: float = 0.03,
        ) -> dict[int, float]:
            """Fit per-slot unit centroids mu_s and cosine thresholds tau_s from synthetic train vectors only."""
            h_norm = F.normalize(h_train.float(), dim=-1)
            taus: dict[int, float] = {}
            for s in range(1, self.n_slots):
                mask = y_train == s
                if int(mask.sum().item()) < 3:
                    continue
                hs = h_norm[mask]
                mu = F.normalize(hs.mean(dim=0, keepdim=True), dim=-1).squeeze(0)
                sims = (hs @ mu).clamp(-1.0, 1.0)
                q_val = float(torch.quantile(sims, quantile).item()) - float(slack)
                tau = max(0.0, min(0.995, q_val))
                self.centroids[s].copy_(mu)
                self.radii_tau[s] = tau
                taus[s] = round(tau, 5)
            self.ood_calibrated.fill_(True)
            return taus

        @torch.no_grad()
        def apply_law19_mount_mask(self, mounted_slots: dict[int, bool]) -> None:
            """Apply Law 19 Deficit-Gated BIOS decisions directly onto hardware slot mask."""
            self.mounted_mask.fill_(True)
            for s, allowed in mounted_slots.items():
                if 1 <= int(s) < self.n_slots:
                    self.mounted_mask[int(s)] = bool(allowed)

        @torch.no_grad()
        def route_batch(
            self,
            h_last: torch.Tensor,
            use_law18: bool = True,
            use_law19: bool = True,
        ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
            """
            Route a batch [B, d_in] through Stage 1 (softmax) + Stage 2 (Law 18 OOD MPU) + Law 19 BIOS.
            Returns (final_slots [B], max_probs [B], cos_sims [B], blocked_by_ood [B]).
            """
            logits = self.net(h_last.float())
            probs = F.softmax(logits, dim=-1)
            p_max, pred = probs.max(dim=-1)

            h_norm = F.normalize(h_last.float(), dim=-1)
            c_sel = self.centroids[pred]
            cos_sim = (h_norm * c_sel).sum(dim=-1)
            tau_sel = self.radii_tau[pred]

            low_conf = p_max < self.min_prob
            ood_fail = torch.zeros_like(low_conf)
            if use_law18 and bool(self.ood_calibrated.item()):
                ood_fail = (pred > 0) & (cos_sim < tau_sel)

            bios_bypass = torch.zeros_like(low_conf)
            if use_law19:
                bios_bypass = (pred > 0) & (~self.mounted_mask[pred])

            final_slots = pred.clone()
            final_slots[low_conf | ood_fail | bios_bypass] = 0
            return final_slots, p_max, cos_sim, ood_fail


# =============================================================================
# 3. LAW 19 DEFICIT-GATED BIOS (AUTONOMOUS HOST-ADAPTIVE MOUNT CONTROLLER)
# =============================================================================

@dataclass
class Law19SlotAudit:
    slot_id: int
    slot_name: str
    n_probe: int
    host_acc: float
    coprocessor_acc: float
    delta_pp: float
    mounted: bool
    reason: str


class Law19DeficitGatedBIOS:
    """
    Law 19 Deficit-Gated Organ Mounting Controller.

    Before a coprocessor is enabled on a specific Neural CPU host, the BIOS measures
    host_acc vs coprocessor_acc on a strictly held-out probe (never test data).
    An organ is mounted if and only if:
        (coprocessor_acc - host_acc) >= min_gain
    """

    def __init__(self, min_gain: float = 0.02):
        self.min_gain = float(min_gain)
        self.audits: dict[int, Law19SlotAudit] = {}

    def evaluate_slot(
        self,
        slot_id: int,
        slot_name: str,
        host_hits: list[bool],
        coprocessor_hits: list[bool],
    ) -> Law19SlotAudit:
        assert len(host_hits) == len(coprocessor_hits) and len(host_hits) > 0
        n = len(host_hits)
        h_acc = sum(1 for x in host_hits if x) / n
        c_acc = sum(1 for x in coprocessor_hits if x) / n
        delta = c_acc - h_acc
        mounted = delta >= self.min_gain
        reason = (
            f"MOUNTED (+{delta*100:.1f} pp >= +{self.min_gain*100:.1f} pp)"
            if mounted
            else f"BYPASSED_LAW19 ({delta*100:+.1f} pp < +{self.min_gain*100:.1f} pp; host is stronger or equal)"
        )
        audit = Law19SlotAudit(
            slot_id=int(slot_id),
            slot_name=str(slot_name),
            n_probe=n,
            host_acc=round(h_acc, 4),
            coprocessor_acc=round(c_acc, 4),
            delta_pp=round(delta * 100.0, 2),
            mounted=mounted,
            reason=reason,
        )
        self.audits[int(slot_id)] = audit
        return audit

    def mount_mask(self) -> dict[int, bool]:
        return {sid: a.mounted for sid, a in self.audits.items()}

    def to_dict(self) -> dict[str, Any]:
        return {
            "min_gain_threshold": self.min_gain,
            "mounted_count": sum(1 for a in self.audits.values() if a.mounted),
            "bypassed_count": sum(1 for a in self.audits.values() if not a.mounted),
            "slots": {
                str(sid): {
                    "slot_name": a.slot_name,
                    "n_probe": a.n_probe,
                    "host_acc": a.host_acc,
                    "coprocessor_acc": a.coprocessor_acc,
                    "delta_pp": a.delta_pp,
                    "mounted": a.mounted,
                    "reason": a.reason,
                }
                for sid, a in sorted(self.audits.items())
            },
        }


# =============================================================================
# 4. ORGAN 16: SANDBOXED PYTHON EXECUTION COPROCESSOR (OPEN-ENDED REAL CODE)
# =============================================================================

# Strict pure-math/data stdlib whitelist (replaces bypassable blacklist!)
_ALLOWED_IMPORTS = frozenset({
    "math", "cmath", "fractions", "decimal", "statistics", "heapq", "collections",
    "itertools", "functools", "bisect", "hashlib", "base64", "binascii", "zlib",
    "json", "re", "datetime", "calendar", "random", "string", "typing",
    "dataclasses", "enum", "copy", "array",
})
_FORBIDDEN_NAMES = frozenset({
    "eval", "exec", "compile", "__import__", "open", "input", "breakpoint",
    "globals", "locals", "vars", "getattr", "setattr", "delattr", "dir",
    "type", "object", "super", "memoryview", "classmethod", "staticmethod",
    "property", "help", "license", "credits", "copyright", "exit", "quit",
    "__builtins__", "__loader__", "__spec__", "__file__", "__cached__", "__package__",
    "sys", "os", "builtins", "bltns", "importlib", "subprocess", "ctypes",
    "inspect", "operator", "Formatter", "vformat", "get_field", "get_value",
})
_FORBIDDEN_ATTRS = frozenset({
    "gi_frame", "gi_code", "gi_yieldfrom", "cr_frame", "cr_code", "cr_await",
    "ag_frame", "ag_code", "f_builtins", "f_globals", "f_locals", "f_back", "f_code",
    "tb_frame", "tb_next", "func_globals", "func_code", "im_func", "im_self",
    "format", "format_map", "vformat", "get_field", "get_value", "Formatter",
    "sys", "os", "io", "builtins", "bltns", "importlib", "subprocess", "socket",
    "ctypes", "inspect", "operator", "types", "codecs", "warnings", "modules",
    "environ", "getattr", "setattr", "delattr", "globals", "locals", "vars",
    "eval", "exec", "open", "system", "popen", "load_module",
    "find_spec", "exec_module",
})


def _minimal_sandbox_env() -> dict[str, str]:
    """Minimal isolated child environment with zero user profile, username, PATH, or secrets."""
    env: dict[str, str] = {"PYTHONIOENCODING": "utf-8"}
    if os.name == "nt" and os.environ.get("SYSTEMROOT"):
        env["SYSTEMROOT"] = os.environ["SYSTEMROOT"]
    return env


_HARDENED_RUNNER = r'''
def _run_sandbox():
    import builtins, importlib, json, sys, types

    ALLOWED_MODS = frozenset({
        "math", "cmath", "fractions", "decimal", "statistics", "heapq", "collections",
        "itertools", "functools", "bisect", "hashlib", "base64", "binascii", "zlib",
        "json", "re", "datetime", "calendar", "random", "string", "typing",
        "dataclasses", "enum", "copy", "array",
    })
    BLOCKED_MOD_ATTRS = frozenset({
        "sys", "os", "io", "builtins", "bltns", "inspect", "operator", "types",
        "codecs", "warnings", "Formatter", "importlib", "subprocess", "socket",
        "ctypes", "abc", "copyreg", "keyword", "linecache", "weakref", "gc",
        "traceback", "functools", "itertools",
    })

    def _make_safe_proxy(mod_obj, mod_name):
        attrs = {}
        for k in dir(mod_obj):
            if k.startswith("_") or k in BLOCKED_MOD_ATTRS:
                continue
            try:
                v = getattr(mod_obj, k)
            except Exception:
                continue
            if isinstance(v, types.ModuleType):
                continue
            attrs[k] = v
        return types.SimpleNamespace(**attrs)

    PRELOADED = {}
    for _m in ALLOWED_MODS:
        try:
            _raw = importlib.import_module(_m)
            PRELOADED[_m] = _make_safe_proxy(_raw, _m)
        except Exception:
            pass

    _INTERNAL_STDLIB = {}
    try:
        _real_time = importlib.import_module("time")
        _INTERNAL_STDLIB["time"] = types.SimpleNamespace(
            strftime=_real_time.strftime,
            strptime=_real_time.strptime,
            struct_time=_real_time.struct_time,
        )
        _INTERNAL_STDLIB["_strptime"] = importlib.import_module("_strptime")
    except Exception:
        pass
    try:
        PRELOADED["datetime"].date(2000, 1, 1).strftime("%A")
    except Exception:
        pass

    payload = json.loads(sys.stdin.read())
    mode = payload["mode"]
    code = payload["code"]

    if hasattr(sys, "set_int_max_str_digits"):
        sys.set_int_max_str_digits(4300)
    sys.setrecursionlimit(250)

    _safe_builtin_names = (
        "abs", "all", "any", "ascii", "bin", "bool", "bytearray", "bytes",
        "callable", "chr", "complex", "dict", "divmod", "enumerate", "filter",
        "float", "frozenset", "hash", "hex", "int", "isinstance", "issubclass",
        "iter", "len", "list", "map", "max", "min", "next", "oct", "ord", "pow",
        "print", "range", "repr", "reversed", "round", "set", "slice", "sorted",
        "str", "sum", "tuple", "zip",
        "Exception", "BaseException", "ValueError", "TypeError", "KeyError",
        "IndexError", "ZeroDivisionError", "AssertionError", "StopIteration",
        "RuntimeError", "ArithmeticError", "OverflowError", "NotImplementedError",
    )
    SAFE_BUILTINS = {k: getattr(builtins, k) for k in _safe_builtin_names if hasattr(builtins, k)}

    def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0:
            raise ImportError("Relative imports are blocked in Organ 16 sandbox")
        if name in _INTERNAL_STDLIB:
            return _INTERNAL_STDLIB[name]
        root = str(name).split(".")[0]
        if root not in PRELOADED:
            raise ImportError(f"Module '{name}' is not in Organ 16 whitelist")
        mod = PRELOADED[root]
        if name != root:
            parts = str(name).split(".")[1:]
            cur = mod
            for part in parts:
                if part.startswith("_") or part in BLOCKED_MOD_ATTRS or not hasattr(cur, part):
                    raise ImportError(f"Submodule '{name}' blocked")
                nxt = getattr(cur, part)
                if isinstance(nxt, types.ModuleType):
                    raise ImportError(f"Submodule '{name}' blocked")
                cur = nxt
            return cur if fromlist else mod
        return mod

    SAFE_BUILTINS["__import__"] = _safe_import
    SAFE_BUILTINS["__build_class__"] = builtins.__build_class__

    compiled_code = compile(code, "<organ16>", "exec")
    compiled_arg = compile(f"__fn__({payload['arg_src']})", "<organ16_arg>", "eval") if mode == "forward" else None
    compiled_exp = compile(payload["expected_src"], "<organ16_exp>", "eval") if (mode == "forward" and payload.get("expected_src") is not None) else None

    _allowed_codes = frozenset(c for c in (compiled_code, compiled_arg, compiled_exp) if c is not None)
    _blocked_prefixes = (
        "open", "os.", "subprocess.", "socket.", "ctypes.", "winreg.", "shutil.",
        "urllib.", "http.", "ftplib.", "webbrowser.", "pty.", "fcntl.", "signal.",
        "msvcrt.", "tempfile.", "pathlib.", "glob.", "sqlite3.", "mmap.", "marshal.",
        "pickle.", "sys._getframe", "sys.settrace", "sys.setprofile", "sys.addaudithook",
        "sys.excepthook", "code.__new__", "function.__new__", "compile",
    )
    _allowed_mod_keys = frozenset(PRELOADED.keys())
    _internal_mod_keys = frozenset(_INTERNAL_STDLIB.keys())

    # Unconditional permanent kernel audit hook: zero mutable disarm flag in __main__!
    def _audit_hook(event, args):
        if event == "open" or any(event.startswith(p) for p in _blocked_prefixes):
            raise PermissionError(f"Organ 16 kernel audit hook blocked '{event}'")
        if event == "exec":
            if not args or args[0] not in _allowed_codes:
                raise PermissionError("Organ 16 kernel audit hook blocked unauthorized exec")
        if event == "import":
            mod_name = str(args[0]) if args else ""
            root_m = mod_name.split(".")[0]
            if root_m not in _allowed_mod_keys and mod_name not in _internal_mod_keys:
                raise PermissionError(f"Organ 16 kernel audit hook blocked import '{mod_name}'")

    # Scrub __main__ globals before arming hook & executing untrusted code
    _g = globals()
    for _gk in list(_g.keys()):
        if _gk not in ("__name__", "__package__", "__spec__"):
            del _g[_gk]

    sys.addaudithook(_audit_hook)

    ns = {"__builtins__": SAFE_BUILTINS, "__name__": "__organ16__"}
    if mode == "script":
        exec(compiled_code, ns, ns)
    elif mode == "forward":
        try:
            exec(compiled_code, ns, ns)
            fn = ns.get("f")
            if fn is None:
                fns = [v for k, v in ns.items() if callable(v) and not k.startswith("__")]
                if not fns:
                    raise ValueError("No callable function found in code")
                fn = fns[-1]
            res = eval(compiled_arg, {"__fn__": fn, "__builtins__": SAFE_BUILTINS}, {})
            out = {"ok": True, "result_repr": repr(res), "error": None}
            if compiled_exp is not None:
                exp_val = eval(compiled_exp, {"__builtins__": SAFE_BUILTINS}, {})
                out["expected_repr"] = repr(exp_val)
                out["exact_match"] = bool(res == exp_val and type(res) is type(exp_val)) or bool(repr(res) == repr(exp_val))
            print(json.dumps(out))
        except Exception as e:
            print(json.dumps({"ok": False, "result_repr": None, "exact_match": False, "error": f"{type(e).__name__}: {e}"}))

_run_sandbox()
'''


class SandboxedPythonExecCoprocessor:
    """
    Organ 16: Defense-in-Depth Sandboxed Python Execution & Inverse-Verification Coprocessor.

    Three independent security layers:
      1. Strict AST whitelist across code, arguments, expected outputs, and test harnesses
         (pure-math stdlib imports only, zero forbidden names, zero underscore/frame/format attrs).
      2. Isolated `python -I` subprocess with strict timeout, recursion cap, and int digit cap.
      3. Runtime stripped `__builtins__` + preloaded-module-only `__import__` + kernel `sys.addaudithook`
         blocking all filesystem (`open`, `os.*`), process (`subprocess.*`), network (`socket.*`),
         and `ctypes` access even if AST checks were bypassed.
    """

    def __init__(self, timeout_sec: float = 1.5, python_exe: str | None = None):
        self.timeout_sec = float(timeout_sec)
        self.python_exe = python_exe or sys.executable

    @staticmethod
    def _audit_tree(tree: ast.AST) -> tuple[bool, str]:
        nodes = list(ast.walk(tree))
        if len(nodes) > 3500:
            return False, f"AST too large ({len(nodes)} > 3500 nodes)"
        for node in nodes:
            if isinstance(node, ast.Import):
                for alias in node.names:
                    parts = alias.name.split(".")
                    root = parts[0]
                    if root not in _ALLOWED_IMPORTS:
                        return False, f"Import '{root}' is not in Organ 16 whitelist"
                    if any(p.startswith("_") or p in _FORBIDDEN_ATTRS for p in parts[1:]):
                        return False, f"Forbidden dotted import: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if getattr(node, "level", 0) != 0:
                    return False, "Relative imports are forbidden"
                parts = (node.module or "").split(".")
                root = parts[0]
                if root not in _ALLOWED_IMPORTS:
                    return False, f"Import-from '{root}' is not in Organ 16 whitelist"
                if any(p.startswith("_") or p in _FORBIDDEN_ATTRS for p in parts[1:]):
                    return False, f"Forbidden dotted import-from: {node.module}"
                for alias in node.names:
                    if alias.name == "*" or alias.name.startswith("_") or alias.name in _FORBIDDEN_NAMES or alias.name in _FORBIDDEN_ATTRS:
                        return False, f"Forbidden import symbol: {alias.name}"
            elif isinstance(node, ast.Name):
                if node.id in _FORBIDDEN_NAMES:
                    return False, f"Forbidden identifier: {node.id}"
            elif isinstance(node, ast.Attribute):
                if node.attr.startswith("_") or node.attr in _FORBIDDEN_ATTRS:
                    return False, f"Forbidden attribute: {node.attr}"
            elif isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
                if isinstance(node.right, ast.Constant) and isinstance(node.right.value, (int, float)) and abs(node.right.value) > 10000:
                    return False, f"Exponent too large: {node.right.value}"
        return True, "OK"

    @staticmethod
    def audit_ast_safety(code: str, arg_src: str = "", expected_src: str = "") -> tuple[bool, str]:
        """Static AST safety gate auditing code, arg_src, and expected_src against strict whitelists."""
        try:
            trees = [ast.parse(code)]
            if arg_src.strip():
                trees.append(ast.parse(f"__f__({arg_src})"))
            if expected_src.strip():
                trees.append(ast.parse(expected_src, mode="eval"))
        except SyntaxError as e:
            return False, f"SyntaxError: {e}"
        for tree in trees:
            ok, reason = SandboxedPythonExecCoprocessor._audit_tree(tree)
            if not ok:
                return False, reason
        return True, "OK"

    def execute_forward(self, code: str, arg_src: str) -> dict[str, Any]:
        """Execute f(arg_src) inside isolated defense-in-depth sandbox and return exact verified output repr."""
        safe, reason = self.audit_ast_safety(code, arg_src)
        if not safe:
            return {"ok": False, "result_repr": None, "error": f"AST_BLOCKED: {reason}"}
        payload = json.dumps({"mode": "forward", "code": code, "arg_src": arg_src})
        try:
            proc = subprocess.run(
                [self.python_exe, "-I", "-c", _HARDENED_RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                cwd=tempfile.gettempdir(),
                env=_minimal_sandbox_env(),
                check=False,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                return {"ok": False, "result_repr": None, "error": proc.stderr.strip()[:200] or "No output"}
            return json.loads(lines[-1])
        except subprocess.TimeoutExpired:
            return {"ok": False, "result_repr": None, "error": "TimeoutExpired"}
        except Exception as e:
            return {"ok": False, "result_repr": None, "error": f"{type(e).__name__}: {e}"}

    def verify_inverse(self, code: str, candidate_arg_src: str, expected_output_src: str) -> dict[str, Any]:
        """
        Verify whether f(candidate_arg_src) == expected_output_src (CRUXEval-I closed loop).
        Returns exact match boolean plus deterministic discrepancy feedback for the Neural CPU.
        """
        safe, reason = self.audit_ast_safety(code, candidate_arg_src, expected_output_src)
        if not safe:
            return {
                "ok": False,
                "exact_match": False,
                "result_repr": None,
                "expected_repr": expected_output_src,
                "error": f"AST_BLOCKED: {reason}",
                "feedback": f"Invalid candidate arguments ({reason}). Provide valid Python literal arguments only.",
            }
        payload = json.dumps({"mode": "forward", "code": code, "arg_src": candidate_arg_src, "expected_src": expected_output_src})
        try:
            proc = subprocess.run(
                [self.python_exe, "-I", "-c", _HARDENED_RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                cwd=tempfile.gettempdir(),
                env=_minimal_sandbox_env(),
                check=False,
            )
            lines = [ln.strip() for ln in proc.stdout.splitlines() if ln.strip()]
            if not lines:
                err = proc.stderr.strip()[:200] or "No output"
                return {
                    "ok": False,
                    "exact_match": False,
                    "result_repr": None,
                    "expected_repr": expected_output_src,
                    "error": err,
                    "feedback": f"Execution failed with error: {err}. Try different input arguments.",
                }
            res = json.loads(lines[-1])
            if res.get("exact_match"):
                res["feedback"] = "EXACT_MATCH"
            elif res.get("ok"):
                res["feedback"] = (
                    f"f({candidate_arg_src}) returned {res.get('result_repr')}, "
                    f"but target output is {res.get('expected_repr', expected_output_src)}. Adjust input arguments."
                )
            else:
                res["feedback"] = (
                    f"f({candidate_arg_src}) raised {res.get('error')}. "
                    f"Provide valid input arguments so f(args) returns {expected_output_src}."
                )
            return res
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "exact_match": False,
                "result_repr": None,
                "expected_repr": expected_output_src,
                "error": "TimeoutExpired",
                "feedback": "Candidate input caused a timeout/infinite loop. Use a smaller valid input.",
            }
        except Exception as e:
            return {
                "ok": False,
                "exact_match": False,
                "result_repr": None,
                "expected_repr": expected_output_src,
                "error": f"{type(e).__name__}: {e}",
                "feedback": f"Execution error: {e}.",
            }

    def execute_script(self, script_code: str) -> dict[str, Any]:
        """
        Execute an AST-audited self-contained Python computation script inside the
        hardened `python -I` runner (`sys.addaudithook` + stripped `__builtins__`).
        """
        safe, reason = self.audit_ast_safety(script_code)
        if not safe:
            return {"ok": False, "stdout": "", "error": f"AST_BLOCKED: {reason}"}
        payload = json.dumps({"mode": "script", "code": script_code})
        try:
            proc = subprocess.run(
                [self.python_exe, "-I", "-c", _HARDENED_RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=self.timeout_sec,
                cwd=tempfile.gettempdir(),
                env=_minimal_sandbox_env(),
                check=False,
            )
            if proc.returncode == 0:
                return {"ok": True, "stdout": proc.stdout.strip(), "error": None}
            err = (proc.stderr or proc.stdout or "Non-zero exit").strip()[-280:]
            return {"ok": False, "stdout": proc.stdout.strip(), "error": err}
        except subprocess.TimeoutExpired:
            return {"ok": False, "stdout": "", "error": "TimeoutExpired"}
        except Exception as e:
            return {"ok": False, "stdout": "", "error": f"{type(e).__name__}: {e}"}

    def verify_unit_tests(self, candidate_code: str, test_code: str, entry_point: str) -> dict[str, Any]:
        """
        Verify a candidate Python function against a unit-test suite inside the
        hardened `python -I` runner (`sys.addaudithook` + stripped `__builtins__`).
        """
        if not entry_point.isidentifier():
            return {"ok": False, "passed": False, "error": "AST_BLOCKED: invalid entry_point", "feedback": "Invalid entry point."}
        harness = f"{candidate_code}\n\n{test_code}\n\ncheck({entry_point})\nprint('__ORGAN16_TESTS_PASSED__')\n"
        safe, reason = self.audit_ast_safety(harness)
        if not safe:
            return {
                "ok": False,
                "passed": False,
                "error": f"AST_BLOCKED: {reason}",
                "feedback": f"Blocked unsafe code ({reason}). Write clean pure-Python code only.",
            }
        payload = json.dumps({"mode": "script", "code": harness})
        try:
            proc = subprocess.run(
                [self.python_exe, "-I", "-c", _HARDENED_RUNNER],
                input=payload,
                capture_output=True,
                text=True,
                timeout=max(2.0, self.timeout_sec),
                cwd=tempfile.gettempdir(),
                env=_minimal_sandbox_env(),
                check=False,
            )
            if proc.returncode == 0 and "__ORGAN16_TESTS_PASSED__" in proc.stdout:
                return {"ok": True, "passed": True, "error": None, "feedback": "ALL_TESTS_PASSED"}
            tb_lines = [ln for ln in (proc.stderr or "").splitlines() if ln.strip()]
            err_tail = " | ".join(tb_lines[-3:]) if tb_lines else "AssertionError or runtime failure"
            return {
                "ok": True,
                "passed": False,
                "error": err_tail[:280],
                "feedback": f"Unit test failed: {err_tail[:260]}",
            }
        except subprocess.TimeoutExpired:
            return {
                "ok": False,
                "passed": False,
                "error": "TimeoutExpired",
                "feedback": "Code timed out (possible infinite loop or slow complexity). Optimize the algorithm.",
            }
        except Exception as e:
            return {
                "ok": False,
                "passed": False,
                "error": f"{type(e).__name__}: {e}",
                "feedback": f"Execution error: {e}",
            }


# =============================================================================
# 5. SEMANTIC LAYER TRAJECTORY MRI & ZERO-WEIGHT-EDIT READOUT ANALYSIS
# =============================================================================

def analyze_semantic_layer_trajectory(
    layer_choice_logits: np.ndarray,
    gold_indices: np.ndarray,
) -> dict[str, Any]:
    """
    Glass-Box MRI of non-algebraic semantic reasoning across transformer/SSM depth.

    Args:
        layer_choice_logits: float array of shape [N, L, C] containing Logit-Lens scores
            for each of C valid answer choices at every layer l in 0..L-1.
        gold_indices: int array of shape [N] with ground-truth choice index in 0..C-1.

    Returns exact metrics separating:
      - final_layer_acc           : what the frozen Neural CPU actually says (l = L-1)
      - peak_single_layer_acc     : best single fixed layer l* across all N prompts
      - oracle_any_layer_acc      : fraction of prompts where ANY layer l >= L//2 got it right
      - suppressed_truth_rate     : fraction of final-layer ERRORS that were ALREADY RIGHT at an earlier layer (l >= L//2)
      - late_layer_gain_rate      : fraction of final-layer CORRECT answers that were WRONG at mid-depth (l = L//2)
    """
    assert layer_choice_logits.ndim == 3, f"Expected [N, L, C], got {layer_choice_logits.shape}"
    N, L, C = layer_choice_logits.shape
    preds = layer_choice_logits.argmax(axis=-1)  # [N, L]
    correct = preds == gold_indices[:, None]     # [N, L]

    acc_by_layer = correct.mean(axis=0)          # [L]
    final_correct = correct[:, -1]
    final_acc = float(final_correct.mean())

    best_layer = int(np.argmax(acc_by_layer))
    best_layer_acc = float(acc_by_layer[best_layer])

    mid_start = max(1, L // 2)
    any_mid_or_late_right = correct[:, mid_start:].any(axis=1)
    any_earlier_right = correct[:, mid_start:-1].any(axis=1) if L - 1 > mid_start else np.zeros(N, dtype=bool)

    final_wrong_mask = ~final_correct
    n_wrong = int(final_wrong_mask.sum())
    suppressed_count = int((final_wrong_mask & any_earlier_right).sum())
    suppressed_rate_of_errors = float(suppressed_count / n_wrong) if n_wrong > 0 else 0.0
    suppressed_rate_of_all = float(suppressed_count / N)

    # First layer where answer locks permanently to the final correct answer
    lock_layers = []
    for i in range(N):
        if final_correct[i]:
            l_lock = L - 1
            for l in range(L - 1, -1, -1):
                if correct[i, l]:
                    l_lock = l
                else:
                    break
            lock_layers.append(l_lock / max(1, L - 1))

    return {
        "n_questions": int(N),
        "n_layers": int(L),
        "n_choices": int(C),
        "final_layer_acc": round(final_acc, 4),
        "best_single_layer": best_layer,
        "best_single_layer_depth_frac": round(best_layer / max(1, L - 1), 3),
        "best_single_layer_acc": round(best_layer_acc, 4),
        "best_vs_final_pp": round((best_layer_acc - final_acc) * 100.0, 2),
        "oracle_mid_to_final_acc": round(float(any_mid_or_late_right.mean()), 4),
        "n_final_errors": n_wrong,
        "n_suppressed_truth_errors": suppressed_count,
        "suppressed_truth_rate_of_errors": round(suppressed_rate_of_errors, 4),
        "suppressed_truth_rate_of_all": round(suppressed_rate_of_all, 4),
        "median_correct_lock_depth_frac": round(float(np.median(lock_layers)), 3) if lock_layers else None,
        "acc_by_layer": [round(float(x), 4) for x in acc_by_layer],
    }


def cv_evaluate_trajectory_readout(
    layer_choice_logits: np.ndarray,
    gold_indices: np.ndarray,
    n_folds: int = 5,
    l2_reg: float = 10.0,
) -> dict[str, Any]:
    """
    Strict K-fold cross-validated linear trajectory readout over per-layer margins [N, L, C].
    Tests whether combining frozen mid-to-late layer logits (without touching a single base weight!)
    recovers suppressed semantic truth out-of-sample compared to reading only the final layer.
    """
    N, L, C = layer_choice_logits.shape
    # Standardize logits across choices per (sample, layer) so scale drift across depth cannot cheat
    mu = layer_choice_logits.mean(axis=-1, keepdims=True)
    sd = layer_choice_logits.std(axis=-1, keepdims=True) + 1e-6
    z = (layer_choice_logits - mu) / sd  # [N, L, C]

    # Use last half of layers (depth >= 0.5) where semantic trajectories live
    l0 = max(0, L // 2)
    z_sub = z[:, l0:, :]  # [N, L_sub, C]
    L_sub = z_sub.shape[1]

    # Simple ridge-regularized layer weights w in R^{L_sub} shared across all choices:
    # score(i, c) = sum_l w_l * z_sub[i, l, c]
    rng = np.random.default_rng(42)
    idx = rng.permutation(N)
    folds = np.array_split(idx, n_folds)

    cv_preds = np.zeros(N, dtype=np.int64)
    learned_ws = []
    for k in range(n_folds):
        val_idx = folds[k]
        tr_idx = np.concatenate([folds[j] for j in range(n_folds) if j != k])
        # Build pairwise difference features: z[i, :, gold] - mean_{c != gold} z[i, :, c] -> target +1
        # plus negative pairs -> closed-form ridge regression over L_sub scalar layer weights!
        X_rows = []
        y_rows = []
        for i in tr_idx:
            g = int(gold_indices[i])
            for c in range(C):
                if c == g:
                    continue
                diff = z_sub[i, :, g] - z_sub[i, :, c]
                X_rows.append(diff)
                y_rows.append(1.0)
                X_rows.append(-diff)
                y_rows.append(-1.0)
        X = np.asarray(X_rows, dtype=np.float64)
        y = np.asarray(y_rows, dtype=np.float64)
        A = X.T @ X + l2_reg * np.eye(L_sub)
        b = X.T @ y
        w = np.linalg.solve(A, b)
        learned_ws.append(w)

        # Predict on held-out fold
        scores = np.tensordot(z_sub[val_idx], w, axes=([1], [0]))  # [N_val, C]
        cv_preds[val_idx] = scores.argmax(axis=-1)

    final_acc = float((layer_choice_logits[:, -1, :].argmax(axis=-1) == gold_indices).mean())
    cv_acc = float((cv_preds == gold_indices).mean())
    w_mean = np.mean(learned_ws, axis=0)
    return {
        "n_folds": n_folds,
        "layer_start": int(l0),
        "n_params": int(L_sub),
        "final_layer_acc": round(final_acc, 4),
        "cv_trajectory_readout_acc": round(cv_acc, 4),
        "delta_pp": round((cv_acc - final_acc) * 100.0, 2),
        "peak_weight_layer": int(l0 + int(np.argmax(w_mean))),
    }
