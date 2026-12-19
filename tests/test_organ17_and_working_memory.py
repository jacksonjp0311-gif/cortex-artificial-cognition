"""CPU unit tests for Organ 17 (Exact SAT/CSP) and Symbiotic Working Memory (Compositional Chaining)."""
from __future__ import annotations

import json

from cortex_lab.organ17_sat_csp import ExactConstraintSATCoprocessor, ParallelTreeOrgan17Verifier
from cortex_lab.symbiote_working_memory import (
    SymbioticWorkingMemory,
    build_compositional_benchmark_120,
)


def test_organ17_total_order_csp_exact_and_unsat():
    org17 = ExactConstraintSATCoprocessor()
    ents = ["red car", "blue car", "green car"]
    cons = [
        {"type": "lt", "a": "red car", "b": "blue car"},
        {"type": "gt", "a": "green car", "b": "blue car"},
    ]
    opts = {
        "(A)": {"entity": "red car", "rank": 0},
        "(B)": {"entity": "blue car", "rank": 0},
        "(C)": {"entity": "green car", "rank": 0},
    }
    res = org17.solve_total_order_csp(ents, cons, opts)
    assert res["ok"] is True and res["unique"] is True and res["answer"] == "(A)"

    # Contradictory constraint must trigger exact UNSAT diagnostic
    cons_bad = cons + [{"type": "lt", "a": "green car", "b": "red car"}]
    res_bad = org17.solve_total_order_csp(ents, cons_bad, opts)
    assert res_bad["ok"] is False and res_bad["status"] == "UNSAT" and "constraint #2" in res_bad["feedback"]


def test_organ17_propositional_sat_validity_and_countermodel():
    org17 = ExactConstraintSATCoprocessor()
    # Modus Ponens + Syllogism: (A -> B), (B -> C), A |= C -> VALID
    r1 = org17.solve_propositional_validity(["A", "B", "C"], ["A -> B", "B -> C", "A"], "C")
    assert r1["ok"] is True and r1["valid"] is True and r1["answer"] == "valid"

    # Affirming the consequent fallacy: (A -> B), B |= A -> INVALID with explicit countermodel!
    r2 = org17.solve_propositional_validity(["A", "B"], ["A -> B", "B"], "A")
    assert r2["ok"] is True and r2["valid"] is False and r2["answer"] == "invalid"
    assert r2["countermodel"]["A"] is False and r2["countermodel"]["B"] is True


def test_organ17_parallel_tree_verifier():
    org17 = ExactConstraintSATCoprocessor()
    bad_spec = "not valid json"
    unsat_spec = json.dumps({
        "entities": ["A", "B"],
        "constraints": [{"type": "lt", "a": "A", "b": "B"}, {"type": "gt", "a": "A", "b": "B"}],
        "options": {"(A)": {"entity": "A", "rank": 0}},
    })
    good_spec = json.dumps({
        "entities": ["A", "B"],
        "constraints": [{"type": "lt", "a": "A", "b": "B"}],
        "options": {"(A)": {"entity": "A", "rank": 0}, "(B)": {"entity": "B", "rank": 0}},
    })
    ver = ParallelTreeOrgan17Verifier.verify_csp_tree(org17, [bad_spec, unsat_spec, good_spec])
    assert ver["solved"] is True and ver["answer"] == "(A)"


def test_compositional_working_memory_and_benchmark_120():
    wm = SymbioticWorkingMemory()
    wm.record("Organ3_Z2Parity", "chain", "Yes")
    wm.record("Organ4_SE2", "route", "No")
    rec = wm.trace_receipt()
    assert rec["n_stages"] == 2 and len(rec["trace_sha256"]) == 16

    bench = build_compositional_benchmark_120()
    assert len(bench) == 120
    assert sum(1 for r in bench if r["chain"] == "Z2_to_SE2") == 40
    assert sum(1 for r in bench if r["chain"] == "Sinf_to_Organ16") == 40
    assert sum(1 for r in bench if r["chain"] == "B24_to_Z2") == 40
