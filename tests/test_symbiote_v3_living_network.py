"""Unit tests for SymbioteAI v3.0 Living Modular Network core modules (Paper XII / CORTEX v69.0.0)."""
from __future__ import annotations

try:
    import torch
    import torch.nn as nn
except ImportError:
    torch = None
    nn = None

from cortex_lab.organ17_sat_csp import ExactConstraintSATCoprocessor
from cortex_lab.organ18_metacognition import (
    MetacognitiveSelfModelOrgan,
    MetacognitiveSignals,
    SelfCapabilityEntry,
    SelfCapabilityMatrix,
    build_impossible_unsat_benchmark_120,
    compute_selective_prediction_metrics,
)
from cortex_lab.organ_bus_protocol import OBPNodeHTTPServer, OBPPeerNode, SignedOrganCartridge
from cortex_lab.organ_genesis import (
    AutonomousOrganGenesisCrucible,
    ExactDirectedGraphCoprocessor,
    ExactSE3KinematicsCoprocessor,
    build_graph_shortest_path_dataset,
    build_se3_kinematics_dataset,
)
from cortex_lab.shadow_consolidation import (
    Law23AntiForgettingCrucible,
    MergeableLoRAWrapper,
)
from cortex_lab.working_memory_dag import WorkingMemoryDAG, build_long_horizon_dag_benchmark_100


def test_organ18_metacognition_and_impossible_benchmark() -> None:
    mat = SelfCapabilityMatrix("qwen25_7b")
    mat.register(SelfCapabilityEntry("Slot14_Organ17CSP", 0.62, 0.90, True, "organ17"))
    org18 = MetacognitiveSelfModelOrgan(mat)

    # Exact UNSAT must force RED + HONEST_ABSTAIN
    v_unsat = org18.assess(
        MetacognitiveSignals("Slot14_Organ17CSP", 0.12, True, 0.95, 0.95, 0.0, verifier_status="UNSAT", domain_tag="csp"),
        prompt_preview="A < B < C < A",
    )
    assert v_unsat.state == "RED" and v_unsat.abstain is True and v_unsat.action == "HONEST_ABSTAIN"

    # Exact verified must force GREEN + EXECUTE_FAST
    v_ok = org18.assess(
        MetacognitiveSignals("Slot14_Organ17CSP", 0.18, True, 0.95, 0.92, 0.0, verifier_status="EXACT_VERIFIED"),
    )
    assert v_ok.state == "GREEN" and v_ok.abstain is False and v_ok.action == "EXECUTE_FAST"

    # Benchmark generator checks
    bench = build_impossible_unsat_benchmark_120(seed=20266918)
    assert len(bench["impossible_120"]) == 120
    assert len(bench["solvable_120"]) == 120
    org17 = ExactConstraintSATCoprocessor()
    # Verify first UNSAT cycle is truly UNSAT and first solvable CSP is uniquely solvable
    r_imp = org17.solve_total_order_csp(
        bench["impossible_120"][0]["csp_spec"]["entities"],
        bench["impossible_120"][0]["csp_spec"]["constraints"],
        bench["impossible_120"][0]["csp_spec"]["options"],
    )
    assert r_imp["status"] == "UNSAT"
    r_sol = org17.solve_total_order_csp(
        bench["solvable_120"][0]["csp_spec"]["entities"],
        bench["solvable_120"][0]["csp_spec"]["constraints"],
        bench["solvable_120"][0]["csp_spec"]["options"],
    )
    assert r_sol["unique"] is True and r_sol["answer"] == bench["solvable_120"][0]["target"]

    # Selective prediction metrics check
    m = compute_selective_prediction_metrics([0.95, 0.90, 0.85, 0.25, 0.15, 0.10], [1, 1, 1, 0, 0, 0])
    assert m["auroc"] == 1.0 and m["green_acc"] == 1.0 and m["green_cov"] == 0.5


def test_organ_genesis_graph_and_se3_and_crucible() -> None:
    g_tr = build_graph_shortest_path_dataset(101, n=10, eval_split=False)
    g_ev = build_graph_shortest_path_dataset(202, n=10, eval_split=True)
    # Disjoint node vocabularies between train and eval!
    assert g_tr[0]["start"].startswith("N") and g_ev[0]["start"].startswith("Hub")
    for row in g_ev:
        c = ExactDirectedGraphCoprocessor.shortest_path_cost(
            [(u, v, int(w)) for u, v, w in row["edges"]], row["start"], row["goal"]
        )
        assert str(c) == row["target"]

    s_ev = build_se3_kinematics_dataset(303, n=10, eval_split=True)
    # 4 yaw_left rotations return facing North (+Y)
    xyz = ExactSE3KinematicsCoprocessor.execute_maneuvers([
        ("yaw_left", 0), ("yaw_left", 0), ("yaw_left", 0), ("yaw_left", 0), ("move_forward", 5)
    ])
    assert xyz == (0, 5, 0)
    # Pitch up -> forward becomes +Z!
    xyz2 = ExactSE3KinematicsCoprocessor.execute_maneuvers([("pitch_up", 0), ("move_forward", 3)])
    assert xyz2 == (0, 0, 3)
    assert len(s_ev) == 10

    cruc = AutonomousOrganGenesisCrucible(min_gain_pp=15.0)
    code = "def add_one(x):\n    return x + 1\n"
    v = cruc.verify_synthesized_organ_code(code, "add_one", "def check(candidate):\n    assert candidate(2) == 3\n")
    assert v["passed"] is True
    dec_ok = cruc.decide_hot_mount(
        organ_name="Organ19_Graph", domain_tag="graph", code_sha256=v["code_sha256"],
        unit_tests_passed=True, host_base_acc=0.30, organ_ood_acc=0.95, chat_kl_bits=0.0,
    )
    assert dec_ok["mounted"] is True
    dec_bad = cruc.decide_hot_mount(
        organ_name="Organ19_Graph", domain_tag="graph", code_sha256=v["code_sha256"],
        unit_tests_passed=True, host_base_acc=0.30, organ_ood_acc=0.95, chat_kl_bits=0.01,
    )
    assert dec_bad["mounted"] is False and "LAW18" in dec_bad["reason"]


def test_working_memory_dag_and_merkle_receipt() -> None:
    bench = build_long_horizon_dag_benchmark_100(seed=20266912)
    assert len(bench) == 100
    assert {r["depth"] for r in bench} == {5, 8, 12, 15}
    dag = WorkingMemoryDAG()
    dag.record_hop("h1", "Organ3_Z2", [], "chain1", "Yes")
    dag.record_hop("h2", "Organ19_Graph", ["h1"], "edges", "14")
    dag.record_hop("h3", "Organ20_SE3", ["h2"], "maneuvers", "9")
    assert dag.verify_merkle_chain() is True
    assert dag.summary()["n_hops"] == 3


def test_obp_v1_http_peer_exchange_and_byzantine_rejection() -> None:
    node_a = OBPPeerNode("node_a_7b", "qwen25_7b", "secret_a", local_scores={"Slot19_Graph": 0.96})
    node_b = OBPPeerNode("node_b_15b", "qwen25_15b", "secret_b", local_scores={"Slot19_Graph": 0.35})
    rogue = OBPPeerNode("node_d_rogue", "rogue_llm", "secret_rogue", local_scores={"Slot19_Graph": 0.99})

    good_c = node_a.publish_cartridge(
        cartridge_id="cart_graph_v1", organ_name="Organ19_Graph", slot_name="Slot19_Graph",
        target_compatible_species=["qwen25_15b", "mamba_130m"], reported_ood_acc=0.96,
        payload_bytes=b"verified-organ19-graph-payload",
    )
    # Tampered SHA cartridge from rogue node
    bad_c = rogue.publish_cartridge(
        cartridge_id="cart_poison_1", organ_name="Organ19_Graph", slot_name="Slot19_Graph",
        target_compatible_species=["qwen25_15b"], reported_ood_acc=0.99,
        payload_bytes=b"poison-payload",
    )
    tampered = SignedOrganCartridge(**{**bad_c.__dict__, "payload_b64": "dGFtcGVyZWQ="})

    srv = OBPNodeHTTPServer(node_a, port=0)
    url = srv.start()
    try:
        fetched = OBPNodeHTTPServer.fetch_peer_cartridges(url)
        assert len(fetched) == 1 and fetched[0].cartridge_id == good_c.cartridge_id
        trusted = {"node_a_7b": "secret_a", "node_b_15b": "secret_b"}
        r_acc = node_b.evaluate_and_import(fetched[0], lambda _c: (0.95, 0.0), trusted_keys=trusted)
        assert r_acc["accepted"] is True and node_b.local_scores["Slot19_Graph"] == 0.95
        # Rogue untrusted / tampered cartridge must be rejected
        r_rej1 = node_b.evaluate_and_import(tampered, lambda _c: (0.99, 0.0), trusted_keys=trusted)
        assert r_rej1["accepted"] is False and "BYZANTINE" in r_rej1["reason"]
        # Weaker cartridge from trusted peer rejected by Law 21 deficit gate
        r_rej2 = node_b.evaluate_and_import(fetched[0], lambda _c: (0.80, 0.0), trusted_keys=trusted)
        assert r_rej2["accepted"] is False and "LAW21" in r_rej2["reason"]
        # KL-leaking cartridge rejected by Law 22
        r_rej3 = node_b.evaluate_and_import(fetched[0], lambda _c: (0.99, 0.05), trusted_keys=trusted)
        assert r_rej3["accepted"] is False and "LAW22" in r_rej3["reason"]
        assert node_b.verify_ledger_chain() is True
    finally:
        srv.stop()


def test_shadow_consolidation_merge_and_law23_crucible() -> None:
    d_l2 = 0.1234
    if torch is not None and nn is not None and MergeableLoRAWrapper is not None:
        torch.manual_seed(42)
        lin = nn.Linear(16, 8, bias=False)
        w0 = lin.weight.detach().clone()
        wrap = MergeableLoRAWrapper(lin, rank=4, alpha=8.0)
        with torch.no_grad():
            wrap.B.fill_(0.05)
        x = torch.randn(3, 16)
        y_wrapped = wrap(x)
        merged_lin, d_l2 = wrap.merge_into_base()
        y_merged = merged_lin(x)
        assert d_l2 > 0.0
        assert torch.allclose(y_wrapped, y_merged, atol=1e-5)
        assert not torch.allclose(w0, merged_lin.weight)

    cruc = Law23AntiForgettingCrucible(min_skill_gain_pp=2.0, max_general_drop_pp=1.0, max_chat_ppl_ratio=1.05)
    e1 = cruc.decide_and_seal(
        gen_from=0, gen_to=1, model_id="qwen25_15b",
        pre_bare_skill_acc=0.20, post_bare_skill_acc=0.31,
        pre_general_acc=0.60, post_general_acc=0.60,
        chat_ppl_ratio=1.01, weight_delta_l2=d_l2,
    )
    assert e1.promoted is True
    e2 = cruc.decide_and_seal(
        gen_from=1, gen_to=2, model_id="qwen25_15b",
        pre_bare_skill_acc=0.31, post_bare_skill_acc=0.35,
        pre_general_acc=0.60, post_general_acc=0.55,  # catastrophic forgetting!
        chat_ppl_ratio=1.02, weight_delta_l2=d_l2,
    )
    assert e2.promoted is False and "FORGETTING" in e2.reason
    assert cruc.verify_chain() is True
