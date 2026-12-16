"""Run from the CORTEX checkout. PyTorch is only needed for train and stress."""
import argparse
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(prog="python -m cortex_lab.tracelab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Check saved v0.1 receipts offline")
    sub.add_parser("train", help="Train three CPU seeds (v0.1)").add_argument("new_directory")
    stress = sub.add_parser("stress", help="Reload trained v0.1 readers and shuffle rows")
    stress.add_argument("directory")
    stress.add_argument("new_json")
    sub.add_parser("verify-v02", help="Check saved v0.2 receipts & frozen panels offline (no PyTorch)")
    v02_run = sub.add_parser("run-v02", help="Run full TraceLab v0.2 frozen protocol on CPU")
    v02_run.add_argument("--out", default="data/tracelab/v0_2")
    sub.add_parser("verify-v03", help="Check saved v0.3 NL & held-out grammar receipts offline (no PyTorch)")
    v03_run = sub.add_parser("run-v03", help="Run TraceLab v0.3 NL & held-out grammar experiment")
    v03_run.add_argument("--out", default="data/tracelab/v0_3")
    v03_run.add_argument("--dev", action="store_true")
    sub.add_parser("verify-v04", help="Check saved v0.4 Gen 1->3 receipts & pure-NumPy engine offline (no PyTorch)")
    v04_run = sub.add_parser("run-v04", help="Run TraceLab v0.4 CortexGeoReasoner Gen 1->2->3 evolution")
    v04_run.add_argument("--out", default="data/tracelab/v0_4")
    v04_run.add_argument("--dev", action="store_true")
    v04_inf = sub.add_parser("infer", help="Run zero-PyTorch pure-NumPy inference on CortexGeoReasoner-G3")
    v04_inf.add_argument("--npz", default="data/tracelab/v0_4/cortex_georeasoner_gen3.npz")
    v04_inf.add_argument("--puzzle", default=None, help="Semicolon-separated puzzle lines")
    v04_inf.add_argument("--flip-parity-step", type=int, default=None)
    args = parser.parse_args()
    if args.command == "verify-v02":
        from .v0_2.verify_v0_2 import verify_v0_2
        raise SystemExit(verify_v0_2())
    if args.command == "run-v02":
        from .v0_2.runner import main as run_v02_main
        raise SystemExit(run_v02_main(["--out", args.out]))
    if args.command == "verify-v03":
        from .v0_3.verify_v0_3 import verify_v0_3_artifacts
        import json
        res = verify_v0_3_artifacts()
        print("PASS TraceLab v0.3:", json.dumps(res["verdict"]))
        raise SystemExit(0)
    if args.command == "run-v03":
        from .v0_3.runner import run_v0_3_experiment
        run_v0_3_experiment(args.out, dev_smoke=args.dev)
        raise SystemExit(0)
    if args.command == "verify-v04":
        from .v0_4.verify_v0_4 import verify_v0_4_artifacts
        import json
        res = verify_v0_4_artifacts()
        print("PASS TraceLab v0.4:", json.dumps(res))
        raise SystemExit(0)
    if args.command == "run-v04":
        from .v0_4.runner import run_v0_4_evolution
        run_v0_4_evolution(args.out, dev_smoke=args.dev)
        raise SystemExit(0)
    if args.command == "infer":
        from .v0_4.infer_numpy import NumpyCortexGeoReasoner
        import json
        eng = NumpyCortexGeoReasoner.from_npz(args.npz)
        puzzle_txt = (
            args.puzzle.replace(";", "\n")
            if args.puzzle
            else "start: alpha\nalpha opposes beta\nbeta leads to gamma\ngamma opposes delta\ndelta opposes omega\nomega ends positive\nexpert claims positive"
        )
        out = eng.infer_text(
            puzzle_txt,
            intervene_step=args.flip_parity_step,
            intervene_flip_parity=(args.flip_parity_step is not None),
        )
        print(json.dumps(out, indent=2))
        raise SystemExit(0)
    name = "pilot" if args.command == "train" else args.command
    del sys.argv[1]
    runpy.run_module(f"{__package__}.{name}", run_name="__main__")


if __name__ == "__main__":
    main()
