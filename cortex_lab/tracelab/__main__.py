"""Run from the CORTEX checkout. PyTorch is only needed for train and stress."""
import argparse
import runpy
import sys


def main():
    parser = argparse.ArgumentParser(prog="python -m cortex_lab.tracelab")
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("verify", help="Check saved v0.1 receipts offline")
    sub.add_parser("train", help="Train three CPU seeds").add_argument("new_directory")
    stress = sub.add_parser("stress", help="Reload trained readers and shuffle rows")
    stress.add_argument("directory")
    stress.add_argument("new_json")
    args = parser.parse_args()
    name = "pilot" if args.command == "train" else args.command
    del sys.argv[1]
    runpy.run_module(f"{__package__}.{name}", run_name="__main__")


if __name__ == "__main__":
    main()
