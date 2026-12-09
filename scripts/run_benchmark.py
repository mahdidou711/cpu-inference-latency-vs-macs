#!/usr/bin/env python3
"""Command line entry point: ``bench`` measures CPU latency into a results directory."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cpu_latency import bench  # noqa: E402


def cmd_bench(args):
    import torch
    torch.set_num_interop_threads(1)
    rows = bench.run(rounds=args.rounds, threads=args.threads, seed=args.seed)
    env = bench.environment()
    out = Path(args.out)
    bench.write_rows(rows, out / "latency_measurements.csv")
    bench.write_environment(env, out / "measurement_environment.json")
    print("environment:", env)
    print("wrote", out / "latency_measurements.csv")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bench", help="measure CPU latency (writes latency_measurements.csv and measurement_environment.json)")
    b.add_argument("--out", default=str(ROOT / "results"))
    b.add_argument("--rounds", type=int, default=3)
    b.add_argument("--threads", type=int, default=1)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=cmd_bench)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
