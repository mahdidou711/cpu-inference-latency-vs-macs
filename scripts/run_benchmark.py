#!/usr/bin/env python3
"""Command line entry point: ``bench`` measures CPU latency into a results directory."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cpu_latency import analysis, bench, consistency, figures  # noqa: E402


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


def cmd_figures(args):
    stats = figures.make_all(args.data, ROOT / "data" / "accuracy_runs.csv", args.assets)
    analysis.write_json(stats, ROOT / "results" / "analysis_summary.json")
    print("wrote figures to", args.assets)


def cmd_render(args):
    """Print the README table and the phrases that docs/analysis.md must quote."""
    data = Path(args.data)
    agg = analysis.aggregate(analysis.read_csv(data / "latency_measurements.csv"))
    acc = analysis.read_csv(ROOT / "data" / "accuracy_runs.csv")
    print(consistency.results_table_md(agg, acc))
    print()
    for k, v in consistency.key_numbers(analysis.analyze(agg), agg).items():
        print("{:<20} {}".format(k, v))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    b = sub.add_parser("bench", help="measure CPU latency (writes latency_measurements.csv and measurement_environment.json)")
    b.add_argument("--out", default=str(ROOT / "results"))
    b.add_argument("--rounds", type=int, default=3)
    b.add_argument("--threads", type=int, default=1)
    b.add_argument("--seed", type=int, default=0)
    b.set_defaults(func=cmd_bench)
    f = sub.add_parser("figures", help="draw the showcase figures from a latency snapshot")
    f.add_argument("--data", default=str(ROOT / "data"), help="directory holding latency_measurements.csv and measurement_environment.json")
    f.add_argument("--assets", default=str(ROOT / "assets"))
    f.set_defaults(func=cmd_figures)
    r = sub.add_parser("render", help="print the results table and the key numbers quoted in the documentation")
    r.add_argument("--data", default=str(ROOT / "data"))
    r.set_defaults(func=cmd_render)
    args = ap.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
