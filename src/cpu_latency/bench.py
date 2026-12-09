"""CPU latency measurement protocol.

One measurement is one forward pass of a whole batch. The model is in eval mode, run under
``torch.no_grad()`` on a fixed seeded float32 input, with a fixed number of intra-op threads.
Warm-up passes come first, then timed repetitions with ``time.perf_counter_ns()``. Each model and
batch size is measured in several independent rounds (model rebuilt, new warm-up) so that the
round-to-round spread is visible. Statistics per round: median (reference), quartiles, IQR, min, max.
"""
import csv
import datetime
import json
import os
import platform
import time
from pathlib import Path

import torch

from .architectures import ModelSpec, build, cost

BATCH_SIZES = (1, 64)
# (warm-up passes, timed passes) for batch 1 and for larger batches.
REPEATS = {"small": (200, 2000), "large": (20, 300)}
FIELDS = ["model", "batch", "round", "median_ms", "q1_ms", "q3_ms", "iqr_ms", "min_ms", "max_ms", "repeats"]

DEFAULT_SPECS = tuple(ModelSpec(d, k, w) for d, k, w in (
    ("fashion-mnist", "mlp", 1), ("fashion-mnist", "mlp", 2),
    ("fashion-mnist", "cnn", 1), ("fashion-mnist", "cnn", 2),
    ("cifar10", "cnn", 1), ("cifar10", "cnn", 2)))


def quantile(sorted_vals, q):
    """Linear-interpolation quantile of an already sorted list."""
    pos = (len(sorted_vals) - 1) * q
    lo = int(pos)
    hi = min(lo + 1, len(sorted_vals) - 1)
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def summarize(times_ns):
    """Statistics in milliseconds of a list of timings in nanoseconds."""
    ms = sorted(t / 1e6 for t in times_ns)
    q1, med, q3 = quantile(ms, 0.25), quantile(ms, 0.5), quantile(ms, 0.75)
    return {"median_ms": med, "q1_ms": q1, "q3_ms": q3, "iqr_ms": q3 - q1,
            "min_ms": ms[0], "max_ms": ms[-1], "repeats": len(ms)}


@torch.no_grad()
def time_forward(model, x, warmup, repeats):
    for _ in range(warmup):
        model(x)
    times = []
    for _ in range(repeats):
        t0 = time.perf_counter_ns()
        model(x)
        times.append(time.perf_counter_ns() - t0)
    return summarize(times)


def cpu_model():
    try:
        with open("/proc/cpuinfo") as f:
            for line in f:
                if line.startswith("model name"):
                    return line.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def environment():
    return {"torch": torch.__version__, "python": platform.python_version(), "cpu": cpu_model(),
            "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(),
            "torch_interop_threads": torch.get_num_interop_threads(),
            "loadavg_1min_at_start": os.getloadavg()[0], "dtype": "float32", "timer": "time.perf_counter_ns",
            "date_utc": datetime.datetime.now(datetime.timezone.utc).strftime("%Y-%m-%d")}


def run(specs=DEFAULT_SPECS, batch_sizes=BATCH_SIZES, rounds=3, threads=1, seed=0, scale=1.0, verbose=True):
    """Measure every (model, batch size) in ``rounds`` rounds; returns rows (list of dicts).

    ``scale`` shrinks the warm-up and repetition counts (tests use a small value)."""
    torch.set_num_threads(threads)
    rows = []
    for rnd in range(rounds):
        for spec in specs:
            model = build(spec, seed=seed)
            gen = torch.Generator().manual_seed(seed)
            for bs in batch_sizes:
                x = torch.randn(bs, *spec.input_shape, generator=gen)
                warm, rep = REPEATS["small" if bs == 1 else "large"]
                r = time_forward(model, x, max(1, int(warm * scale)), max(5, int(rep * scale)))
                rows.append({"model": spec.name, "batch": bs, "round": rnd, **r})
                if verbose:
                    print("round {} {:<22} batch {:<3} median {:9.4f} ms  IQR {:8.4f}".format(
                        rnd, spec.name, bs, r["median_ms"], r["iqr_ms"]), flush=True)
    return rows


def write_rows(rows, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        for r in rows:
            w.writerow({k: ("{:.6f}".format(v) if isinstance(v, float) else v) for k, v in r.items()})


def write_environment(env, path):
    with Path(path).open("w") as f:
        json.dump(env, f, indent=2)
        f.write("\n")


def model_costs(specs=DEFAULT_SPECS):
    return {s.name: cost(s) for s in specs}
