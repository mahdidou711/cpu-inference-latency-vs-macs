"""Aggregate latency rounds and test whether latency follows parameters or MACs.

Inputs: ``latency_measurements.csv`` (one row per model, batch size and round) and
``accuracy_runs.csv`` (one row per trained model). Everything printed in the README and in
``docs/analysis.md`` is derived from these two files by the functions below.
"""
import csv
import json
import statistics
from pathlib import Path

import numpy as np

from .architectures import ModelSpec, cost

BATCHES = (1, 64)


def read_csv(path):
    with Path(path).open(newline="") as f:
        return list(csv.DictReader(f))


def spec_from_name(name):
    """Inverse of ModelSpec.name, e.g. 'cifar10-cnn-w2'."""
    dataset, kind, w = name.rsplit("-", 2)
    return ModelSpec(dataset, kind, int(w[1:]))


def aggregate(rows):
    """One entry per (model, batch): median of the round medians, spread between rounds.

    ``median_ms``: median over rounds of the per-round median latency. ``iqr_ms``: median over
    rounds of the per-round interquartile range (spread of single passes inside a round).
    ``round_min_ms`` / ``round_max_ms``: extreme per-round medians (spread between rounds)."""
    groups = {}
    for r in rows:
        groups.setdefault((r["model"], int(r["batch"])), []).append(r)
    out = {}
    for (model, batch), rs in groups.items():
        med = [float(r["median_ms"]) for r in rs]
        spec = spec_from_name(model)
        params, macs = cost(spec)
        m = statistics.median(med)
        out[(model, batch)] = {
            "model": model, "batch": batch, "rounds": len(rs), "params": params, "macs": macs,
            "median_ms": m, "iqr_ms": statistics.median(float(r["iqr_ms"]) for r in rs),
            "round_min_ms": min(med), "round_max_ms": max(med),
            "per_image_ms": m / batch, "gmacs_per_s": macs * batch / (m * 1e6)}
    return out


def ranks(v):
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for val in np.unique(v):  # average rank of ties
        m = v == val
        r[m] = r[m].mean()
    return r


def spearman(x, y):
    return float(np.corrcoef(ranks(x), ranks(y))[0, 1])


def loglog_fit(x, y):
    """Power-law fit y = a x^e: returns the exponent e and the R^2 of the fit in log-log space."""
    lx, ly = np.log(np.asarray(x, float)), np.log(np.asarray(y, float))
    slope, icpt = np.polyfit(lx, ly, 1)
    pred = slope * lx + icpt
    ss_res, ss_tot = float(((ly - pred) ** 2).sum()), float(((ly - ly.mean()) ** 2).sum())
    return {"exponent": float(slope), "r2": 1.0 - ss_res / ss_tot}


def affine_fit(x, y):
    """Straight line y = intercept + slope x: returns intercept, slope and R^2."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    slope, icpt = np.polyfit(x, y, 1)
    pred = slope * x + icpt
    ss_res, ss_tot = float(((y - pred) ** 2).sum()), float(((y - y.mean()) ** 2).sum())
    return {"intercept": float(icpt), "slope": float(slope), "r2": 1.0 - ss_res / ss_tot}


def analyze(agg, batches=BATCHES):
    """Statistics per batch size over the distinct models."""
    result = {"n_models": len({m for m, _ in agg}), "per_batch": {}}
    for b in batches:
        ents = sorted((e for (m, bb), e in agg.items() if bb == b), key=lambda e: e["macs"])
        params, macs = [e["params"] for e in ents], [e["macs"] for e in ents]
        lat = [e["median_ms"] for e in ents]
        result["per_batch"][str(b)] = {
            "spearman_vs_params": spearman(params, lat), "spearman_vs_macs": spearman(macs, lat),
            "loglog_vs_params": loglog_fit(params, lat), "loglog_vs_macs": loglog_fit(macs, lat),
            "affine_vs_macs": affine_fit([m / 1e6 for m in macs], lat)}
    return result


def join_accuracy(agg, accuracy_rows):
    """Accuracy runs enriched with the latency of their model."""
    out = []
    for r in accuracy_rows:
        name = "{}-{}-w{}".format(r["dataset"], r["kind"], r["width"])
        row = dict(r, model=name)
        for b in BATCHES:
            row["lat_b{}_ms".format(b)] = agg[(name, b)]["median_ms"]
        out.append(row)
    return out


def write_json(obj, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with Path(path).open("w") as f:
        json.dump(obj, f, indent=2)
        f.write("\n")
