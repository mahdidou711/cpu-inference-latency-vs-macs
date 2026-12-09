"""Cross-checks between the data files and the numbers quoted in the documentation.

``results_table_md`` and ``key_numbers`` render, from the frozen latency snapshot and the accuracy
table, every figure that README.md and docs/analysis.md quote. ``doc_errors`` verifies that the
documents contain exactly these renderings and name the same PyTorch version as the snapshot.
"""
from . import analysis
from .architectures import cost
from .bench import BATCH_SIZES as BATCHES, DEFAULT_SPECS

TABLE_HEADER = ("| Dataset | Model | Epochs | Parameters | MACs | Latency batch 1 (ms) | Latency batch 64 (ms) "
                "| Float test acc. (%) | PTQ test acc. (%) |")


def accuracy_errors(acc_rows):
    """Parameter and MAC counts of the accuracy table against the closed-form costs."""
    errors = []
    for r in acc_rows:
        spec = analysis.spec_from_name("{}-{}-w{}".format(r["dataset"], r["kind"], r["width"]))
        if (int(r["n_parameters"]), int(r["n_macs"])) != cost(spec):
            errors.append("{}: counts differ from the closed form".format(r["run"]))
    return errors


def snapshot_errors(rows, expected_rounds=3):
    """Every default model and batch size is present with the expected number of ordered rounds."""
    errors = []
    names = {s.name for s in DEFAULT_SPECS}
    seen = {(r["model"], int(r["batch"])): 0 for r in rows}
    for r in rows:
        seen[(r["model"], int(r["batch"]))] += 1
        v = [float(r[k]) for k in ("min_ms", "q1_ms", "median_ms", "q3_ms", "max_ms")]
        if v != sorted(v) or v[0] <= 0:
            errors.append("unordered statistics in {} batch {}".format(r["model"], r["batch"]))
    for name in names:
        for b in BATCHES:
            if seen.get((name, b)) != expected_rounds:
                errors.append("{} batch {}: {} rounds".format(name, b, seen.get((name, b), 0)))
    return errors


def results_table_md(agg, acc_rows):
    """README results table: one line per trained model, latency of its architecture."""
    lines = [TABLE_HEADER, "|" + "---|" * 3 + "---:|" * 6]
    for r in analysis.join_accuracy(agg, acc_rows):
        lines.append("| {} | {}-w{} | {} | {:,} | {:,} | {:.4f} | {:.4f} | {:.2f} | {:.2f} |".format(
            r["dataset"], r["kind"].upper(), r["width"], r["epochs"], int(r["n_parameters"]), int(r["n_macs"]),
            r["lat_b1_ms"], r["lat_b64_ms"], 100 * float(r["float_test_acc"]), 100 * float(r["ptq_test_acc"])))
    return "\n".join(lines)


def key_numbers(stats, agg):
    """Phrases that docs/analysis.md must contain, keyed by a short name."""
    out = {}
    for b in analysis.BATCHES:
        s = stats["per_batch"][str(b)]
        out["spearman_b{}".format(b)] = "Spearman {:.2f} with MACs and {:.2f} with parameters".format(
            s["spearman_vs_macs"], s["spearman_vs_params"])
        out["loglog_macs_b{}".format(b)] = "MACs: exponent {:.2f} (R² {:.2f})".format(
            s["loglog_vs_macs"]["exponent"], s["loglog_vs_macs"]["r2"])
        out["loglog_params_b{}".format(b)] = "parameters: exponent {:.2f} (R² {:.2f})".format(
            s["loglog_vs_params"]["exponent"], s["loglog_vs_params"]["r2"])
        out["affine_b{}".format(b)] = "intercept {:.3f} ms, slope {:.2f} ms per million MACs (R² {:.2f})".format(
            s["affine_vs_macs"]["intercept"], s["affine_vs_macs"]["slope"], s["affine_vs_macs"]["r2"])
    mlp = [agg[(m, 64)]["gmacs_per_s"] for m in sorted({m for m, _ in agg}) if "-mlp-" in m]
    cnn = [agg[(m, 64)]["gmacs_per_s"] for m in sorted({m for m, _ in agg}) if "-cnn-" in m]
    out["throughput_mlp"] = "{:.1f} to {:.1f} GMAC/s for the MLPs".format(min(mlp), max(mlp))
    out["throughput_cnn"] = "{:.1f} to {:.1f} GMAC/s for the CNNs".format(min(cnn), max(cnn))
    return out


def doc_errors(readme, analysis_md, env, agg, stats, acc_rows):
    """Problems found between the documents and the snapshot (empty list = consistent)."""
    errors = []
    version = "PyTorch {}".format(env["torch"])
    for label, text in (("README.md", readme), ("docs/analysis.md", analysis_md)):
        if version not in text:
            errors.append("{} does not name {}".format(label, version))
    for line in results_table_md(agg, acc_rows).splitlines():
        if line not in readme:
            errors.append("README table line missing: {}".format(line))
    for key, phrase in key_numbers(stats, agg).items():
        if phrase not in analysis_md:
            errors.append("docs/analysis.md lacks {!r} ({})".format(phrase, key))
    return errors
