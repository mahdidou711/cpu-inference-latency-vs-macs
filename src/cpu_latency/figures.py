"""Showcase figures, drawn from the latency snapshot and the accuracy table only."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import matplotlib.ticker as mticker  # noqa: E402
import numpy as np  # noqa: E402

from . import analysis  # noqa: E402

COLORS = {"fashion-mnist": "#1f77b4", "cifar10": "#d95f02"}
MARKERS = {"mlp": "s", "cnn": "o"}
BATCHES = analysis.BATCHES
SAVE = {"dpi": 160, "metadata": {"Software": None}}


def _human(v):
    if v >= 1e6:
        return "{:g}M".format(v / 1e6)
    if v >= 1e3:
        return "{:g}k".format(v / 1e3)
    return "{:g}".format(v)


def _log_ticks(ax, axis="x"):
    """1-2-5 tick labels on a log axis, no minor labels (call after the limits are final)."""
    lo, hi = getattr(ax, "get_" + axis + "lim")()
    ticks = [m * 10.0 ** e for e in range(int(np.floor(np.log10(lo))) - 1, int(np.ceil(np.log10(hi))) + 1)
             for m in (1, 2, 5) if lo <= m * 10.0 ** e <= hi]
    getattr(ax, "set_" + axis + "ticks")(ticks)
    getattr(ax, axis + "axis").set_major_formatter(mticker.FuncFormatter(lambda v, _: _human(v)))
    getattr(ax, axis + "axis").set_minor_formatter(mticker.NullFormatter())


def _legend_handles():
    h = [plt.Line2D([], [], marker="o", ls="", color=c, markeredgecolor="black", label=k) for k, c in COLORS.items()]
    h += [plt.Line2D([], [], marker=m, ls="", color="white", markeredgecolor="black", label=k.upper())
          for k, m in MARKERS.items()]
    return h


def _env_note(env):
    return "{}, PyTorch {}, 1 thread, float32".format(env["cpu"].replace("13th Gen ", "").replace("Intel(R) Core(TM) ", "Intel Core "),
                                                     env["torch"])


def _spread_labels(ax, pts, x_label, min_gap):
    """Labels for points sharing one x: stacked at x_label, spaced by min_gap, with leader lines."""
    pts = sorted(pts, key=lambda p: p[1])
    ys = [p[1] for p in pts]
    for i in range(1, len(ys)):
        ys[i] = max(ys[i], ys[i - 1] + min_gap)
    shift = (np.mean([p[1] for p in pts]) - np.mean(ys))
    for (x, y, text), ly in zip(pts, ys):
        ax.annotate(text, (x, y), xytext=(x_label, ly + shift), textcoords="data", fontsize=7, va="center",
                    arrowprops={"arrowstyle": "-", "lw": 0.5, "color": "0.4"})


def accuracy_vs_latency(acc_rows, env, path):
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.6), sharey=True)
    for ax, b in zip(axes, BATCHES):
        groups = {}
        for r in acc_rows:
            x, y = r["lat_b{}_ms".format(b)], 100 * float(r["float_test_acc"])
            ax.scatter(x, y, s=55, c=COLORS[r["dataset"]], marker=MARKERS[r["kind"]],
                       edgecolors="black", linewidths=0.5, zorder=3)
            groups.setdefault(r["model"], []).append((x, y, "{}-w{}, {} ep".format(r["kind"], r["width"], r["epochs"])))
        for model, pts in groups.items():
            if len(pts) == 1:
                x, y, t = pts[0]
                left = model == "fashion-mnist-cnn-w1"
                ax.annotate(t, (x, y), textcoords="offset points", xytext=(-8 if left else 7, -3),
                            ha="right" if left else "left", fontsize=7)
            else:
                _spread_labels(ax, pts, pts[0][0] * 1.45, 2.4)
        ax.set_xscale("log")
        lo, hi = ax.get_xlim()
        ax.set_xlim(lo * 0.8, hi * 2.4)
        _log_ticks(ax, "x")
        ax.set_xlabel("Median CPU latency, batch {} (ms)".format(b))
        ax.set_title("Batch size {}".format(b), fontsize=11)
        ax.grid(True, which="both", alpha=0.3)
    axes[0].set_ylim(47, 95)
    axes[0].set_ylabel("Float test accuracy (%)")
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.02))
    fig.text(0.5, 0.012, _env_note(env) + ". Accuracy: short training runs, one seed.", ha="center", fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.09, 1, 1))
    fig.savefig(path, **SAVE)
    plt.close(fig)


def _model_points(agg, b):
    return sorted((e for (m, bb), e in agg.items() if bb == b), key=lambda e: e["macs"])


def _label(model):
    d, k, w = model.rsplit("-", 2)
    return "{}-{}".format(k, w) if d == "fashion-mnist" else "cifar-{}-{}".format(k, w)


def latency_vs_macs(agg, stats, env, path):
    fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), sharex="row")
    for col, b in enumerate(BATCHES):
        ents = _model_points(agg, b)
        s = stats["per_batch"][str(b)]
        for row, (key, xlabel, sp, fit) in enumerate((
                ("macs", "MACs per image", s["spearman_vs_macs"], s["loglog_vs_macs"]),
                ("params", "Parameters", s["spearman_vs_params"], s["loglog_vs_params"]))):
            ax = axes[row, col]
            xs, ys = np.array([e[key] for e in ents], float), np.array([e["median_ms"] for e in ents])
            lx, ly = np.log(xs), np.log(ys)
            slope, icpt = np.polyfit(lx, ly, 1)
            grid = np.geomspace(xs.min() * 0.8, xs.max() * 1.25, 50)
            ax.plot(grid, np.exp(icpt) * grid ** slope, "--", color="0.5", lw=1, zorder=1)
            for e in ents:
                d, k, _ = e["model"].rsplit("-", 2)
                ax.scatter(e[key], e["median_ms"], s=55, c=COLORS[d], marker=MARKERS[k], edgecolors="black",
                           linewidths=0.5, zorder=3)
                ax.annotate(_label(e["model"]), (e[key], e["median_ms"]), textcoords="offset points",
                            xytext=(6, -10), fontsize=7)
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.margins(x=0.12, y=0.15)
            _log_ticks(ax, "x")
            _log_ticks(ax, "y")
            ax.set_xlabel(xlabel + " (log scale)")
            ax.set_ylabel("Median latency (ms)")
            ax.set_title("Batch {}: Spearman {:.2f}, log-log exponent {:.2f}, $R^2$ = {:.2f}".format(
                b, sp, fit["exponent"], fit["r2"]), fontsize=9.5)
            ax.grid(True, which="both", alpha=0.3)
    fig.legend(handles=_legend_handles(), loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, 0.025))
    fig.text(0.5, 0.012, _env_note(env) + ". Dashed: least-squares power law in log-log space.", ha="center", fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    fig.savefig(path, **SAVE)
    plt.close(fig)


def throughput(agg, env, path):
    models = [e["model"] for e in _model_points(agg, 1)]
    x = np.arange(len(models))
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for i, (b, hatch) in enumerate(zip(BATCHES, ("", "//"))):
        vals = [agg[(m, b)]["gmacs_per_s"] for m in models]
        bars = ax.bar(x + (i - 0.5) * 0.38, vals, 0.38, hatch=hatch, label="batch {}".format(b),
                      color=[COLORS[m.rsplit("-", 2)[0]] for m in models], edgecolor="black", linewidth=0.6)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v + 0.3, "{:.1f}".format(v), ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([_label(m) for m in models])
    ax.set_ylabel("Throughput (GMAC/s)")
    ax.set_title("Effective throughput = MACs x batch / median latency", fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)
    handles = [plt.Rectangle((0, 0), 1, 1, fc="white", ec="black", hatch=h, label="batch {}".format(b))
               for b, h in zip(BATCHES, ("", "//"))]
    handles += [plt.Rectangle((0, 0), 1, 1, fc=c, ec="black", label=k) for k, c in COLORS.items()]
    ax.set_ylim(0, 29)
    ax.legend(handles=handles, fontsize=8, loc="upper right", ncol=2)
    fig.text(0.5, 0.012, _env_note(env), ha="center", fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, **SAVE)
    plt.close(fig)


def latency_spread(agg, env, path):
    models = [e["model"] for e in _model_points(agg, 1)]
    x = np.arange(len(models))
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharey=True)
    for ax, b in zip(axes, BATCHES):
        within = [100 * agg[(m, b)]["iqr_ms"] / agg[(m, b)]["median_ms"] for m in models]
        between = [100 * (agg[(m, b)]["round_max_ms"] - agg[(m, b)]["round_min_ms"]) / agg[(m, b)]["median_ms"]
                   for m in models]
        ax.bar(x - 0.19, within, 0.38, color="#4c78a8", edgecolor="black", linewidth=0.6, label="within a round: IQR / median")
        ax.bar(x + 0.19, between, 0.38, color="#f58518", edgecolor="black", linewidth=0.6,
               label="between rounds: (max - min) / median")
        ax.set_xticks(x)
        ax.set_xticklabels([_label(m) for m in models], rotation=30, ha="right", fontsize=8)
        ax.set_title("Batch size {}".format(b), fontsize=11)
        ax.grid(True, axis="y", alpha=0.3)
    axes[0].set_ylabel("Relative spread of the latency (%)")
    axes[0].legend(fontsize=7.5, loc="upper left")
    fig.text(0.5, 0.012, _env_note(env) + ". Rounds = independent re-measurements with a rebuilt model.", ha="center",
             fontsize=7, color="0.35")
    fig.tight_layout(rect=(0, 0.03, 1, 1))
    fig.savefig(path, **SAVE)
    plt.close(fig)


def params_vs_macs(agg, path):
    ents = _model_points(agg, 1)
    fig, ax = plt.subplots(figsize=(7.4, 5.2))
    xs = np.array([e["params"] for e in ents], float)
    grid = np.geomspace(xs.min() * 0.7, xs.max() * 1.5, 20)
    for ratio in (1, 5, 10):
        ax.plot(grid, ratio * grid, ":", color="0.6", lw=1)
        ax.annotate("MACs = {} x parameters".format(ratio), (grid[-1], ratio * grid[-1]), fontsize=7, color="0.4",
                    ha="right", va="bottom", rotation=0, xytext=(0, 3), textcoords="offset points")
    for e in ents:
        d, k, _ = e["model"].rsplit("-", 2)
        ax.scatter(e["params"], e["macs"], s=60, c=COLORS[d], marker=MARKERS[k], edgecolors="black", linewidths=0.5, zorder=3)
        ax.annotate(_label(e["model"]), (e["params"], e["macs"]), textcoords="offset points", xytext=(7, -3), fontsize=8)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(grid[0], grid[-1])
    _log_ticks(ax, "x")
    _log_ticks(ax, "y")
    ax.set_xlabel("Parameters (log scale)")
    ax.set_ylabel("MACs per image (log scale)")
    ax.set_title("Parameters and MACs are different cost measures", fontsize=10)
    ax.legend(handles=_legend_handles(), fontsize=8, loc="upper left")
    ax.grid(True, which="both", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, **SAVE)
    plt.close(fig)


def make_all(latency_dir, accuracy_csv, assets_dir):
    """Draw the five showcase figures from <latency_dir>/latency_measurements.csv and
    measurement_environment.json, and from the accuracy table ``accuracy_csv``."""
    latency_dir, assets_dir = Path(latency_dir), Path(assets_dir)
    assets_dir.mkdir(parents=True, exist_ok=True)
    agg = analysis.aggregate(analysis.read_csv(latency_dir / "latency_measurements.csv"))
    stats = analysis.analyze(agg)
    acc_rows = analysis.join_accuracy(agg, analysis.read_csv(accuracy_csv))
    env = json.loads((latency_dir / "measurement_environment.json").read_text())
    accuracy_vs_latency(acc_rows, env, assets_dir / "accuracy_vs_latency.png")
    latency_vs_macs(agg, stats, env, assets_dir / "latency_vs_macs.png")
    throughput(agg, env, assets_dir / "throughput_gmacs.png")
    latency_spread(agg, env, assets_dir / "latency_spread.png")
    params_vs_macs(agg, assets_dir / "params_vs_macs.png")
    return stats
