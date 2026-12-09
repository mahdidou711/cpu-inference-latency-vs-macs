import json
from pathlib import Path

from cpu_latency import analysis, consistency, figures

DATA = Path(__file__).resolve().parent.parent / "data"


def test_accuracy_table_counts_match_closed_form():
    rows = analysis.read_csv(DATA / "accuracy_runs.csv")
    assert len(rows) == 9
    assert consistency.accuracy_errors(rows) == []


def test_snapshot_is_complete_and_ordered():
    rows = analysis.read_csv(DATA / "latency_measurements.csv")
    assert consistency.snapshot_errors(rows) == []


def test_snapshot_environment_is_single_threaded_float32():
    env = json.loads((DATA / "measurement_environment.json").read_text())
    assert env["torch_threads"] == 1 and env["torch_interop_threads"] == 1
    assert env["dtype"] == "float32" and env["torch"] and env["cpu"]


def test_every_trained_model_has_a_measured_latency():
    agg = analysis.aggregate(analysis.read_csv(DATA / "latency_measurements.csv"))
    rows = analysis.join_accuracy(agg, analysis.read_csv(DATA / "accuracy_runs.csv"))
    assert all(r["lat_b1_ms"] > 0 and r["lat_b64_ms"] > r["lat_b1_ms"] for r in rows)


def test_snapshot_supports_the_macs_ranking():
    agg = analysis.aggregate(analysis.read_csv(DATA / "latency_measurements.csv"))
    stats = analysis.analyze(agg)
    for b in ("1", "64"):
        s = stats["per_batch"][b]
        assert s["spearman_vs_macs"] > s["spearman_vs_params"]
        assert s["loglog_vs_macs"]["r2"] > s["loglog_vs_params"]["r2"]


def test_figures_are_drawn(tmp_path):
    figures.make_all(DATA, DATA / "accuracy_runs.csv", tmp_path)
    names = {"accuracy_vs_latency", "latency_vs_macs", "throughput_gmacs", "latency_spread", "params_vs_macs"}
    assert {p.stem for p in tmp_path.glob("*.png")} == names
    assert all(p.stat().st_size > 20_000 for p in tmp_path.glob("*.png"))
