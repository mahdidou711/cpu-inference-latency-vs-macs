import csv

import pytest

from cpu_latency import bench
from cpu_latency.architectures import ModelSpec


def test_quantile_interpolates():
    v = [1.0, 2.0, 3.0, 4.0]
    assert bench.quantile(v, 0.0) == 1.0
    assert bench.quantile(v, 1.0) == 4.0
    assert bench.quantile(v, 0.5) == 2.5
    assert bench.quantile(v, 0.25) == pytest.approx(1.75)


def test_summarize_units_and_order():
    s = bench.summarize([1_000_000, 2_000_000, 3_000_000, 4_000_000, 5_000_000])
    assert s["median_ms"] == 3.0 and s["min_ms"] == 1.0 and s["max_ms"] == 5.0
    assert s["iqr_ms"] == pytest.approx(s["q3_ms"] - s["q1_ms"])
    assert s["repeats"] == 5


def test_quick_run_invariants_and_files(tmp_path):
    specs = (ModelSpec("fashion-mnist", "mlp", 1), ModelSpec("cifar10", "cnn", 1))
    rows = bench.run(specs, batch_sizes=(1, 4), rounds=2, scale=0.01, verbose=False)
    assert len(rows) == 2 * len(specs) * 2
    for r in rows:
        assert 0 < r["min_ms"] <= r["q1_ms"] <= r["median_ms"] <= r["q3_ms"] <= r["max_ms"]
        assert r["iqr_ms"] == pytest.approx(r["q3_ms"] - r["q1_ms"])
        assert r["repeats"] >= 5
    out = tmp_path / "lat.csv"
    bench.write_rows(rows, out)
    with out.open(newline="") as f:
        back = list(csv.DictReader(f))
    assert list(back[0]) == bench.FIELDS and len(back) == len(rows)
    env = bench.environment()
    assert env["torch_threads"] == 1 and env["dtype"] == "float32"
    bench.write_environment(env, tmp_path / "env.json")
    assert (tmp_path / "env.json").stat().st_size > 50
