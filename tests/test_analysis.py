import pytest

from cpu_latency import analysis
from cpu_latency.architectures import ModelSpec, cost


def test_ranks_average_ties():
    assert list(analysis.ranks([3, 1, 1, 2])) == [3.0, 0.5, 0.5, 2.0]


def test_spearman_monotone_and_reversed():
    assert analysis.spearman([1, 2, 3, 4], [10, 20, 35, 90]) == pytest.approx(1.0)
    assert analysis.spearman([1, 2, 3, 4], [9, 7, 3, 1]) == pytest.approx(-1.0)


def test_loglog_fit_recovers_power_law():
    x = [1.0, 10.0, 100.0, 1000.0]
    fit = analysis.loglog_fit(x, [3.0 * v ** 1.5 for v in x])
    assert fit["exponent"] == pytest.approx(1.5) and fit["r2"] == pytest.approx(1.0)


def test_affine_fit_recovers_line():
    fit = analysis.affine_fit([0, 1, 2, 3], [0.5, 2.5, 4.5, 6.5])
    assert fit["intercept"] == pytest.approx(0.5) and fit["slope"] == pytest.approx(2.0)
    assert fit["r2"] == pytest.approx(1.0)


def test_spec_from_name_roundtrip():
    for spec in (ModelSpec("cifar10", "cnn", 2), ModelSpec("fashion-mnist", "mlp", 1)):
        assert analysis.spec_from_name(spec.name) == spec


def _rows(model, batch, medians, iqrs):
    return [{"model": model, "batch": str(batch), "round": str(i), "median_ms": str(m), "iqr_ms": str(q)}
            for i, (m, q) in enumerate(zip(medians, iqrs))]


def test_aggregate_uses_median_of_rounds_and_throughput():
    rows = _rows("fashion-mnist-mlp-w1", 64, [0.2, 0.1, 0.4], [0.01, 0.03, 0.02])
    e = analysis.aggregate(rows)[("fashion-mnist-mlp-w1", 64)]
    assert e["median_ms"] == 0.2 and e["iqr_ms"] == 0.02
    assert (e["round_min_ms"], e["round_max_ms"]) == (0.1, 0.4)
    assert e["per_image_ms"] == pytest.approx(0.2 / 64)
    macs = cost(ModelSpec("fashion-mnist", "mlp", 1))[1]
    assert e["gmacs_per_s"] == pytest.approx(macs * 64 / 0.2 / 1e6)


def test_analyze_perfect_macs_ranking():
    rows = []
    for spec, lat in ((ModelSpec("fashion-mnist", "mlp", 1), 1.0), (ModelSpec("fashion-mnist", "cnn", 1), 3.0),
                      (ModelSpec("cifar10", "cnn", 2), 9.0)):
        rows += _rows(spec.name, 1, [lat], [0.0]) + _rows(spec.name, 64, [lat * 10], [0.0])
    res = analysis.analyze(analysis.aggregate(rows))
    assert res["n_models"] == 3
    assert res["per_batch"]["1"]["spearman_vs_macs"] == pytest.approx(1.0)
