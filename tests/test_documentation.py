import json
from pathlib import Path

from cpu_latency import analysis, consistency

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"


def _load():
    agg = analysis.aggregate(analysis.read_csv(DATA / "latency_measurements.csv"))
    env = json.loads((DATA / "measurement_environment.json").read_text())
    acc = analysis.read_csv(DATA / "accuracy_runs.csv")
    return agg, analysis.analyze(agg), env, acc


def test_readme_and_analysis_quote_the_snapshot():
    agg, stats, env, acc = _load()
    errors = consistency.doc_errors((ROOT / "README.md").read_text(), (ROOT / "docs" / "analysis.md").read_text(),
                                    env, agg, stats, acc)
    assert errors == []


def test_readme_names_the_host_and_links_licence_files():
    readme = (ROOT / "README.md").read_text()
    assert "Intel Core i5-1335U (x86-64)" in readme
    for name in ("LICENSE", "NOTICE"):
        assert "({})".format(name) in readme and (ROOT / name).is_file()


def test_notice_versions_match_requirements():
    notice, req = (ROOT / "NOTICE").read_text(), (ROOT / "requirements.txt").read_text()
    for line in req.splitlines():
        if "==" in line:
            name, version = line.split("==")
            assert version in notice, name
