# cpu-inference-latency-vs-macs: targets all, test, bench, figures, clean.
# The interpreter can be overridden: make PYTHON=.venv/bin/python test
PYTHON ?= python3
export PYTHONPATH := $(CURDIR)/src
export MPLCONFIGDIR := $(CURDIR)/.mplconfig

.PHONY: all test bench figures clean

all: test figures

test:
	$(PYTHON) -m pytest -q

# Showcase figures in assets/ from a latency snapshot (default: the committed data/).
# After make bench: make figures DATA=results ASSETS=results/assets
DATA ?= data
ASSETS ?= assets
figures:
	$(PYTHON) scripts/run_benchmark.py figures --data $(DATA) --assets $(ASSETS)

# Re-measure CPU latency into results/ (ignored by Git). Takes a few minutes.
bench:
	$(PYTHON) scripts/run_benchmark.py bench --out results

clean:
	rm -rf results .pytest_cache .mplconfig
	find . -name __pycache__ -type d -not -path './.venv/*' -prune -exec rm -rf {} +
