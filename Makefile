# cpu-inference-latency-vs-macs: targets all, test, bench, figures, clean.
# The interpreter can be overridden: make PYTHON=.venv/bin/python test
PYTHON ?= python3
export PYTHONPATH := $(CURDIR)/src
export MPLCONFIGDIR := $(CURDIR)/.mplconfig

.PHONY: all test clean

all: test

test:
	$(PYTHON) -m pytest -q

clean:
	rm -rf results .pytest_cache .mplconfig
	find . -name __pycache__ -type d -not -path './.venv/*' -prune -exec rm -rf {} +
