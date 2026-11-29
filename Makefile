# Everyday commands. The same checks run in CI (.github/workflows/tests.yml).
PY ?= python

.PHONY: install lint format test test-fast golden golden-exact coverage clean

install:            ## editable install with every optional part used by the tests
	$(PY) -m pip install -e ".[hybrid,bench,dev]"
	pre-commit install || true

lint:               ## ruff lint + format check
	ruff check .
	ruff format --check .

format:             ## apply ruff fixes and formatting
	ruff check --fix .
	ruff format .

test-fast:          ## everything but the slow readers and trainings (~8 min on 2 vCPU)
	$(PY) -m pytest -q -m "not slow"

test:               ## the whole suite (~25 min on 2 vCPU)
	$(PY) -m pytest -q

golden:             ## golden outputs within 1e-3 mV (any machine)
	$(PY) -m pytest -q tests/test_golden.py

golden-exact:       ## golden outputs md5-exact (the check for speed-ups and clean-ups)
	ECGDIG_GOLDEN_EXACT=1 $(PY) -m pytest -q tests/test_golden.py

coverage:           ## line coverage of every package, with the missing lines
	$(PY) -m pytest -q --cov --cov-report=term-missing

clean:
	rm -rf .pytest_cache .ruff_cache .coverage .coverage.* cov.md
	find . -name __pycache__ -type d -prune -exec rm -rf {} +
