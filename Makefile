PY ?= $(shell if [ -x .venv/bin/python ]; then echo .venv/bin/python; else echo python; fi)

.PHONY: install lint test fixtures pipeline tcia clean

install:
	$(PY) -m pip install -e ".[dev]"

lint:
	$(PY) -m ruff check .

test:
	$(PY) -m pytest --cov=dicomvolumeqc --cov-report=term-missing --cov-fail-under=85 -q

fixtures:
	$(PY) -m dicomvolumeqc.cli fixtures --out data/fixtures

pipeline:
	$(PY) -m dicomvolumeqc.cli run-all --out data/fixtures --reports reports --export export

# Real scans from The Cancer Imaging Archive: about 1.2 GB to download, 5 GB on disk.
tcia:
	$(PY) scripts/fetch_tcia.py cptac
	$(PY) scripts/fetch_tcia.py phi
	for s in cptac phi; do $(PY) -m dicomvolumeqc.cli deid --input data/tcia/$$s --out data/tcia_deid/$$s \
		--crosswalk reports/tcia/$$s/deid_crosswalk.csv --reports reports/tcia/$$s || exit 1; done
	$(PY) scripts/score_deid.py
	$(PY) -m dicomvolumeqc.cli export --input data/tcia_deid/cptac --out export_tcia \
		--reports reports/tcia/cptac --json > reports/tcia/cptac/export.json
	$(PY) scripts/tcia_report.py reports/tcia/cptac/export.json

clean:
	rm -rf data/fixtures export .pytest_cache .ruff_cache .coverage htmlcov
	find . -type d -name __pycache__ -prune -exec rm -rf {} +
