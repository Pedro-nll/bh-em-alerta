.PHONY: train test serve
PYTHON ?= python3
train:
	$(PYTHON) src/pipeline.py --through 2026-08
test:
	$(PYTHON) -m pytest --cov=src --cov-report=term-missing --cov-report=json:reports/coverage-unitaria.json --junitxml=reports/pytest.xml
	node tests/engine.test.js
serve:
	$(PYTHON) -m http.server 8080 --directory web
