PYTHON = .venv/bin/python
PYTEST = .venv/bin/pytest

.PHONY: install test lint validate-data run-research dashboard

install:
	$(PYTHON) -m pip install -e ".[dev,research]"

test:
	$(PYTEST)

lint:
	.venv/bin/ruff check src tests

dashboard:
	.venv/bin/streamlit run src/indiquant/reporting/streamlit_app.py
