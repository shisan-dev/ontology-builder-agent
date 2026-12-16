PYTHON := ../.venv/bin/python
PYTEST := ../.venv/bin/pytest

.PHONY: web mcp test

web:
	PYTHONPATH=. $(PYTHON) -m ontology_builder.web.app

mcp:
	PYTHONPATH=. $(PYTHON) -m ontology_builder.mcp.server

test:
	PYTHONPATH=. $(PYTEST) -v
