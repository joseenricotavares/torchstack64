.PHONY: check lint types test

# The same commands as the workflow: a green `make check` and a green CI are the same claim.
check: lint types test

lint:
	ruff check .
	ruff format --check .

types:
	mypy src/torchstack64

test:
	pytest --cov=torchstack64 --cov-report=term-missing --cov-fail-under=80
