# `make check` runs what CI runs; `make e2e` adds real Hub data (tests/e2e, ~80 MB, reused from artifacts/e2e).

RUN = uv run

.PHONY: sync format check test e2e docs build check-tag

sync:
	uv sync --group dev

format:
	$(RUN) ruff check --fix .
	$(RUN) ruff format .

check:
	$(RUN) ruff check .
	$(RUN) ruff format --check .
	$(RUN) ty check
	$(RUN) python scripts/maintenance/render_docs.py --check
	$(RUN) pytest -q

test:  # pass pytest options with ARGS, e.g. make test ARGS='-m "not slow"'
	$(RUN) pytest -q $(ARGS)

e2e:
	$(RUN) pytest -q tests/e2e --e2e

docs:
	$(RUN) python scripts/maintenance/render_docs.py

build:
	rm -rf dist
	uv build

check-tag:  # the release tag is v<the package version>
	test "$(TAG)" = "v$$($(RUN) python -c 'import epishelf; print(epishelf.__version__)')" || { echo "tag $(TAG) is not the package version"; exit 1; }
