# All targets run through uv with the locked environment (Python 3.12).
UV_RUN := uv run --frozen
# Offline by default: any uncached SEC, GLEIF, or Wikidata request fails instead of leaving
# the machine. Only `make data` reaches the network.
OFFLINE := ASOFKIT_OFFLINE=1 TERRITORY_OFFLINE=1

.PHONY: sync lint format format-check lock-check test universe messy pipeline results card data ci

sync:
	uv sync --locked

lint:
	$(UV_RUN) ruff check .

format:
	$(UV_RUN) ruff format .

format-check:
	$(UV_RUN) ruff format --check .

# uv.lock agrees with pyproject.toml (no resolution, no network).
lock-check:
	uv lock --locked --offline

# Property tests use the derandomized "ci" Hypothesis profile (conftest.py).
test:
	$(OFFLINE) $(UV_RUN) pytest

# Network: fetch Wikidata, SEC (2 requests per second), and GLEIF (0.8 per second) into
# cache/, then write derived tables to data/public. Add REFRESH=1 to refetch.
data:
	$(UV_RUN) python -m territory.universe.build $(if $(REFRESH),--refresh,)
	$(OFFLINE) $(UV_RUN) python -m territory.universe.unify

# Offline steps on committed data.
universe:
	$(OFFLINE) $(UV_RUN) python -m territory.universe.unify

messy:
	$(OFFLINE) $(UV_RUN) python -m territory.messy.generate

pipeline:
	$(OFFLINE) $(UV_RUN) python -m territory.pipeline

# Runs the pipeline, then writes RESULTS.md, the README block, exports/, and site/.
results:
	$(OFFLINE) $(UV_RUN) python -m territory.results

# Resolve one typed name, e.g. make card NAME="Caterpilar Inc" COUNTRY=US
card:
ifndef NAME
	$(error usage: make card NAME="Caterpilar Inc" [COUNTRY=US])
endif
	$(OFFLINE) $(UV_RUN) python -m territory.card "$(NAME)" --country "$(COUNTRY)"

ci: lint format-check lock-check test
