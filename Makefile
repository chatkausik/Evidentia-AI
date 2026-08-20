.DEFAULT_GOAL := help
UV := uv

.PHONY: help install test test-unit test-integration lint fmt typecheck check api web eval-retrieval eval-ablation clean

help: ## Show available targets
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "\033[36m%-18s\033[0m %s\n", $$1, $$2}'

install: ## Sync dependencies
	$(UV) sync

test: ## Run the full test suite (no live provider calls)
	$(UV) run pytest

test-unit: ## Run unit tests only
	$(UV) run pytest tests/unit

test-integration: ## Run integration tests only
	$(UV) run pytest tests/integration -m integration

lint: ## Lint
	$(UV) run ruff check src tests

fmt: ## Format and autofix
	$(UV) run ruff format src tests
	$(UV) run ruff check --fix src tests

typecheck: ## Static types
	$(UV) run mypy src

check: lint typecheck test ## Lint + types + tests

api: ## Run the API locally on :8100
	$(UV) run uvicorn evidentia.api.app:app --reload --port 8100

web: ## Run the Research Studio on :3100 (needs `make api` in another shell)
	cd apps/web && npm run dev

eval-retrieval: ## Retrieval quality gate: Recall@10 > 0.85
	$(UV) run evidentia eval retrieval

eval-ablation: ## Pipeline ablation ladder (§24)
	$(UV) run evidentia eval ablation

clean: ## Remove caches and build artifacts
	rm -rf .pytest_cache .ruff_cache .mypy_cache dist build
	find . -type d -name __pycache__ -not -path "./.venv/*" -exec rm -rf {} +
