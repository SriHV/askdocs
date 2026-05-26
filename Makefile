.PHONY: install dev test run lint format ci docker-build docker-run clean

install:
	pip install -r requirements.txt

dev: install
	cp -n .env.example .env || true
	@echo "Now edit .env to add your OPENAI_API_KEY, then run: make run"

run:
	uvicorn app.main:app --reload

test:
	pytest -q

lint:
	ruff check app tests
	ruff format --check app tests

format:
	ruff format app tests
	ruff check --fix app tests

ci: lint test

docker-build:
	docker build -t askdocs .

docker-run:
	docker run --rm -p 8000:8000 --env-file .env -v $(PWD)/data:/app/data askdocs

clean:
	rm -rf data __pycache__ .pytest_cache app/__pycache__ tests/__pycache__ .ruff_cache
