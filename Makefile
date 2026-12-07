.PHONY: run seed test lint eval

run:
	uvicorn app.api:app --reload

seed:
	python scripts/seed_demo.py

test:
	pytest -q

lint:
	ruff check .

eval:
	python -m evaluation.retrieval_ablation
	python -m evaluation.sensor_fault_eval
	python -m evaluation.injection_eval
