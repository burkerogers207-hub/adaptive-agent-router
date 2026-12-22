.PHONY: install test benchmark ablation demo serve docker
install:
	pip install -e ".[dev]"
test:
	pytest -q
benchmark:
	python -m adaptive_agent_router.cli benchmark --n 2000
ablation:
	python -m adaptive_agent_router.cli ablation
demo:
	python -m adaptive_agent_router.cli demo
serve:
	uvicorn adaptive_agent_router.serving.app:app --host 0.0.0.0 --port 8000
docker:
	docker build -t adaptive-agent-router . && docker run --rm -p 8000:8000 adaptive-agent-router
