.PHONY: install install-dev install-training test lint format clean

install:
	pip install -e .

install-dev:
	pip install -e ".[dev]"

install-training:
	pip install -e ".[training]"
	pip install -r training/requirements.txt

test:
	pytest tests/ -v --tb=short

test-cov:
	pytest tests/ -v --cov=livekit.plugins.lsd_detector --cov-report=term-missing

lint:
	ruff check livekit/ tests/

format:
	ruff format livekit/ tests/

# Training pipeline
train:
	cd training && python train.py \
		--config configs/multitask_lora.yaml \
		--train-data data/merged_train.jsonl \
		--eval-data data/merged_eval.jsonl

evaluate:
	cd training && python evaluate.py \
		--model checkpoints/lsd-detector-indic/best \
		--eval-data data/merged_eval.jsonl \
		--output results/eval_results.json

export-onnx:
	cd training && python export_onnx.py \
		--checkpoint checkpoints/lsd-detector-indic/best \
		--output export/model.onnx \
		--config configs/export.yaml

quantize:
	cd training && python quantize_onnx.py \
		--input export/model.onnx \
		--output export/model_q8.onnx

# Benchmarks
bench-latency:
	python benchmarks/bench_latency.py \
		--model training/export/model_q8.onnx \
		--output benchmarks/results_latency.json

bench-accuracy:
	python benchmarks/bench_accuracy.py \
		--model training/export/model_q8.onnx \
		--eval-data training/data/merged_eval.jsonl \
		--output benchmarks/results_accuracy.json

bench-codemix:
	python benchmarks/bench_codemix.py \
		--model training/export/model_q8.onnx \
		--output benchmarks/results_codemix.json

bench-all: bench-latency bench-accuracy bench-codemix

# Full pipeline
pipeline: train evaluate export-onnx quantize bench-all

clean:
	rm -rf build/ dist/ *.egg-info/ .pytest_cache/ __pycache__/
	find . -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true
	find . -name "*.pyc" -delete 2>/dev/null || true
