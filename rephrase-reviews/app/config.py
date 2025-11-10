import os

# Model settings
MODEL_NAME = os.getenv("REPHRASE_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
MODEL_PATH = os.getenv("REPHRASE_MODEL_PATH", "/app/models/qwen2.5-0.5b-instruct")

# Optimal generation parameters (tested and verified)
MAX_INPUT_TOKENS = int(os.getenv("REPHRASE_MAX_INPUT_TOKENS", 512))
MAX_NEW_TOKENS = int(os.getenv("REPHRASE_MAX_NEW_TOKENS", 512))  # Increased to handle long reviews without truncation
# Optimal parameters for Qwen2.5-0.5B-Instruct rephrasing tasks (research-based, optimized for fact preservation)
# Research consensus: Temperature 0.4 (stricter), Top-p 0.8 (more focused), Top-k 30 (more focused), Repetition Penalty 1.15 (prevent rambling)
TEMPERATURE = float(os.getenv("REPHRASE_TEMPERATURE", 0.4))  # 0.4 for maximum fact preservation (research: lower = more deterministic)
TOP_P = float(os.getenv("REPHRASE_TOP_P", 0.8))  # 0.8 for more focused outputs (research: lower = less random additions)
TOP_K = int(os.getenv("REPHRASE_TOP_K", 30))  # 30 for more focused token selection (research: lower = fewer hallucinations)
REPETITION_PENALTY = float(os.getenv("REPHRASE_REPETITION_PENALTY", 1.15))  # 1.15 to prevent rambling and excessive additions

# Batch processing
MAX_BATCH_SIZE = int(os.getenv("REPHRASE_MAX_BATCH_SIZE", 32))

# vLLM GPU memory optimization
# For 0.5B model, we only need ~3-4GB total (model + KV cache)
# Default vLLM uses 90% of GPU memory - way too much for tiny models!
GPU_MEMORY_UTILIZATION = float(os.getenv("REPHRASE_GPU_MEMORY_UTILIZATION", 0.30))  # 30% = ~4.8GB on 16GB GPU (freed for highlights, m2m)

# FastText language detection
FASTTEXT_MODEL_PATH = os.getenv("FASTTEXT_MODEL_PATH", "/app/lid.176.ftz")

# Service metadata
SERVICE_TITLE = os.getenv("REPHRASE_SERVICE_TITLE", "Review Rephrasing Service")
SERVICE_VERSION = os.getenv("REPHRASE_SERVICE_VERSION", "2.0.0")
