"""Configuration for Property AI Highlights inference service."""
import os


def _get_bool(name: str, default: bool) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


# Model settings
# Default stays on 0.5B to fit constrained/shared GPU budgets.
MODEL_NAME = os.getenv("HIGHLIGHTS_MODEL_NAME", "Qwen/Qwen2.5-0.5B-Instruct")
MODEL_PATH = os.getenv("HIGHLIGHTS_MODEL_PATH", "/app/models/highlights-model")

# Generation parameters (optimized for short deterministic snippets + retries)
MAX_INPUT_TOKENS = int(os.getenv("HIGHLIGHTS_MAX_INPUT_TOKENS", 1024))
MAX_NEW_TOKENS = int(os.getenv("HIGHLIGHTS_MAX_NEW_TOKENS", 128))  # Short snippets
MIN_NEW_TOKENS = int(os.getenv("HIGHLIGHTS_MIN_NEW_TOKENS", 24))  # ~20-28 words so model can't stop too early
NO_REPEAT_NGRAM_SIZE = int(os.getenv("HIGHLIGHTS_NO_REPEAT_NGRAM_SIZE", 4))  # Reduce repetitive loops on CPU decode
TEMPERATURE = float(os.getenv("HIGHLIGHTS_TEMPERATURE", 0.3))  # Lower for more deterministic JSON
TOP_P = float(os.getenv("HIGHLIGHTS_TOP_P", 0.9))
TOP_K = int(os.getenv("HIGHLIGHTS_TOP_K", 50))
REPETITION_PENALTY = float(os.getenv("HIGHLIGHTS_REPETITION_PENALTY", 1.1))

# vLLM GPU memory optimization
# On a 16GB shared node with rephrase (30%) and m2m, ~2.98 GB free at startup.
# 15% (2.21 GB) is the stable shared-node default.
GPU_MEMORY_UTILIZATION = float(os.getenv("HIGHLIGHTS_GPU_MEMORY_UTILIZATION", 0.15))

# Reduce max_model_len from vLLM default (32768) to cut KV cache memory.
# Highlights use ~1K input + 128 output; 4K is usually enough and safer on shared T4.
MAX_MODEL_LEN = int(os.getenv("HIGHLIGHTS_MAX_MODEL_LEN", 4096))

# Disable torch.compile/cudagraph initialization spikes by default for shared T4 stability.
ENFORCE_EAGER = _get_bool("HIGHLIGHTS_ENFORCE_EAGER", True)

# Concurrency control
MAX_CONCURRENT_REQUESTS = int(os.getenv("HIGHLIGHTS_MAX_CONCURRENT", 10))

# Timeouts
REQUEST_TIMEOUT = float(os.getenv("HIGHLIGHTS_REQUEST_TIMEOUT", 60.0))

# Service metadata
SERVICE_TITLE = os.getenv("HIGHLIGHTS_SERVICE_TITLE", "Property AI Highlights Service")
SERVICE_VERSION = os.getenv("HIGHLIGHTS_SERVICE_VERSION", "1.0.0")
