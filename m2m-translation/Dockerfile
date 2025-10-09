FROM nvidia/cuda:11.8.0-cudnn8-devel-ubuntu22.04 AS builder

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    HF_HOME=/tmp/huggingface \
    TRANSFORMERS_CACHE=/tmp/huggingface

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    python3.10-dev \
    python3.10-venv \
    python3-pip \
    build-essential \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.10 /usr/bin/python

RUN pip install --no-cache-dir --upgrade pip && \
    python -m venv /opt/venv

ENV PATH="/opt/venv/bin:$PATH"

COPY requirements-gpu.txt .
RUN pip install --no-cache-dir -r requirements-gpu.txt

RUN mkdir -p /models && \
    python -c "from transformers import AutoTokenizer, AutoModelForSeq2SeqLM; \
    print('Downloading m2m100_1.2B...'); \
    tokenizer = AutoTokenizer.from_pretrained('facebook/m2m100_1.2B', cache_dir='/tmp/hf_cache'); \
    model = AutoModelForSeq2SeqLM.from_pretrained('facebook/m2m100_1.2B', cache_dir='/tmp/hf_cache'); \
    tokenizer.save_pretrained('/models/m2m100_1.2B'); \
    model.save_pretrained('/models/m2m100_1.2B', safe_serialization=True); \
    del model, tokenizer; \
    print('Downloading marefa-mt-en-ar...'); \
    tokenizer = AutoTokenizer.from_pretrained('marefa-nlp/marefa-mt-en-ar', cache_dir='/tmp/hf_cache'); \
    model = AutoModelForSeq2SeqLM.from_pretrained('marefa-nlp/marefa-mt-en-ar', cache_dir='/tmp/hf_cache'); \
    tokenizer.save_pretrained('/models/marefa-mt-en-ar'); \
    model.save_pretrained('/models/marefa-mt-en-ar', safe_serialization=True); \
    print('Models downloaded successfully')" && \
    find /models -type f \( -name "*.bin" -o -name "pytorch_model*.bin" \) -delete && \
    find /models -type f -name "training_args.bin" -delete && \
    rm -rf /tmp/hf_cache /tmp/huggingface ~/.cache /root/.cache /var/tmp/* /tmp/*

FROM nvidia/cuda:11.8.0-cudnn8-runtime-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /app
ENV PYTHONPATH=/app

RUN apt-get update && apt-get install -y --no-install-recommends \
    python3.10 \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && ln -s /usr/bin/python3.10 /usr/bin/python \
    && apt-get clean && \
    rm -rf /var/cache/apt/* /tmp/* /var/tmp/* /usr/share/doc /usr/share/man

COPY --from=builder /opt/venv /opt/venv
COPY --from=builder /models /app/models
ENV PATH="/opt/venv/bin:$PATH"

COPY app/ ./app/

RUN find /opt/venv -type d \( -name "__pycache__" -o -name "tests" -o -name "test" \) -exec rm -rf {} + 2>/dev/null || true && \
    find /opt/venv -type f \( -name "*.pyc" -o -name "*.pyo" \) -delete 2>/dev/null || true && \
    find /opt/venv/lib -type f -name "*.so" -exec strip --strip-unneeded {} \; 2>/dev/null || true && \
    find /app/models -type f \( -name "*.bin" -o -name "pytorch_model*.bin" -o -name "training_args.bin" \) -delete 2>/dev/null || true && \
    find /app/models -type f -name "optimizer.pt" -delete 2>/dev/null || true && \
    find . -type d -name "__pycache__" -exec rm -rf {} + 2>/dev/null || true && \
    rm -rf /root/.cache /tmp/* /var/tmp/* /usr/share/doc /usr/share/man

EXPOSE 8000

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--workers", "1", "--timeout-keep-alive", "30", "--timeout-graceful-shutdown", "30", "--limit-concurrency", "1000", "--limit-max-requests", "10000"]
