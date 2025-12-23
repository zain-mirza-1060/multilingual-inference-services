FROM nvidia/cuda:12.1.1-devel-ubuntu22.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    CUDA_VISIBLE_DEVICES=0

# Install Python 3.11 and system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
    software-properties-common \
    && add-apt-repository ppa:deadsnakes/ppa \
    && apt-get update && apt-get install -y --no-install-recommends \
    python3.11 \
    python3.11-dev \
    python3.11-distutils \
    python3-pip \
    build-essential \
    curl \
    wget \
    && rm -rf /var/lib/apt/lists/*

# Set python3.11 as default
RUN update-alternatives --install /usr/bin/python3 python3 /usr/bin/python3.11 1
RUN update-alternatives --install /usr/bin/python python /usr/bin/python3.11 1

WORKDIR /app

# Upgrade pip early
RUN pip install --no-cache-dir --upgrade pip setuptools wheel

# Install PyTorch with CUDA 12.1 wheels
RUN pip install --no-cache-dir --index-url https://download.pytorch.org/whl/cu121 \
    torch==2.1.2 torchvision==0.16.2 torchaudio==2.1.2

COPY requirements.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

COPY app ./app
RUN mkdir -p /app/models

# Download and cache the configured model snapshot.
# Default pinned to 0.5B for shared-GPU environments.
ARG HIGHLIGHTS_MODEL_ID=Qwen/Qwen2.5-0.5B-Instruct
RUN python -c "from huggingface_hub import snapshot_download; model_id='${HIGHLIGHTS_MODEL_ID}'; print(f'Downloading {model_id}...'); snapshot_download(repo_id=model_id, local_dir='/app/models/highlights-model', local_dir_use_symlinks=False); print('Model cached successfully!')"

ENV HIGHLIGHTS_MODEL_NAME=${HIGHLIGHTS_MODEL_ID}
ENV HIGHLIGHTS_MODEL_PATH=/app/models/highlights-model
ENV HIGHLIGHTS_GPU_MEMORY_UTILIZATION=0.20
ENV HIGHLIGHTS_MAX_CONCURRENT=10

EXPOSE 8011

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8011"]
