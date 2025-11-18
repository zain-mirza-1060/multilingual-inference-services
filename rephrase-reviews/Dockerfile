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

# Download and cache the Qwen model
RUN python -c "from pathlib import Path; from transformers import AutoTokenizer, AutoModelForCausalLM; model_id = 'Qwen/Qwen2.5-0.5B-Instruct'; target_dir = Path('/app/models/qwen2.5-0.5b-instruct'); target_dir.mkdir(parents=True, exist_ok=True); print('Downloading tokenizer...'); AutoTokenizer.from_pretrained(model_id).save_pretrained(target_dir); print('Downloading model...'); AutoModelForCausalLM.from_pretrained(model_id).save_pretrained(target_dir); print('Model cached successfully!');"

# Download FastText LID model
RUN wget -O /app/lid.176.ftz https://dl.fbaipublicfiles.com/fasttext/supervised-models/lid.176.ftz

ENV REPHRASE_MODEL_PATH=/app/models/qwen2.5-0.5b-instruct
ENV REPHRASE_MODEL_TYPE=qwen
ENV REPHRASE_GPU_MEMORY_UTILIZATION=0.30

EXPOSE 8010

CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8010"]
