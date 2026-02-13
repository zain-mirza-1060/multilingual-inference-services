# CN Models: Multilingual AI Inference Microservices

> Containerized FastAPI services for translation, review rephrasing and property highlights, with GPU/CPU paths and CI/CD to EKS.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-009688?logo=fastapi&logoColor=white)
![Transformers](https://img.shields.io/badge/Transformers-Hugging%20Face-FFD21E?logo=huggingface&logoColor=black)
![vLLM](https://img.shields.io/badge/vLLM-GPU%20serving-4B8BBE)
![CTranslate2](https://img.shields.io/badge/CTranslate2-optimized-orange)
![Docker](https://img.shields.io/badge/Docker-2496ED?logo=docker&logoColor=white)
![CircleCI](https://img.shields.io/badge/CircleCI-343434?logo=circleci&logoColor=white)
![AWS EKS](https://img.shields.io/badge/AWS-ECR%20%7C%20EKS-FF9900?logo=amazonaws&logoColor=white)
![pytest](https://img.shields.io/badge/pytest-0A9EDC?logo=pytest&logoColor=white)

## Overview

CN Models is a monorepo of five independent FastAPI model-serving microservices. Three of them serve M2M100 translation in different flavors (standard, live/low-latency, and a CTranslate2-optimized 418M build). The other two serve Qwen2.5-0.5B-Instruct for multilingual review rephrasing and for generating short, guest-facing property highlight snippets.

Each service is self-contained, with its own configuration, model wrapper, Dockerfiles and compose files. GPU deployments use vLLM on CUDA, and CPU deployments fall back to Hugging Face transformers. A CircleCI pipeline builds each image, pushes it to Amazon ECR and rolls it out to Kubernetes on EKS depending on the branch.

## Features

- **Multilingual translation:** M2M100-based single (`/translate`) and batch (`/translate_batch`) endpoints covering 100+ languages, with background model preloading.
- **Optimized variants:** A live translation service tuned for low latency, and a CTranslate2 build of M2M100 418M for faster inference.
- **Resilience layer:** Rate limiter with request queue, LRU translation cache, circuit breaker and request timeout handling.
- **Long-text handling:** Long inputs are split into chunks and translated in parallel workers.
- **Observability endpoints:** `/health`, `/stats`, `/metrics`, `/queue-status`, `/device` and `/languages` on the translation services.
- **Review rephrasing:** Single (`/rephrase`) and batch (`/batch`, up to 128 texts) rephrasing with Qwen2.5, with optional fastText language detection when no language is supplied.
- **Property highlights:** Generates short highlight snippets from review aspects (liked or concern), with semaphore-based concurrency control and request timeouts. Single and batch (up to 50 items) endpoints.
- **Snippet validation and retry:** Output is checked for schema, length, digits and second-person wording, and generation is retried on failure.
- **GPU and CPU deployment:** vLLM on CUDA GPUs with a transformers CPU fallback, separate Dockerfiles and compose files for each mode.
- **CI/CD:** CircleCI matrix builds per service, image push to ECR and Kubernetes deployment updates on EKS by branch.
- **Automated tests:** pytest suites covering API, model and utility code.

## Architecture

Each top-level folder is an independent FastAPI service. The translation services wrap M2M100 (transformers or CTranslate2) with an in-memory cache, rate limiter and circuit breaker. The rephrase and highlights services serve Qwen2.5-0.5B-Instruct through vLLM on GPU or transformers on CPU, and the highlights service adds a validator with retry. Configuration comes from environment variables.

```mermaid
flowchart LR
    subgraph sg1["Client"]
        n_client["API clients / cron jobs"]
    end
    subgraph sg2["Backend"]
        n_translate_svc["Translation services (m2m, live, ctranslate2)"]
        n_rephrase_svc["Rephrase Reviews service"]
        n_highlights_svc["Property Highlights service"]
        n_m2m_model["M2M100 model"]
        n_qwen_model["Qwen2.5-0.5B-Instruct (vLLM/transformers)"]
    end
    subgraph sg3["Data"]
        n_cache[/"In-memory cache and rate limiter"/]
    end
    subgraph sg4["Infrastructure"]
        n_ci["CircleCI"]
        n_ecr["AWS ECR"]
        n_eks["EKS Kubernetes"]
    end
    n_client -->|POST translate| n_translate_svc
    n_client -->|POST rephrase/batch| n_rephrase_svc
    n_client -->|POST highlights| n_highlights_svc
    n_translate_svc -->|cache, rate limit, circuit break| n_cache
    n_translate_svc -->|inference| n_m2m_model
    n_rephrase_svc -->|generation| n_qwen_model
    n_highlights_svc -->|generation + validation| n_qwen_model
    n_ci -->|push images| n_ecr
    n_ci -->|roll out deployments| n_eks
```

### How it works

1. A client (an API consumer or scheduled job) sends a request to the relevant service, such as `POST /translate`, `POST /batch` or `POST /v1/generate`.
2. Translation services first check the LRU cache, then pass through the rate limiter and circuit breaker. Long text is chunked and translated in parallel by the M2M100 model.
3. The rephrase and highlights services build a prompt and run generation on Qwen2.5-0.5B-Instruct. The highlights service validates the output and retries on failure.
4. On the delivery side, CircleCI builds each service image, pushes it to ECR and updates the EKS deployments.

## Tech Stack

| Layer | Technology |
|---|---|
| Language | Python |
| API framework | FastAPI, Uvicorn, Pydantic |
| Models | M2M100, Qwen2.5-0.5B-Instruct |
| Inference | Hugging Face Transformers, vLLM, CTranslate2 |
| Language ID | fastText |
| Containers | Docker, Docker Compose |
| CI/CD | CircleCI |
| Cloud | AWS ECR, AWS EKS / Kubernetes |
| Testing | pytest |

## Project Structure

```
.
├── .circleci/config.yml          # Build, push to ECR, deploy to EKS
├── .env.example
├── m2m-translation/              # Standard M2M100 translation (port 8000)
├── live-m2m-translation/         # Low-latency translation variant (port 8000)
├── m2m100-418m-ctranslate2/      # CTranslate2-optimized translation (port 8000)
├── rephrase-reviews/             # Qwen2.5 review rephrasing (port 8010)
└── property-highlights/          # Qwen2.5 highlight generation (port 8011)
    ├── app/                      # main.py, model.py, config.py, validator.py
    ├── tests/
    ├── Dockerfile                # GPU (vLLM / CUDA)
    ├── Dockerfile.cpu
    ├── docker-compose.yml
    └── docker-compose.cpu.yml
```

## Getting Started

### Prerequisites

- Docker and Docker Compose
- Python 3.10+ for local runs
- NVIDIA GPU with the container toolkit for GPU mode (optional)

### Installation

```bash
git clone https://github.com/zain-mirza-1060/multilingual-inference-services.git
cd multilingual-inference-services
```

For a local Python run of a service (example):

```bash
cd property-highlights && pip install -r requirements.cpu.txt
```

### Environment Variables

Configuration is read from environment variables (see `.env.example`). All are optional and have in-code defaults. The first block applies to `rephrase-reviews` and the second to `property-highlights`.

| Variable | Description | Required |
|---|---|---|
| `REPHRASE_MODEL_NAME` | Rephrase model name | No |
| `REPHRASE_MODEL_PATH` | Rephrase model path | No |
| `REPHRASE_MAX_INPUT_TOKENS` | Max input tokens for rephrase | No |
| `REPHRASE_MAX_NEW_TOKENS` | Max generated tokens for rephrase | No |
| `REPHRASE_TEMPERATURE` | Sampling temperature | No |
| `REPHRASE_TOP_P` | Top-p sampling | No |
| `REPHRASE_TOP_K` | Top-k sampling | No |
| `REPHRASE_REPETITION_PENALTY` | Repetition penalty | No |
| `REPHRASE_MAX_BATCH_SIZE` | Max batch size | No |
| `REPHRASE_GPU_MEMORY_UTILIZATION` | vLLM GPU memory fraction | No |
| `FASTTEXT_MODEL_PATH` | Path to fastText language ID model | No |
| `REPHRASE_SERVICE_TITLE` | Service title | No |
| `REPHRASE_SERVICE_VERSION` | Service version | No |
| `DEVICE` | `cpu` or `cuda` | No |
| `HIGHLIGHTS_MODEL_NAME` | Highlights model name | No |
| `HIGHLIGHTS_MODEL_PATH` | Highlights model path | No |
| `HIGHLIGHTS_MAX_INPUT_TOKENS` | Max input tokens | No |
| `HIGHLIGHTS_MAX_NEW_TOKENS` | Max new tokens | No |
| `HIGHLIGHTS_MIN_NEW_TOKENS` | Min new tokens | No |
| `HIGHLIGHTS_NO_REPEAT_NGRAM_SIZE` | No-repeat n-gram size | No |
| `HIGHLIGHTS_TEMPERATURE` | Sampling temperature | No |
| `HIGHLIGHTS_TOP_P` | Top-p sampling | No |
| `HIGHLIGHTS_TOP_K` | Top-k sampling | No |
| `HIGHLIGHTS_REPETITION_PENALTY` | Repetition penalty | No |
| `HIGHLIGHTS_GPU_MEMORY_UTILIZATION` | vLLM GPU memory fraction | No |
| `HIGHLIGHTS_MAX_MODEL_LEN` | vLLM max model length | No |
| `HIGHLIGHTS_MAX_CONCURRENT` | Max concurrent requests | No |
| `HIGHLIGHTS_REQUEST_TIMEOUT` | Request timeout (seconds) | No |
| `HIGHLIGHTS_SERVICE_TITLE` | Service title | No |
| `HIGHLIGHTS_SERVICE_VERSION` | Service version | No |

### Running locally

Each service is independent, so run commands from its folder. GPU mode uses `docker-compose.yml`; CPU mode uses `docker-compose.cpu.yml`.

```bash
# Property highlights (CPU), served on port 8011
cd property-highlights
docker-compose -f docker-compose.cpu.yml up --build -d
curl http://localhost:8011/v1/health

# Review rephrasing (CPU), served on port 8010
cd ../rephrase-reviews
docker-compose -f docker-compose.cpu.yml up --build -d
```

The translation services follow the same pattern and listen on port 8000. They also include `build.sh` and `requirements-gpu.txt` for GPU setups.

### Running tests

Install pytest if it isn't already in your environment, then run from a service folder:

```bash
cd m2m-translation && pytest tests
cd property-highlights && pytest tests
```

### Building / Deployment

```bash
cd <service> && docker build -t <service> .
```

CircleCI (`.circleci/config.yml`) builds each service in a matrix, pushes images to ECR and updates EKS deployments by branch.

## Usage

Translate text:

```bash
curl -X POST http://localhost:8000/translate \
  -H "Content-Type: application/json" \
  -d '{"text": "Hello, how are you?", "source_lang": "en", "target_lang": "fr"}'
```

The response includes the `translation`, a `cached` flag and `response_time_ms`.

Rephrase a review (language is auto-detected if omitted):

```bash
curl -X POST http://localhost:8010/rephrase \
  -H "Content-Type: application/json" \
  -d '{"text": "Great location but the room was small.", "language": "en"}'
```

Generate a property highlight:

```bash
curl -X POST http://localhost:8011/v1/generate \
  -H "Content-Type: application/json" \
  -d '{"aspect": "staff", "aspect_type": "liked", "exemplar_texts": ["Staff were very helpful."], "mentions": 12}'
```

Other endpoints:

| Service | Routes |
|---|---|
| Translation | `/translate_batch`, `/languages`, `/health`, `/stats`, `/metrics`, `/queue-status`, `/device` |
| Rephrase Reviews | `/batch`, `/health`, `/info` |
| Property Highlights | `/v1/batch_generate`, `/v1/health`, `/v1/info` |

FastAPI's interactive docs are available at `/docs` on each service.

## License

Released under the MIT License, see [LICENSE](LICENSE).
