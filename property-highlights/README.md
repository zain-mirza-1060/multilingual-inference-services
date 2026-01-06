# Property AI Highlights Inference Service

Production-ready FastAPI microservice for generating Expedia-style property highlight snippets using Qwen2.5-0.5B-Instruct.

> **Architecture & DevOps**: Property Highlights follows **rephrase-reviews** as the architectural and deployment guide. See `cn-models/rephrase-reviews/` for Docker, K8s, CircleCI, and GPU allocation patterns. Both services run on the shared ai-team-gpu node: rephrase at 30% GPU memory, highlights at 20%.

## 🚀 Key Features

- **Structured API Output** - Service always returns strict JSON responses
- **No Second-Person** - Snippets are guest-facing only; "your/you" etc. are banned and enforced by validation + retry
- **Expedia-Style Snippets** - 20-35 word concise highlights
- **Batch Processing** - Process multiple aspects efficiently
- **Concurrency Control** - Semaphore-based request limiting
- **GPU & CPU Support** - vLLM for GPU, transformers fallback for CPU
- **Production Ready** - Health checks, timeouts, error handling

## 🏗️ Architecture

```
┌─────────────────┐    HTTP API     ┌──────────────────┐
│   IH-135 Cron   │ ──────────────► │  FastAPI Service │
│   (orchestrator)│                 │  (Port 8011)     │
└─────────────────┘                 └──────────────────┘
```

- **FastAPI Service** - Standalone API that handles highlight generation
- **Cron Job** - Separate process that calls the API via HTTP requests
- **Clean Separation** - No shared dependencies or complex orchestration

## 📁 Directory Structure

```
property-highlights/
├── app/
│   ├── __init__.py
│   ├── config.py          # Runtime settings and defaults
│   ├── main.py            # FastAPI application entrypoint
│   ├── model.py           # Model loading and generation logic
│   └── validator.py       # Snippet validation (schema, length, no digits, no second-person)
├── Dockerfile             # GPU-optimized container
├── requirements.txt       # Python dependencies
└── README.md
```

## 🚀 Quick Start

### CPU Deployment (M4 MacBook Air / Testing)

**Recommended for local development on non-CUDA systems:**

```bash
# Build and run with CPU support
docker-compose -f docker-compose.cpu.yml up --build -d

# Check health
curl http://localhost:8011/v1/health

# View logs
docker-compose -f docker-compose.cpu.yml logs -f highlights-service
```

### GPU Deployment (Production)

```bash
# Build and run with GPU support
docker-compose up --build -d

# Check health
curl http://localhost:8011/v1/health

# View logs
docker-compose logs -f highlights-service
```

### Local Development (CPU)

```bash
# Install CPU dependencies
pip install -r requirements.cpu.txt

# Run locally
uvicorn app.main:app --host 0.0.0.0 --port 8011 --reload
```

## 📊 API Endpoints

### `POST /v1/generate` - Single Highlight

```bash
curl -X POST http://localhost:8011/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "aspect": "staff",
    "aspect_type": "liked",
    "exemplar_texts": ["The staff was very friendly and helpful."],
    "mentions": 100
  }'
```

**Response:**
```json
{
  "aspect": "staff",
  "snippet": "Guests consistently praised the friendly team for attentive service, smooth assistance during check-in, and helpful local recommendations that improved the overall stay experience.",
  "metrics": {
    "input_tokens": 150,
    "output_tokens": 25,
    "total_tokens": 175,
    "json_valid": true
  }
}
```

### `POST /v1/batch_generate` - Batch Highlights

```bash
curl -X POST http://localhost:8011/v1/batch_generate \
  -H "Content-Type: application/json" \
  -d '{
    "items": [
      {
        "aspect": "staff",
        "aspect_type": "liked",
        "exemplar_texts": ["The staff was very friendly."],
        "mentions": 100
      },
      {
        "aspect": "wifi",
        "aspect_type": "concern",
        "exemplar_texts": ["WiFi was slow and unreliable."],
        "mentions": 50,
        "severity": "medium"
      }
    ]
  }'
```

**Response:**
```json
{
  "count": 2,
  "results": [
    {
      "success": true,
      "aspect": "staff",
      "snippet": "Friendly and helpful staff provide excellent service.",
      "metrics": {...}
    },
    {
      "success": true,
      "aspect": "wifi",
      "snippet": "WiFi connectivity can be unreliable in some areas.",
      "metrics": {...}
    }
  ],
  "aggregate_metrics": {
    "total_input_tokens": 300,
    "total_output_tokens": 50,
    "json_valid_count": 2,
    "failed_count": 0
  }
}
```

### `GET /v1/health` - Health Check

```bash
curl http://localhost:8011/v1/health
```

### `GET /v1/info` - Model Information

```bash
curl http://localhost:8011/v1/info
```

## ⚙️ Configuration

Environment variables:

| Variable | Description | Default |
|----------|-------------|---------|
| `HIGHLIGHTS_MODEL_PATH` | Local model path | `/app/models/highlights-model` |
| `HIGHLIGHTS_MODEL_NAME` | Remote model ID | `Qwen/Qwen2.5-0.5B-Instruct` |
| `HIGHLIGHTS_MAX_INPUT_TOKENS` | Input truncation limit | `1024` |
| `HIGHLIGHTS_MAX_NEW_TOKENS` | Max generated tokens | `128` |
| `HIGHLIGHTS_TEMPERATURE` | Sampling temperature | `0.3` |
| `HIGHLIGHTS_TOP_P` | Nucleus sampling | `0.9` |
| `HIGHLIGHTS_TOP_K` | Top-k sampling | `50` |
| `HIGHLIGHTS_REPETITION_PENALTY` | Repetition penalty | `1.1` |
| `HIGHLIGHTS_GPU_MEMORY_UTILIZATION` | GPU memory usage (20% on shared node) | `0.20` |
| `HIGHLIGHTS_MAX_CONCURRENT` | Max concurrent requests | `10` |
| `HIGHLIGHTS_REQUEST_TIMEOUT` | Request timeout (seconds) | `60.0` |

## 🛡️ Quality & Safety Features

### No second-person guarantee
Snippets must be **guest-facing** (e.g. "Guests loved…", "The hotel…"). The service **never** returns second-person language ("your", "yours", "you", "you're", "you've", "you'll"). This is enforced by:
1. **Prompt**: system prompt includes an explicit BAN list and correct-style examples.
2. **Validation**: every model output is checked (regex, word boundaries, case-insensitive) for banned tokens before being returned.
3. **Retry**: if validation fails (banned words, digits, quote coverage, length, formatting), the service retries up to 2 times with targeted correction guidance; if still invalid, it returns a structured per-item error instead of passing bad text.

### JSON and schema
- Extracts snippet text from model output (JSON is still accepted as fallback)
- Validates output schema and snippet rules (20-35 words, no digits, no second-person)

### Error handling
- Per-item errors in batch responses (1:1 with inputs)
- Timeout handling
- Failed items return `success: false` with an `error` message; no silent pass-through of invalid snippets

### Concurrency Control
- Semaphore-based limiting
- Prevents overload
- Configurable max concurrent requests

## 📈 Monitoring & Metrics

### Health Endpoint (`/v1/health`)
- Service status and model loading state
- Device information (cuda/cpu)
- Engine type (vllm/transformers)

### Model Info Endpoint (`/v1/info`)
- Model name, path, and device
- Engine configuration

### Response Metrics
- Input/output tokens per request
- JSON validity rate
- Batch success/failure counts

## 🐳 Docker Deployment

### GPU Deployment (Production)

```bash
# Build and run
docker-compose up --build -d

# Check logs
docker-compose logs -f highlights-service

# Stop
docker-compose down
```

### CPU Deployment (Development/Testing)

```bash
# Build and run (for M4 MacBook Air or other non-CUDA systems)
docker-compose -f docker-compose.cpu.yml up --build -d

# Check logs
docker-compose -f docker-compose.cpu.yml logs -f highlights-service

# Stop
docker-compose -f docker-compose.cpu.yml down
```

### Resource Configuration
- **GPU**: 4GB memory limit, 2GB reservation, NVIDIA runtime
- **CPU**: 6GB memory limit, 4GB reservation, CPU-only
- **Health Checks**: 30s interval, 10s timeout, 3 retries
- **Restart Policy**: `unless-stopped` for high availability

## 🔧 Development

### Local Setup

```bash
# Clone and setup
cd property-highlights

# Install dependencies
pip install -r requirements.txt

# Run locally
uvicorn app.main:app --host 0.0.0.0 --port 8011 --reload
```

### Running tests

```bash
# Unit tests (validator, retry behaviour)
python3 -m pytest tests/ -v
```

### Manual API testing

```bash
# Test single highlight
curl -X POST http://localhost:8011/v1/generate \
  -H "Content-Type: application/json" \
  -d '{
    "aspect": "staff",
    "aspect_type": "liked",
    "exemplar_texts": ["The staff was amazing!"],
    "mentions": 100
  }'

# Test batch
curl -X POST http://localhost:8011/v1/batch_generate \
  -H "Content-Type: application/json" \
  -d '{"items": [{"aspect": "staff", "aspect_type": "liked", "exemplar_texts": ["Great staff!"], "mentions": 100}]}'
```

## 🔍 Troubleshooting

### Common Issues

- **Out of Memory**: Reduce `HIGHLIGHTS_GPU_MEMORY_UTILIZATION` or batch size
- **JSON Invalid**: Check model output, may need prompt tuning
- **Slow Performance**: Verify GPU availability or use CPU version
- **Health Check Fails**: Check model loading and dependencies

### Debug Mode

```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
uvicorn app.main:app --host 0.0.0.0 --port 8011
```

## 📝 Notes

- Model is prompted to output snippet-only text; service normalizes responses into JSON
- Snippets target 20-35 words (one or two short sentences)
- No mention counts or numbers in snippet text
- Batch processing groups by aspect type for efficiency
- Concurrency is controlled via semaphore (default: 10 concurrent)
