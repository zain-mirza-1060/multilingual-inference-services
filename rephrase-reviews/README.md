# Multilingual Review Rephrasing Service

Production-ready FastAPI microservice for rephrasing hotel reviews in 50+ languages while maintaining language integrity and preventing translation errors.

## 🚀 Key Features

- **50+ Language Support** - English, Spanish, French, German, Italian, Portuguese, Russian, Arabic, Chinese, Japanese, Korean, Hindi, Thai, Hebrew, Greek, and many more
- **Language Preservation** - Bulletproof guards prevent cross-language translation
- **Fast Performance** - ~3.4 seconds per text, batch processing up to 20 texts
- **Production Ready** - Memory limits, restart policies, health checks, metrics
- **GPU & CPU Support** - Optimized for both deployment scenarios
- **Quality Controls** - Script detection, empty output guards, confidence thresholds

## 🏗️ Architecture

```
┌─────────────────┐    HTTP API     ┌──────────────────┐
│   Cron Job      │ ──────────────► │  FastAPI Service │
│   (separate)    │                 │  (Port 8010)     │
└─────────────────┘                 └──────────────────┘
```

- **FastAPI Service** - Standalone API that handles rephrasing requests
- **Cron Job** - Separate process that calls the API via HTTP requests
- **Clean Separation** - No shared dependencies or complex orchestration

## 🛠️ Technical Stack

- **Model**: Qwen2.5-0.5B-Instruct (multilingual, instruction-tuned)
- **Framework**: FastAPI + Docker
- **Language Detection**: FastText LID (176 languages)
- **Optimizations**: Precomputed bad words, config-driven parameters
- **Monitoring**: Real-time drift/no-op metrics

## 📁 Directory Structure

```
rephrase_reviews/
├── app/
│   ├── __init__.py
│   ├── config.py          # Runtime settings and defaults
│   ├── main.py            # FastAPI application entrypoint
│   └── model.py           # Model loading and generation logic
├── Dockerfile             # GPU-optimized container
├── Dockerfile.cpu         # CPU-optimized container
├── docker-compose.yml     # GPU deployment (default)
├── docker-compose.cpu.yml # CPU deployment
├── requirements.txt       # GPU dependencies
├── requirements.cpu.txt   # CPU dependencies
└── README.md
```

## 🚀 Quick Start

### GPU Deployment (Default)
```bash
# Build and run with GPU support
docker-compose up --build -d

# Check health
curl http://localhost:8010/health
```

### CPU Deployment
```bash
# Build and run with CPU support
docker-compose -f docker-compose.cpu.yml up --build -d

# Check health
curl http://localhost:8010/health
```

### Local Development
```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
uvicorn app.main:app --host 0.0.0.0 --port 8010 --reload
```

## 📊 API Endpoints

### `POST /batch` - Process Multiple Texts
```bash
curl -X POST http://localhost:8010/batch \
  -H "Content-Type: application/json" \
  -d '{
    "texts": [
      "The hotel was amazing and the staff was very friendly.",
      "El personal fue muy amable y la ubicación excelente.",
      "Le service était excellent et la nourriture délicieuse."
    ]
  }'
```

**Response:**
```json
{
  "count": 3,
  "results": [
    {
      "original": "The hotel was amazing and the staff was very friendly.",
      "rephrased": "The hotel was outstanding, and the service team was delightful.",
      "cached": false,
      "model": "/app/models/qwen2.5-0.5b-instruct"
    }
  ],
  "model": "/app/models/qwen2.5-0.5b-instruct"
}
```

### `GET /health` - Service Health & Metrics
```bash
curl http://localhost:8010/health
```

**Response:**
```json
{
  "status": "healthy",
  "model_loaded": true,
  "device": "cuda",
  "metrics": {
    "language_drift_count": 0,
    "noop_count": 3
  }
}
```

### `GET /info` - Model Information
```bash
curl http://localhost:8010/info
```

## ⚙️ Configuration

Environment variables override defaults:

| Variable | Description | Default |
|----------|-------------|---------|
| `REPHRASE_MODEL_PATH` | Local model path | `/app/models/qwen2.5-0.5b-instruct` |
| `REPHRASE_MODEL_NAME` | Remote model ID | `Qwen/Qwen2.5-0.5B-Instruct` |
| `REPHRASE_DEVICE` | Device (cuda/cpu) | `cuda` |
| `REPHRASE_MAX_INPUT_TOKENS` | Input truncation limit | `512` |
| `REPHRASE_MAX_NEW_TOKENS` | Max generated tokens | `56` |
| `REPHRASE_TEMPERATURE` | Sampling temperature | `0.6` |
| `REPHRASE_TOP_P` | Nucleus sampling cutoff | `0.85` |
| `REPHRASE_TOP_K` | Top-k sampling | `0` (disabled) |
| `REPHRASE_REPETITION_PENALTY` | Repetition penalty | `1.12` |
| `REPHRASE_NO_REPEAT_NGRAM_SIZE` | N-gram repetition prevention | `3` |
| `REPHRASE_MAX_BATCH_SIZE` | Maximum batch size | `20` |
| `FT_LID_PATH` | FastText model path | `lid.176.ftz` |

## 🛡️ Quality & Safety Features

### Language Preservation
- **Script Detection** - Prevents cross-script mistakes (Latin ↔ Arabic ↔ Chinese)
- **FastText LID** - 176-language detection with confidence thresholds
- **Language Guards** - Returns original text if language drift detected
- **Bad Words Filtering** - Prevents unwanted language mixing

### Quality Controls
- **Empty Output Guard** - Returns original for empty/punctuation-only outputs
- **Short Text Policy** - Returns original for texts < 4 words
- **Script Consistency** - Enforces same script family in input/output
- **Confidence Gating** - Only uses high-confidence language detection

### Performance Optimizations
- **Precomputed Bad Words** - No per-request computation
- **Script Caching** - Single script detection per sample
- **Batch Processing** - Process up to 20 texts simultaneously
- **Memory Management** - Configurable limits and reservations

## 📈 Monitoring & Metrics

### Health Endpoint (`/health`)
- Service status and model loading state
- Real-time drift and no-op counters
- Device information (cuda/cpu)

### Model Info Endpoint (`/info`)
- Model name, path, and device
- Memory configuration
- Performance metrics

### Logging
- Language detection results
- Quality guard triggers
- Performance metrics
- Error handling

## 🐳 Docker Deployment

### GPU Deployment (Production)
```bash
# Build and run
docker-compose up --build -d

# Check logs
docker-compose logs -f rephrase-service

# Stop
docker-compose down
```

### CPU Deployment (Development/Testing)
```bash
# Build and run
docker-compose -f docker-compose.cpu.yml up --build -d

# Check logs
docker-compose -f docker-compose.cpu.yml logs -f rephrase-service

# Stop
docker-compose -f docker-compose.cpu.yml down
```

### Resource Configuration
- **GPU**: 4GB memory limit, 2GB reservation, NVIDIA runtime
- **CPU**: 2GB memory limit, 1GB reservation, CPU-only
- **Health Checks**: 30s interval, 10s timeout, 3 retries
- **Restart Policy**: `unless-stopped` for high availability

## 🔧 Development

### Local Setup
```bash
# Clone and setup
git clone <repository>
cd rephrase_reviews

# Install dependencies
pip install -r requirements.txt

# Run locally
uvicorn app.main:app --host 0.0.0.0 --port 8010 --reload
```

### Testing
```bash
# Test single text
curl -X POST http://localhost:8010/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["The hotel was amazing!"]}'

# Test multiple languages
curl -X POST http://localhost:8010/batch \
  -H "Content-Type: application/json" \
  -d '{"texts": ["Great hotel!", "Excelente hotel!", "Hôtel magnifique!"]}'
```

## 🌍 Supported Languages

### Major Languages
English, Spanish, French, German, Italian, Portuguese, Russian, Arabic, Chinese, Japanese, Korean, Hindi, Thai, Vietnamese, Turkish, Polish, Dutch, Swedish, Danish, Norwegian

### European Languages
Finnish, Czech, Hungarian, Romanian, Bulgarian, Croatian, Slovak, Slovenian, Estonian, Latvian, Lithuanian, Greek, Hebrew, Persian, Urdu

### Asian Languages
Bengali, Tamil, Telugu, Malayalam, Kannada, Gujarati, Punjabi, Odia, Assamese, Nepali, Sinhala, Burmese, Khmer, Lao, Georgian, Amharic

### Additional Languages
Swahili, Zulu, Afrikaans, Albanian, Azerbaijani, Belarusian, Bosnian, Catalan, Welsh, Basque, Galician, Icelandic, Irish, Macedonian, Maltese, Serbian, Ukrainian, Uzbek, Kazakh, Kyrgyz, Tajik, Mongolian, Tibetan, Dzongkha, Indonesian, Malay, Filipino, Cebuano, Waray, Ilocano, Kapampangan, Bikol, Hiligaynon, Pangasinan, Maranao, Tausug

## 🚀 Production Deployment

### Prerequisites
- Docker and Docker Compose
- NVIDIA Docker runtime (for GPU deployment)
- 4GB+ RAM (2GB+ for CPU deployment)
- 10GB+ disk space for model storage

### Deployment Steps
1. **Clone repository**
2. **Configure environment** (optional)
3. **Deploy with Docker Compose**
4. **Verify health endpoint**
5. **Monitor metrics**

### Monitoring
- Health checks every 30 seconds
- Memory usage monitoring
- Language drift tracking
- Performance metrics

## 🔍 Troubleshooting

### Common Issues
- **Out of Memory**: Reduce batch size or increase memory limits
- **Language Drift**: Check FastText model loading
- **Slow Performance**: Verify GPU availability or use CPU version
- **Health Check Fails**: Check model loading and dependencies

### Debug Mode
```bash
# Enable debug logging
export LOG_LEVEL=DEBUG
docker-compose up
```

## 📝 License

This project is part of the CuddlyNest review processing pipeline.

## 🤝 Contributing

1. Fork the repository
2. Create a feature branch
3. Make your changes
4. Test thoroughly
5. Submit a pull request

## 📞 Support

For issues and questions, please check the logs and health endpoints first, then contact the development team.