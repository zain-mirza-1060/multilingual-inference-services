# Translation Service

Production-ready translation microservice supporting 100+ languages with advanced caching, batching, and rate limiting.

## Features

- **100+ Languages**: Translate between any supported language pair
- **Advanced Caching**: LRU cache with 2000+ capacity and monitoring
- **Batch Processing**: Efficient batch translation with cache optimization
- **Rate Limiting**: Configurable request throttling (60 req/min)
- **GPU Support**: Automatic GPU detection with CPU fallback
- **Long Text Processing**: Intelligent chunking for texts exceeding token limits
- **Production Ready**: Dockerized, thread-safe, optimized for both CPU and GPU

## Quick Start

```bash
# Automatic build (detects GPU/CPU)
./build.sh auto

# Manual options
./build.sh gpu    # GPU version (requires NVIDIA Docker)
./build.sh cpu    # CPU-only version

# View API documentation
open http://localhost:8000/docs
```

## Configuration

- `DEVICE=auto` (auto-detect GPU/CPU, default)
- `DEVICE=cpu` (force CPU usage)
- `DEVICE=cuda` (force GPU usage)
- `MAX_REQUESTS_PER_MINUTE=60`
- `CACHE_MAX_SIZE=2000`

## Performance

### GPU Performance
- **Model Loading**: 10-30 seconds
- **Translation**: 2-5 seconds for long texts
- **Memory Usage**: ~2-3GB GPU memory

### CPU Performance
- **Model Loading**: 60-90 seconds
- **Translation**: 20-40 seconds for long texts
- **Memory Usage**: ~2-3GB RAM

### General Metrics
- **Cached Responses**: 4-21ms (median 21ms)
- **Batch Processing**: 8ms average (extremely fast for cached content)
- **Cache Hit Rate**: 85.3% (multi-language test)
- **Concurrent Performance**: 4.25 requests/second

## Development

```bash
# Install dependencies
pip install -r requirements.txt

# Run locally
uvicorn app.main:app --host 0.0.0.0 --port 8000

# Run tests
python -m pytest tests/
```

## API Documentation

- **Swagger UI**: `http://localhost:8000/docs` - Interactive API explorer
- **ReDoc**: `http://localhost:8000/redoc` - Alternative documentation



## Docker

```bash
# GPU version (requires NVIDIA Docker)
docker-compose up --build

# CPU-only version
docker-compose -f docker-compose.cpu.yml up --build

# Check device status
curl http://localhost:8000/device
```

## Architecture

- **Model**: Facebook M2M100-418M (100 languages)
- **Framework**: FastAPI with Uvicorn
- **Device Support**: Automatic GPU/CPU detection with CUDA optimization
- **Text Processing**: Intelligent chunking for long texts with parallel processing
- **Caching**: In-memory LRU cache with thread safety
- **Rate Limiting**: Sliding window algorithm
- **Testing**: Comprehensive test suite with 25+ test cases