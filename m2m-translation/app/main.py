import time
import uuid
import asyncio
import logging
from typing import Dict, Any, Optional
from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import RedirectResponse, JSONResponse
from pydantic import BaseModel, Field
from .model import translate, get_device, TranslationError, UnsupportedLanguageError, _load_models, _load_marefa_models
from .config import (MAX_REQUESTS_PER_MINUTE, CACHE_MAX_SIZE, SUPPORTED_LANGUAGES,
                    REQUEST_TIMEOUT, MAX_QUEUE_SIZE, CIRCUIT_BREAKER_THRESHOLD,
                    CIRCUIT_BREAKER_TIMEOUT)
from .utils import (EnhancedRateLimiter, TranslationCache, LongTextTranslator,
                   CircuitBreaker, RequestTimeoutHandler)

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

app = FastAPI(
    title="Translation Service",
    description="Production-ready, low-latency translation microservice supporting 100+ languages with advanced caching, batching, and rate limiting.",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

rate_limiter = EnhancedRateLimiter(MAX_REQUESTS_PER_MINUTE, 60, MAX_QUEUE_SIZE)
cache = TranslationCache(CACHE_MAX_SIZE)
long_text_translator = LongTextTranslator(max_workers=4, target_tokens=100)
circuit_breaker = CircuitBreaker(CIRCUIT_BREAKER_THRESHOLD, CIRCUIT_BREAKER_TIMEOUT)
timeout_handler = RequestTimeoutHandler(REQUEST_TIMEOUT)


request_queue: Dict[str, Dict[str, Any]] = {}
REQUEST_QUEUE_TTL = 300

cleanup_task: Optional[asyncio.Task] = None
model_loading_task: Optional[asyncio.Task] = None

@app.on_event("startup")
async def startup_event():
    """Pre-load models on startup for faster first request"""
    global cleanup_task, model_loading_task

    logger.info("Starting up translation service...")

    cleanup_task = asyncio.create_task(cleanup_request_queue())

    model_loading_task = asyncio.create_task(preload_models_background())

    logger.info("Startup complete - models loading in background")

async def preload_models_background():
    """Pre-load models in background without blocking startup"""
    try:
        logger.info("Background model loading started...")
        _load_models()  
        _load_marefa_models() 
        logger.info("All models pre-loaded successfully")
    except Exception as e:
        logger.error(f"Failed to pre-load models: {e}")
        logger.warning("Models will be loaded on first request")

async def cleanup_request_queue():
    """Background task to clean up old queued requests"""
    try:
        while True:
            await asyncio.sleep(60)
            current_time = time.time()
            expired_ids = [
                req_id for req_id, req_data in request_queue.items()
                if current_time - req_data["timestamp"] > REQUEST_QUEUE_TTL
            ]
            for req_id in expired_ids:
                del request_queue[req_id]
                logger.debug(f"Cleaned up expired request: {req_id}")
            if expired_ids:
                logger.info(f"Cleaned up {len(expired_ids)} expired queued requests")
    except asyncio.CancelledError:
        logger.info("Cleanup task cancelled - shutting down")
        raise

@app.on_event("shutdown")
async def shutdown_event():
    """Graceful shutdown"""
    global cleanup_task, model_loading_task

    logger.info("Shutting down translation service...")

    if cleanup_task and not cleanup_task.done():
        cleanup_task.cancel()
        try:
            await cleanup_task
        except asyncio.CancelledError:
            logger.info("Cleanup task terminated")

    if model_loading_task and not model_loading_task.done():
        model_loading_task.cancel()
        try:
            await model_loading_task
        except asyncio.CancelledError:
            logger.info("Model loading task terminated")

    request_queue.clear()
    logger.info("Request queue cleared")

    logger.info("Shutdown complete")


class TranslateRequest(BaseModel):
    text: str = Field(..., description="Text to translate", example="Hello, how are you?")
    source_lang: str = Field(default="en", description="Source language code", example="en")
    target_lang: str = Field(default="fr", description="Target language code", example="fr")
    use_async: bool = Field(default=True, description="Use async processing for better performance", example=True)
    max_workers: int = Field(default=4, description="Maximum number of parallel workers", example=4)
    priority: int = Field(default=1, description="Request priority (1=high, 2=normal, 3=low)", example=1)

class BatchTranslateRequest(BaseModel):
    texts: list = Field(..., description="List of texts to translate", example=["Hello", "World", "How are you?"])
    source_lang: str = Field(default="en", description="Source language code", example="en")
    target_lang: str = Field(default="fr", description="Target language code", example="fr")
    use_async: bool = Field(default=True, description="Use async processing for better performance", example=True)

class QueueStatusResponse(BaseModel):
    queue_size: int
    estimated_wait_time: float
    rate_limit_status: str

@app.middleware("http")
async def check_rate_limit(request: Request, call_next):
    if request.url.path in ["/languages", "/stats", "/device", "/queue-status", "/docs", "/redoc", "/"]:
        response = await call_next(request)
        return response
    
    if not rate_limiter.allow_request():
        request_id = str(uuid.uuid4())
        if rate_limiter.queue_request(request_id):
            request_queue[request_id] = {
                "request": request,
                "timestamp": time.time(),
                "status": "queued"
            }
            return JSONResponse(
                status_code=202,
                content={
                    "detail": "Request queued for processing",
                    "request_id": request_id,
                    "estimated_wait_time": rate_limiter.get_estimated_wait_time(),
                    "queue_size": rate_limiter.get_queue_size()
                }
            )
        else:
            return JSONResponse(
                status_code=429,
                content={
                    "detail": "Too Many Requests - Queue Full",
                    "error": "Rate limit exceeded and queue is full",
                    "estimated_wait_time": rate_limiter.get_estimated_wait_time()
                }
            )
    
    response = await call_next(request)
    return response

def _generate_cache_key(source_lang: str, target_lang: str, text: str) -> str:
    """
    Generate optimized cache key for translation requests.
    Uses simple string concatenation for short texts, hash for long ones.
    """
    key_base = f"{source_lang}:{target_lang}:{text}"
    if len(key_base) > 200:
        import hashlib
        return hashlib.md5(key_base.encode()).hexdigest()
    return key_base

@app.post("/translate",
          summary="Single Text Translation",
          description="Translate a single text from source language to target language with caching and performance metrics")
async def translate_text(request: TranslateRequest) -> Dict[str, Any]:
    start_time = time.time()
    logger.info(f"Translation request: {request.source_lang} -> {request.target_lang}, text length: {len(request.text)}")

    cache_key = _generate_cache_key(request.source_lang, request.target_lang, request.text)

    cached_result = cache.get(cache_key)
    if cached_result:
        logger.debug("Cache hit")
        return {
            "translation": cached_result,
            "cached": True,
            "response_time_ms": round((time.time() - start_time) * 1000, 2)
        }

    try:
        def translate_with_circuit_breaker():
            if request.max_workers != 4:
                translator = LongTextTranslator(max_workers=request.max_workers, target_tokens=100)
            else:
                translator = long_text_translator

            return translator.translate_long_text(
                text=request.text,
                source_lang=request.source_lang,
                target_lang=request.target_lang,
                translate_func=translate,
                use_async=request.use_async
            )

        result = circuit_breaker.call(translate_with_circuit_breaker)

        if "error" not in result:
            cache.set(cache_key, result["translation"])
            logger.info(f"Translation successful, cached. Response time: {round((time.time() - start_time) * 1000, 2)}ms")

        return {
            "translation": result["translation"],
            "cached": False,
            "chunked": result.get("chunked", False),
            "chunks_processed": result.get("chunks_processed", 1),
            "response_time_ms": round((time.time() - start_time) * 1000, 2),
            "error": result.get("error")
        }
    except UnsupportedLanguageError as e:
        logger.warning(f"Unsupported language pair: {e}")
        raise HTTPException(status_code=400, detail=str(e))
    except TranslationError as e:
        logger.error(f"Translation error: {e}")
        raise HTTPException(status_code=500, detail=str(e))
    except Exception as e:
        error_msg = str(e)
        logger.error(f"Unexpected error: {e}")
        if "Circuit breaker is OPEN" in error_msg:
            raise HTTPException(
                status_code=503,
                detail="Service temporarily unavailable - Circuit breaker is open"
            )
        elif "timeout" in error_msg.lower():
            raise HTTPException(
                status_code=408,
                detail=f"Request timed out after {REQUEST_TIMEOUT} seconds"
            )
        else:
            raise HTTPException(status_code=500, detail=error_msg)

@app.post("/translate_batch",
          summary="Batch Text Translation",
          description="Translate multiple texts efficiently with batch processing and cache-aware optimization")
async def translate_text_batch(request: BatchTranslateRequest) -> Dict[str, Any]:
    start_time = time.time()
    logger.info(f"Batch translation request: {request.source_lang} -> {request.target_lang}, {len(request.texts)} texts")

    results = []
    uncached_texts = []
    indices = []
    cached_count = 0

    for idx, text in enumerate(request.texts):
        cache_key = _generate_cache_key(request.source_lang, request.target_lang, text)
        cached = cache.get(cache_key)

        if cached:
            results.append(cached)
            cached_count += 1
        else:
            results.append(None)
            uncached_texts.append(text)
            indices.append(idx)

    if uncached_texts:
        try:
            batch_results = long_text_translator.translate_long_text_batch(
                texts=uncached_texts,
                source_lang=request.source_lang,
                target_lang=request.target_lang,
                translate_func=translate,
                use_async=False
            )

            for i, batch_result in enumerate(batch_results):
                idx = indices[i]
                translation = batch_result["translation"]
                results[idx] = translation
                cache_key = _generate_cache_key(request.source_lang, request.target_lang, uncached_texts[i])
                cache.set(cache_key, translation)

            logger.info(f"Batch translation complete. Cached: {cached_count}/{len(request.texts)}")
        except (UnsupportedLanguageError, TranslationError) as e:
            logger.error(f"Batch translation error: {e}")
            raise HTTPException(status_code=400 if isinstance(e, UnsupportedLanguageError) else 500, detail=str(e))

    return {
        "translations": results,
        "cached_count": cached_count,
        "total_count": len(request.texts),
        "cache_hit_rate": f"{(cached_count / len(request.texts) * 100):.1f}%" if request.texts else "0.0%",
        "response_time_ms": round((time.time() - start_time) * 1000, 2)
    }

@app.get("/")
def root():
    return RedirectResponse(url="/docs")

@app.get("/health")
def health_check() -> Dict[str, str]:
    """Health check endpoint"""
    return {"status": "healthy", "service": "translation"}

@app.get("/languages",
         summary="Supported Languages",
         description="Get list of all supported language codes and names")
def get_supported_languages() -> Dict[str, Any]:
    """Get list of supported languages"""
    return {
        "supported_languages": SUPPORTED_LANGUAGES,
        "total_languages": len(SUPPORTED_LANGUAGES),
        "total_combinations": len(SUPPORTED_LANGUAGES) * len(SUPPORTED_LANGUAGES)
    }

@app.get("/stats",
         summary="Cache Statistics",
         description="Get cache performance metrics and rate limiting information")
def get_cache_stats() -> Dict[str, Any]:
    """Get cache and performance statistics"""
    return {
        "cache_stats": cache.get_stats(),
        "rate_limit": {
            "max_requests_per_minute": MAX_REQUESTS_PER_MINUTE,
            "queue_size": rate_limiter.get_queue_size(),
            "estimated_wait_time": rate_limiter.get_estimated_wait_time()
        },
        "circuit_breaker": {
            "state": circuit_breaker.state.value,
            "failure_count": circuit_breaker.failure_count
        }
    }

@app.get("/metrics",
         summary="Prometheus-style Metrics",
         description="Get detailed metrics for monitoring")
def get_metrics() -> Dict[str, Any]:
    """Get detailed metrics for monitoring and observability"""
    import torch

    cache_stats = cache.get_stats()
    device_name = get_device()

    metrics = {
        "cache": {
            "hits": cache_stats["hits"],
            "misses": cache_stats["misses"],
            "hit_rate_percent": float(cache_stats["hit_rate"].rstrip('%')),
            "size": cache_stats["size"],
            "max_size": cache_stats["max_size"]
        },
        "rate_limiter": {
            "queue_size": rate_limiter.get_queue_size(),
            "max_queue_size": MAX_QUEUE_SIZE,
            "estimated_wait_time_seconds": rate_limiter.get_estimated_wait_time()
        },
        "circuit_breaker": {
            "state": circuit_breaker.state.value,
            "failure_count": circuit_breaker.failure_count,
            "threshold": CIRCUIT_BREAKER_THRESHOLD
        },
        "request_queue": {
            "size": len(request_queue),
            "ttl_seconds": REQUEST_QUEUE_TTL
        },
        "device": {
            "type": device_name,
            "cuda_available": torch.cuda.is_available(),
            "gpu_count": torch.cuda.device_count() if torch.cuda.is_available() else 0
        }
    }

    if torch.cuda.is_available():
        metrics["device"]["memory_allocated_mb"] = torch.cuda.memory_allocated(0) / 1024 / 1024
        metrics["device"]["memory_reserved_mb"] = torch.cuda.memory_reserved(0) / 1024 / 1024

    return metrics

@app.get("/queue-status",
         summary="Queue Status",
         description="Get current queue status and estimated wait times")
def get_queue_status() -> QueueStatusResponse:
    """Get queue status information"""
    return QueueStatusResponse(
        queue_size=rate_limiter.get_queue_size(),
        estimated_wait_time=rate_limiter.get_estimated_wait_time(),
        rate_limit_status="active" if rate_limiter.allow_request() else "limited"
    )

@app.get("/device",
         summary="Device Information",
         description="Get information about the current device (CPU/GPU) and system status")
def get_device_info() -> Dict[str, Any]:
    """Get device and GPU information"""
    import torch
    device_name = get_device()

    device_info = {
        "device": device_name,
        "cuda_available": torch.cuda.is_available(),
        "cuda_device_count": torch.cuda.device_count() if torch.cuda.is_available() else 0,
        "device_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU",
        "memory_allocated_mb": round(torch.cuda.memory_allocated(0) / 1024 / 1024, 2) if torch.cuda.is_available() else 0,
        "memory_reserved_mb": round(torch.cuda.memory_reserved(0) / 1024 / 1024, 2) if torch.cuda.is_available() else 0
    }

    return device_info