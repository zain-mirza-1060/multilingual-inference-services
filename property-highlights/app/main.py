"""FastAPI service for Property AI Highlights generation."""
import asyncio
import logging
from typing import List, Optional, Literal
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, ValidationError

from .config import SERVICE_TITLE, SERVICE_VERSION, MAX_CONCURRENT_REQUESTS, REQUEST_TIMEOUT
from .model import generate_highlight, generate_highlights_batch, get_model_info, warmup

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Concurrency semaphore
_semaphore = asyncio.Semaphore(MAX_CONCURRENT_REQUESTS)


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Lifespan context manager for startup/shutdown."""
    # Startup
    logger.info("Starting highlights service...")
    try:
        warmup()
        logger.info("Service started successfully")
    except Exception as e:
        logger.error(f"Failed to start service: {e}")
        raise
    
    yield
    
    # Shutdown
    logger.info("Shutting down highlights service...")


# FastAPI app
app = FastAPI(
    title=SERVICE_TITLE,
    version=SERVICE_VERSION,
    description="Property AI Highlights generation using Qwen2.5-0.5B-Instruct",
    lifespan=lifespan,
)


# Request/Response models
class HighlightItem(BaseModel):
    """Single highlight generation request item."""
    aspect: str = Field(..., description="Aspect name (e.g., 'staff', 'wifi')")
    aspect_type: Literal["liked", "concern"] = Field(..., description="'liked' or 'concern'")
    exemplar_texts: List[str] = Field(..., description="List of exemplar quote texts (up to 3)", max_items=3)
    mentions: int = Field(..., description="Number of mentions from facts", ge=0)
    severity: Optional[Literal["low", "medium", "high", "critical"]] = Field(
        None, description="Severity for concerns: 'low', 'medium', 'high', 'critical'"
    )


class GenerateRequest(BaseModel):
    """Single highlight generation request."""
    aspect: str = Field(..., description="Aspect name")
    aspect_type: Literal["liked", "concern"] = Field(..., description="'liked' or 'concern'")
    exemplar_texts: List[str] = Field(..., description="Exemplar quote texts (up to 3)", max_items=3)
    mentions: int = Field(..., description="Number of mentions", ge=0)
    severity: Optional[Literal["low", "medium", "high", "critical"]] = Field(
        None, description="Severity for concerns"
    )


class BatchGenerateRequest(BaseModel):
    """Batch highlight generation request."""
    items: List[HighlightItem] = Field(..., description="List of highlight items", min_items=1, max_items=50)


class HighlightResponse(BaseModel):
    """Single highlight response."""
    aspect: str
    snippet: str
    metrics: dict


class BatchItemResponse(BaseModel):
    """Single item in batch response."""
    success: bool
    aspect: Optional[str] = None
    snippet: Optional[str] = None
    error: Optional[str] = None
    metrics: Optional[dict] = None


class BatchGenerateResponse(BaseModel):
    """Batch highlight generation response."""
    count: int
    results: List[BatchItemResponse]
    aggregate_metrics: dict


class ModelInfoResponse(BaseModel):
    """Model information response."""
    model_name: str
    model_path: str
    device: str
    engine: str


# Routes
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": SERVICE_TITLE,
        "version": SERVICE_VERSION,
        "status": "running",
        "endpoints": {
            "generate": "/v1/generate",
            "batch_generate": "/v1/batch_generate",
            "info": "/v1/info",
            "health": "/v1/health",
        }
    }


@app.get("/v1/health")
async def health():
    """Health check endpoint."""
    try:
        model_info = get_model_info()
        return {
            "status": "healthy",
            "model_loaded": True,
            "device": model_info["device"],
            "engine": model_info["engine"],
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e),
        }


@app.get("/v1/info", response_model=ModelInfoResponse)
async def info():
    """Get model information."""
    try:
        return get_model_info()
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/v1/generate", response_model=HighlightResponse)
async def generate_single(request: GenerateRequest):
    """Generate a single highlight snippet."""
    async with _semaphore:
        try:
            loop = asyncio.get_event_loop()
            result, metrics, error = await asyncio.wait_for(
                loop.run_in_executor(
                    None,
                    generate_highlight,
                    request.aspect,
                    request.aspect_type,
                    request.exemplar_texts,
                    request.mentions,
                    request.severity,
                ),
                timeout=REQUEST_TIMEOUT,
            )
            if result is None:
                raise HTTPException(
                    status_code=422,
                    detail=error or f"Failed to generate valid output for aspect {request.aspect}",
                )
            return HighlightResponse(
                aspect=result["aspect"],
                snippet=result["snippet"],
                metrics=metrics,
            )
        except asyncio.TimeoutError:
            logger.error("Request timeout for aspect %s", request.aspect)
            raise HTTPException(status_code=504, detail="Request timeout")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except HTTPException:
            raise
        except Exception as e:
            logger.error("Generate failed: %s", e)
            raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/v1/batch_generate", response_model=BatchGenerateResponse)
async def generate_batch(request: BatchGenerateRequest):
    """Generate highlights for a batch of aspects. Results are 1:1 with inputs; failed items have error set."""
    async with _semaphore:
        try:
            items = [
                {
                    "aspect": item.aspect,
                    "aspect_type": item.aspect_type,
                    "exemplar_texts": item.exemplar_texts,
                    "mentions": item.mentions,
                    "severity": item.severity,
                }
                for item in request.items
            ]
            loop = asyncio.get_event_loop()
            results, aggregate_metrics, errors = await asyncio.wait_for(
                loop.run_in_executor(None, generate_highlights_batch, items),
                timeout=REQUEST_TIMEOUT * len(items),
            )
            n = len(items)
            item_metrics = aggregate_metrics.get("item_metrics") or []
            batch_results = []
            for idx in range(n):
                item = request.items[idx]
                result = results[idx]
                err = errors[idx] if idx < len(errors) else None
                metrics_for_item = item_metrics[idx] if idx < len(item_metrics) else None
                if result is None:
                    batch_results.append(
                        BatchItemResponse(
                            success=False,
                            aspect=item.aspect,
                            error=err or "Validation or generation failed",
                            metrics=metrics_for_item,
                        )
                    )
                else:
                    batch_results.append(
                        BatchItemResponse(
                            success=True,
                            aspect=result["aspect"],
                            snippet=result["snippet"],
                            error=None,
                            metrics=metrics_for_item,
                        )
                    )
            return BatchGenerateResponse(
                count=len(batch_results),
                results=batch_results,
                aggregate_metrics=aggregate_metrics,
            )
        except asyncio.TimeoutError:
            logger.error("Batch request timeout")
            raise HTTPException(status_code=504, detail="Request timeout")
        except ValueError as e:
            raise HTTPException(status_code=400, detail=str(e))
        except Exception as e:
            logger.error("Batch generate failed: %s", e, exc_info=True)
            raise HTTPException(status_code=500, detail="Internal server error")


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8011)  # Port 8011 to avoid conflict with rephrase (8010)
