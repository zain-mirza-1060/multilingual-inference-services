"""Simple FastAPI service for text rephrasing."""
import logging
from typing import List, Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from .config import SERVICE_TITLE, SERVICE_VERSION
from .model import rephrase_text, rephrase_batch, get_model_info, warmup

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(
    title=SERVICE_TITLE,
    version=SERVICE_VERSION,
    description="Multilingual review rephrasing using Qwen2.5-0.5B-Instruct with optimal parameters",
)


# Request/Response models
class RephraseRequest(BaseModel):
    text: str = Field(..., description="Text to rephrase", min_length=1, max_length=2000)
    language: Optional[str] = Field(None, description="Language code (e.g., 'en', 'es'). Auto-detected if not provided.")


class BatchRephraseRequest(BaseModel):
    texts: List[str] = Field(..., description="List of texts to rephrase", min_items=1, max_items=128)
    languages: Optional[List[str]] = Field(
        None,
        description="Optional language codes aligned with texts (e.g., ['en','es']). Auto-detected if not provided."
    )


class RephraseResponse(BaseModel):
    original: str
    rephrased: str
    model: str
    metrics: dict  # input_tokens, output_tokens, total_tokens


class BatchRephraseResponse(BaseModel):
    count: int
    results: List[RephraseResponse]
    model: str
    total_metrics: dict  # Aggregated input_tokens, output_tokens, total_tokens


class ModelInfoResponse(BaseModel):
    model_name: str
    model_path: str
    device: str
    engine: str
    fasttext_available: bool


# Routes
@app.get("/")
async def root():
    """Root endpoint."""
    return {
        "service": SERVICE_TITLE,
        "version": SERVICE_VERSION,
        "status": "running",
        "endpoints": {
            "rephrase": "/rephrase",
            "batch": "/batch",
            "info": "/info",
            "health": "/health",
        }
    }


@app.get("/health")
async def health():
    """Health check endpoint."""
    try:
        model_info = get_model_info()
        return {
            "status": "healthy",
            "model_loaded": True,
            "device": model_info["device"],
            "engine": model_info["engine"],
            "fasttext_available": model_info["fasttext_available"],
        }
    except Exception as e:
        logger.error(f"Health check failed: {e}")
        return {
            "status": "unhealthy",
            "model_loaded": False,
            "error": str(e),
        }


@app.get("/info", response_model=ModelInfoResponse)
async def info():
    """Get model information."""
    try:
        return get_model_info()
    except Exception as e:
        logger.error(f"Failed to get model info: {e}")
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/rephrase", response_model=RephraseResponse)
async def rephrase_single(request: RephraseRequest):
    """Rephrase a single text."""
    try:
        rephrased, metrics = rephrase_text(request.text, language=request.language)
        model_info = get_model_info()
        return RephraseResponse(
            original=request.text,
            rephrased=rephrased,
            model=model_info["model_path"],
            metrics=metrics,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Rephrase failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


@app.post("/batch", response_model=BatchRephraseResponse)
async def rephrase_multiple(request: BatchRephraseRequest):
    """Rephrase multiple texts in batch."""
    try:
        rephrased_texts, total_metrics = rephrase_batch(request.texts, languages=request.languages)
        model_info = get_model_info()
        
        # For batch, return aggregated metrics in total_metrics
        # Individual item metrics are returned from rephrase_batch
        results = []
        for idx, (orig, reph) in enumerate(zip(request.texts, rephrased_texts)):
            # Use actual per-item metrics from batch processing
            item_metrics = total_metrics["item_metrics"][idx]
            results.append(RephraseResponse(
                original=orig,
                rephrased=reph,
                model=model_info["model_path"],
                metrics=item_metrics,
            ))
        
        return BatchRephraseResponse(
            count=len(results),
            results=results,
            model=model_info["model_path"],
            total_metrics=total_metrics,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))
    except Exception as e:
        logger.error(f"Batch rephrase failed: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")


# Startup event
@app.on_event("startup")
async def startup_event():
    """Initialize the model on startup."""
    logger.info("Starting rephrase service...")
    try:
        warmup()
        logger.info("Service started successfully")
    except Exception as e:
        logger.error(f"Failed to start service: {e}")
        raise


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8010)
