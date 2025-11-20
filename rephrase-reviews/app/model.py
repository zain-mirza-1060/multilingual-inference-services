"""Simplified rephrase pipeline using Qwen2.5-0.5B-Instruct with optimal parameters."""
import logging
import os
from typing import List, Optional
import threading

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    LLM = None
    SamplingParams = None
    VLLM_AVAILABLE = False

try:
    import fasttext
    FASTTEXT_AVAILABLE = True
except ImportError:
    FASTTEXT_AVAILABLE = False

from .config import (
    MAX_INPUT_TOKENS,
    MAX_NEW_TOKENS,
    MODEL_NAME,
    MODEL_PATH,
    REPETITION_PENALTY,
    TEMPERATURE,
    TOP_K,
    TOP_P,
    FASTTEXT_MODEL_PATH,
    GPU_MEMORY_UTILIZATION,
)

logger = logging.getLogger(__name__)

# Language code to full name mapping
LANG_MAP = {
    'en': 'English', 'es': 'Spanish', 'fr': 'French', 'de': 'German',
    'it': 'Italian', 'pt': 'Portuguese', 'nl': 'Dutch', 'pl': 'Polish',
    'ru': 'Russian', 'tr': 'Turkish', 'zh': 'Chinese', 'ja': 'Japanese',
    'ko': 'Korean', 'ar': 'Arabic', 'cs': 'Czech', 'da': 'Danish',
    'fi': 'Finnish', 'sv': 'Swedish', 'no': 'Norwegian', 'el': 'Greek',
    'he': 'Hebrew', 'th': 'Thai', 'vi': 'Vietnamese', 'id': 'Indonesian',
    'hi': 'Hindi', 'uk': 'Ukrainian', 'ro': 'Romanian', 'hu': 'Hungarian',
    'bg': 'Bulgarian', 'sk': 'Slovak', 'hr': 'Croatian', 'sr': 'Serbian',
    'sl': 'Slovenian', 'lt': 'Lithuanian', 'lv': 'Latvian', 'et': 'Estonian',
}

# System prompt - Direct, explicit instructions for fact preservation
# Uses "rephrase" which is semantically better for fact preservation (change wording, not content)
# Clear negative constraints prevent additions, removals, or changes to facts
SYSTEM_PROMPT = "You rephrase texts but you never add, remove or change facts."

# Engine state
_engine: Optional[LLM] = None
_hf_model: Optional[AutoModelForCausalLM] = None
_tokenizer: Optional[AutoTokenizer] = None
_fasttext_model = None
_device: Optional[str] = None
_engine_lock = threading.Lock()


def _load_model() -> None:
    """Lazy-load tokenizer and generation backend."""
    global _engine, _hf_model, _tokenizer, _device, _fasttext_model
    if _tokenizer is not None:
        return

    if torch.cuda.is_available():
        device_idx = torch.cuda.current_device()
        device_name = torch.cuda.get_device_name(device_idx)
        _device = f"cuda:{device_idx} ({device_name})"
    else:
        _device = "cpu"
    logger.info("Loading model from %s on %s", MODEL_PATH, _device)

    # Load tokenizer
    _tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH)

    # Load generation engine
    if torch.cuda.is_available() and VLLM_AVAILABLE:
        logger.info(f"Using vLLM for GPU inference (gpu_memory_utilization={GPU_MEMORY_UTILIZATION})")
        _engine = LLM(
            model=MODEL_PATH,
            trust_remote_code=True,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,  # Optimize memory for small models
        )
    else:
        logger.info("Using transformers for CPU inference")
        _hf_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
        _hf_model.to(_device)

    # Load FastText for language detection
    if FASTTEXT_AVAILABLE and os.path.exists(FASTTEXT_MODEL_PATH):
        logger.info("Loading FastText language detection model")
        _fasttext_model = fasttext.load_model(FASTTEXT_MODEL_PATH)
    else:
        logger.warning("FastText not available - language detection disabled")


def _detect_language(text: str) -> str:
    """Detect language using FastText. Returns language code (en, es, fr, etc)."""
    if _fasttext_model is None:
        return 'en'  # Default to English
    
    try:
        predictions = _fasttext_model.predict(text.replace('\n', ' '), k=1)
        detected = predictions[0][0].replace('__label__', '')
        return detected
    except Exception as e:
        logger.warning(f"Language detection failed: {e}")
        return 'en'


def _get_language_name(lang_code: Optional[str] = None, text: Optional[str] = None) -> str:
    """
    Get full language name from code, or auto-detect from text.
    
    Args:
        lang_code: Language code from DB (e.g., 'en', 'es', 'fr')
        text: Review text for auto-detection if no code provided
        
    Returns:
        Full language name (e.g., 'English', 'Spanish', 'French')
    """
    # If language code provided, use it
    if lang_code:
        return LANG_MAP.get(lang_code.lower(), 'English')
    
    # Fallback: auto-detect from text
    if text:
        detected_code = _detect_language(text)
        return LANG_MAP.get(detected_code, 'English')
    
    # Ultimate fallback
    return 'English'


def _calculate_dynamic_tokens(word_count: int) -> tuple[int, str]:
    """
    Calculate optimal max_new_tokens based on word count and return token band.
    
    Token Bands (optimized for batch processing and efficiency):
    - short: ≤10 words → 50 tokens (~23% of reviews)
    - medium: 11-30 words → 100 tokens (~35% of reviews)
    - medium_long: 31-50 words → 150 tokens (~19% of reviews)
    - long: 51-80 words → 200 tokens (~10% of reviews)
    - very_long: 81-120 words → 300 tokens (~8% of reviews)
    - ultra_long: 121-200 words → 400 tokens (~3% of reviews)
    - skip: >200 words → return None to signal "return original" (~1-2% of reviews)
    
    Note: max_new_tokens is an upper bound - model stops at EOS token or when done.
    These limits provide safety ceiling to prevent excessive generation while allowing
    complete rephrasing of longer reviews.
    
    Returns:
        Tuple of (max_new_tokens, band_name) or (None, 'skip') if too long
    """
    if word_count <= 10:
        return 50, "short"
    elif word_count <= 30:
        return 100, "medium"
    elif word_count <= 50:
        return 150, "medium_long"
    elif word_count <= 80:
        return 200, "long"
    elif word_count <= 120:
        return 300, "very_long"
    elif word_count <= 200:
        return 400, "ultra_long"
    else:
        return None, "skip"  # Too long, return original


def _build_prompt(text: str, language: str) -> str:
    """Build chat prompt with simple, effective template for Qwen2.5-0.5B-Instruct.
    
    Research shows: Qwen2.5-0.5B-Instruct works effectively WITHOUT a system prompt.
    For task-specific work like rewriting, put all instruction in user prompt.
    """
    messages = []
    # Only add system prompt if it's not None
    if SYSTEM_PROMPT:
        messages.append({"role": "system", "content": SYSTEM_PROMPT})
    # User prompt: Simple and direct - system prompt handles constraints
    # Uses "rephrase" to match system prompt for consistency
    messages.append({"role": "user", "content": f"Rephrase this {language} review in {language}: {text}"})
    return _tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def _generate_vllm(prompts: List[str], max_new_tokens: int) -> List[str]:
    """Generate using vLLM (GPU)."""
    sampling_params = SamplingParams(
        temperature=TEMPERATURE,
        top_p=TOP_P,
        top_k=TOP_K,
        repetition_penalty=REPETITION_PENALTY,
        max_tokens=max_new_tokens,
    )
    outputs = _engine.generate(prompts, sampling_params)
    return [output.outputs[0].text for output in outputs]


def _generate_transformers(prompts: List[str], max_new_tokens: int) -> List[str]:
    """Generate using transformers (CPU)."""
    results = []
    for prompt in prompts:
        inputs = _tokenizer(prompt, return_tensors="pt", max_length=MAX_INPUT_TOKENS, truncation=True)
        inputs = {k: v.to(_device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = _hf_model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=TEMPERATURE,
                do_sample=True,
                top_p=TOP_P,
                top_k=TOP_K,
                repetition_penalty=REPETITION_PENALTY,
            )
        
        # Decode only the generated part
        generated = outputs[0][inputs['input_ids'].shape[1]:]
        result = _tokenizer.decode(generated, skip_special_tokens=True)
        results.append(result)
    
    return results


def rephrase_text(text: str, language: Optional[str] = None) -> tuple[str, dict]:
    """
    Rephrase a single review.
    
    Args:
        text: Review text to rephrase
        language: Language code (e.g., 'en', 'es') or None for auto-detect
        
    Returns:
        Tuple of (rephrased_text, metrics_dict)
        metrics_dict contains: input_tokens, output_tokens, total_tokens, token_band
    """
    with _engine_lock:
        _load_model()
    
    # Get language name
    lang_name = _get_language_name(lang_code=language, text=text)
    
    # Calculate dynamic tokens based on word count
    word_count = len(text.split())
    max_new_tokens, token_band = _calculate_dynamic_tokens(word_count)
    
    # If review is too long (>200 words), return original
    if max_new_tokens is None:
        logger.info(f"Review too long ({word_count} words), returning original")
        return text, {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "token_band": token_band,
            "word_count": word_count,
            "skipped": True,
        }
    
    # Build prompt and generate
    prompt = _build_prompt(text, lang_name)
    
    # Count input tokens
    input_ids = _tokenizer.encode(prompt)
    input_tokens = len(input_ids)
    
    if _engine:
        results = _generate_vllm([prompt], max_new_tokens)
    else:
        results = _generate_transformers([prompt], max_new_tokens)
    
    rephrased = results[0].strip()
    
    # Count output tokens
    output_tokens = len(_tokenizer.encode(rephrased))
    
    # Calculate metrics
    metrics = {
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
        "token_band": token_band,
        "word_count": word_count,
        "skipped": False,
    }
    
    return rephrased, metrics


def rephrase_batch(texts: List[str], languages: Optional[List[str]] = None) -> tuple[List[str], dict]:
    """
    Rephrase a batch of reviews with optimized token-band grouping.
    
    Groups reviews by token band for efficient batch processing:
    - short (≤10 words): 50 tokens
    - medium (11-30 words): 100 tokens
    - medium_long (31-50 words): 150 tokens
    - long (51-80 words): 200 tokens
    - very_long (81-120 words): 300 tokens
    - ultra_long (121-200 words): 400 tokens
    - skip (>200 words): returns original text
    
    Args:
        texts: List of review texts
        languages: List of language codes (or None for auto-detect)
        
    Returns:
        Tuple of (rephrased_texts, metrics_dict)
        metrics_dict contains: input_tokens, output_tokens, total_tokens, band_distribution, skipped_count
    """
    with _engine_lock:
        _load_model()
    
    # Handle language hints
    if languages is None:
        languages = [None] * len(texts)
    elif len(languages) < len(texts):
        logger.warning(
            "languages list shorter than texts (%d vs %d); padding with auto-detect",
            len(languages),
            len(texts),
        )
        languages = languages + [None] * (len(texts) - len(languages))
    elif len(languages) > len(texts):
        logger.warning(
            "languages list longer than texts (%d vs %d); truncating extras",
            len(languages),
            len(texts),
        )
        languages = languages[:len(texts)]
    
    # Phase 1: Calculate token bands and language, then group by (token_band, language)
    # Structure: {(max_tokens, lang_name): [(idx, text, word_count, band), ...]}
    groups = {}
    skipped_reviews = []  # Reviews that are too long
    
    for idx, text in enumerate(texts):
        lang_code = languages[idx]
        word_count = len(text.split())
        max_tokens, band = _calculate_dynamic_tokens(word_count)
        lang_name = _get_language_name(lang_code=lang_code, text=text)
        
        # If review is too long, mark for skipping
        if max_tokens is None:
            skipped_reviews.append((idx, text, word_count, band))
            continue
        
        # Group by both token band AND language for optimal batching
        group_key = (max_tokens, lang_name)
        if group_key not in groups:
            groups[group_key] = []
        groups[group_key].append((idx, text, word_count, band))
    
    # Phase 2: Process each (token_band, language) group separately
    results_map = {}  # {idx: (rephrased, metrics)}
    band_counts = {}  # {band: count}
    lang_counts = {}  # {lang: count}
    
    # Handle skipped reviews (return original)
    for idx, text, word_count, band in skipped_reviews:
        logger.info(f"Review {idx} too long ({word_count} words), returning original")
        results_map[idx] = (
            text,
            {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "token_band": band,
                "word_count": word_count,
                "skipped": True,
            }
        )
        band_counts[band] = band_counts.get(band, 0) + 1
    
    for (max_tokens, lang_name), items in groups.items():
        # Build prompts for this group
        group_prompts = []
        group_indices = []
        
        for idx, text, word_count, band in items:
            prompt = _build_prompt(text, lang_name)
            group_prompts.append(prompt)
            group_indices.append((idx, word_count, band))
            band_counts[band] = band_counts.get(band, 0) + 1
            lang_counts[lang_name] = lang_counts.get(lang_name, 0) + 1
        
        # Generate for this group
        logger.info(f"Processing {len(group_prompts)} {lang_name} reviews with max_tokens={max_tokens} (band={items[0][3]})")
        if _engine:
            group_results = _generate_vllm(group_prompts, max_tokens)
        else:
            group_results = _generate_transformers(group_prompts, max_tokens)
        
        # Store results with metrics
        for (idx, word_count, band), prompt, rephrased in zip(group_indices, group_prompts, group_results):
            input_tokens = len(_tokenizer.encode(prompt))
            output_tokens = len(_tokenizer.encode(rephrased))
            results_map[idx] = (
                rephrased.strip(),
                {
                    "input_tokens": input_tokens,
                    "output_tokens": output_tokens,
                    "total_tokens": input_tokens + output_tokens,
                    "token_band": band,
                    "word_count": word_count,
                    "skipped": False,
                }
            )
    
    # Phase 3: Reconstruct results in original order and aggregate metrics
    rephrased_texts = []
    item_metrics_list = []  # Store individual metrics for each review
    total_input_tokens = 0
    total_output_tokens = 0
    
    for idx in range(len(texts)):
        rephrased, item_metrics = results_map[idx]
        rephrased_texts.append(rephrased)
        item_metrics_list.append(item_metrics)
        total_input_tokens += item_metrics["input_tokens"]
        total_output_tokens += item_metrics["output_tokens"]
    
    # Aggregate metrics
    metrics = {
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "band_distribution": band_counts,  # {"short": 23, "medium": 35, ...}
        "language_distribution": lang_counts,  # {"English": 50, "Spanish": 30, ...}
        "skipped_count": len(skipped_reviews),  # Number of reviews >200 words returned as original
        "item_metrics": item_metrics_list,  # Individual metrics for each review
    }
    
    return rephrased_texts, metrics


def get_model_info() -> dict:
    """Get model information."""
    with _engine_lock:
        _load_model()
    
    return {
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "device": _device,
        "engine": "vllm" if _engine else "transformers",
        "fasttext_available": _fasttext_model is not None,
    }


def warmup() -> None:
    """Warm up the model."""
    logger.info("Warming up model...")
    _, metrics = rephrase_text("This is a test review.", language="en")
    logger.info(f"Warmup complete - test metrics: {metrics}")
    logger.info("Warmup complete")
