import os
import logging
from typing import List, Optional
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .config import MODEL_PATH, TOKENIZER_PATH, MAX_LENGTH, SUPPORTED_LANGUAGES, GPU_CACHE_CLEAR_FREQUENCY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tokenizer = None
model = None
device = None


# Global request counter for GPU cache management
request_counter = 0

class TranslationError(Exception):
    """Custom exception for translation errors"""
    pass

class UnsupportedLanguageError(Exception):
    """Custom exception for unsupported language pairs"""
    pass

def get_device() -> str:
    """
    Get the device (CPU/CUDA) for model inference.

    Returns:
        str: Device name ('cpu' or 'cuda')
    """
    global device
    if device is not None:
        return device

    device_env = os.getenv("DEVICE", "auto").lower()

    if device_env == "cpu":
        device = "cpu"
    elif device_env == "cuda" or device_env == "gpu":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            logger.warning("CUDA requested but not available, falling back to CPU")
            device = "cpu"
    else:
        if torch.cuda.is_available():
            device = "cuda"
            logger.info("CUDA available, using GPU")
        else:
            device = "cpu"
            logger.info("CUDA not available, using CPU")

    return device

def _load_models() -> None:
    """
    Load translation models and tokenizer.
    Thread-safe lazy loading with global state.
    """
    global tokenizer, model

    if tokenizer is not None:
        return

    device_name = get_device()
    logger.info(f"Loading models on device: {device_name}")

    try:
        tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_PATH)

        model = AutoModelForSeq2SeqLM.from_pretrained(
            MODEL_PATH,
            attn_implementation="sdpa"  
        )

        if device_name == "cuda":
            model = model.to(device_name)
            if torch.cuda.is_available():
                model = model.half()
                logger.info("Model converted to half precision (FP16)")

        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise


def _clear_gpu_cache_if_needed() -> None:
    """
    Clear GPU cache periodically to prevent memory fragmentation.
    Called after every GPU_CACHE_CLEAR_FREQUENCY requests.
    """
    global request_counter

    request_counter += 1
    if request_counter % GPU_CACHE_CLEAR_FREQUENCY == 0:
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            logger.debug(f"GPU cache cleared after {request_counter} requests")

def translate(text: str, source_lang: str = "en", target_lang: str = "fr") -> str:
    """
    Translate text from source language to target language using M2M100 model.

    Args:
        text: Text to translate
        source_lang: Source language code
        target_lang: Target language code

    Returns:
        str: Translated text

    Raises:
        UnsupportedLanguageError: If language pair is not supported
        TranslationError: If translation fails
    """
    return _translate_with_m2m(text, source_lang, target_lang)



def _translate_with_m2m(text: str, source_lang: str, target_lang: str) -> str:
    """
    Translate text using M2M100 model (all language pairs).
    """
    _load_models()

    if source_lang not in SUPPORTED_LANGUAGES or target_lang not in SUPPORTED_LANGUAGES:
        raise UnsupportedLanguageError(f"Unsupported language pair: {source_lang} -> {target_lang}")

    try:
        device_name = get_device()
        tokenizer.src_lang = source_lang
        inputs = tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)

        if device_name == "cuda":
            inputs = {k: v.to(device_name) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model.generate(
                **inputs,
                forced_bos_token_id=tokenizer.get_lang_id(target_lang),
                max_length=MAX_LENGTH,
                num_beams=2,  
                early_stopping=True
            )

        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)
        # Clear GPU cache periodically
        _clear_gpu_cache_if_needed()

        if translation and len(translation.strip()) > 0:
            logger.debug(f"Translation successful: {text[:50]}... -> {translation[:50]}...")
            return translation
        else:
            raise TranslationError(f"Translation produced empty result for: {text[:50]}...")

    except UnsupportedLanguageError:
        raise
    except TranslationError:
        raise
    except Exception as e:
        logger.error(f"Translation failed: {e}")
        raise TranslationError(f"Translation failed: {str(e)}")

def translate_batch(texts: List[str], source_lang: str = "en", target_lang: str = "fr") -> List[str]:
    """
    Translate a batch of texts from source language to target language.
    Args:
        texts: List of texts to translate
        source_lang: Source language code
        target_lang: Target language code

    Returns:
        List[str]: List of translated texts

    Raises:
        UnsupportedLanguageError: If language pair is not supported
        TranslationError: If translation fails
    """
    translations = []
    for text in texts:
        translations.append(translate(text, source_lang, target_lang))
    return translations
