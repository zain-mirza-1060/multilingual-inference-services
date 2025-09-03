import os
import logging
from typing import List
import torch
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
from .config import MODEL_PATH, TOKENIZER_PATH, MAX_LENGTH, SUPPORTED_LANGUAGES, MAREFA_MODEL_PATH, MAREFA_TOKENIZER_PATH

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tokenizer = None
model = None
device = None
marefa_tokenizer = None
marefa_model = None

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
        model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_PATH)

        if device_name == "cuda":
            model = model.to(device_name)
            if torch.cuda.is_available():
                model = model.half()
                logger.info("Model converted to half precision (FP16)")

        logger.info("Models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load models: {e}")
        raise

def _load_marefa_models() -> None:
    """
    Load Marefa translation models and tokenizer for English to Arabic.
    Thread-safe lazy loading with global state.
    """
    global marefa_tokenizer, marefa_model

    if marefa_tokenizer is not None:
        return

    device_name = get_device()
    logger.info(f"Loading Marefa models on device: {device_name}")

    try:
        marefa_tokenizer = AutoTokenizer.from_pretrained(MAREFA_TOKENIZER_PATH)
        marefa_model = AutoModelForSeq2SeqLM.from_pretrained(MAREFA_MODEL_PATH)

        if device_name == "cuda":
            marefa_model = marefa_model.to(device_name)
            if torch.cuda.is_available():
                marefa_model = marefa_model.half()
                logger.info("Marefa model converted to half precision (FP16)")

        logger.info("Marefa models loaded successfully")
    except Exception as e:
        logger.error(f"Failed to load Marefa models: {e}")
        raise

def translate(text: str, source_lang: str = "en", target_lang: str = "fr") -> str:
    """
    Translate text from source language to target language.
    Uses Marefa model for English to Arabic, M2M100 for all other pairs.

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
    if source_lang == "en" and target_lang == "ar":
        return _translate_with_marefa(text)
    
    return _translate_with_m2m(text, source_lang, target_lang)

def _translate_with_marefa(text: str) -> str:
    """
    Translate text using Marefa model (English to Arabic only).
    """
    _load_marefa_models()
    
    try:
        device_name = get_device()
        inputs = marefa_tokenizer(text, return_tensors="pt", max_length=MAX_LENGTH, truncation=True)

        if device_name == "cuda":
            inputs = {k: v.to(device_name) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = marefa_model.generate(
                **inputs,
                max_length=MAX_LENGTH,
                num_beams=4,
                early_stopping=True
            )

        translation = marefa_tokenizer.decode(outputs[0], skip_special_tokens=True)

        if translation and len(translation.strip()) > 0:
            logger.debug(f"Marefa translation successful: {text[:50]}... -> {translation[:50]}...")
            return translation
        else:
            raise TranslationError(f"Translation produced empty result for: {text[:50]}...")

    except Exception as e:
        logger.error(f"Marefa translation failed: {e}")
        raise TranslationError(f"Translation failed: {str(e)}")

def _translate_with_m2m(text: str, source_lang: str, target_lang: str) -> str:
    """
    Translate text using M2M100 model (all language pairs except en->ar).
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
                num_beams=4,
                early_stopping=True
            )

        translation = tokenizer.decode(outputs[0], skip_special_tokens=True)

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
    Uses translate() which automatically routes to the appropriate model.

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
