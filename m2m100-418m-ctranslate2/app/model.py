import os
import logging
from typing import List, Optional
import torch
import ctranslate2
from transformers import AutoTokenizer
from .config import MODEL_PATH, MAX_LENGTH, SUPPORTED_LANGUAGES, GPU_CACHE_CLEAR_FREQUENCY

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

tokenizer = None
translator = None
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
    Load CTranslate2 translator and tokenizer.
    Thread-safe lazy loading with global state.
    """
    global tokenizer, translator

    if tokenizer is not None:
        return

    device_name = get_device()
    logger.info(f"Loading models on device: {device_name}")

    try:
        # Load tokenizer from model path
        tokenizer = AutoTokenizer.from_pretrained(MODEL_PATH, clean_up_tokenization_spaces=True)

        # Determine compute type based on device
        if device_name == "cuda":
            compute_type = "float16"  # Use FP16 for GPU
        else:
            compute_type = "int8"  # Use INT8 quantization for CPU

        # Load CTranslate2 translator
        translator = ctranslate2.Translator(MODEL_PATH, device=device_name, compute_type=compute_type)

        logger.info(f"CTranslate2 translator loaded successfully with {compute_type} precision")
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
    Translate text using M2M100 CTranslate2 model (all language pairs).
    """
    _load_models()

    if source_lang not in SUPPORTED_LANGUAGES or target_lang not in SUPPORTED_LANGUAGES:
        raise UnsupportedLanguageError(f"Unsupported language pair: {source_lang} -> {target_lang}")

    try:
        # Set source language for tokenizer
        tokenizer.src_lang = source_lang

        # Tokenize input text and convert to tokens (not IDs)
        source_tokens = tokenizer.convert_ids_to_tokens(tokenizer.encode(text))

        # Prepare target prefix with target language token
        target_prefix = [tokenizer.lang_code_to_token[target_lang]]

        # Translate with CTranslate2
        results = translator.translate_batch(
            source=[source_tokens],
            target_prefix=[target_prefix],
            max_batch_size=1,
            beam_size=2,
            max_decoding_length=MAX_LENGTH
        )

        # Get the translated tokens and remove the first token (target language prefix)
        translated_tokens = results[0].hypotheses[0][1:]

        # Convert tokens back to IDs and decode to text
        translation = tokenizer.decode(tokenizer.convert_tokens_to_ids(translated_tokens))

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
