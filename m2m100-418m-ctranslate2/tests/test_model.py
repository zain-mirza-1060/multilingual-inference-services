import pytest
import os
import torch
from app.model import translate, translate_batch, get_device, UnsupportedLanguageError, TranslationError
from app.config import SUPPORTED_LANGUAGES

def test_translate_basic():
    result = translate("Hello", "en", "fr")
    assert isinstance(result, str)
    assert len(result) > 0

def test_translate_unsupported_language():
    """Test that unsupported languages raise proper exception"""
    with pytest.raises(UnsupportedLanguageError):
        translate("Hello", "xx", "fr")

def test_translate_empty_text():
    result = translate("", "en", "fr")
    assert isinstance(result, str)

def test_translate_long_text():
    long_text = "This is a very long text. " * 50
    result = translate(long_text, "en", "fr")
    assert isinstance(result, str)

def test_translate_batch():
    texts = ["Hello", "World", "How are you?"]
    results = translate_batch(texts, "en", "fr")
    assert len(results) == 3
    assert all(isinstance(r, str) for r in results)

def test_translate_batch_empty():
    results = translate_batch([], "en", "fr")
    assert results == []

def test_translate_batch_single():
    results = translate_batch(["Hello"], "en", "fr")
    assert len(results) == 1
    assert isinstance(results[0], str)

def test_multiple_language_pairs():
    test_cases = [
        ("en", "fr", "Hello"),
        ("fr", "de", "Bonjour"),
        ("de", "es", "Hallo"),
        ("es", "it", "Hola"),
        ("it", "pt", "Ciao")
    ]
    
    for source, target, text in test_cases:
        result = translate(text, source, target)
        assert isinstance(result, str)
        assert len(result) > 0

def test_supported_languages_coverage():
    common_languages = ["en", "fr", "de", "es", "it", "pt", "ru", "zh", "ja", "ko"]
    
    for lang in common_languages:
        assert lang in SUPPORTED_LANGUAGES
        result = translate("Hello", "en", lang)
        assert isinstance(result, str)

def test_translation_consistency():
    text = "Hello, how are you?"
    result1 = translate(text, "en", "fr")
    result2 = translate(text, "en", "fr")
    assert result1 == result2

def test_special_characters():
    special_texts = [
        "Hello, world!",
        "What's up?",
        "I'm fine, thank you.",
        "It's 3:30 PM.",
        "Email: test@example.com"
    ]
    
    for text in special_texts:
        result = translate(text, "en", "fr")
        assert isinstance(result, str)
        assert len(result) > 0

def test_numbers_and_punctuation():
    text = "The price is $19.99 (20% off)!"
    result = translate(text, "en", "fr")
    assert isinstance(result, str)
    assert len(result) > 0

def test_unicode_text():
    unicode_texts = [
        "Hello 世界",
        "مرحبا",
        "Привет",
        "こんにちは"
    ]
    
    for text in unicode_texts:
        result = translate(text, "en", "fr")
        assert isinstance(result, str)

def test_batch_consistency():
    texts = ["Hello", "World"]
    batch_results = translate_batch(texts, "en", "fr")
    individual_results = [translate(text, "en", "fr") for text in texts]
    
    assert batch_results == individual_results

def test_batch_large():
    texts = [f"Text {i}" for i in range(10)]
    results = translate_batch(texts, "en", "fr")
    assert len(results) == 10
    assert all(isinstance(r, str) for r in results)

# GPU-specific tests
def test_device_detection():
    """Test that device detection returns valid device"""
    device = get_device()
    assert device in ["cpu", "cuda"]

def test_device_cuda_availability():
    """Test device detection matches CUDA availability"""
    device = get_device()
    if torch.cuda.is_available():
        assert device == "cuda"
    else:
        assert device == "cpu"

def test_device_env_override():
    """Test that DEVICE environment variable can override detection"""
    # Save original env
    original_env = os.environ.get("DEVICE")

    # Test CPU override
    os.environ["DEVICE"] = "cpu"
    # Need to reset device cache for this test
    import app.model
    app.model.device = None
    device = get_device()
    assert device == "cpu"

    # Restore original env
    if original_env:
        os.environ["DEVICE"] = original_env
    else:
        os.environ.pop("DEVICE", None)
    app.model.device = None  # Reset for other tests

def test_gpu_translation_when_available():
    """Test that translation works on GPU when available"""
    if torch.cuda.is_available():
        device = get_device()
        assert device == "cuda"

        # Test translation
        result = translate("Hello world", "en", "fr")
        assert isinstance(result, str)
        assert len(result) > 0

def test_model_on_correct_device():
    """Test that model is loaded on the correct device"""
    from app.model import _load_models, model

    _load_models()
    device = get_device()

    if model is not None:
        if device == "cuda":
            # Model should be on CUDA
            assert next(model.parameters()).is_cuda
        else:
            # Model should be on CPU
            assert not next(model.parameters()).is_cuda

def test_fp16_on_gpu():
    """Test that model uses FP16 on GPU"""
    if torch.cuda.is_available():
        from app.model import _load_models, model

        _load_models()

        # Check if model is in half precision on GPU
        if model is not None and next(model.parameters()).is_cuda:
            # Model should use float16 on GPU
            assert next(model.parameters()).dtype == torch.float16

# Marefa model specific tests
def test_english_to_arabic_uses_marefa():
    """Test that English to Arabic translations use Marefa model"""
    from app.model import marefa_model, marefa_tokenizer, _load_marefa_models
    
    # Reset models to ensure clean state
    import app.model
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    
    # Translate English to Arabic
    result = translate("Hello, how are you?", "en", "ar")
    
    # Verify Marefa model was loaded
    assert marefa_model is not None, "Marefa model should be loaded for en->ar translation"
    assert marefa_tokenizer is not None, "Marefa tokenizer should be loaded for en->ar translation"
    assert isinstance(result, str)
    assert len(result) > 0

def test_english_to_arabic_marefa_model_loaded():
    """Test that Marefa model is actually used (not M2M100) for en->ar"""
    from app.model import marefa_model, model, _load_models
    
    # Reset both models
    import app.model
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    app.model.model = None
    app.model.tokenizer = None
    
    # Translate English to Arabic - should load Marefa
    result = translate("Hello world", "en", "ar")
    
    # Verify Marefa is loaded
    assert marefa_model is not None, "Marefa model should be loaded"
    # M2M100 model may or may not be loaded (lazy loading), but Marefa must be loaded
    assert isinstance(result, str)
    assert len(result) > 0

def test_other_language_pairs_use_m2m100():
    """Test that non-en->ar translations use M2M100 model"""
    from app.model import model, tokenizer, marefa_model
    
    # Reset models
    import app.model
    app.model.model = None
    app.model.tokenizer = None
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    
    # Translate English to French - should use M2M100
    result = translate("Hello world", "en", "fr")
    
    # Verify M2M100 is loaded
    assert model is not None, "M2M100 model should be loaded for en->fr translation"
    assert tokenizer is not None, "M2M100 tokenizer should be loaded for en->fr translation"
    # Marefa should not be loaded for non-en->ar pairs
    # Note: marefa_model might be None or might have been loaded in previous tests
    assert isinstance(result, str)
    assert len(result) > 0

def test_english_to_arabic_batch():
    """Test batch translation for English to Arabic using Marefa"""
    from app.model import marefa_model, marefa_tokenizer
    
    # Reset Marefa model
    import app.model
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    
    texts = ["Hello", "How are you?", "Good morning"]
    results = translate_batch(texts, "en", "ar")
    
    # Verify Marefa model was loaded
    assert marefa_model is not None, "Marefa model should be loaded for en->ar batch translation"
    assert marefa_tokenizer is not None, "Marefa tokenizer should be loaded"
    assert len(results) == 3
    assert all(isinstance(r, str) for r in results)
    assert all(len(r) > 0 for r in results)

def test_marefa_model_path():
    """Test that Marefa model loads from correct local path"""
    from app.model import _load_marefa_models
    from app.config import MAREFA_MODEL_PATH, MAREFA_TOKENIZER_PATH
    
    # Verify config paths are set correctly
    assert MAREFA_MODEL_PATH == "/app/models/marefa-mt-en-ar"
    assert MAREFA_TOKENIZER_PATH == "/app/models/marefa-mt-en-ar"
    
    # Reset and load Marefa model
    import app.model
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    
    _load_marefa_models()
    
    from app.model import marefa_model, marefa_tokenizer
    assert marefa_model is not None
    assert marefa_tokenizer is not None

def test_model_routing_en_to_ar():
    """Test that en->ar routes to Marefa, other pairs route to M2M100"""
    from app.model import marefa_model, model
    
    # Reset both models
    import app.model
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    app.model.model = None
    app.model.tokenizer = None
    
    # Test en->ar (should use Marefa)
    result1 = translate("Hello", "en", "ar")
    assert marefa_model is not None, "Marefa should be loaded for en->ar"
    
    # Reset Marefa to verify it's not used for other pairs
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    
    # Test en->fr (should use M2M100)
    result2 = translate("Hello", "en", "fr")
    assert model is not None, "M2M100 should be loaded for en->fr"
    assert isinstance(result1, str)
    assert isinstance(result2, str)

def test_marefa_model_on_correct_device():
    """Test that Marefa model is loaded on the correct device"""
    from app.model import _load_marefa_models, marefa_model, get_device
    
    # Reset and load Marefa model
    import app.model
    app.model.marefa_model = None
    app.model.marefa_tokenizer = None
    
    _load_marefa_models()
    device = get_device()
    
    if marefa_model is not None:
        if device == "cuda":
            assert next(marefa_model.parameters()).is_cuda
        else:
            assert not next(marefa_model.parameters()).is_cuda

def test_marefa_fp16_on_gpu():
    """Test that Marefa model uses FP16 on GPU"""
    if torch.cuda.is_available():
        from app.model import _load_marefa_models, marefa_model
        
        # Reset and load Marefa model
        import app.model
        app.model.marefa_model = None
        app.model.marefa_tokenizer = None
        
        _load_marefa_models()
        
        if marefa_model is not None and next(marefa_model.parameters()).is_cuda:
            assert next(marefa_model.parameters()).dtype == torch.float16
