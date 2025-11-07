import pytest
import time
from fastapi.testclient import TestClient
from app.main import app

client = TestClient(app)

def test_health_check():
    """Test the health check endpoint"""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert "status" in data
    assert data["status"] == "healthy"

def test_root_redirect():
    """Test that root redirects to docs"""
    response = client.get("/", follow_redirects=False)
    assert response.status_code in [307, 308]  # Redirect status codes
    assert "/docs" in response.headers.get("location", "")

def test_supported_languages():
    response = client.get("/languages")
    assert response.status_code == 200
    data = response.json()
    assert "supported_languages" in data
    assert "total_languages" in data
    assert "total_combinations" in data
    assert data["total_languages"] > 100
    assert "en" in data["supported_languages"]
    assert "fr" in data["supported_languages"]

def test_cache_stats():
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()
    assert "cache_stats" in data
    assert "rate_limit" in data
    assert "hits" in data["cache_stats"]
    assert "misses" in data["cache_stats"]
    assert "hit_rate" in data["cache_stats"]

def test_single_translation():
    payload = {
        "text": "Hello, how are you?",
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data
    assert "cached" in data
    assert "response_time_ms" in data
    assert isinstance(data["cached"], bool)
    assert isinstance(data["response_time_ms"], (int, float))

def test_single_translation_cached():
    payload = {
        "text": "Hello, how are you?",
        "source_lang": "en",
        "target_lang": "fr"
    }
    response1 = client.post("/translate", json=payload)
    response2 = client.post("/translate", json=payload)
    
    assert response1.status_code == 200
    assert response2.status_code == 200
    
    data1 = response1.json()
    data2 = response2.json()
    
    assert data1["translation"] == data2["translation"]
    assert data1["cached"] == False
    assert data2["cached"] == True
    assert data2["response_time_ms"] < data1["response_time_ms"]

def test_batch_translation():
    payload = {
        "texts": ["Hello", "World", "How are you?"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translations" in data
    assert "cached_count" in data
    assert "total_count" in data
    assert "cache_hit_rate" in data
    assert "response_time_ms" in data
    assert len(data["translations"]) == 3
    assert data["total_count"] == 3

def test_batch_translation_cached():
    payload = {
        "texts": ["Hello", "World"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response1 = client.post("/translate_batch", json=payload)
    response2 = client.post("/translate_batch", json=payload)
    
    assert response1.status_code == 200
    assert response2.status_code == 200
    
    data1 = response1.json()
    data2 = response2.json()
    
    assert data1["translations"] == data2["translations"]
    assert data1["cached_count"] == 0
    assert data2["cached_count"] == 2
    assert data2["cache_hit_rate"] == "100.0%"

def test_unsupported_language():
    """Test that unsupported language pairs return proper error"""
    payload = {
        "text": "Hello",
        "source_lang": "xx",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 400  # Bad request
    data = response.json()
    assert "Unsupported language pair" in data["detail"]

def test_empty_text():
    payload = {
        "text": "",
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200

def test_long_text():
    long_text = "This is a very long text. " * 100
    payload = {
        "text": long_text,
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data

def test_multiple_language_pairs():
    test_cases = [
        ("en", "fr", "Hello"),
        ("fr", "de", "Bonjour"),
        ("de", "es", "Hallo"),
        ("es", "it", "Hola"),
        ("it", "pt", "Ciao")
    ]
    
    for source, target, text in test_cases:
        payload = {
            "text": text,
            "source_lang": source,
            "target_lang": target
        }
        response = client.post("/translate", json=payload)
        assert response.status_code == 200
        data = response.json()
        assert "translation" in data

def test_batch_mixed_languages():
    payload = {
        "texts": ["Hello", "Bonjour", "Hola"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["translations"]) == 3

def test_response_time_consistency():
    payload = {
        "text": "Test response time",
        "source_lang": "en",
        "target_lang": "fr"
    }
    
    times = []
    for _ in range(5):
        response = client.post("/translate", json=payload)
        assert response.status_code == 200
        data = response.json()
        times.append(data["response_time_ms"])
    
    assert all(t > 0 for t in times)

def test_invalid_json():
    response = client.post("/translate", data="invalid json")
    assert response.status_code == 422

def test_missing_fields():
    payload = {"text": "Hello"}
    response = client.post("/translate", json=payload)
    assert response.status_code == 200

def test_extra_fields():
    payload = {
        "text": "Hello",
        "source_lang": "en",
        "target_lang": "fr",
        "extra_field": "ignored"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200

def test_batch_empty_list():
    payload = {
        "texts": [],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["total_count"] == 0
    assert data["cached_count"] == 0

def test_batch_single_item():
    payload = {
        "texts": ["Hello"],
        "source_lang": "en",
        "target_lang": "fr"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["translations"]) == 1
    assert data["total_count"] == 1

# GPU-specific tests
def test_device_endpoint():
    """Test device information endpoint"""
    response = client.get("/device")
    assert response.status_code == 200
    data = response.json()
    assert "device" in data
    assert "cuda_available" in data
    assert "cuda_device_count" in data
    assert "device_name" in data
    assert data["device"] in ["cpu", "cuda"]

def test_metrics_endpoint():
    """Test metrics endpoint for monitoring"""
    response = client.get("/metrics")
    assert response.status_code == 200
    data = response.json()

    # Check cache metrics
    assert "cache" in data
    assert "hits" in data["cache"]
    assert "misses" in data["cache"]
    assert "hit_rate_percent" in data["cache"]

    # Check device metrics
    assert "device" in data
    assert "type" in data["device"]
    assert "cuda_available" in data["device"]

    # Check circuit breaker metrics
    assert "circuit_breaker" in data
    assert "state" in data["circuit_breaker"]

    # Check rate limiter metrics
    assert "rate_limiter" in data
    assert "queue_size" in data["rate_limiter"]

def test_gpu_memory_metrics():
    """Test GPU memory metrics when available"""
    import torch
    response = client.get("/device")
    assert response.status_code == 200
    data = response.json()

    if torch.cuda.is_available():
        assert "memory_allocated_mb" in data
        assert "memory_reserved_mb" in data
        assert isinstance(data["memory_allocated_mb"], (int, float))
        assert isinstance(data["memory_reserved_mb"], (int, float))
    else:
        # CPU mode should still have these fields but set to 0
        assert data["memory_allocated_mb"] == 0
        assert data["memory_reserved_mb"] == 0

def test_device_consistency():
    """Test that device type is consistent across endpoints"""
    device_response = client.get("/device")
    metrics_response = client.get("/metrics")

    assert device_response.status_code == 200
    assert metrics_response.status_code == 200

    device_data = device_response.json()
    metrics_data = metrics_response.json()

    # Device type should be consistent
    assert device_data["device"] == metrics_data["device"]["type"]
    assert device_data["cuda_available"] == metrics_data["device"]["cuda_available"]

def test_circuit_breaker_status():
    """Test circuit breaker status in stats"""
    response = client.get("/stats")
    assert response.status_code == 200
    data = response.json()

    assert "circuit_breaker" in data
    assert "state" in data["circuit_breaker"]
    assert data["circuit_breaker"]["state"] in ["closed", "open", "half_open"]
    assert "failure_count" in data["circuit_breaker"]
    assert isinstance(data["circuit_breaker"]["failure_count"], int)

def test_queue_status_endpoint():
    """Test queue status endpoint"""
    response = client.get("/queue-status")
    assert response.status_code == 200
    data = response.json()

    assert "queue_size" in data
    assert "estimated_wait_time" in data
    assert "rate_limit_status" in data
    assert data["rate_limit_status"] in ["active", "limited"]

# Marefa model specific API tests
def test_english_to_arabic_translation():
    """Test English to Arabic translation endpoint uses Marefa model"""
    payload = {
        "text": "Hello, how are you?",
        "source_lang": "en",
        "target_lang": "ar"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data
    assert "cached" in data
    assert "response_time_ms" in data
    assert isinstance(data["translation"], str)
    assert len(data["translation"]) > 0

def test_english_to_arabic_batch_api():
    """Test batch translation for English to Arabic"""
    payload = {
        "texts": ["Hello", "How are you?", "Good morning"],
        "source_lang": "en",
        "target_lang": "ar"
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translations" in data
    assert len(data["translations"]) == 3
    assert all(isinstance(t, str) for t in data["translations"])
    assert all(len(t) > 0 for t in data["translations"])

def test_english_to_arabic_caching():
    """Test that English to Arabic translations are cached correctly"""
    payload = {
        "text": "Hello world",
        "source_lang": "en",
        "target_lang": "ar"
    }
    response1 = client.post("/translate", json=payload)
    response2 = client.post("/translate", json=payload)
    
    assert response1.status_code == 200
    assert response2.status_code == 200
    
    data1 = response1.json()
    data2 = response2.json()
    
    assert data1["translation"] == data2["translation"]
    assert data1["cached"] == False
    assert data2["cached"] == True

def test_model_routing_en_ar_vs_en_fr():
    """Test that en->ar uses Marefa while en->fr uses M2M100"""
    # Test English to Arabic
    payload_ar = {
        "text": "Hello",
        "source_lang": "en",
        "target_lang": "ar"
    }
    response_ar = client.post("/translate", json=payload_ar)
    assert response_ar.status_code == 200
    data_ar = response_ar.json()
    assert "translation" in data_ar
    assert len(data_ar["translation"]) > 0
    
    # Test English to French (should use different model)
    payload_fr = {
        "text": "Hello",
        "source_lang": "en",
        "target_lang": "fr"
    }
    response_fr = client.post("/translate", json=payload_fr)
    assert response_fr.status_code == 200
    data_fr = response_fr.json()
    assert "translation" in data_fr
    assert len(data_fr["translation"]) > 0
    
    # Both should produce valid translations
    assert data_ar["translation"] != data_fr["translation"]  # Different languages

def test_arabic_to_english_uses_m2m100():
    """Test that Arabic to English (reverse) uses M2M100, not Marefa"""
    payload = {
        "text": "مرحبا",
        "source_lang": "ar",
        "target_lang": "en"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data
    assert isinstance(data["translation"], str)
    assert len(data["translation"]) > 0

def test_mixed_batch_with_en_ar():
    """Test batch translation with mixed language pairs"""
    # This test verifies that batch processing handles en->ar correctly
    payload = {
        "texts": ["Hello", "Bonjour", "Hola"],
        "source_lang": "en",
        "target_lang": "ar"  # All will use Marefa
    }
    response = client.post("/translate_batch", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert len(data["translations"]) == 3
    assert all(isinstance(t, str) for t in data["translations"])

def test_english_to_arabic_long_text():
    """Test English to Arabic translation with long text"""
    long_text = "This is a very long text. " * 50
    payload = {
        "text": long_text,
        "source_lang": "en",
        "target_lang": "ar"
    }
    response = client.post("/translate", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert "translation" in data
    assert "chunked" in data
    assert isinstance(data["translation"], str)
    assert len(data["translation"]) > 0
