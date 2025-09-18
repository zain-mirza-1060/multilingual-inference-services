import pytest
import time
import threading
from app.utils import EnhancedRateLimiter, LRUCache, TranslationCache

def test_rate_limiter_allow_requests():
    limiter = EnhancedRateLimiter(5, 60, 10)

    for _ in range(5):
        assert limiter.allow_request() == True

    assert limiter.allow_request() == False

def test_rate_limiter_time_window():
    limiter = EnhancedRateLimiter(2, 1, 10)

    assert limiter.allow_request() == True
    assert limiter.allow_request() == True
    assert limiter.allow_request() == False

    time.sleep(1.1)
    assert limiter.allow_request() == True

def test_rate_limiter_thread_safety():
    limiter = EnhancedRateLimiter(10, 60, 10)
    results = []

    def make_request():
        results.append(limiter.allow_request())

    threads = [threading.Thread(target=make_request) for _ in range(15)]

    for thread in threads:
        thread.start()

    for thread in threads:
        thread.join()

    assert sum(results) == 10
    assert len(results) == 15

def test_lru_cache_basic():
    cache = LRUCache(3)
    
    cache.set("key1", "value1")
    assert cache.get("key1") == "value1"
    assert cache.get("key2") is None

def test_lru_cache_eviction():
    cache = LRUCache(2)
    
    cache.set("key1", "value1")
    cache.set("key2", "value2")
    cache.set("key3", "value3")
    
    assert cache.get("key1") is None
    assert cache.get("key2") == "value2"
    assert cache.get("key3") == "value3"

def test_lru_cache_reorder():
    cache = LRUCache(2)
    
    cache.set("key1", "value1")
    cache.set("key2", "value2")
    cache.get("key1")
    cache.set("key3", "value3")
    
    assert cache.get("key1") == "value1"
    assert cache.get("key2") is None
    assert cache.get("key3") == "value3"

def test_lru_cache_stats():
    cache = LRUCache(10)
    
    cache.set("key1", "value1")
    cache.get("key1")
    cache.get("key2")
    
    stats = cache.get_stats()
    assert stats["hits"] == 1
    assert stats["misses"] == 1
    assert stats["hit_rate"] == "50.0%"
    assert stats["size"] == 1
    assert stats["max_size"] == 10

def test_lru_cache_thread_safety():
    cache = LRUCache(100)
    results = []
    
    def set_value(i):
        cache.set(f"key{i}", f"value{i}")
        results.append(cache.get(f"key{i}"))
    
    threads = [threading.Thread(target=set_value, args=(i,)) for i in range(50)]
    
    for thread in threads:
        thread.start()
    
    for thread in threads:
        thread.join()
    
    assert len(results) == 50
    assert all(r is not None for r in results)

def test_translation_cache_basic():
    cache = TranslationCache(10)
    
    cache.set("key1", "value1")
    assert cache.get("key1") == "value1"
    assert cache.get("key2") is None

def test_translation_cache_stats():
    cache = TranslationCache(10)
    
    cache.set("key1", "value1")
    cache.get("key1")
    cache.get("key2")
    
    stats = cache.get_stats()
    assert "hits" in stats
    assert "misses" in stats
    assert "hit_rate" in stats
    assert "size" in stats
    assert "max_size" in stats

def test_translation_cache_eviction():
    cache = TranslationCache(2)
    
    cache.set("key1", "value1")
    cache.set("key2", "value2")
    cache.set("key3", "value3")
    
    assert cache.get("key1") is None
    assert cache.get("key2") == "value2"
    assert cache.get("key3") == "value3"

def test_cache_performance():
    cache = LRUCache(1000)
    
    start_time = time.time()
    
    for i in range(1000):
        cache.set(f"key{i}", f"value{i}")
    
    for i in range(1000):
        cache.get(f"key{i}")
    
    end_time = time.time()
    duration = end_time - start_time
    
    assert duration < 1.0

def test_rate_limiter_performance():
    limiter = EnhancedRateLimiter(1000, 60, 100)

    start_time = time.time()

    for _ in range(1000):
        limiter.allow_request()

    end_time = time.time()
    duration = end_time - start_time

    assert duration < 1.0

def test_cache_memory_efficiency():
    cache = LRUCache(100)
    
    for i in range(200):
        cache.set(f"key{i}", f"value{i}")
    
    stats = cache.get_stats()
    assert stats["size"] == 100
    assert stats["max_size"] == 100

def test_concurrent_cache_operations():
    cache = TranslationCache(50)
    
    def worker(worker_id):
        for i in range(10):
            key = f"worker{worker_id}_key{i}"
            value = f"worker{worker_id}_value{i}"
            cache.set(key, value)
            assert cache.get(key) == value
    
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(5)]
    
    for thread in threads:
        thread.start()
    
    for thread in threads:
        thread.join()
    
    stats = cache.get_stats()
    assert stats["size"] <= 50
