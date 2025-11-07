import time
import threading
import asyncio
import concurrent.futures
import re
from collections import deque, OrderedDict
from functools import partial
from typing import Optional, List, Dict, Any
from enum import Enum

class CircuitState(Enum):
    CLOSED = "closed"
    OPEN = "open"
    HALF_OPEN = "half_open"

class CircuitBreaker:
    def __init__(self, failure_threshold: int = 10, timeout: int = 60):
        self.failure_threshold = failure_threshold
        self.timeout = timeout
        self.failure_count = 0
        self.last_failure_time = None
        self.state = CircuitState.CLOSED
        self._lock = threading.Lock()

    def call(self, func, *args, **kwargs):
        with self._lock:
            if self.state == CircuitState.OPEN:
                if time.time() - self.last_failure_time > self.timeout:
                    self.state = CircuitState.HALF_OPEN
                else:
                    raise Exception("Circuit breaker is OPEN")
            
            try:
                result = func(*args, **kwargs)
                if self.state == CircuitState.HALF_OPEN:
                    self.state = CircuitState.CLOSED
                    self.failure_count = 0
                return result
            except Exception as e:
                self.failure_count += 1
                self.last_failure_time = time.time()
                if self.failure_count >= self.failure_threshold:
                    self.state = CircuitState.OPEN
                raise e

class EnhancedRateLimiter:
    def __init__(self, max_requests: int, per_seconds: int, max_queue_size: int = 100):
        self.max_requests = max_requests
        self.per_seconds = per_seconds
        self.max_queue_size = max_queue_size
        self.request_times = deque()
        self.queue = deque()
        self._lock = threading.Lock()
        self._processing = False

    def allow_request(self) -> bool:
        with self._lock:
            current_time = time.time()
            # Clean old requests
            while self.request_times and self.request_times[0] < current_time - self.per_seconds:
                self.request_times.popleft()
            
            if len(self.request_times) < self.max_requests:
                self.request_times.append(current_time)
                return True
            return False

    def queue_request(self, request_id: str) -> bool:
        with self._lock:
            if len(self.queue) >= self.max_queue_size:
                return False
            self.queue.append((request_id, time.time()))
            return True

    def get_queued_request(self) -> Optional[str]:
        with self._lock:
            if not self.queue:
                return None
            request_id, _ = self.queue.popleft()
            return request_id

    def get_queue_size(self) -> int:
        with self._lock:
            return len(self.queue)

    def get_estimated_wait_time(self) -> float:
        with self._lock:
            if not self.request_times:
                return 0.0
            oldest_request = self.request_times[0]
            return max(0, self.per_seconds - (time.time() - oldest_request))


class LRUCache:
    def __init__(self, max_size: int = 1000):
        self.cache = OrderedDict()
        self.max_size = max_size
        self._lock = threading.RLock()
        self.hits = 0
        self.misses = 0

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
                self.hits += 1
                return self.cache[key]
            self.misses += 1
            return None

    def set(self, key: str, value: str) -> None:
        with self._lock:
            if key in self.cache:
                self.cache.move_to_end(key)
            else:
                if len(self.cache) >= self.max_size:
                    self.cache.popitem(last=False)
            self.cache[key] = value

    def get_stats(self) -> Dict[str, Any]:
        total = self.hits + self.misses
        hit_rate = (self.hits / total * 100) if total > 0 else 0
        return {
            "hits": self.hits,
            "misses": self.misses,
            "hit_rate": f"{hit_rate:.1f}%",
            "size": len(self.cache),
            "max_size": self.max_size
        }

class TranslationCache:
    def __init__(self, max_size: int = 2000):
        self.cache = LRUCache(max_size)

    def get(self, key: str) -> Optional[str]:
        return self.cache.get(key)

    def set(self, key: str, value: str) -> None:
        self.cache.set(key, value)

    def get_stats(self) -> Dict[str, Any]:
        return self.cache.get_stats()

class TextChunker:
    def __init__(self, target_tokens: int = 100, max_tokens: int = 1024):
        self.target_tokens = target_tokens
        self.max_tokens = max_tokens
        self.estimated_chars_per_token = 4
    
    def estimate_tokens(self, text: str) -> int:
        return len(text) // self.estimated_chars_per_token
    
    def split_by_sentences(self, text: str) -> List[str]:
        sentences = re.split(r'(?<=[.!?])\s+', text.strip())
        return [s.strip() for s in sentences if s.strip()]
    
    def split_by_paragraphs(self, text: str) -> List[str]:
        paragraphs = text.split('\n\n')
        return [p.strip() for p in paragraphs if p.strip()]
    
    def create_chunks(self, text: str) -> List[str]:
        if self.estimate_tokens(text) <= self.target_tokens:
            return [text]
        
        chunks = []
        current_chunk = ""
        paragraphs = self.split_by_paragraphs(text)
        
        for paragraph in paragraphs:
            if self.estimate_tokens(paragraph) <= self.target_tokens:
                if self.estimate_tokens(current_chunk + paragraph) <= self.target_tokens:
                    current_chunk += ("\n\n" if current_chunk else "") + paragraph
                else:
                    if current_chunk:
                        chunks.append(current_chunk.strip())
                    current_chunk = paragraph
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                    current_chunk = ""
                
                sentences = self.split_by_sentences(paragraph)
                for sentence in sentences:
                    if self.estimate_tokens(current_chunk + sentence) <= self.target_tokens:
                        current_chunk += (" " if current_chunk else "") + sentence
                    else:
                        if current_chunk:
                            chunks.append(current_chunk.strip())
                        current_chunk = sentence
                        
                        if self.estimate_tokens(sentence) > self.target_tokens:
                            words = sentence.split()
                            temp_chunk = ""
                            for word in words:
                                if self.estimate_tokens(temp_chunk + word) <= self.target_tokens:
                                    temp_chunk += (" " if temp_chunk else "") + word
                                else:
                                    if temp_chunk:
                                        chunks.append(temp_chunk.strip())
                                    temp_chunk = word
                            current_chunk = temp_chunk
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks

class ParallelTranslator:
    def __init__(self, max_workers: int = 4):
        self.max_workers = max_workers
        self.chunker = TextChunker()
        self._model_loaded = False
    
    def translate_chunk(self, chunk: str, source_lang: str, target_lang: str, translate_func) -> str:
        try:
            return translate_func(chunk, source_lang, target_lang)
        except Exception as e:
            return f"Translation failed for chunk: {str(e)}"
    
    def translate_chunks_parallel(self, chunks: List[str], source_lang: str, target_lang: str, translate_func) -> List[str]:
        if len(chunks) == 1:
            return [self.translate_chunk(chunks[0], source_lang, target_lang, translate_func)]
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=min(self.max_workers, len(chunks))) as executor:
            translate_partial = partial(self.translate_chunk, 
                                     source_lang=source_lang, 
                                     target_lang=target_lang, 
                                     translate_func=translate_func)
            
            future_to_chunk = {executor.submit(translate_partial, chunk): chunk for chunk in chunks}
            
            results = []
            for future in concurrent.futures.as_completed(future_to_chunk):
                try:
                    result = future.result()
                    results.append(result)
                except Exception as e:
                    results.append(f"Translation failed: {str(e)}")
            
            return results
    
    async def translate_chunks_async(self, chunks: List[str], source_lang: str, target_lang: str, translate_func) -> List[str]:
        loop = asyncio.get_event_loop()
        
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            tasks = []
            for chunk in chunks:
                task = loop.run_in_executor(
                    executor, 
                    self.translate_chunk, 
                    chunk, 
                    source_lang, 
                    target_lang, 
                    translate_func
                )
                tasks.append(task)
            
            results = await asyncio.gather(*tasks, return_exceptions=True)
            
            processed_results = []
            for result in results:
                if isinstance(result, Exception):
                    processed_results.append(f"Translation failed: {str(result)}")
                else:
                    processed_results.append(result)
            
            return processed_results

class RequestTimeoutHandler:
    def __init__(self, timeout_seconds: int = 30):
        self.timeout_seconds = timeout_seconds

    def execute_with_timeout(self, func, *args, **kwargs):
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as executor:
            future = executor.submit(func, *args, **kwargs)
            try:
                return future.result(timeout=self.timeout_seconds)
            except concurrent.futures.TimeoutError:
                future.cancel()
                raise TimeoutError(f"Request timed out after {self.timeout_seconds} seconds")


class LongTextTranslator:
    def __init__(self, max_workers: int = 4, target_tokens: int = 100):
        self.parallel_translator = ParallelTranslator(max_workers)
        self.chunker = TextChunker(target_tokens)
        self.timeout_handler = RequestTimeoutHandler()
    
    def translate_long_text(self, text: str, source_lang: str, target_lang: str, translate_func, use_async: bool = False) -> Dict[str, Any]:
        start_time = time.time()

        if self.chunker.estimate_tokens(text) <= self.chunker.target_tokens:
            try:
                result = self.timeout_handler.execute_with_timeout(
                    translate_func, text, source_lang, target_lang
                )
                return {
                    "translation": result,
                    "chunked": False,
                    "chunks_processed": 1,
                    "response_time_ms": round((time.time() - start_time) * 1000, 2)
                }
            except TimeoutError:
                return {
                    "translation": f"Translation timed out for: {text[:50]}...",
                    "chunked": False,
                    "chunks_processed": 1,
                    "response_time_ms": round((time.time() - start_time) * 1000, 2),
                    "error": "timeout"
                }

        chunks = self.chunker.create_chunks(text)

        try:
            if use_async:
                try:
                    loop = asyncio.get_running_loop()
                    chunk_translations = self.parallel_translator.translate_chunks_parallel(chunks, source_lang, target_lang, translate_func)
                except RuntimeError:
                    chunk_translations = asyncio.run(
                        self.parallel_translator.translate_chunks_async(chunks, source_lang, target_lang, translate_func)
                    )
            else:
                chunk_translations = self.parallel_translator.translate_chunks_parallel(chunks, source_lang, target_lang, translate_func)
        except Exception as e:
            return {
                "translation": f"Translation failed: {str(e)}",
                "chunked": True,
                "chunks_processed": len(chunks),
                "response_time_ms": round((time.time() - start_time) * 1000, 2),
                "error": str(e)
            }

        full_translation = " ".join(chunk_translations)

        return {
            "translation": full_translation,
            "chunked": True,
            "chunks_processed": len(chunks),
            "chunk_translations": chunk_translations,
            "response_time_ms": round((time.time() - start_time) * 1000, 2)
        }
    
    def translate_long_text_batch(self, texts: List[str], source_lang: str, target_lang: str, translate_func, use_async: bool = False) -> List[Dict[str, Any]]:
        results = []
        for text in texts:
            result = self.translate_long_text(text, source_lang, target_lang, translate_func, use_async)
            results.append(result)
        return results