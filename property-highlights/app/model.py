"""Property AI Highlights model inference using Qwen2.5-0.5B-Instruct."""
import json
import logging
import re
import threading
import inspect
from typing import List, Optional, Dict, Any, Tuple

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from vllm import LLM, SamplingParams
    VLLM_AVAILABLE = True
except ImportError:
    LLM = None
    SamplingParams = None
    VLLM_AVAILABLE = False

from .config import (
    MAX_INPUT_TOKENS,
    MAX_NEW_TOKENS,
    MIN_NEW_TOKENS,
    NO_REPEAT_NGRAM_SIZE,
    MODEL_NAME,
    MODEL_PATH,
    TEMPERATURE,
    TOP_P,
    TOP_K,
    REPETITION_PENALTY,
    GPU_MEMORY_UTILIZATION,
    MAX_MODEL_LEN,
    ENFORCE_EAGER,
)
from .validator import (
    validate_highlight_output,
    is_retriable_reason,
    get_coverage_feedback,
    MIN_SNIPPET_WORDS,
)

logger = logging.getLogger(__name__)

# Minimal system prompt tuned for small models.
SYSTEM_PROMPT = """Write one concise property highlight sentence.
- Use only information from the provided quotes.
- Keep focus on the requested aspect and sentiment type.
- Write in English.
- Output only the final sentence text."""

# Engine state (singleton pattern)
_engine: Optional[LLM] = None
_hf_model: Optional[AutoModelForCausalLM] = None
_tokenizer: Optional[AutoTokenizer] = None
_device: Optional[str] = None
_engine_lock = threading.Lock()

# Decode-time banned words to reduce validator failures on small models.
_BANNED_WORDS = [
    "you", "your", "yours", "you're", "you've", "you'll",
    "You", "Your", "Yours", "You're", "You've", "You'll",
    " you", " your", " yours", " you're", " you've", " you'll",
    " you", " your", " yours", " you\u2019re", " you\u2019ve", " you\u2019ll",
]


def _load_model() -> None:
    """Lazy-load tokenizer and generation backend."""
    global _engine, _hf_model, _tokenizer, _device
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
        logger.info(
            "Using vLLM for GPU inference "
            f"(gpu_memory_utilization={GPU_MEMORY_UTILIZATION}, "
            f"max_model_len={MAX_MODEL_LEN}, enforce_eager={ENFORCE_EAGER})"
        )
        _engine = LLM(
            model=MODEL_PATH,
            trust_remote_code=True,
            gpu_memory_utilization=GPU_MEMORY_UTILIZATION,
            max_model_len=MAX_MODEL_LEN,
            enforce_eager=ENFORCE_EAGER,
        )
    else:
        logger.info("Using transformers for CPU inference")
        _hf_model = AutoModelForCausalLM.from_pretrained(MODEL_PATH)
        _hf_model.to(_device)

    logger.info("Model loaded successfully")


# Exact trailing phrases to strip when model echoes prompt (order: longest first)
_ECHO_PHRASES_STRIP = (
    "the guests found the aspect very good.",
    "the aspect was excellent.",
    "wrong: your guests loved it.",
    "wrong: your aspect was great.",
)
_ECHO_CONNECTOR_RE = re.compile(r"(?:\s+(?:and|or|but))\s*$", re.IGNORECASE)
_TRAILING_CONNECTOR_RE = re.compile(
    r"(?:\s+(?:and|or|but|with|to|for|of|in|on|at|from|by|as))+[\"')\]]*\s*$",
    re.IGNORECASE,
)
_SENTENCE_END_RE = re.compile(r"[.!?][\"')\]]*")
_MIN_COMPLETE_SENTENCE_WORDS = max(18, MIN_SNIPPET_WORDS - 2)
_WORD_RE = re.compile(r"\b[a-z][a-z'\-]+\b", re.IGNORECASE)
_ANCHOR_STOPWORDS = frozenset(
    "a an and are as at be by for from has have had he her hers him his i in is it its of on or that the their them they this to was were will with".split()
)
_NON_ENGLISH_HINT_CHARS = re.compile(r"[áéíóúñüçА-Яа-яЁё]", re.IGNORECASE)
_NON_ENGLISH_HINT_WORDS = frozenset(
    {
        "desayuno", "ubicacion", "ubicación", "servicios", "atencion", "atención",
        "dengan", "kamar", "ramahan", "serta", "posisi", "tengah", "kota",
        "dormitorio", "habitacion", "habitación", "limpieza", "personal",
        "absolutement", "ketinggian", "tersedi", "fasilitasi", "ramah", "pelayanan",
    }
)


def _build_bad_words_ids() -> List[List[int]]:
    """Build bad_words_ids for transformers decode-time blocking."""
    bad_words_ids: List[List[int]] = []
    for word in _BANNED_WORDS:
        token_ids = _tokenizer.encode(word, add_special_tokens=False)
        if token_ids:
            bad_words_ids.append(token_ids)
    return bad_words_ids


def _looks_non_english_text(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    if _NON_ENGLISH_HINT_CHARS.search(lowered):
        return True
    words = re.findall(r"[a-zA-Z\u00C0-\u017F']+", lowered)
    if not words:
        return False
    hint_hits = sum(1 for w in words if w in _NON_ENGLISH_HINT_WORDS)
    if hint_hits >= 2:
        return True
    if hint_hits >= 1 and len(words) <= 10:
        return True
    letters = [c for c in text if c.isalpha()]
    if letters:
        non_ascii = sum(1 for c in letters if ord(c) > 127)
        if non_ascii / len(letters) > 0.2:
            return True
    return False


def _prepare_exemplar_texts(exemplar_texts: List[str]) -> List[str]:
    """Keep short English-like exemplar snippets only."""
    cleaned: List[str] = []
    for raw in exemplar_texts[:3]:
        if not raw or not isinstance(raw, str):
            continue
        text = raw.strip()
        if not text or _looks_non_english_text(text):
            continue
        # Keep only first complete sentence where possible to reduce mixed-aspect drift.
        sent = _truncate_to_complete_sentence(text, min_words=0)
        if sent:
            text = sent
        else:
            text = " ".join(text.split()[:28]).strip(" ,;:-")
            if text and text[-1] not in ".!?":
                text += "."
        if len(text.split()) < 4:
            continue
        cleaned.append(text)
        if len(cleaned) >= 2:
            break
    return cleaned


def _first_words(text: str, n: int = 8) -> str:
    """First n words of text, stripped."""
    if not text:
        return ""
    return " ".join(text.strip().split()[:n])


def _anchor_terms(text: str, max_terms: int = 3) -> List[str]:
    """
    Extract stable lexical anchors from a quote, in source order.
    These are used for coverage-focused retries/salvage.
    """
    if not text:
        return []
    terms: List[str] = []
    seen = set()
    for token in _WORD_RE.findall(text.lower()):
        if len(token) < 4 or token in _ANCHOR_STOPWORDS:
            continue
        if token in seen:
            continue
        seen.add(token)
        terms.append(token)
        if len(terms) >= max_terms:
            break
    return terms


def _build_missing_quote_hint(exemplar_texts: List[str], missing_idx: List[int]) -> Optional[str]:
    """Build concise retry guidance with anchor terms for missing quotes."""
    if not exemplar_texts or not missing_idx:
        return None
    parts: List[str] = []
    for idx in missing_idx[:2]:
        if idx >= len(exemplar_texts):
            continue
        terms = _anchor_terms(exemplar_texts[idx], max_terms=3)
        if terms:
            parts.append(
                f"Quote {idx + 1} was not reflected; include at least one term from: {', '.join(terms)}."
            )
        elif exemplar_texts[idx]:
            excerpt = _first_words(exemplar_texts[idx], 8)
            parts.append(f"Quote {idx + 1} was not reflected; include a detail from: \"{excerpt}\".")
    return " ".join(parts) if parts else None


def _strip_prompt_echo(text: str) -> str:
    """Strip echoed prompt guidance/examples without leaving dangling connectors."""
    if not text:
        return text

    out = text.strip()

    # Strip leading non-English echo (e.g. "Absolutement tout - The bathroom...")
    for prefix in (r"^absolutement\s+tout\s*[-–:]?\s*", r"^absolutement\s*[-–:]?\s*"):
        out = re.sub(prefix, "", out, flags=re.IGNORECASE).strip()

    # Strip leading meta labels when model starts with them.
    out = re.sub(
        r"^\s*(?:correct(?:ed)?(?:\s*style)?|final answer|final output|final sentence(?:s)?|output(?:\s+only)?|issue)\s*:\s*",
        "",
        out,
        flags=re.IGNORECASE,
    ).strip()
    # If model echoes "Output only: ...", keep content after that marker.
    output_only_match = re.search(r"output\s+only\s*:\s*", out, flags=re.IGNORECASE)
    if output_only_match:
        out = out[output_only_match.end():].strip()

    # Strip prompt leakage labels sometimes echoed by the model.
    lower = out.lower()
    for marker in (
        "final sentences:",
        "final sentence:",
        " correct style:",
        " correct style -",
        " corrected style:",
        " corrected:",
        " final answer:",
        " final output:",
        " output:",
        " validation issue:",
        " non-english.",
        " non-english ",
        " validated by the provided rules.",
        " validated by the rules.",
        " validated by the provided",
        " passes validation.",
    ):
        if marker in lower:
            out = out[: lower.index(marker)].strip()
            lower = out.lower()
            break

    # Strip echoed example chunks "OK: The ..." / "OK: Guests ..."
    for sep in (" ok: the ", " ok: guests "):
        pos = lower.find(sep)
        if pos != -1:
            out = out[:pos].strip()
            lower = out.lower()

    # Strip trailing echo phrases with optional connector prefix ("... and The aspect was excellent.")
    while True:
        changed = False
        lower = out.lower().rstrip()
        for phrase in _ECHO_PHRASES_STRIP:
            if lower.endswith(phrase):
                cut = len(lower) - len(phrase)
                out = out[:cut].rstrip()
                out = _ECHO_CONNECTOR_RE.sub("", out).strip()
                changed = True
                break
        if not changed:
            break

    # Final cleanup for dangling connector tails after stripping.
    out = _TRAILING_CONNECTOR_RE.sub("", out).strip()
    # Remove alternative-answer tails and meta note parentheticals.
    out = re.sub(r"[.!?]\s*or\s+[A-Z].*$", "", out, flags=re.IGNORECASE).strip()
    out = re.sub(
        r"\((?:[^)]*(?:note|positive|negative|one concise property highlight|simplified version|prompt)[^)]*)\)",
        "",
        out,
        flags=re.IGNORECASE,
    ).strip()
    return out


def _truncate_to_complete_sentence(text: str, min_words: int = 0) -> Optional[str]:
    """
    Keep text only up to the last complete sentence terminator.
    Returns None when no complete sentence terminator exists.
    When min_words > 0, returns None if the truncated candidate would have fewer words (avoid over-trim to too_short).
    """
    if not text:
        return None
    matches = list(_SENTENCE_END_RE.finditer(text))
    if not matches:
        return None
    for match in reversed(matches):
        candidate = text[:match.end()].strip()
        if not candidate:
            continue
        if min_words > 0 and len(candidate.split()) < min_words:
            continue
        return candidate
    return None


def _build_prompt(
    aspect: str,
    aspect_type: str,
    exemplar_texts: List[str],
    severity: Optional[str] = None,
    correction_hint: Optional[str] = None,
    previous_output: Optional[str] = None,
    validation_error: Optional[str] = None,
    missing_quote_hint: Optional[str] = None,
) -> str:
    """Build a short prompt tuned for deterministic small-model behavior."""
    exemplar_section = "\n".join([f"- {t}" for t in exemplar_texts[:2]])
    context = f"Aspect: {aspect}\nType: {aspect_type}"
    if severity:
        context += f"\nSeverity: {severity}"

    retry_notes: List[str] = []
    if validation_error:
        retry_notes.append(f"Previous validation issue: {validation_error}.")
    if missing_quote_hint:
        retry_notes.append(missing_quote_hint)
    if previous_output:
        compact_prev = " ".join(previous_output.split())
        if len(compact_prev) > 220:
            compact_prev = compact_prev[:220].rstrip() + "..."
        retry_notes.append(f"Previous invalid output: \"{compact_prev}\".")
    if correction_hint:
        retry_notes.append(f"Rewrite guidance: {correction_hint}")
    retry_block = ""
    if retry_notes:
        retry_block = "Retry notes:\n" + "\n".join([f"- {note}" for note in retry_notes]) + "\n\n"

    user_body = f"""Write one highlight sentence.

{context}

Review quotes:
{exemplar_section}

Rules:
- Use only details from these quotes.
- Keep the text focused on this aspect and this type.
- Do not use second-person words.
- Return one complete sentence, about 18-30 words.

{retry_block}Return the sentence."""

    messages = [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": user_body},
    ]
    return _tokenizer.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)


def _strip_markdown_fences(text: str) -> str:
    """Remove common markdown code-fence wrappers."""
    text = re.sub(r'```json\s*', '', text)
    text = re.sub(r'```\s*', '', text)
    return text.strip()


def _extract_snippet(text: str) -> Optional[str]:
    """
    Extract snippet text from model output.

    Primary mode is plain text; JSON is accepted as compatibility fallback.
    """
    text = _strip_markdown_fences(text)

    if not text:
        return None

    # Backward compatibility: if model still outputs JSON, recover snippet.
    json_match = re.search(r'\{[^{}]*"snippet"[^{}]*\}', text, re.DOTALL)
    if json_match:
        text = json_match.group(0)
    try:
        parsed = json.loads(text)
        if isinstance(parsed, dict) and isinstance(parsed.get("snippet"), str):
            snippet = parsed["snippet"].strip()
            snippet = _strip_prompt_echo(snippet)
            snippet = _truncate_to_complete_sentence(snippet, min_words=_MIN_COMPLETE_SENTENCE_WORDS) or snippet
            return snippet or None
    except json.JSONDecodeError:
        pass

    # Try snippet field extraction from malformed JSON-ish text.
    snippet_match = re.search(r'"snippet"\s*:\s*"([^"]+)"', text)
    if snippet_match:
        snippet = snippet_match.group(1).strip()
        snippet = _strip_prompt_echo(snippet)
        snippet = _truncate_to_complete_sentence(snippet, min_words=_MIN_COMPLETE_SENTENCE_WORDS) or snippet
        return snippet or None

    # Snippet-only mode: combine non-empty lines first so we don't lose continuations.
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return None

    block = " ".join(lines).strip()
    block = re.sub(r"^\s*snippet\s*:\s*", "", block, flags=re.IGNORECASE).strip()
    block = block.strip('"').strip("'").strip()
    block = _strip_prompt_echo(block)

    # Prefer one complete sentence; this reduces trailing drift on small models.
    complete = _truncate_to_complete_sentence(block, min_words=_MIN_COMPLETE_SENTENCE_WORDS)
    if complete:
        return complete

    # Short incomplete fragment after stripping: force retry.
    if block and len(block.split()) < MIN_SNIPPET_WORDS and not _truncate_to_complete_sentence(block, min_words=0):
        return None

    # If model forgot terminal punctuation but content is otherwise usable, normalize to one sentence.
    if block and len(block.split()) >= _MIN_COMPLETE_SENTENCE_WORDS:
        return block.rstrip(" ,;:-") + "."

    if block:
        return block

    # Final fallback: first non-empty line if it already ends as a complete sentence and is long enough.
    first_line = lines[0]
    first_line = re.sub(r"^\s*snippet\s*:\s*", "", first_line, flags=re.IGNORECASE).strip()
    first_line = first_line.strip('"').strip("'").strip()
    first_line = _strip_prompt_echo(first_line)
    complete_first = _truncate_to_complete_sentence(first_line, min_words=_MIN_COMPLETE_SENTENCE_WORDS)
    return complete_first or first_line or None


def _generate_vllm(
    prompts: List[str],
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    bad_words: Optional[List[str]] = None,
) -> List[str]:
    """Generate using vLLM (GPU), with optional bad-word blocking when supported."""
    sampling_kwargs: Dict[str, Any] = {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "repetition_penalty": repetition_penalty,
        "max_tokens": max_new_tokens,
    }
    try:
        params = inspect.signature(SamplingParams).parameters
        if "min_tokens" in params:
            sampling_kwargs["min_tokens"] = min_new_tokens
    except Exception:
        pass

    if bad_words:
        try:
            params = inspect.signature(SamplingParams).parameters
            if "bad_words" in params:
                sampling_kwargs["bad_words"] = bad_words
        except Exception:
            pass

    sampling_params = SamplingParams(**sampling_kwargs)
    outputs = _engine.generate(prompts, sampling_params)
    return [output.outputs[0].text for output in outputs]


def _generate_transformers(
    prompts: List[str],
    max_new_tokens: int,
    min_new_tokens: int,
    temperature: float,
    top_p: float,
    top_k: int,
    repetition_penalty: float,
    bad_words_ids: Optional[List[List[int]]] = None,
) -> List[str]:
    """Generate using transformers (CPU). min_new_tokens avoids stopping too early."""
    results = []
    do_sample = temperature > 0.0
    for prompt in prompts:
        inputs = _tokenizer(prompt, return_tensors="pt", max_length=MAX_INPUT_TOKENS, truncation=True)
        inputs = {k: v.to(_device) for k, v in inputs.items()}

        generation_kwargs: Dict[str, Any] = {
            "max_new_tokens": max_new_tokens,
            "min_new_tokens": min_new_tokens,
            "do_sample": do_sample,
            "repetition_penalty": repetition_penalty,
            "no_repeat_ngram_size": max(0, NO_REPEAT_NGRAM_SIZE),
        }
        if do_sample:
            generation_kwargs.update({
                "temperature": temperature,
                "top_p": top_p,
                "top_k": top_k,
            })
        if bad_words_ids:
            generation_kwargs["bad_words_ids"] = bad_words_ids

        with torch.no_grad():
            outputs = _hf_model.generate(**inputs, **generation_kwargs)

        generated = outputs[0][inputs['input_ids'].shape[1]:]
        result = _tokenizer.decode(generated, skip_special_tokens=True)
        results.append(result)

    return results


def generate_highlight(
    aspect: str,
    aspect_type: str,
    exemplar_texts: List[str],
    mentions: int,
    severity: Optional[str] = None,
) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any], Optional[str]]:
    """
    Generate a single highlight snippet with validation and retry.

    Returns:
        (result_dict, metrics_dict, error_message)
        result_dict: {"aspect": str, "snippet": str} or None if failed
        error_message: non-None when result is None (validation or parse failure)
    """
    with _engine_lock:
        _load_model()

    exemplar_texts = _prepare_exemplar_texts(exemplar_texts)
    if not exemplar_texts:
        metrics = {
            "input_tokens": 0,
            "output_tokens": 0,
            "total_tokens": 0,
            "json_valid": False,
            "attempts": 0,
        }
        return None, metrics, "no_usable_exemplars"

    max_attempts = 2
    total_input_tokens = 0
    total_output_tokens = 0
    last_error: Optional[str] = None
    previous_output: Optional[str] = None
    next_missing_quote_hint: Optional[str] = None
    hint_for_format = "Use one clear sentence, no labels, and only facts from quotes."
    bad_words_ids = _build_bad_words_ids()

    for attempt in range(max_attempts):
        decode_temperature = 0.0
        decode_top_p = 1.0
        decode_top_k = -1
        hint = None if attempt == 0 else hint_for_format
        missing_quote_hint = None

        prompt = _build_prompt(
            aspect,
            aspect_type,
            exemplar_texts,
            severity=severity,
            correction_hint=hint,
            previous_output=previous_output if attempt > 0 else None,
            validation_error=last_error if attempt > 0 else None,
            missing_quote_hint=next_missing_quote_hint if attempt > 0 else None,
        )
        input_tokens = len(_tokenizer.encode(prompt))
        total_input_tokens += input_tokens

        if _engine:
            results = _generate_vllm(
                [prompt],
                MAX_NEW_TOKENS,
                MIN_NEW_TOKENS,
                temperature=decode_temperature,
                top_p=decode_top_p,
                top_k=decode_top_k,
                repetition_penalty=REPETITION_PENALTY,
                bad_words=_BANNED_WORDS,
            )
        else:
            results = _generate_transformers(
                [prompt],
                MAX_NEW_TOKENS,
                MIN_NEW_TOKENS,
                temperature=decode_temperature,
                top_p=decode_top_p,
                top_k=decode_top_k,
                repetition_penalty=REPETITION_PENALTY,
                bad_words_ids=bad_words_ids,
            )
        generated_text = results[0].strip()
        previous_output = generated_text
        output_tokens = len(_tokenizer.encode(generated_text))
        total_output_tokens += output_tokens

        snippet = _extract_snippet(generated_text)
        if not snippet:
            last_error = "Failed to parse snippet"
            next_missing_quote_hint = None
            if attempt < max_attempts - 1 and is_retriable_reason(last_error):
                logger.warning("Parse failed for %s (attempt %s), retrying", aspect, attempt + 1)
                continue
            metrics = {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_input_tokens + total_output_tokens,
                "json_valid": True,
                "attempts": attempt + 1,
            }
            return None, metrics, last_error

        parsed = {"aspect": aspect, "snippet": snippet}
        valid, reason = validate_highlight_output(
            parsed, aspect, exemplar_texts=exemplar_texts, aspect_type=aspect_type
        )
        if valid:
            result = {"aspect": aspect, "snippet": parsed["snippet"]}
            metrics = {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_input_tokens + total_output_tokens,
                "json_valid": True,
                "attempts": attempt + 1,
            }
            return result, metrics, None

        last_error = reason
        missing_idx = get_coverage_feedback(snippet, exemplar_texts)
        next_missing_quote_hint = _build_missing_quote_hint(exemplar_texts, missing_idx)
        if not is_retriable_reason(reason) or attempt >= max_attempts - 1:
            metrics = {
                "input_tokens": total_input_tokens,
                "output_tokens": total_output_tokens,
                "total_tokens": total_input_tokens + total_output_tokens,
                "json_valid": True,
                "attempts": attempt + 1,
            }
            return None, metrics, last_error
        logger.warning("Validation failed for %s: %s (attempt %s), retrying", aspect, reason, attempt + 1)

    metrics = {
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "json_valid": True,
        "attempts": max_attempts,
    }
    return None, metrics, last_error


def generate_highlights_batch(
    items: List[Dict[str, Any]],
) -> Tuple[List[Optional[Dict[str, Any]]], Dict[str, Any], List[Optional[str]]]:
    """
    Generate highlights for a batch of aspects. Each item gets validation and up to 2 retries.

    Returns:
        (results_list, aggregate_metrics, errors_list)
        results_list[i]: highlight dict or None; errors_list[i]: error message when result is None.
    """
    results: List[Optional[Dict[str, Any]]] = []
    errors: List[Optional[str]] = []
    total_input_tokens = 0
    total_output_tokens = 0
    json_valid_count = 0
    item_metrics: List[Dict[str, Any]] = []

    for item in items:
        result, metrics, error = generate_highlight(
            aspect=item["aspect"],
            aspect_type=item["aspect_type"],
            exemplar_texts=item.get("exemplar_texts", []),
            mentions=item.get("mentions", 0),
            severity=item.get("severity"),
        )
        results.append(result)
        errors.append(error)
        total_input_tokens += metrics.get("input_tokens", 0)
        total_output_tokens += metrics.get("output_tokens", 0)
        if result is not None:
            json_valid_count += 1
        metric_entry = dict(metrics)
        if error:
            metric_entry["error"] = error
        item_metrics.append(metric_entry)

    aggregate_metrics = {
        "total_input_tokens": total_input_tokens,
        "total_output_tokens": total_output_tokens,
        "total_tokens": total_input_tokens + total_output_tokens,
        "json_valid_count": json_valid_count,
        "failed_count": len(items) - json_valid_count,
        "item_count": len(items),
        "item_metrics": item_metrics,
    }
    return results, aggregate_metrics, errors


def get_model_info() -> Dict[str, Any]:
    """Get model information."""
    with _engine_lock:
        _load_model()
    
    return {
        "model_name": MODEL_NAME,
        "model_path": MODEL_PATH,
        "device": _device,
        "engine": "vllm" if _engine else "transformers",
    }


def warmup() -> None:
    """Load the model at startup so the server can report healthy. Skip inference warmup to avoid
    blocking for minutes on CPU (1.5B); first request may be slower."""
    logger.info("Warming up model...")
    with _engine_lock:
        _load_model()
    logger.info("Model loaded; server ready (first inference may be slower).")
