"""Validation for highlight snippet output.

Hard failures (never retried as soft):
- JSON schema (exact keys aspect, snippet; aspect matches expected)
- No digits in snippet
- No second-person tokens (your/yours/you/you're/you've/you'll)

Soft retriable: too_short, too_long, incomplete_sentence, prompt_leakage, non_english.
"""
import re
import unicodedata
from typing import Dict, Any, Tuple, Optional, List

# Only reject near-verbatim copy of one exemplar; allow summaries that capture the collective idea
SIMILARITY_THRESHOLD = 0.95

# Snippet length bounds (soft, retriable)
MIN_SNIPPET_WORDS = 14
MAX_SNIPPET_WORDS = 45

# Quote coverage: minimum unique token overlap for a quote to count as "used" (1 = fewer false fails on paraphrase)
MIN_QUOTE_OVERLAP_TOKENS = 1
# Minimum total overlap: snippet must share at least this many tokens with exemplars overall
MIN_TOTAL_OVERLAP_TOKENS = 3
# If max pairwise exemplar-to-exemplar similarity >= this, require only 1 quote (near-duplicate exemplars)
EXEMPLAR_SIMILARITY_HIGH_THRESHOLD = 0.35
# If exemplars are lexically almost disjoint, strict 2-quote lexical coverage is brittle on small CPU models.
# In that case we require one quote, while still enforcing total token overlap.
EXEMPLAR_SIMILARITY_LOW_THRESHOLD = 0.06
# Require at least two "rich" exemplars before enforcing strict multi-quote lexical coverage.
MIN_EXEMPLAR_TOKEN_SET_FOR_STRICT_MULTI = 4

# Minimum token length to keep when normalizing for coverage (filter very short tokens)
MIN_TOKEN_LEN_COVERAGE = 3

# Small built-in English stopwords (no external deps) for coverage normalization
_STOPWORDS = frozenset(
    "a an and are as at be by for from has he in is it its of on that the to was were will with".split()
)

# Word-boundary regex for banned second-person tokens (case-insensitive).
# Applied after normalizing curly apostrophes to straight.
BANNED_PATTERN = re.compile(
    r"\b(your|yours|you|you're|you've|you'll)\b",
    re.IGNORECASE,
)

DIGIT_PATTERN = re.compile(r"\d")

# For similarity: strip punctuation and tokenize
_PUNCT_WHITESPACE = re.compile(r"[^\w\s]+|\s+")
_TERMINAL_PUNCT = re.compile(r"[.!?][\"')\]]*\s*$")
_DANGLING_CONNECTOR = re.compile(
    r"\b(and|or|but|with|to|for|of|in|on|at|from|by|as)\b[\"')\]]*[.!?]?\s*$",
    re.IGNORECASE,
)
_PROMPT_LEAKAGE = re.compile(
    r"\b(correct(?:ed)?(?:\s*style)?|final output|final answer|final sentence(?:s)?|output(?:\s+only)?|issue|wrong)\s*:",
    re.IGNORECASE,
)
_SECTION_LABEL_LEAKAGE = re.compile(r"\b(?:pros|cons)\s*:", re.IGNORECASE)
# Meta/validation-error phrases echoed by model from retry prompts
_META_LEAKAGE = re.compile(
    r"\b(validation\s+issue|non-english|too_short|output\s+only|validated\s+by\s+(?:the\s+)?(?:provided\s+)?rules?|passes\s+validation)\b",
    re.IGNORECASE,
)
_PLACEHOLDER = re.compile(r"<[^>]+>")
_FIRST_PERSON = re.compile(r"\b(i|me|my|mine|we|us|our|ours)\b", re.IGNORECASE)
_NON_ENGLISH_HINT_CHARS = re.compile(r"[áéíóúñüçА-Яа-яЁё]", re.IGNORECASE)
_NON_ENGLISH_HINT_WORDS = frozenset(
    {
        "desayuno", "ubicacion", "ubicación", "servicios", "atencion", "atención",
        "dengan", "kamar", "ramahan", "serta", "posisi", "tengah", "kota",
        "dormitorio", "habitacion", "habitación", "limpieza", "personal",
        "absolutement", "ketinggian", "tersedi", "fasilitasi", "ramah", "pelayanan",
    }
)
_POSITIVE_WORDS = frozenset(
    {
        "good", "great", "excellent", "friendly", "helpful", "clean", "comfortable", "pleasant",
        "convenient", "spacious", "delicious", "smooth", "easy", "welcoming", "attentive", "cozy",
        "ideal", "enjoyable", "perfect", "recommended",
    }
)
_NEGATIVE_WORDS = frozenset(
    {
        "dirty", "poor", "bad", "unpleasant", "uncomfortable", "fraud", "fraudulent", "smell",
        "odor", "issues", "issue", "lacking", "cramped", "inadequate", "broken", "leak", "leaks",
        "noisy", "noise", "disturbance", "unsanitary", "problematic", "fail", "failed", "denied",
        "small", "tiny", "difficult", "challenging", "limited", "unreliable", "lack", "lacks",
        "maintenance", "unsafe", "risk", "requires", "required", "needs", "concern",
    }
)
_META_NOTE = re.compile(
    r"\((?:[^)]*(?:note|positive|negative|one concise property highlight|simplified version|prompt)[^)]*)\)",
    re.IGNORECASE,
)
_ALTERNATIVE_ANSWER = re.compile(r"[.!?]\s*or\s+[A-Z]", re.IGNORECASE)
_STAFF_FOOD_MISMATCH = re.compile(
    r"(?:\bstaff\b[^.!?]{0,40}\b(?:tasty|delicious|flavorful)\b)|"
    r"(?:\b(?:tasty|delicious|flavorful)\b[^.!?]{0,40}\bstaff\b)",
    re.IGNORECASE,
)
_ASPECT_KEYWORDS = {
    "staff": {"staff", "team", "reception", "host"},
    "location": {"location", "center", "central", "near", "distance", "walk", "access"},
    "cleanliness": {"clean", "cleanliness", "dirty", "hygiene", "odor", "smell"},
    "bathroom_cleanliness": {"bathroom", "toilet", "shower", "bath", "sink", "hygiene"},
    "comfort": {"comfortable", "comfort", "cozy", "rest", "bed"},
    "sleep_quality": {"sleep", "bed", "pillow", "noise", "night"},
    "breakfast": {"breakfast", "buffet", "coffee"},
    "restaurant": {"restaurant", "dining", "menu"},
    "neighborhood_dining": {"restaurant", "dining", "nearby"},
    "room_size": {"room", "size", "spacious", "small", "space"},
    "wifi": {"wifi", "internet", "connection", "signal"},
    "value": {"value", "price", "cost", "money", "worth"},
    "pool": {"pool", "swimming"},
    "temperature_hvac": {"air", "ac", "heating", "temperature", "hvac"},
    "shower_pressure": {"shower", "pressure", "water"},
    "toiletries": {"toiletries", "shampoo", "soap", "amenities"},
    "attractions_proximity": {"attraction", "museum", "landmark", "near", "walk"},
    "noise": {"noise", "quiet", "loud", "sound"},
}
_ALL_ASPECT_TOKENS = set().union(*_ASPECT_KEYWORDS.values())


def _normalize_for_validation(text: str) -> str:
    """NFKC normalize, replace curly apostrophe, strip."""
    if not text:
        return ""
    t = unicodedata.normalize("NFKC", text)
    t = t.replace("\u2019", "'")  # curly apostrophe -> straight
    return t.strip()


def _normalize_for_similarity(text: str) -> str:
    """Lowercase, replace punctuation with space, collapse whitespace."""
    t = text.lower().strip()
    t = _PUNCT_WHITESPACE.sub(" ", t)
    return " ".join(t.split())


def _token_set(text: str) -> set:
    """Token set from normalized-for-similarity text."""
    return set(_normalize_for_similarity(text).split())


def _jaccard(a: set, b: set) -> float:
    """Jaccard similarity |A & B| / |A | B|; 0 if both empty."""
    if not a and not b:
        return 0.0
    inter = len(a & b)
    union = len(a | b)
    return inter / union if union else 0.0


def _normalize_for_coverage(text: str) -> set:
    """Normalize for quote coverage: lowercase, NFKC, curly apostrophe, no punctuation, tokenize, drop stopwords and short tokens."""
    if not text or not isinstance(text, str):
        return set()
    t = unicodedata.normalize("NFKC", text.lower().strip())
    t = t.replace("\u2019", "'")
    t = _PUNCT_WHITESPACE.sub(" ", t)
    tokens = [w for w in t.split() if len(w) >= MIN_TOKEN_LEN_COVERAGE and w not in _STOPWORDS]
    return set(tokens)


def _exemplars_near_duplicate(exemplar_texts: List[str]) -> bool:
    """True if any pair of exemplars has high similarity (so we only require 1 quote)."""
    if not exemplar_texts or len(exemplar_texts) < 2:
        return True
    token_sets = [_normalize_for_coverage(ex) for ex in exemplar_texts[:3] if ex and isinstance(ex, str)]
    if len(token_sets) < 2:
        return True
    for i in range(len(token_sets)):
        for j in range(i + 1, len(token_sets)):
            if _jaccard(token_sets[i], token_sets[j]) >= EXEMPLAR_SIMILARITY_HIGH_THRESHOLD:
                return True
    return False


def _required_quote_count(exemplar_texts: List[str]) -> int:
    """
    Adaptive number of quotes required for lexical coverage.
    - 1 quote when exemplars are near-duplicate, too sparse, or almost lexically disjoint.
    - 2 quotes when exemplars are sufficiently rich and moderately distinct.
    """
    if not exemplar_texts or len(exemplar_texts) < 2:
        return 1
    if _exemplars_near_duplicate(exemplar_texts):
        return 1

    token_sets = [_normalize_for_coverage(ex) for ex in exemplar_texts[:3] if ex and isinstance(ex, str)]
    if len(token_sets) < 2:
        return 1

    rich_sets = [s for s in token_sets if len(s) >= MIN_EXEMPLAR_TOKEN_SET_FOR_STRICT_MULTI]
    if len(rich_sets) < 2:
        return 1

    pairwise = []
    for i in range(len(rich_sets)):
        for j in range(i + 1, len(rich_sets)):
            pairwise.append(_jaccard(rich_sets[i], rich_sets[j]))
    if not pairwise:
        return 1

    max_sim = max(pairwise)
    if max_sim >= EXEMPLAR_SIMILARITY_HIGH_THRESHOLD:
        return 1
    if max_sim <= EXEMPLAR_SIMILARITY_LOW_THRESHOLD:
        return 1
    return 2


def _check_quote_coverage(snippet: str, exemplar_texts: List[str]) -> bool:
    """
    True if snippet has sufficient quote coverage.
    - When only 1 exemplar: skip (do not fail).
    - Adaptive quote requirement (1 or 2) based on exemplar richness/similarity.
    - Per-quote: >= MIN_QUOTE_OVERLAP_TOKENS (1) token overlap to count as used.
    - Also require total overlap (snippet tokens seen in any exemplar) >= MIN_TOTAL_OVERLAP_TOKENS.
    """
    if not exemplar_texts or len(exemplar_texts) < 2:
        return True
    snippet_tokens = _normalize_for_coverage(snippet)
    if not snippet_tokens:
        return False
    required_quotes = _required_quote_count(exemplar_texts)
    min_total_overlap = MIN_TOTAL_OVERLAP_TOKENS if required_quotes >= 2 else max(2, MIN_TOTAL_OVERLAP_TOKENS - 1)
    quotes_used = 0
    all_quote_tokens = set()
    for ex in exemplar_texts[:3]:
        if not ex or not isinstance(ex, str):
            continue
        quote_tokens = _normalize_for_coverage(ex)
        all_quote_tokens |= quote_tokens
        overlap = len(snippet_tokens & quote_tokens)
        if overlap >= MIN_QUOTE_OVERLAP_TOKENS:
            quotes_used += 1
    total_overlap = len(snippet_tokens & all_quote_tokens)
    if total_overlap < min_total_overlap:
        return False
    return quotes_used >= required_quotes


def get_coverage_feedback(snippet: str, exemplar_texts: List[str]) -> List[int]:
    """
    Return 0-based indices of exemplar quotes that had no token overlap with snippet.
    Used to build retry hint: "Include a detail from quote N: ...".
    """
    if not snippet or not exemplar_texts:
        return []
    snippet_tokens = _normalize_for_coverage(snippet)
    if not snippet_tokens:
        return list(range(min(3, len(exemplar_texts))))
    missing = []
    for idx, ex in enumerate(exemplar_texts[:3]):
        if not ex or not isinstance(ex, str):
            continue
        quote_tokens = _normalize_for_coverage(ex)
        if len(snippet_tokens & quote_tokens) < MIN_QUOTE_OVERLAP_TOKENS:
            missing.append(idx)
    return missing


def _word_count(snippet: str) -> int:
    """Word count from normalized snippet (whitespace split)."""
    if not snippet:
        return 0
    t = _PUNCT_WHITESPACE.sub(" ", snippet.strip())
    return len(t.split())


def _sentence_count(snippet: str) -> int:
    if not snippet:
        return 0
    return len(re.findall(r"[.!?]+[\"')\]]*", snippet))


def _looks_repetitive(snippet: str) -> bool:
    """Detect low-value repetition loops common in small-model outputs."""
    tokens = [t for t in _normalize_for_similarity(snippet).split() if len(t) >= 3]
    if len(tokens) < 10:
        return False
    unique_ratio = len(set(tokens)) / max(len(tokens), 1)
    if unique_ratio < 0.55:
        return True
    bigrams = list(zip(tokens, tokens[1:]))
    if len(bigrams) >= 6:
        bigram_ratio = len(set(bigrams)) / len(bigrams)
        if bigram_ratio < 0.72:
            return True
    return False


def _looks_non_english(snippet: str) -> bool:
    """
    Lightweight heuristic to catch obvious non-English outputs.
    This is intentionally conservative; it only triggers on strong signals.
    """
    lowered = snippet.lower()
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
    letters = [c for c in snippet if c.isalpha()]
    if letters:
        non_ascii = sum(1 for c in letters if ord(c) > 127)
        if non_ascii / len(letters) > 0.2:
            return True
    return False


def _aspect_keywords_for(aspect: str) -> set:
    if aspect in _ASPECT_KEYWORDS:
        return _ASPECT_KEYWORDS[aspect]
    return {p for p in aspect.replace("-", "_").split("_") if len(p) >= 3}


def _is_aspect_relevant(snippet: str, aspect: str) -> bool:
    snippet_tokens = _normalize_for_coverage(snippet)
    if not snippet_tokens:
        return False
    keywords = _aspect_keywords_for(aspect)
    if not keywords:
        return True
    return len(snippet_tokens & keywords) >= 1


def _has_polarity_mismatch(snippet: str, aspect_type: Optional[str]) -> bool:
    if not aspect_type:
        return False
    normalized = _normalize_for_similarity(snippet)
    tokens = set(normalized.split())
    pos_hits = len(tokens & _POSITIVE_WORDS)
    neg_hits = len(tokens & _NEGATIVE_WORDS)
    has_contrast = bool(re.search(r"\b(but|however|although|though|despite)\b", normalized))
    if aspect_type == "liked":
        if neg_hits > pos_hits:
            return True
        if has_contrast and neg_hits >= 1:
            return True
        return False
    if aspect_type == "concern":
        if neg_hits == 0:
            return True
        return pos_hits > neg_hits
    return False


def _is_aspect_focused(snippet: str, aspect: str) -> bool:
    if aspect == "staff" and _STAFF_FOOD_MISMATCH.search(snippet):
        return False
    tokens = _normalize_for_coverage(snippet)
    if not tokens:
        return False
    target = _aspect_keywords_for(aspect)
    if not target:
        return True
    target_hits = len(tokens & target)
    if target_hits < 1:
        return False
    foreign_hits = len(tokens & (_ALL_ASPECT_TOKENS - target))
    if foreign_hits > target_hits + 1 and target_hits <= 1:
        return False
    return True


def _is_complete_sentence(snippet: str) -> bool:
    """
    True when snippet ends as a complete sentence and not with a dangling connector.
    """
    if not snippet:
        return False
    s = _normalize_for_validation(snippet)
    if not _TERMINAL_PUNCT.search(s):
        return False
    if _DANGLING_CONNECTOR.search(s):
        return False
    return True


def validate_highlight_output(
    parsed: Dict[str, Any],
    expected_aspect: str,
    exemplar_texts: Optional[List[str]] = None,
    aspect_type: Optional[str] = None,
) -> Tuple[bool, Optional[str]]:
    """Validate parsed model output. Hard checks first; then soft (retriable) too_similar."""
    if not isinstance(parsed, dict):
        return False, "output is not a JSON object"

    keys = set(parsed.keys())
    if keys != {"aspect", "snippet"}:
        return False, "schema must have exactly keys: aspect, snippet"

    aspect = parsed.get("aspect")
    snippet = parsed.get("snippet")

    if not isinstance(aspect, str) or not isinstance(snippet, str):
        return False, "aspect and snippet must be strings"

    if aspect != expected_aspect:
        return False, f"aspect mismatch: got '{aspect}', expected '{expected_aspect}'"

    snippet = snippet.strip()
    if not snippet:
        return False, "snippet is empty"

    # Unicode hardening before any regex
    normalized = _normalize_for_validation(snippet)

    # Hard: no digits (on original snippet to catch any digit)
    if DIGIT_PATTERN.search(snippet):
        return False, "snippet must not contain digits"

    # Hard: no banned words (on normalized so curly apostrophe doesn't hide you're)
    match = BANNED_PATTERN.search(normalized)
    if match:
        return False, f"snippet contains banned word: '{match.group(0)}'"

    # Soft: no prompt/meta leakage markers or template placeholders.
    if _PROMPT_LEAKAGE.search(snippet):
        return False, "prompt_leakage"
    if _SECTION_LABEL_LEAKAGE.search(snippet):
        return False, "prompt_leakage"
    if _META_LEAKAGE.search(snippet):
        return False, "prompt_leakage"
    if _PLACEHOLDER.search(snippet):
        return False, "prompt_leakage"
    if _META_NOTE.search(snippet):
        return False, "prompt_leakage"
    if _ALTERNATIVE_ANSWER.search(snippet):
        return False, "prompt_leakage"
    if _FIRST_PERSON.search(snippet):
        return False, "first_person"
    if _looks_non_english(snippet):
        return False, "non_english"
    if not _is_aspect_focused(snippet, expected_aspect):
        return False, "aspect_irrelevant"
    if _has_polarity_mismatch(snippet, aspect_type):
        return False, "polarity_mismatch"

    # Soft (retriable) order: keep only high-signal format checks.
    word_count = _word_count(snippet)
    if word_count < MIN_SNIPPET_WORDS:
        return False, "too_short"
    if word_count > MAX_SNIPPET_WORDS:
        return False, "too_long"

    if not _is_complete_sentence(snippet):
        return False, "incomplete_sentence"

    return True, None


def is_retriable_reason(reason: Optional[str]) -> bool:
    """True if validation failure should trigger a retry."""
    if not reason:
        return False
    r = reason.lower()
    return (
        "banned" in r
        or "digit" in r
        or "schema" in r
        or "json" in r
        or "parse" in r
        or "output is not" in r
        or "too_short" in r
        or "too_long" in r
        or "incomplete_sentence" in r
        or "prompt_leakage" in r
        or "first_person" in r
        or "non_english" in r
        or "aspect_irrelevant" in r
        or "polarity_mismatch" in r
    )
