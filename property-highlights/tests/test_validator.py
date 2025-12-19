"""Unit tests for simplified highlight validator behavior."""

from app.validator import (
    validate_highlight_output,
    is_retriable_reason,
    BANNED_PATTERN,
    DIGIT_PATTERN,
    _normalize_for_validation,
)


def test_valid_output_passes():
    parsed = {
        "aspect": "location",
        "snippet": "Central location near transit and restaurants made daily travel easier while guests appreciated walkable access to key attractions throughout their stay.",
    }
    valid, err = validate_highlight_output(parsed, "location")
    assert valid is True
    assert err is None


def test_banned_second_person_fails():
    parsed = {
        "aspect": "location",
        "snippet": "Your location is near major attractions and transport links for easy access.",
    }
    valid, err = validate_highlight_output(parsed, "location")
    assert valid is False
    assert "banned" in err.lower()


def test_digits_fail():
    parsed = {
        "aspect": "breakfast",
        "snippet": "Breakfast includes 12 choices and friendly service each morning in a relaxed setting.",
    }
    valid, err = validate_highlight_output(parsed, "breakfast")
    assert valid is False
    assert "digit" in err.lower()


def test_schema_fail_extra_keys():
    parsed = {
        "aspect": "staff",
        "snippet": "Guests praised helpful staff and smooth check-in guidance throughout the stay.",
        "mentions": 10,
    }
    valid, err = validate_highlight_output(parsed, "staff")
    assert valid is False
    assert "schema" in err.lower()


def test_aspect_mismatch_fails():
    parsed = {
        "aspect": "wifi",
        "snippet": "Staff were friendly and efficient during check-in and departure assistance.",
    }
    valid, err = validate_highlight_output(parsed, "staff")
    assert valid is False
    assert "aspect" in err.lower() or "mismatch" in err.lower()


def test_empty_snippet_fails():
    parsed = {"aspect": "location", "snippet": "   "}
    valid, err = validate_highlight_output(parsed, "location")
    assert valid is False
    assert "empty" in err.lower()


def test_min_length_enforced():
    parsed = {"aspect": "staff", "snippet": "Friendly staff during check-in and support."}
    valid, err = validate_highlight_output(parsed, "staff")
    assert valid is False
    assert err == "too_short"


def test_max_length_enforced():
    snippet = (
        "Guests appreciated central access, smooth transit links, helpful directions, clean common areas, friendly staff interactions, "
        "comfortable rooms, nearby dining options, convenient shopping routes, practical local tips, calm evening surroundings, "
        "and a reliable overall stay experience that supported both leisure and business travel plans without disruption, "
        "while morning logistics, evening returns, and neighborhood navigation remained consistently easy for first-time visitors."
    )
    parsed = {"aspect": "location", "snippet": snippet}
    valid, err = validate_highlight_output(parsed, "location")
    assert valid is False
    assert err == "too_long"


def test_incomplete_sentence_fails():
    parsed = {
        "aspect": "location",
        "snippet": "Great location near transit and restaurants with easy walking access to attractions and nearby landmarks that guests regularly visited for dining, shopping, and sightseeing convenience",
    }
    valid, err = validate_highlight_output(parsed, "location")
    assert valid is False
    assert err == "incomplete_sentence"


def test_prompt_leakage_fails():
    parsed = {
        "aspect": "wifi",
        "snippet": "Reliable connection in rooms and lobby for streaming and remote work. Final answer: wifi is great.",
    }
    valid, err = validate_highlight_output(parsed, "wifi")
    assert valid is False
    assert err == "prompt_leakage"


def test_prompt_leakage_final_sentence_fails():
    parsed = {
        "aspect": "staff",
        "snippet": "Staff were attentive and welcoming throughout the stay. Final Sentences: Staff support was excellent.",
    }
    valid, err = validate_highlight_output(parsed, "staff")
    assert valid is False
    assert err == "prompt_leakage"


def test_prompt_leakage_issue_output_only_fails():
    parsed = {
        "aspect": "staff",
        "snippet": "Issue: word_count Output only: Staff were attentive and welcoming throughout the stay.",
    }
    valid, err = validate_highlight_output(parsed, "staff")
    assert valid is False
    assert err == "prompt_leakage"


def test_first_person_fails():
    parsed = {
        "aspect": "cleanliness",
        "snippet": "I noticed repeated cleanliness issues and odors during my stay despite responsive maintenance follow-up.",
    }
    valid, err = validate_highlight_output(parsed, "cleanliness")
    assert valid is False
    assert err == "first_person"


def test_non_english_fails():
    parsed = {
        "aspect": "comfort",
        "snippet": "El desayuno y la ubicación son excelentes, con buena atención y servicios adecuados.",
    }
    valid, err = validate_highlight_output(parsed, "comfort")
    assert valid is False
    assert err == "non_english"


def test_curly_apostrophe_normalization():
    snippet = "Guests said you\u2019re going to enjoy this location and nearby attractions."
    normalized = _normalize_for_validation(snippet)
    assert "'" in normalized and "\u2019" not in normalized
    assert BANNED_PATTERN.search(normalized) is not None


def test_pattern_smoke_checks():
    assert BANNED_PATTERN.search("Your location is great") is not None
    assert BANNED_PATTERN.search("The location is central") is None
    assert DIGIT_PATTERN.search("wifi has 5 bars") is not None


def test_aspect_bleed_is_rejected():
    parsed = {
        "aspect": "wifi",
        "snippet": "WiFi worked well in most rooms while guests also mentioned nearby dining and convenient location during their stay.",
    }
    valid, err = validate_highlight_output(parsed, "wifi", exemplar_texts=["wifi fast", "restaurant nearby"], aspect_type="liked")
    assert valid is False
    assert err == "aspect_irrelevant"


def test_sentence_count_not_strictly_limited_anymore():
    parsed = {
        "aspect": "location",
        "snippet": "Central position made sightseeing easy. Nearby transit links were convenient. Guests could walk to restaurants quickly.",
    }
    valid, err = validate_highlight_output(parsed, "location")
    assert valid is True
    assert err is None


def test_polarity_mismatch_liked_rejected():
    parsed = {
        "aspect": "comfort",
        "snippet": "Guest comfort was poor, with cramped and uncomfortable conditions creating a difficult stay.",
    }
    valid, err = validate_highlight_output(parsed, "comfort", aspect_type="liked")
    assert valid is False
    assert err == "polarity_mismatch"


def test_polarity_mismatch_concern_requires_negative_cue():
    parsed = {
        "aspect": "pool",
        "snippet": "Shared pool areas support community engagement and social interaction for residents in a welcoming environment.",
    }
    valid, err = validate_highlight_output(parsed, "pool", aspect_type="concern")
    assert valid is False
    assert err == "polarity_mismatch"


def test_staff_food_semantic_mismatch_rejected():
    parsed = {
        "aspect": "staff",
        "snippet": "Friendly staff made the visit enjoyable, and staff were welcoming and tasty throughout the stay.",
    }
    valid, err = validate_highlight_output(parsed, "staff", aspect_type="liked")
    assert valid is False
    assert err == "aspect_irrelevant"


def test_prompt_leakage_parenthetical_note_rejected():
    parsed = {
        "aspect": "sleep_quality",
        "snippet": "The mattress felt too soft and caused restless sleep throughout the night. (Note: This is a simplified version.)",
    }
    valid, err = validate_highlight_output(parsed, "sleep_quality", aspect_type="concern")
    assert valid is False
    assert err == "prompt_leakage"


def test_prompt_leakage_alternative_answer_rejected():
    parsed = {
        "aspect": "bathroom_cleanliness",
        "snippet": "The bathroom was dirty and unsanitary throughout the stay. or The bathroom needs urgent cleaning attention.",
    }
    valid, err = validate_highlight_output(parsed, "bathroom_cleanliness", aspect_type="concern")
    assert valid is False
    assert err == "prompt_leakage"


def test_retriable_reason_matrix():
    assert is_retriable_reason("snippet contains banned word: 'your'") is True
    assert is_retriable_reason("snippet must not contain digits") is True
    assert is_retriable_reason("schema must have exactly keys: aspect, snippet") is True
    assert is_retriable_reason("Failed to parse JSON") is True
    assert is_retriable_reason("too_short") is True
    assert is_retriable_reason("too_long") is True
    assert is_retriable_reason("incomplete_sentence") is True
    assert is_retriable_reason("prompt_leakage") is True
    assert is_retriable_reason("first_person") is True
    assert is_retriable_reason("non_english") is True
    assert is_retriable_reason("aspect_irrelevant") is True
    assert is_retriable_reason("polarity_mismatch") is True
