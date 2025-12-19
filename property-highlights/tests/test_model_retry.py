"""Golden test: model output containing 'Your ...' triggers validation failure and retry/error."""
from unittest.mock import patch, MagicMock

from app.model import generate_highlight, _extract_snippet
from app.validator import validate_highlight_output, is_retriable_reason


def test_validate_rejects_your_snippet():
    """Validator must reject snippet containing 'your' (second-person)."""
    parsed = {"aspect": "location", "snippet": "Your location is right next to a big park."}
    valid, err = validate_highlight_output(parsed, "location")
    assert valid is False
    assert err is not None
    assert "banned" in err.lower()
    assert is_retriable_reason(err) is True


def test_generate_highlight_returns_error_when_model_returns_your():
    """When model output contains 'Your ...', generate_highlight returns None and structured error."""
    import app.model as model_module

    bad_output = '{"aspect":"location","snippet":"Your location is right next to the park."}'
    mock_tok = MagicMock()
    mock_tok.apply_chat_template.return_value = "prompt"
    mock_tok.encode.return_value = [1, 2, 3]

    def fake_load():
        model_module._tokenizer = mock_tok
        model_module._engine = None

    with patch("app.model._load_model", side_effect=fake_load):
        with patch("app.model._generate_transformers", return_value=[bad_output]):
            result, metrics, error = generate_highlight(
                aspect="location",
                aspect_type="liked",
                exemplar_texts=["The hotel is next to the park."],
                mentions=100,
            )
    assert result is None
    assert error is not None
    assert "banned" in error.lower() or "your" in error.lower()
    assert "input_tokens" in metrics


def test_extract_snippet_cuts_to_last_complete_sentence():
    text = "Great location near the old town and the beach with walking access to shops and restaurants. Guests loved it. Great location near the old town and"
    snippet = _extract_snippet(text)
    assert snippet == "Great location near the old town and the beach with walking access to shops and restaurants. Guests loved it."


def test_extract_snippet_removes_echo_and_connector_without_shipping_broken_tail():
    text = "Great location near the old town and The aspect was excellent."
    snippet = _extract_snippet(text)
    # No complete sentence remains after stripping echo/connector, so force retry.
    assert snippet is None


def test_extract_snippet_joins_multiline_output_before_completion_check():
    text = "Great location near the old town and the beach with easy access to shops\nand restaurants, while guests also appreciated the calm street atmosphere."
    snippet = _extract_snippet(text)
    assert snippet is not None
    assert snippet.endswith(".")


def test_extract_snippet_strips_corrected_style_marker():
    text = "Reliable wifi in rooms and lobby for remote work and streaming. Corrected style: Guests found the wifi very good."
    snippet = _extract_snippet(text)
    assert snippet == "Reliable wifi in rooms and lobby for remote work and streaming."


def test_extract_snippet_strips_final_sentence_label():
    text = "Final Sentence: Staff were attentive and welcoming throughout the stay with smooth support at check-in and checkout."
    snippet = _extract_snippet(text)
    assert snippet == "Staff were attentive and welcoming throughout the stay with smooth support at check-in and checkout."


def test_extract_snippet_strips_issue_and_output_only_labels():
    text = "Issue: word_count Output only: Staff were attentive and welcoming throughout the stay with smooth support at check-in and checkout."
    snippet = _extract_snippet(text)
    assert snippet == "Staff were attentive and welcoming throughout the stay with smooth support at check-in and checkout."


def test_extract_snippet_strips_alternative_answer_tail():
    text = "The bathroom was dirty and unsanitary throughout the stay. or The bathroom needs urgent cleaning attention."
    snippet = _extract_snippet(text)
    assert snippet is None


def test_generate_highlight_returns_error_when_exemplars_non_english():
    import app.model as model_module

    mock_tok = MagicMock()
    mock_tok.apply_chat_template.return_value = "prompt"
    mock_tok.encode.return_value = [1, 2, 3]

    def fake_load():
        model_module._tokenizer = mock_tok
        model_module._engine = None

    with patch("app.model._load_model", side_effect=fake_load):
        result, metrics, error = generate_highlight(
            aspect="cleanliness",
            aspect_type="concern",
            exemplar_texts=["Плесень на потолке в ванную.", "Absolutement tout, c'était dingue."],
            mentions=3,
        )
    assert result is None
    assert error == "no_usable_exemplars"
    assert metrics.get("attempts") == 0
