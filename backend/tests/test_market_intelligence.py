from app.market_intelligence import _number, normalize_outcome_tokens


def test_number_normalization():
    assert _number("12.5") == 12.5
    assert _number(None) is None
    assert _number("bad") is None


def test_binary_market_token_resolution_uses_explicit_yes_no_labels():
    result = normalize_outcome_tokens({"tokens": [
        {"token_id": "yes-asset", "outcome": "Yes"},
        {"token_id": "no-asset", "outcome": "No"},
    ]})
    assert result["binary_market"] is True
    assert result["yes_token_id"] == "yes-asset"
    assert result["no_token_id"] == "no-asset"


def test_multi_outcome_market_is_never_guessed_as_yes_no():
    result = normalize_outcome_tokens({"tokens": [
        {"token_id": "a", "outcome": "Team A"},
        {"token_id": "b", "outcome": "Team B"},
        {"token_id": "c", "outcome": "Draw"},
    ]})
    assert result["binary_market"] is False
    assert result["yes_token_id"] is None


def test_clob_token_id_json_arrays_pair_with_explicit_outcomes():
    result = normalize_outcome_tokens({"clobTokenIds": '["y", "n"]', "outcomes": '["Yes", "No"]'})
    assert result["binary_market"] is True
    assert result["yes_token_id"] == "y"
    assert result["no_token_id"] == "n"
