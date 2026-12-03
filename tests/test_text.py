from sentiment_mlops.text import normalize_text, tokenize


def test_normalize_lowercases_strips_html_and_punctuation():
    assert normalize_text("<b>GREAT</b> coffee!!  Really, great.") == "great coffee really great"


def test_normalize_removes_accents_and_one_letter_tokens():
    assert normalize_text("Café à la carte, I a x") == "cafe la carte"


def test_normalize_is_idempotent_and_handles_none():
    once = normalize_text("Hello, World! <br> 123")
    assert normalize_text(once) == once
    assert normalize_text(None) == ""


def test_tokenize_matches_sklearn_default_pattern():
    assert tokenize("It's a 5-star item") == ["it", "star", "item"]
