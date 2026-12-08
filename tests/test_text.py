import pytest

from sarcasm.text import ALWAYS_PAIR, LEGACY_INPUT_FORMAT, PAIR_OR_SINGLE, clean, encode


def test_clean_strips_urls_markdown_and_whitespace():
    assert clean("Oh *great*,  see https://x.y/z\n\n**wow**") == "Oh great, see wow"


def test_clean_non_string():
    assert clean(None) == ""
    assert clean(float("nan")) == ""


def test_clean_caps_length():
    assert len(clean("a" * 2000)) == 512


def test_legacy_format_is_always_pair():
    # v1 of the deployed model was trained with every row as a pair.
    assert LEGACY_INPUT_FORMAT == ALWAYS_PAIR


def _tokens(tok, enc, i):
    return tok.convert_ids_to_tokens(enc["input_ids"][i])


def test_always_pair_uses_empty_first_segment(tokenizer):
    enc = encode(tokenizer, ["", "parent"], ["msg", "msg"], input_format=ALWAYS_PAIR, max_length=32)
    no_ctx, ctx = _tokens(tokenizer, enc, 0), _tokens(tokenizer, enc, 1)
    sep = tokenizer.sep_token
    assert no_ctx[:3] == [tokenizer.cls_token, sep, sep]
    assert len(ctx) > len(no_ctx)


def test_pair_or_single_matches_plain_tokenizer_calls(tokenizer):
    enc = encode(
        tokenizer,
        ["", "How was it?", ""],
        ["first", "second", "third"],
        input_format=PAIR_OR_SINGLE,
        max_length=32,
    )
    assert enc["input_ids"][0] == tokenizer("first")["input_ids"]
    assert enc["input_ids"][1] == tokenizer("How was it?", "second")["input_ids"]
    assert enc["input_ids"][2] == tokenizer("third")["input_ids"]


def test_encode_truncates(tokenizer):
    enc = encode(
        tokenizer, ["word " * 100], ["word " * 100], input_format=PAIR_OR_SINGLE, max_length=20
    )
    assert len(enc["input_ids"][0]) == 20


def test_encode_validates_inputs(tokenizer):
    with pytest.raises(ValueError, match="input_format"):
        encode(tokenizer, None, ["x"], input_format="nope", max_length=8)
    with pytest.raises(ValueError, match="contexts"):
        encode(tokenizer, ["a", "b"], ["x"], input_format=PAIR_OR_SINGLE, max_length=8)


def test_encode_empty(tokenizer):
    assert encode(tokenizer, [], [], input_format=PAIR_OR_SINGLE, max_length=8)["input_ids"] == []
