"""Tests for groundingdino/util/vl_utils.py.

These build the caption/token-span mapping that the --token_spans inference
path depends on. create_positive_map_from_span only needs an object exposing
char_to_token, so most tests use a stub; one exercises a real tokenizer.
"""

import os
import random

import pytest
import torch

from groundingdino.util.vl_utils import (
    build_captions_and_token_span,
    build_id2posspan_and_caption,
    create_positive_map_from_span,
)


class _StubTokenized:
    """Minimal stand-in for a HuggingFace BatchEncoding.

    `mapping` gives character offset -> token index; anything absent returns
    None, which is how a real tokenizer reports an unmappable offset.
    """

    def __init__(self, mapping):
        self._mapping = mapping

    def char_to_token(self, index):
        return self._mapping.get(index)


# ---------------------------------------------------------------------------
# create_positive_map_from_span
# ---------------------------------------------------------------------------

def test_positive_map_shape_follows_boxes_and_max_text_len():
    tokenized = _StubTokenized({0: 1, 2: 1})
    span = [[[0, 3]], [[0, 3]]]                 # two boxes
    pmap = create_positive_map_from_span(tokenized, span, max_text_len=32)
    assert pmap.shape == (2, 32)


def test_positive_map_marks_the_token_range_and_normalises():
    # characters 0..2 -> token 1, characters 3..5 -> token 2
    tokenized = _StubTokenized({0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2})
    pmap = create_positive_map_from_span(tokenized, [[[0, 6]]], max_text_len=16)
    row = pmap[0]
    assert row[1] == pytest.approx(0.5, abs=1e-4)
    assert row[2] == pytest.approx(0.5, abs=1e-4)
    assert row.sum() == pytest.approx(1.0, abs=1e-4)
    assert row[0] == 0.0 and row[3:].sum() == 0.0


def test_positive_map_single_token_span_sums_to_one():
    tokenized = _StubTokenized({0: 3, 1: 3, 2: 3})
    pmap = create_positive_map_from_span(tokenized, [[[0, 3]]], max_text_len=8)
    assert pmap[0, 3] == pytest.approx(1.0, abs=1e-4)
    assert pmap[0].sum() == pytest.approx(1.0, abs=1e-4)


def test_positive_map_row_is_zero_when_the_span_cannot_be_mapped():
    """char_to_token returning None for the whole span leaves an empty row.

    The trailing 1e-6 in the normalisation keeps this at 0 rather than NaN.
    """
    tokenized = _StubTokenized({})
    pmap = create_positive_map_from_span(tokenized, [[[0, 3]]], max_text_len=8)
    assert pmap[0].sum() == 0.0
    assert not torch.isnan(pmap).any()


def test_positive_map_recovers_when_the_first_offset_is_unmappable():
    """A span starting on whitespace falls forward to beg + 1, then beg + 2."""
    tokenized = _StubTokenized({1: 4, 2: 4})     # offset 0 is absent
    pmap = create_positive_map_from_span(tokenized, [[[0, 3]]], max_text_len=8)
    assert pmap[0, 4] == pytest.approx(1.0, abs=1e-4)


def test_positive_map_handles_several_spans_for_one_box():
    tokenized = _StubTokenized({0: 1, 1: 1, 5: 3, 6: 3})
    pmap = create_positive_map_from_span(tokenized, [[[0, 2], [5, 7]]], max_text_len=8)
    assert pmap[0, 1] == pytest.approx(0.5, abs=1e-4)
    assert pmap[0, 3] == pytest.approx(0.5, abs=1e-4)


def test_positive_map_debug_env_var_marks_only_the_first_token(monkeypatch):
    tokenized = _StubTokenized({0: 1, 1: 1, 2: 1, 3: 2, 4: 2, 5: 2})
    monkeypatch.setenv("SHILONG_DEBUG_ONLY_ONE_POS", "TRUE")
    pmap = create_positive_map_from_span(tokenized, [[[0, 6]]], max_text_len=16)
    assert pmap[0, 1] == pytest.approx(1.0, abs=1e-4)
    assert pmap[0, 2] == 0.0


# ---------------------------------------------------------------------------
# build_captions_and_token_span
# ---------------------------------------------------------------------------

def test_captions_are_dot_separated_and_spans_index_into_them():
    caption, spans = build_captions_and_token_span(["cat", "dog"], force_lowercase=True)
    assert caption == "cat . dog ."
    # Every recorded span must slice out the category name it belongs to.
    assert caption[spans["cat"][0][0]:spans["cat"][0][1]] == "cat"
    assert caption[spans["dog"][0][0]:spans["dog"][0][1]] == "dog"


def test_multi_word_category_gets_one_span_per_word():
    caption, spans = build_captions_and_token_span(["traffic light"], force_lowercase=True)
    assert len(spans["traffic light"]) == 2
    words = [caption[a:b] for a, b in spans["traffic light"]]
    assert words == ["traffic", "light"]


def test_force_lowercase_normalises_the_key_and_the_caption():
    caption, spans = build_captions_and_token_span(["Dog"], force_lowercase=True)
    assert "dog" in spans and "Dog" not in spans
    assert caption.startswith("dog")


def test_force_lowercase_disabled_preserves_case():
    caption, spans = build_captions_and_token_span(["Dog"], force_lowercase=False)
    assert "Dog" in spans
    assert caption.startswith("Dog")


def test_slash_category_selects_one_alternative():
    """A name like "a/b" picks among "a", "b" and the whole string."""
    random.seed(0)
    caption, spans = build_captions_and_token_span(["cat/kitten"], force_lowercase=True)
    assert len(spans) == 1
    chosen = next(iter(spans))
    assert chosen in {"cat", "kitten", "cat/kitten"}
    for start, end in spans[chosen]:
        assert caption[start:end] in chosen


def test_empty_category_list_yields_empty_caption():
    caption, spans = build_captions_and_token_span([], force_lowercase=True)
    assert caption == ""
    assert spans == {}


def test_spans_stay_valid_across_many_categories():
    names = ["cat", "dog", "traffic light", "fire hydrant", "stop sign"]
    caption, spans = build_captions_and_token_span(names, force_lowercase=True)
    for name, span_list in spans.items():
        recovered = " ".join(caption[a:b] for a, b in span_list)
        assert recovered == name


# ---------------------------------------------------------------------------
# build_id2posspan_and_caption
# ---------------------------------------------------------------------------

def test_id2posspan_keys_on_category_id():
    categories = [{"id": 1, "name": "Cat"}, {"id": 7, "name": "Dog"}]
    id2posspan, caption = build_id2posspan_and_caption(categories)
    assert set(id2posspan) == {1, 7}
    assert caption == "cat . dog ."
    assert caption[id2posspan[1][0][0]:id2posspan[1][0][1]] == "cat"
    assert caption[id2posspan[7][0][0]:id2posspan[7][0][1]] == "dog"


def test_id2posspan_lowercases_names():
    id2posspan, caption = build_id2posspan_and_caption([{"id": 3, "name": "STOP Sign"}])
    assert "stop" in caption and "STOP" not in caption
    assert len(id2posspan[3]) == 2          # one span per word


# ---------------------------------------------------------------------------
# with a real tokenizer
# ---------------------------------------------------------------------------

@pytest.mark.slow
def test_positive_map_with_a_real_tokenizer():
    """End-to-end: build a caption, tokenise it, and confirm the spans line up."""
    transformers = pytest.importorskip("transformers")
    try:
        tokenizer = transformers.AutoTokenizer.from_pretrained("bert-base-uncased")
    except OSError as exc:
        pytest.skip(f"bert-base-uncased unavailable: {exc}")

    caption, spans = build_captions_and_token_span(["cat", "dog"], force_lowercase=True)
    tokenized = tokenizer(caption, return_tensors="pt")
    token_span = [spans["cat"], spans["dog"]]
    pmap = create_positive_map_from_span(tokenized, token_span, max_text_len=256)

    assert pmap.shape == (2, 256)
    # Each box maps onto at least one token, and rows are probability-normalised.
    for row in pmap:
        assert row.sum() == pytest.approx(1.0, abs=1e-3)
    # "cat" and "dog" must land on different tokens.
    assert pmap[0].argmax() != pmap[1].argmax()
