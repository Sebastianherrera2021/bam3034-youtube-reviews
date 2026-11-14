"""Report Table 6: the application must handle every kind of input.

These tests check robustness (no crash, a valid label) for every case.
Whether each label is *right* depends on the model, so that is reported in
the table by make_table6.py instead of failing the build.
"""

import pytest

from pipeline import LABELS, classify, classify_detailed
from src.table6_cases import CASES


@pytest.mark.parametrize("case,text,expected", CASES, ids=[c[0] for c in CASES])
def test_every_input_returns_a_valid_label(case, text, expected):
    assert classify(text) in LABELS


@pytest.mark.parametrize("text", ["", "   ", None, 12345, "!!! ??? 123"])
def test_inputs_without_words_are_neutral(text):
    assert classify(text) == "neutral"


def test_clear_english_cases_with_baseline():
    assert classify("The camera on this phone is amazing!") == "positive"
    assert classify("Worst phone I ever bought, it overheats.") == "negative"
    assert classify("The battery is not good at all.") == "negative"   # negation kept


def test_details_name_the_model():
    out = classify_detailed("Great phone")
    assert out["model"] and out["label"] == "positive"
