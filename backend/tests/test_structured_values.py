"""Whole-value validation of IDs, dates and codes, as OCR splits them."""
import pytest

from app.services import fusion, rules
from app.services.document_context import check_structured_values, field_kind
from app.services.field_extraction import annotate_field_labels, split_glued_labels

VALID_AADHAAR = "2345 6789 0124"


def _check(text: str, doc_type: str = "generic"):
    """{flagged word: suggestions} for text as OCR would return it."""
    words = []
    for line, content in enumerate(text.split("\n")):
        for token in content.split():
            words.append(
                {"text": token, "conf": 96.0, "left": 0, "top": 0, "width": 100,
                 "height": 20, "block_num": 1, "par_num": 1, "line_num": line}
            )
    words = annotate_field_labels(split_glued_labels(words))
    flags, suggestions = check_structured_values(words, doc_type)
    return {w["text"]: suggestions.get(i, []) for i, w in enumerate(words) if flags[i]}


def test_verhoeff_known_value():
    assert rules.verhoeff_valid("2363")
    assert not rules.verhoeff_valid("2364")


def test_checksum_catches_every_single_digit_misread():
    number = VALID_AADHAAR.replace(" ", "")
    for i, original in enumerate(number):
        for digit in "0123456789".replace(original, ""):
            assert not rules.valid_aadhaar(number[:i] + digit + number[i + 1 :])


@pytest.mark.parametrize(
    "text",
    [
        f"Aadhaar Number: {VALID_AADHAAR}",
        f"Aadhaar Nurnber: {VALID_AADHAAR}",
        "Aadhaar No: 234567890124",
        "Aadhaar Number: XXXX XXXX 0124",
        "Date of Birth: 15/08/1998",
        "Date of Birth: 15 Aug 1998",
        "Date of Issue: 15-August-2020",
        "Date of Issue: 15.08.2020",
        "DOB:15/08/1998",
        "DOB: 15/08/1998 Gender: Male",
        "जन्म तिथि / DOB: 15/08/1998",
        "Valid From: 01/01/2020 to 01/01/2030",
        "PAN Number: ABCDE1234F",
        "PAN: SBIOO1234B",  # every character is a digit look-alike
        "Passport No: S1234567",
        "PIN Code: 560 001",
        "Remarks: The BOSS signed at 10:30",
        "General instructions for applicants",
        "Plan for 2024",
    ],
)
def test_correct_values_are_not_flagged(text):
    assert _check(text) == {}


@pytest.mark.parametrize(
    "text, expected",
    [
        # One misread digit: well formed, wrong checksum, so all are suspect.
        ("Aadhaar Number: 2345 6789 0134", {"2345": [], "6789": [], "0134": []}),
        ("Aadhaar Number: 2345 67B9 0124", {"67B9": ["6789"]}),
        ("Aadhaar Number: 2345 6789", {"2345": [], "6789": []}),
        ("Date of Birth: 31/02/1998", {"31/02/1998": []}),
        ("Date of Birth: 15/08/2998", {"15/08/2998": []}),
        ("Date of Birth: 15/O8/1998", {"15/O8/1998": ["15/08/1998"]}),
        ("DOB:31/02/1998", {"31/02/1998": []}),
        ("DOB: 31/02/1998 Gender: Male", {"31/02/1998": []}),
        ("Valid From: 01/01/2020 to 01/13/2030", {"01/13/2030": []}),
        ("PAN Number: ABCDE12345", {"ABCDE12345": ["ABCDE1234S"]}),
        ("PAN Number: ABCD31234F", {"ABCD31234F": []}),
        ("PAN Number: A8CDE1Z34F", {"A8CDE1Z34F": []}),
        ("PAN Number: A8CDEI234F", {"A8CDEI234F": ["ABCDE1234F"]}),
        ("Passport No: 51234567", {"51234567": ["S1234567"]}),
        ("PIN Code: 56001", {"56001": []}),
        ("Gender: Mole", {"Mole": []}),
    ],
)
def test_bad_values_are_flagged_with_safe_suggestions(text, expected):
    assert _check(text) == expected


def test_unlabelled_number_on_an_aadhaar_card():
    assert _check(VALID_AADHAAR, "aadhaar") == {}
    assert set(_check("2345 6789 0134", "aadhaar")) == {"2345", "6789", "0134"}
    assert _check("2345 6789 0134", "generic") == {}
    # A 16-digit Virtual ID is not an Aadhaar number.
    assert _check("9123 4567 8901 2345", "aadhaar") == {}


def test_unlabelled_number_on_a_pan_card():
    assert _check("ABCDE1234F", "pan") == {}
    assert _check("ABCDEI234F", "pan") == {"ABCDEI234F": ["ABCDE1234F"]}


@pytest.mark.parametrize("confidence", [0, 60, 100])
def test_rule_failure_always_needs_review(confidence):
    """The original bug: a clearly-read invalid ID scored 0.25 and was hidden."""
    score = fusion.fused_error_score(confidence, True, False, 0.0)
    assert fusion.REVIEW_THRESHOLD <= score <= 1.0


def test_similar_labels_stay_distinct():
    assert field_kind("Phone Number") is None
    assert field_kind("Place of Birth") is None
    assert field_kind("Father’s Name") == "name"


def test_glued_label_shares_the_box():
    label, value = split_glued_labels(
        [{"text": "DOB:15/08/1998", "left": 10, "width": 140}]
    )
    assert (label["text"], label["left"], label["width"]) == ("DOB:", 10, 46)  # capitals are wide
    assert (value["text"], value["left"], value["width"]) == ("15/08/1998", 56, 94)
