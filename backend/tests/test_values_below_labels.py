"""Values printed under their label, as on PAN cards. All numbers are made up."""
import pytest

from app.services.document_context import attach_values_below, check_structured_values
from app.services.field_extraction import annotate_field_labels, split_glued_labels


def _read(text: str, doc_type: str = "generic"):
    """({value: label}, {flagged word: suggestions}) for text as OCR returns it."""
    words = [
        {"text": token, "conf": 90.0, "left": 0, "top": 0, "width": 100,
         "height": 20, "block_num": 1, "par_num": 1, "line_num": line}
        for line, content in enumerate(text.split("\n"))
        for token in content.split()
    ]
    words = attach_values_below(annotate_field_labels(split_glued_labels(words)), doc_type)
    flags, suggestions = check_structured_values(words, doc_type)
    labels = {w["text"]: w["field_label"] for w in words if w["field_label"]}
    return labels, {w["text"]: suggestions[i] for i, w in enumerate(words) if flags[i]}


CARD = """Permanent Account Number Card = 3%
{pan}
नाम / Name
ASHA RAO
Date of Birth 4७४ Mourn,
{dob} हस्ताक्षर / Signature"""


@pytest.mark.parametrize("doc_type", ["generic", "pan"])
def test_pan_card_values_are_found_behind_stray_marks(doc_type):
    labels, flagged = _read(CARD.format(pan="ABCPE1234F", dob="01/02/2005"), doc_type)
    assert labels == {"ABCPE1234F": "Permanent Account Number", "01/02/2005": "Date of Birth"}
    assert flagged == {"3%": [], "4७४": []}  # still shown, but not as the PAN or date


def test_misread_values_below_are_flagged():
    labels, flagged = _read(CARD.format(pan="ABCPEI234F", dob="31/02/2005"))
    assert labels["ABCPEI234F"] == "Permanent Account Number"
    assert flagged["ABCPEI234F"] == ["ABCPE1234F"]
    assert flagged["31/02/2005"] == []


@pytest.mark.parametrize(
    "text, value, label",
    [
        ("Date of Birth:\n15 Aug 1998", "Aug", "Date of Birth"),
        ("Aadhaar Number:\n2345 6789 0124", "6789", "Aadhaar Number"),
        ("Passport No\n| S1234567", "S1234567", "Passport No"),
        ("PIN Code:\n560001", "560001", "PIN Code"),
        ("PAN Number:\nstray words\nABCPE1234F", "ABCPE1234F", "PAN Number"),
        ("Date of Birth\n15/08/1998 Gender: Male", "15/08/1998", "Date of Birth"),
    ],
)
def test_value_on_a_later_line(text, value, label):
    labels, flagged = _read(text)
    assert labels[value] == label
    assert flagged == {}


def test_two_labels_above_their_two_values():
    labels, flagged = _read("Date of Issue: Date of Expiry:\n01/01/2020 01/13/2030")
    assert labels == {"01/01/2020": "Date of Issue", "01/13/2030": "Date of Expiry"}
    assert flagged == {"01/13/2030": []}


@pytest.mark.parametrize(
    "text, flagged",
    [
        # A wrong value beside its label isn't swapped for another one below.
        ("Date of Birth: 31/02/1998\n01/01/2020", {"31/02/1998": []}),
        ("PAN Number: ABCD31234F\nABCPE1234F", {"ABCD31234F": []}),
        ("PIN Code: 56001\n560001", {"56001": []}),
        # The next label's value isn't taken, nor a date from later prose.
        ("Date of Birth:\nDate of Issue: 01/01/2020", {}),
        ("Date of Birth:\nvalid till 01/01/2090", {}),
        # Too far away.
        ("Date of Birth:\na\nb\n31/02/1998", {}),
    ],
)
def test_other_values_are_left_alone(text, flagged):
    labels, found = _read(text)
    assert found == flagged
    below = text.split("\n")[-1].split()[-1]
    assert labels.get(below) != "Date of Birth" and labels.get(below) != "PAN Number"
