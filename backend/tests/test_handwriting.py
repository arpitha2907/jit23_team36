import json
from types import SimpleNamespace

import cv2
import numpy as np
import pytest

from app.core.config import settings
from app.services import handwriting

PAGE = cv2.imencode(".png", np.full((3000, 2400, 3), 255, np.uint8))[1].tobytes()


@pytest.fixture()
def models_answer(monkeypatch):
    """models_answer(main, check): what each model replies with."""
    calls = []

    def _set(main, check):
        answers = {settings.openai_vision_model: main, settings.openai_vision_check_model: check}

        def create(**kwargs):
            calls.append(kwargs)
            answer = answers[kwargs["model"]]
            if isinstance(answer, Exception):
                raise answer
            content = answer if isinstance(answer, str) else json.dumps({"lines": answer})
            message = SimpleNamespace(content=content)
            return SimpleNamespace(choices=[SimpleNamespace(message=message)])

        client = SimpleNamespace(chat=SimpleNamespace(completions=SimpleNamespace(create=create)))
        monkeypatch.setattr(handwriting, "_client", lambda: client)
        return calls

    return _set


def _flagged(reading):
    return {f["token"]: f["suggestions"] for f in reading["fields"] if f["fused_error_score"] >= 0.4}


def test_words_the_models_disagree_on_are_flagged(models_answer):
    models_answer(["నంబరు 412 ఏప్రిల్ 1988", "Copy of document"], ["నంబరు 412 ఆఫ్ 1988", "copy of document."])
    reading = handwriting.read_page(PAGE)
    assert reading["raw_text"] == "నంబరు 412 ఏప్రిల్ 1988\nCopy of document"
    assert _flagged(reading) == {"ఏప్రిల్": ["ఆఫ్"]}  # case and full stops don't count


def test_differing_digits_are_flagged(models_answer):
    models_answer(["Sold for 2450 only"], ["Sold for 2460 only"])
    assert _flagged(handwriting.read_page(PAGE)) == {"2450": ["2460"]}


@pytest.mark.parametrize(
    "first, second, expected",
    [
        ("a b c", "a b c", {}),
        ("a c", "a b c", {0: ["a b"]}),  # missed by the first reading
        ("c", "b c", {0: ["b c"]}),
        ("a b c", "a c", {1: []}),  # only the first reading has it
        ("a bc d", "a b c d", {1: ["b c"]}),
        ("a [?] c", "a b c", {1: ["b"]}),
        ("a [?] c", "a [?] c", {1: []}),
        ("", "a b", {}),
        ("a b", "", {0: [], 1: []}),
    ],
)
def test_compare(first, second, expected):
    assert handwriting.compare(first.split(), second.split()) == expected


def test_field_rules_still_apply(models_answer):
    lines = ["Date of Birth: 31/02/1998", "DOB:15/08/1998"]
    models_answer(lines, lines)
    reading = handwriting.read_page(PAGE)
    assert list(_flagged(reading)) == ["31/02/1998"]
    assert [f["token"] for f in reading["fields"]][-2:] == ["DOB:", "15/08/1998"]
    assert all(f["left"] is None and f["ocr_confidence"] is None for f in reading["fields"])


@pytest.mark.parametrize("bad", [RuntimeError("secret name"), "not json", '{"lines": [1]}', "{}"])
def test_any_failure_is_reported_without_document_text(models_answer, bad):
    models_answer(["fine"], bad)
    with pytest.raises(handwriting.ReadingFailed) as failure:
        handwriting.read_page(PAGE)
    assert "secret" not in str(failure.value)


def test_empty_page_is_a_failure(models_answer):
    models_answer([], [])
    with pytest.raises(handwriting.ReadingFailed, match="no text"):
        handwriting.read_page(PAGE)


def test_disabled_without_a_key(monkeypatch):
    monkeypatch.setattr(settings, "handwriting_reader_enabled", True)
    monkeypatch.setattr(settings, "openai_api_key", "")
    assert not handwriting.is_enabled()


def test_endless_answer_is_refused(models_answer):
    models_answer(["word " * 1001], ["word"])
    with pytest.raises(handwriting.ReadingFailed, match="too much text"):
        handwriting.read_page(PAGE)
