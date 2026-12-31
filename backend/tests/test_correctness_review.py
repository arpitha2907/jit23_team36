"""Bugs found in the correctness review."""
import threading
import types

import pytest

from app.core import security
from app.services import (
    correction,
    document_context,
    field_extraction,
    ml_context,
    nlp_check,
    ocr_service,
    rules,
)


def _flagged(line: str) -> list[str]:
    words = [
        {"text": t, "conf": 95, "left": 0, "top": 0, "width": 9, "height": 9,
         "block_num": 1, "par_num": 1, "line_num": 1}
        for t in line.split()
    ]
    words = field_extraction.annotate_field_labels(field_extraction.split_glued_labels(words))
    flags, _ = document_context.check_structured_values(words, "generic")
    return [w["text"] for w, flag in zip(words, flags) if flag]


@pytest.mark.parametrize("line, wrong", [
    ("Ramesh Kumar DOB: 31/02/1998", ["31/02/1998"]),
    ("Ramesh Kumar DOB: 21/02/1998", []),
    ("Name: Asha Date: 31/02/2020", ["31/02/2020"]),
    ("Name: Asha PIN: 5600", ["5600"]),
    ("Date of hearing was moved again", []),
    ("Address: B-12/4 MG Road", []),
])
def test_values_are_checked_wherever_their_label_is(line, wrong):
    assert _flagged(line) == wrong


@pytest.mark.parametrize("token", ["B-12", "S-14/2", "I/201"])
def test_house_numbers_are_not_misread_digits(token):
    assert not rules.rule_flag(token)
    assert rules.rule_flag("O1/02/1998")


@pytest.mark.parametrize("token, wrong", [
    ("certficate.", True), ("(submited", True), ("submitted,", False), ("Smt.", False),
    ("GOVT.", False), ("Centre,", False), ("organisation", False), ("Panchayat", False), ("...", False),
])
def test_punctuation_does_not_hide_a_misspelling(token, wrong):
    assert nlp_check.nlp_flag(token) is wrong


def test_most_common_spelling_comes_first():
    assert nlp_check.spelling_candidates("teh")[0] == "the"
    assert nlp_check.spelling_candidates("adress")[0] == "address"


@pytest.mark.parametrize("token, expected", [
    ("Certficate,", "Certificate,"), ("(submited", "(submitted"), ("CERTFICATE", "CERTIFICATE"),
])
def test_suggestions_keep_capitals_and_punctuation(token, expected):
    assert correction.suggest_corrections([token], 0, contextual_candidates=[])[0] == expected


@pytest.mark.parametrize("read, meant", [
    ("ದಿನಾ೦ಕ:", "ದಿನಾಂಕ:"), ("ಇ೦ಜಿನಿಯರ್", "ಇಂಜಿನಿಯರ್"),
    ("స౦ఖ్య", "సంఖ్య"),
    ("೨೦೨೪", "೨೦೨೪"), ("೦೪", "೦೪"), ("ವಾರ್ಡ್೧೦", "ವಾರ್ಡ್೧೦"), ("ಸ೦೧", "ಸ೦೧"), ("2020", "2020"),
])
def test_zero_inside_a_word_becomes_the_sign_it_looks_like(read, meant):
    assert ocr_service.fix_zero_signs(read) == meant


def test_word_cut_off_the_context_gets_no_score():
    import torch

    columns, present = ml_context._mask_positions(torch.tensor([[1, 9, 2], [1, 2, 3]]), 9)
    assert columns[0] == 1
    assert present == [True, False]


def test_models_are_not_mixed_up_between_documents(monkeypatch):
    def loader(kind):
        return types.SimpleNamespace(
            from_pretrained=lambda name: types.SimpleNamespace(name=name, eval=lambda: None)
        )

    monkeypatch.setattr(ml_context, "_models", {})
    monkeypatch.setattr(ml_context, "AutoTokenizer", loader("tokenizer"))
    monkeypatch.setattr(ml_context, "AutoModelForMaskedLM", loader("model"))
    mixed = []

    def use(language):
        for _ in range(200):
            tokenizer, model = ml_context._get_model([language])
            if tokenizer.name != model.name or ("muril" in model.name) != (language == "kan"):
                mixed.append(language)

    threads = [threading.Thread(target=use, args=(code,)) for code in ("eng", "kan") * 3]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert not mixed
    assert len(ml_context._models) == 2


@pytest.mark.parametrize("name, value, message", [
    ("secret_key", "replace-with-a-long-random-string", "SECRET_KEY"),
    ("secret_key", "", "SECRET_KEY"),
    ("encryption_key", "replace-with-a-generated-fernet-key", "ENCRYPTION_KEY"),
])
def test_server_refuses_to_start_with_example_settings(monkeypatch, name, value, message):
    monkeypatch.setattr(security, "_fernet", None)
    monkeypatch.setattr(security.settings, name, value)
    with pytest.raises(RuntimeError, match=message):
        security.check_settings()
