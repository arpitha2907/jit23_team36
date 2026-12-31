"""Error correction: merges deterministic digit/letter-confusable fixes,
dictionary spelling candidates, and context-ranked language-model
predictions into one suggestion list. Always returned as suggestions for
human approval -- never auto-applied -- per the project plan's caution
against silently "fixing" government records.
"""
from app.services import ml_context, nlp_check, rules


def _looks_numeric_field(token: str) -> bool:
    """True if this token is (or should be) a pure-digit field -- an ID
    number, date, or code. For these, a generic word-level language model
    has no real signal (it will happily suggest English words for a masked
    digit string); the deterministic confusable-character fix in rules.py
    is far more reliable."""
    return rules.rule_flag(token)


def _clean_contextual_candidates(candidates: list) -> list:
    """BERT's wordpiece vocabulary includes subword continuations (e.g.
    '##ing') and punctuation, which are meaningless as standalone
    suggestions -- filter those out."""
    cleaned = []
    for c in candidates:
        if not c or c.startswith("##"):
            continue
        if not any(ch.isalnum() for ch in c):
            continue
        cleaned.append(c)
    return cleaned


def _styled_like(token: str, candidate: str) -> str:
    """The dictionary and BERT answer in lowercase without punctuation, so
    "Certficate," -> "certificate" would lose the capital and the comma."""
    before, word, after = nlp_check.split_punctuation(token)
    if len(word) > 1 and word.isupper():
        candidate = candidate.upper()
    elif word[:1].isupper():
        candidate = candidate[:1].upper() + candidate[1:]
    return before + candidate + after


def suggest_corrections(
    sentence_tokens: list,
    index: int,
    k: int = 5,
    contextual_candidates: list | None = None,
    language_codes=None,
    llm_candidates: list | None = None,
) -> list:
    token = sentence_tokens[index]

    # Numeric/ID-style fields: undo classic OCR digit/letter confusions
    # deterministically instead of asking a word-level language model,
    # which isn't the right tool for arbitrary ID/date numbers.
    if _looks_numeric_field(token):
        normalized = rules.normalize_confusables(token)
        return [normalized] if normalized != token else []

    # GPT saw the whole line and found nothing to fix (a correct name, or
    # scanner noise): the dictionary/BERT candidates for such tokens are
    # noise themselves ("Ramesh" -> "rates, frames"), so don't show them.
    # The reviewer can still type a value. None = GPT wasn't consulted.
    if llm_candidates is not None and not llm_candidates:
        return []

    spell_candidates = nlp_check.spelling_candidates(
        token,
        k=k,
        languages=language_codes,
    )

    if contextual_candidates is None:
        contextual_candidates = []
        try:
            raw = ml_context.top_k_predictions(
                sentence_tokens,
                index,
                k=k,
                language_codes=language_codes,
            )
            contextual_candidates = _clean_contextual_candidates(raw)
        except Exception:
            # ML layer is best-effort; detection still works from rules+NLP if
            # the model isn't available (e.g. no internet to download weights).
            pass
    else:
        contextual_candidates = _clean_contextual_candidates(contextual_candidates)

    ranked = []
    seen = set()
    # Dictionary candidates first: they're constrained to real words close
    # in edit distance to the OCR'd token, which is more reliable than a
    # general-purpose masked LM that isn't fine-tuned for OCR correction and
    # can suggest fluent-sounding but unrelated words (see project_plan.md's
    # note on "No Free Lunches" -- generic LLM correction can hallucinate).
    # Contextual candidates are kept as secondary options.
    # Optional GPT candidates (llm_correction.py) go first: they see the whole
    # line and are told to leave valid words alone, so they are the most
    # targeted -- and the reviewer still approves every suggestion.
    local_candidates = [
        _styled_like(token, c) for c in spell_candidates + contextual_candidates
    ]
    for candidate in (llm_candidates or []) + local_candidates:
        key = candidate.lower()
        if not candidate or key == token.lower() or key in seen:
            continue
        seen.add(key)
        ranked.append(candidate)

    return ranked[:k]
