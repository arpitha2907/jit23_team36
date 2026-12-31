"""Orchestrates the full per-document OCR pipeline:

preprocess -> OCR -> field extraction -> rules/NLP/ML detection
-> fusion -> correction suggestions.
"""
import logging

from app.services import (
    correction,
    document_context,
    field_extraction,
    fusion,
    languages,
    llm_correction,
    ml_context,
    nlp_check,
    ocr_service,
    preprocessing,
)

logger = logging.getLogger(__name__)

# A crop with fewer clearly read words than this is checked against the whole photo.
_MIN_CLEAR_WORDS = 10
_CLEAR_CONFIDENCE = 60


def join_lines(tokens: list[str], lines: list[int | None]) -> str:
    """Document text with the scan's line breaks."""
    text = ""
    for i, token in enumerate(tokens):
        if i:
            text += " " if lines[i] == lines[i - 1] else "\n"
        text += token
    return text


def _clear_words(words: list[dict]) -> int:
    return sum(
        w["conf"] >= _CLEAR_CONFIDENCE and sum(c.isalnum() for c in w["text"]) >= 2 for w in words
    )


def _read_page(image_path: str, language_codes: list[str]) -> tuple[preprocessing.Page, list[dict]]:
    """Clean up and OCR the photo. If the crop holds hardly any words it was
    probably not the document, so the whole photo is read too and the better
    result kept."""
    page = preprocessing.preprocess_image(image_path)
    words = ocr_service.run_ocr(page.image, languages=language_codes)["words"]
    if page.cropped and _clear_words(words) < _MIN_CLEAR_WORDS:
        whole = preprocessing.preprocess_image(image_path, crop=False)
        whole_words = ocr_service.run_ocr(whole.image, languages=language_codes)["words"]
        if _clear_words(whole_words) > _clear_words(words):
            return whole, whole_words
    return page, words


def process_document(
    image_path: str,
    doc_type: str = "generic",
    ocr_languages: str | list[str] | None = None,
) -> dict:
    normalized_languages = languages.normalize_language_codes(ocr_languages)
    page, ocr_words = _read_page(image_path, normalized_languages)
    image_height, image_width = page.image.shape[:2]

    words = field_extraction.annotate_field_labels(
        field_extraction.split_glued_labels(ocr_words)
    )
    normalized_doc_type = document_context.normalize_document_type(doc_type)
    words = document_context.attach_values_below(words, normalized_doc_type)
    tokens = [w["text"] for w in words]
    lines = field_extraction.line_numbers(words)

    # Structured fields get deterministic validators.  Only values where
    # language context is meaningful are sent through the expensive model.
    rule_flags, rule_suggestions = document_context.check_structured_values(
        words, normalized_doc_type
    )
    nlp_flags = [
        document_context.should_run_dictionary_check(w, normalized_doc_type)
        and nlp_check.nlp_flag(w["text"], languages=normalized_languages)
        for w in words
    ]
    context_indices = [
        i
        for i, w in enumerate(words)
        if document_context.should_run_context_model(w, normalized_doc_type)
    ]

    # ML is best-effort: without model weights the rules and dictionary
    # layers still work, but say so in the log rather than hiding it.
    surprisal = {}
    if context_indices:
        try:
            surprisal = dict(
                zip(
                    context_indices,
                    ml_context.batch_token_surprisal(
                        tokens,
                        _indices=context_indices,
                        language_codes=normalized_languages,
                    ),
                )
            )
        except Exception:
            logger.warning("Context model unavailable; scoring without it", exc_info=True)

    scores = [
        fusion.fused_error_score(
            w["conf"], rule_flags[i], nlp_flags[i], surprisal.get(i, 0.0)
        )
        for i, w in enumerate(words)
    ]

    # Collect all contextual suggestions in batches, one model pass per batch
    # rather than one per flagged token.
    suggestion_indices = [i for i in context_indices if scores[i] >= fusion.REVIEW_THRESHOLD]
    contextual_candidates = {}
    if suggestion_indices:
        try:
            contextual_candidates = ml_context.batch_top_k_predictions(
                tokens,
                suggestion_indices,
                language_codes=normalized_languages,
            )
        except Exception:
            logger.warning("Context suggestions unavailable", exc_info=True)

    # Optional, off by default: one batched GPT call for the same flagged
    # free-text tokens.  Returns {} when disabled or on any failure.
    llm_candidates = llm_correction.suggest_batch(
        words,
        suggestion_indices,
        doc_type=normalized_doc_type,
        language_codes=normalized_languages,
    )

    def suggestions_for(i: int) -> list[str]:
        if scores[i] < fusion.REVIEW_THRESHOLD or words[i]["is_label_token"]:
            return []
        if i in rule_suggestions:
            return rule_suggestions[i]
        kind = document_context.field_kind(words[i]["field_label"], normalized_doc_type)
        if kind in document_context.STRUCTURED_KINDS:
            return []
        if kind == "name" and not rule_flags[i]:
            # Dictionary and BERT guesses for a personal name are just other
            # words; only GPT (if enabled) has anything useful to offer.
            return llm_candidates.get(i) or []
        return correction.suggest_corrections(
            tokens,
            i,
            # The batch call above already made the best-effort ML attempt.
            # An empty list stops correction retrying one call per token.
            contextual_candidates=contextual_candidates.get(i, []),
            language_codes=normalized_languages,
            llm_candidates=llm_candidates.get(i),
        )

    fields = [
        {
            "token": w["text"],
            "index": i,
            "line_index": lines[i],
            "ocr_confidence": w["conf"],
            "rule_flag": rule_flags[i],
            "nlp_flag": nlp_flags[i],
            "ml_surprisal": surprisal.get(i, 0.0),
            "fused_error_score": scores[i],
            "suggestions": suggestions_for(i),
            "left": w["left"],
            "top": w["top"],
            "width": w["width"],
            "height": w["height"],
            "field_label": w["field_label"],
            "is_label_token": w["is_label_token"],
        }
        for i, w in enumerate(words)
    ]

    return {
        "raw_text": join_lines(tokens, lines),
        "doc_type": normalized_doc_type,
        "ocr_languages": "+".join(normalized_languages),
        "fields": fields,
        "image_width": image_width,
        "image_height": image_height,
        "page_matrix": page.matrix,
        "cropped": page.cropped,
    }
