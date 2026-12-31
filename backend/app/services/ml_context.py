"""Contextual ML error detection: a BERT masked-language-model scores how
surprising each OCR token is given its surrounding sentence, and offers
context-ranked replacement candidates.

Token positions are whitespace-split OCR words, not BERT wordpieces. Each
call masks exactly the target word (`is_split_into_words=True` collapses
it to a single [MASK] regardless of how many wordpieces it would normally
split into) and reads the model's prediction at that position.

Model weights are loaded lazily, once per process and model. English documents use the configured BERT model; Indic and mixed
documents use the configured Indic model. The first document for a model can
download weights, which is why the frontend polls generously on a first run.
"""
import threading
from typing import List, Optional

import torch
from transformers import AutoModelForMaskedLM, AutoTokenizer

from app.core.config import settings

DEFAULT_BATCH_SIZE = 8
CONTEXT_WINDOW = 64  # words kept each side of the masked token
MAX_SEQ_LEN = 512

_models: dict = {}
_load_lock = threading.Lock()


def _get_model(language_codes=None):
    model_name = settings.model_name_for_languages(language_codes)
    # Documents are processed side by side, so one in English and one in
    # Kannada must never end up with each other's tokenizer or model.
    with _load_lock:
        if model_name not in _models:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForMaskedLM.from_pretrained(model_name)
            model.eval()
            _models[model_name] = (tokenizer, model)
        return _models[model_name]


def _window(tokens: List[str], index: int):
    """Slices a fixed-size context window around `index` so sequence
    length -- and therefore cost per position -- doesn't scale with
    document length. Returns (windowed_tokens, local_index)."""
    start = max(index - CONTEXT_WINDOW, 0)
    end = min(index + CONTEXT_WINDOW + 1, len(tokens))
    return tokens[start:end], index - start


def _masked_encoding(tokenizer, word_lists: List[List[str]]):
    return tokenizer(
        word_lists,
        is_split_into_words=True,
        truncation=True,
        max_length=MAX_SEQ_LEN,
        padding=True,
        return_tensors="pt",
    )


def _mask_positions(
    input_ids: torch.Tensor, mask_token_id: int
) -> tuple[torch.Tensor, list[bool]]:
    """Column index of the [MASK] token in each row, and whether the row has
    one: long words before it can push it past MAX_SEQ_LEN."""
    is_mask = input_ids == mask_token_id
    return is_mask.float().argmax(dim=1), is_mask.any(dim=1).tolist()


def _mask_logits(model, encoding, mask_cols: torch.Tensor) -> torch.Tensor:
    """Vocabulary scores at each row's [MASK] only: (batch, vocab).

    Scoring every position of a batch takes several GB with the Indic model's
    197,000-entry vocabulary, enough to get the server killed on a full page.
    """
    rows = torch.arange(len(mask_cols))
    with torch.no_grad():
        head = getattr(model, "cls", None)  # BERT's vocabulary layer
        if head is None:
            return model(**encoding).logits[rows, mask_cols]
        hidden = model.base_model(**encoding).last_hidden_state
        return head(hidden[rows, mask_cols])


def token_surprisal(tokens: List[str], index: int, language_codes=None) -> float:
    """-log P(original token | context), via one masked BERT forward pass.
    Returns 0.0 for an empty token list or an out-of-range index, rather
    than raising -- callers treat this as "no ML signal available"."""
    if not tokens or index < 0 or index >= len(tokens):
        return 0.0
    try:
        results = batch_token_surprisal(
            tokens,
            batch_size=1,
            _indices=[index],
            language_codes=language_codes,
        )
        return results[0]
    except Exception:
        return 0.0


def batch_token_surprisal(
    tokens: List[str],
    batch_size: int = DEFAULT_BATCH_SIZE,
    _indices: Optional[List[int]] = None,
    language_codes=None,
) -> List[float]:
    """Surprisal for every token in `tokens`, batching multiple masked
    variants into as few forward passes as possible -- `ceil(n/batch_size)`
    calls total, not one sequential call per token."""
    if batch_size <= 0:
        raise ValueError("batch_size must be a positive integer")
    if not tokens:
        return []

    indices = _indices if _indices is not None else list(range(len(tokens)))
    tokenizer, model = _get_model(language_codes)
    mask_id = tokenizer.mask_token_id

    surprisals = [0.0] * len(indices)
    for chunk_start in range(0, len(indices), batch_size):
        chunk = indices[chunk_start : chunk_start + batch_size]
        windows = []
        target_ids = []
        for idx in chunk:
            windowed, local_idx = _window(tokens, idx)
            masked_words = list(windowed)
            original_word = masked_words[local_idx]
            masked_words[local_idx] = tokenizer.mask_token
            windows.append(masked_words)
            ids = tokenizer.encode(original_word, add_special_tokens=False)
            target_ids.append(ids[0] if ids else tokenizer.unk_token_id)

        encoding = _masked_encoding(tokenizer, windows)
        mask_cols, has_mask = _mask_positions(encoding["input_ids"], mask_id)
        log_probs = torch.log_softmax(_mask_logits(model, encoding, mask_cols), dim=-1)
        for row, target_id in enumerate(target_ids):
            if not has_mask[row]:
                continue  # no signal, rather than the score of another position
            # Floor avoids -inf surprisal on a near-zero predicted probability.
            log_p = max(log_probs[row, target_id].item(), -30.0)
            surprisals[chunk_start + row] = -log_p

    return surprisals


def top_k_predictions(tokens: List[str], index: int, k: int = 5, language_codes=None) -> List[str]:
    """Top-k predicted tokens (raw BERT vocabulary strings, including
    wordpiece continuations -- callers filter those) for the masked
    position at `index`."""
    if not tokens or index < 0 or index >= len(tokens):
        return []

    return batch_top_k_predictions(
        tokens,
        [index],
        k=k,
        language_codes=language_codes,
    )[index]


def batch_top_k_predictions(
    tokens: List[str],
    indices: List[int],
    k: int = 5,
    language_codes=None,
) -> dict[int, List[str]]:
    """Return contextual candidates for several tokens in batched passes.

    Correction suggestions used to invoke one transformer forward pass per
    flagged token.  Keeping the same masked-LM behavior but batching those
    requests makes the expensive correction stage scale with batches rather
    than with the number of flagged fields.
    """
    if not tokens or not indices:
        return {}
    tokenizer, model = _get_model(language_codes)
    predictions: dict[int, List[str]] = {}

    for chunk_start in range(0, len(indices), DEFAULT_BATCH_SIZE):
        chunk = indices[chunk_start : chunk_start + DEFAULT_BATCH_SIZE]
        windows = []
        for idx in chunk:
            if idx < 0 or idx >= len(tokens):
                continue
            windowed, local_idx = _window(tokens, idx)
            masked_words = list(windowed)
            masked_words[local_idx] = tokenizer.mask_token
            windows.append((idx, masked_words))

        if not windows:
            continue
        encoding = _masked_encoding(tokenizer, [words for _, words in windows])
        mask_cols, has_mask = _mask_positions(encoding["input_ids"], tokenizer.mask_token_id)
        logits = _mask_logits(model, encoding, mask_cols)
        for row, (idx, _) in enumerate(windows):
            if not has_mask[row]:
                continue
            probs = torch.softmax(logits[row], dim=-1)
            top_ids = torch.topk(probs, k).indices.tolist()
            predictions[idx] = tokenizer.convert_ids_to_tokens(top_ids)
    return predictions
