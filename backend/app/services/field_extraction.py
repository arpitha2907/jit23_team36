"""Groups OCR'd words into lines and matches known government-document
field labels (Name, Date of Birth, ID Number, ...) against each line, so
downstream code can tell a label ("Date of Birth") apart from its value
("15/08/1998") instead of treating every word as an anonymous token.

Detection is layout + fuzzy-match based, using data Tesseract already
provides (block_num/par_num/line_num group words into lines) plus a
configurable list of common field labels found on government ID documents.
"""
import difflib
import re
from typing import List, Optional, Tuple

from app.services.render_preview import text_width

# Default set of field labels commonly found on government ID documents.
# Extend/override this list per document type as needed.
KNOWN_LABELS = [
    "Name",
    "Full Name",
    "Given Name",
    "Surname",
    "Date of Birth",
    "DOB",
    "Gender",
    "Nationality",
    "Address",
    "ID Number",
    "Aadhaar Number",
    "Aadhaar No",
    "PAN",
    "PAN Number",
    "PAN No",
    "Permanent Account Number",
    "Passport Number",
    "Passport No",
    "PIN Code",
    "Sex",
    "Issuing Authority",
    "Place of Birth",
    "Date of Issue",
    "Date of Expiry",
    "Valid Until",
    "Valid From",
    "Father's Name",
    "Mother's Name",
    "Husband's Name",
]

# Too short and common to recognize without a colon ("Date of hearing ...").
_COLON_ONLY_LABELS = ["Date", "PIN", "Postal Code"]
# Worth finding even behind other words ("Ramesh Kumar DOB: 31/02/1998"),
# because the value has a format to check.
_FORMAT_LABELS = [
    "Date of Birth", "DOB", "Date of Issue", "Date of Expiry", "Aadhaar Number",
    "Aadhaar No", "PAN", "PAN Number", "PAN No", "Permanent Account Number",
    "Passport Number", "Passport No", "PIN Code",
]

# High enough that prose doesn't become a label ("General" ~ "Gender" is 0.77).
_MATCH_THRESHOLD = 0.8
# Labels shorter than this must match exactly ("Plan" ~ "PAN" is 0.86).
_MIN_FUZZY_LABEL_LENGTH = 5
_MAX_LABEL_TOKENS = 4
# More words than this before a colon is a sentence, not a field label.
_MAX_COLON_LABEL_TOKENS = 6

# "DOB:15/08/1998" or ":15/08/1998" read as a single OCR word. The prefix has
# no digits, so times stay whole, and "://" is left alone.
_GLUED_LABEL = re.compile(r"([^\d:]*:)([^/\s].*)")


def split_glued_labels(words: List[dict]) -> List[dict]:
    """Splits "label:value" words in two, so the value gets checked instead
    of being swallowed by its label. The box is shared by printed width."""
    result = []
    for w in words:
        match = _GLUED_LABEL.fullmatch(w["text"])
        if not match:
            result.append(w)
            continue
        label, value = match.groups()
        share = text_width(label) / max(text_width(label) + text_width(value), 1)
        label_width = round((w.get("width") or 0) * share)
        result.append({**w, "text": label, "width": label_width})
        result.append(
            {
                **w,
                "text": value,
                "left": (w.get("left") or 0) + label_width,
                "width": (w.get("width") or 0) - label_width,
            }
        )
    return result


def group_lines(words: List[dict]) -> List[List[int]]:
    """Groups word indices by (block_num, par_num, line_num), preserving
    Tesseract's original reading order within and across lines."""
    lines: List[List[int]] = []
    current_key = None
    current_group: List[int] = []
    for idx, w in enumerate(words):
        key = (w.get("block_num"), w.get("par_num"), w.get("line_num"))
        if key != current_key and current_group:
            lines.append(current_group)
            current_group = []
        current_key = key
        current_group.append(idx)
    if current_group:
        lines.append(current_group)
    return lines


def line_numbers(words: List[dict]) -> List[int]:
    """The 0-based text line each word sits on."""
    numbers = [0] * len(words)
    for number, line in enumerate(group_lines(words)):
        for idx in line:
            numbers[idx] = number
    return numbers


def _similarity(text: str, label: str) -> float:
    if len(label) < _MIN_FUZZY_LABEL_LENGTH:
        return float(text.lower() == label.lower())
    return difflib.SequenceMatcher(None, text.lower(), label.lower()).ratio()


def _ending_label(texts: List[str], known_labels: List[str]) -> Optional[Tuple[int, str]]:
    """(number of words, label) of the known label these words end with."""
    best = None
    for length in range(1, min(_MAX_LABEL_TOKENS + 1, len(texts)) + 1):
        text = " ".join(texts[-length:]).strip(" :")
        for known in known_labels:
            ratio = _similarity(text, known)
            if ratio >= _MATCH_THRESHOLD and (best is None or ratio > best[0]):
                best = (ratio, length, known)
    return best and best[1:]


def _find_colon_labels(
    line_indices: List[int], words: List[dict]
) -> List[Tuple[int, int, str]]:
    """(start, end, label) positions of every "Label:" on the line. The first
    may be any short phrase, unless it ends with a label whose value has a fixed
    format; later ones must be known labels, so that a line
    such as "DOB: 15/08/1998 Gender: Male" yields two separate fields."""
    labels: List[Tuple[int, int, str]] = []
    for pos, idx in enumerate(line_indices):
        if not words[idx]["text"].endswith(":"):
            continue
        end = pos + 1
        previous_end = labels[-1][1] if labels else 0
        texts = [words[i]["text"] for i in line_indices[previous_end:end]]
        if not labels:
            found = _ending_label(texts, _FORMAT_LABELS)
            if found and found[0] < len(texts):
                labels.append((end - found[0], end, found[1]))
                continue
            # A date or number before the label is another field's value.
            start = max(
                (n for n, t in enumerate(texts, 1) if sum(map(str.isdigit, t)) >= 4), default=0
            )
            start = start if start < len(texts) else 0
            text = " ".join(texts[start:]).strip(" :")
            if text and len(texts) - start <= _MAX_COLON_LABEL_TOKENS:
                labels.append((start, end, text))
            continue
        found = _ending_label(texts, KNOWN_LABELS + _COLON_ONLY_LABELS)
        if found:
            labels.append((end - found[0], end, found[1]))
    return labels


def _best_label_match(
    line_indices: List[int], words: List[dict]
) -> Optional[Tuple[int, str]]:
    """Tries progressively longer token prefixes of the line against
    KNOWN_LABELS and returns (tokens_in_label, matched_label) for whichever
    prefix length scores the *highest similarity ratio* overall -- not
    simply the longest prefix that clears the threshold. Without this, a
    label like "ID Number" followed by digits (no colon) would keep
    matching as the prefix grows ("ID Number 4512...") since a few
    unrelated trailing tokens don't necessarily drop the ratio below
    cutoff; picking the best-scoring length instead avoids swallowing
    value tokens into the label.
    """
    best_ratio = 0.0
    best = None
    max_len = min(_MAX_LABEL_TOKENS, len(line_indices))
    for length in range(1, max_len + 1):
        prefix_text = " ".join(
            words[i]["text"].strip(":") for i in line_indices[:length]
        ).strip()
        if not prefix_text:
            continue
        for label in KNOWN_LABELS:
            ratio = _similarity(prefix_text, label)
            if ratio > best_ratio:
                best_ratio = ratio
                best = (length, label)
    if best_ratio >= _MATCH_THRESHOLD:
        return best
    return None


def annotate_field_labels(words: List[dict]) -> List[dict]:
    """Returns a new list (same order/length as `words`) where each word
    dict has two extra keys:
      - is_label_token: True if this word is part of a detected field label
      - field_label: the matched label string if this word is that
        field's *value*, else None
    The last word of each label also gets label_text, the matched label, so
    that a label with nothing after it can still be found.

    Words on lines where no label could be confidently identified are left
    untouched (is_label_token=False, field_label=None) -- they're simply
    not part of any recognized label:value pair.
    """
    annotated = [dict(w) for w in words]
    for w in annotated:
        w["is_label_token"] = False
        w["field_label"] = None

    for line_indices in group_lines(words):
        labels = _find_colon_labels(line_indices, words)
        if not labels:
            match = _best_label_match(line_indices, words)
            if not match:
                continue
            labels = [(0, match[0], match[1])]

        for number, (start, end, label_text) in enumerate(labels):
            is_last = number + 1 == len(labels)
            value_end = len(line_indices) if is_last else labels[number + 1][0]
            for idx in line_indices[start:end]:
                annotated[idx]["is_label_token"] = True
            annotated[line_indices[end - 1]]["label_text"] = label_text
            for idx in line_indices[end:value_end]:
                annotated[idx]["field_label"] = label_text

    return annotated
