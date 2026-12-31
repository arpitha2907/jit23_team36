"""Document-type and field-aware context for government-document OCR.

The language model is useful for ordinary language, but it is not the right
validator for an Aadhaar number, a date, or a PAN.  This module supplies the
missing document context: it maps OCR values to the field they came from and
validates the *whole* field value, because Tesseract splits values such as
"2345 6789 0124" or "15 Aug 1998" into several words.
"""

from __future__ import annotations

import difflib
import re
from calendar import monthrange
from datetime import date

from app.services import rules
from app.services.field_extraction import group_lines

KNOWN_DOCUMENT_TYPES = {"generic", "aadhaar", "pan", "passport", "marksheet"}

_FIELD_ALIASES = {
    "date": "date",
    "dob": "date",
    "d.o.b": "date",
    "date of birth": "date",
    "birth date": "date",
    "date of issue": "date",
    "issue date": "date",
    "date of expiry": "date",
    "expiry date": "date",
    "valid until": "date",
    "valid from": "date",
    "aadhaar": "aadhaar",
    "aadhaar no": "aadhaar",
    "aadhaar number": "aadhaar",
    "pan": "pan",
    "pan no": "pan",
    "pan number": "pan",
    "permanent account number": "pan",
    "passport no": "passport",
    "passport number": "passport",
    "pin": "pincode",
    "pin code": "pincode",
    "pincode": "pincode",
    "postal code": "pincode",
    "gender": "gender",
    "sex": "gender",
    "name": "name",
    "full name": "name",
    "given name": "name",
    "given names": "name",
    "surname": "name",
    "father's name": "name",
    "mother's name": "name",
    "husband's name": "name",
    "address": "address",
}
_BIRTH_LABELS = {"dob", "d.o.b", "date of birth", "birth date"}

# Kinds with a fixed format: validated by rule, never by a language model.
STRUCTURED_KINDS = frozenset({"date", "aadhaar", "pan", "pincode", "passport", "gender"})

# OCR also misreads labels ("Aadhaar Nurnber"), so near matches count. Short
# labels must match exactly: "plan" is one letter away from "pan".
_LABEL_SIMILARITY = 0.85
_MIN_FUZZY_LABEL_LENGTH = 6

_GENDER_VALUES = {"male", "female", "other", "transgender", "m", "f", "o", "t"}
_MONTHS = {
    name: number
    for number, names in enumerate(
        (
            ("jan", "january"), ("feb", "february"), ("mar", "march"),
            ("apr", "april"), ("may",), ("jun", "june"), ("jul", "july"),
            ("aug", "august"), ("sep", "sept", "september"),
            ("oct", "october"), ("nov", "november"), ("dec", "december"),
        ),
        start=1,
    )
    for name in names
}
_DAY_FIRST = re.compile(
    r"(\d{1,2})(?:st|nd|rd|th)?[\s/.,-]+(\d{1,2}|[a-z]+)[\s/.,-]+(\d{4}|\d{2})"
)
_MONTH_FIRST = re.compile(r"([a-z]+)[\s.]+(\d{1,2})(?:st|nd|rd|th)?[\s,]+(\d{4})")
_YEAR_FIRST = re.compile(r"(\d{4})[/.-](\d{1,2})[/.-](\d{1,2})")

# How many OCR words one value of each kind may be split into.
_MAX_VALUE_WORDS = {
    "date": 3, "aadhaar": 3, "pan": 3, "passport": 2, "pincode": 2, "gender": 1,
}
_DIGIT_GROUP = re.compile(r"[\dOolI|SB]{4}")
_PAN_SHAPED = re.compile(r"(?=(?:.*\d){2})(?=(?:.*[A-Z]){2})[A-Z0-9]{10}")

# Cards often print a value under its label, so these kinds are also looked for
# on the next lines. The number is how many letters and digits a value has.
_VALUE_LENGTH = {"date": 8, "aadhaar": 12, "pan": 10, "passport": 8, "pincode": 6}
_LINES_BELOW = 2
# What a misread value still looks like, so that it is checked and flagged.
_D = r"[\dOolI|SB]"
_BROKEN_VALUE = {
    "date": re.compile(rf"{_D}{{1,2}}[/.-]{_D}{{1,2}}[/.-]{_D}{{2,4}}"),
    "aadhaar": re.compile(rf"{_D}{{4}} ?{_D}{{4}} ?{_D}{{4}}"),
    "pan": _PAN_SHAPED,
    "passport": re.compile(r"(?=(?:.*\d){5})[A-Z0-9]{8}"),
    "pincode": re.compile(rf"(?=(?:.*\d){{4}}){_D}{{6}}"),
}


def normalize_document_type(doc_type: str | None) -> str:
    value = (doc_type or "generic").strip().lower()
    return value if value in KNOWN_DOCUMENT_TYPES else "generic"


def _normalize_label(field_label: str | None) -> str:
    # Dropping non-Latin text lets a bilingual "जन्म तिथि / DOB" match "dob".
    text = re.sub(r"[^a-z0-9'. ]+", " ", (field_label or "").lower().replace("’", "'"))
    return " ".join(text.split()).strip(" .")


def field_kind(field_label: str | None, doc_type: str | None = None) -> str | None:
    """Return the semantic kind of a field value, if it is known."""
    label = _normalize_label(field_label)
    if not label:
        return None
    # Generic labels become document-specific only when the user selected a
    # document type; this avoids treating every "ID Number" as Aadhaar.
    if label in {"id number", "id no", "identity number"}:
        kind = normalize_document_type(doc_type)
        return kind if kind in {"aadhaar", "pan", "passport"} else None
    if label in _FIELD_ALIASES:
        return _FIELD_ALIASES[label]
    if len(label) >= _MIN_FUZZY_LABEL_LENGTH:
        match = difflib.get_close_matches(label, _FIELD_ALIASES, n=1, cutoff=_LABEL_SIMILARITY)
        if match:
            return _FIELD_ALIASES[match[0]]
    return None


def _valid_date(value: str, must_be_past: bool = False) -> bool:
    text = value.strip(" .,;:|").lower()
    if match := _YEAR_FIRST.fullmatch(text):
        year, month, day = match.groups()
    elif match := _MONTH_FIRST.fullmatch(text):
        month, day, year = match.groups()
    elif match := _DAY_FIRST.fullmatch(text):
        day, month, year = match.groups()
    else:
        return False
    month_number = int(month) if month.isdigit() else _MONTHS.get(month, 0)
    # "00" is a leap year, so a two-digit 29/02 is judged on its real year.
    year_number = int(year) + (2000 if len(year) == 2 else 0)
    if not (1800 <= year_number <= 2200 and 1 <= month_number <= 12):
        return False
    if not 1 <= int(day) <= monthrange(year_number, month_number)[1]:
        return False
    if must_be_past and len(year) == 4:
        return date(year_number, month_number, int(day)) <= date.today()
    return True


def _valid_value(kind: str, value: str, field_label: str | None = None) -> bool:
    compact = re.sub(r"[\s-]", "", value).strip(".,;:|")
    if kind == "date":
        return _valid_date(value, _normalize_label(field_label) in _BIRTH_LABELS)
    if kind == "aadhaar":
        return rules.valid_aadhaar(compact)
    if kind == "gender":
        return compact.lower() in _GENDER_VALUES
    return rules.matches_field(compact.upper(), kind)


def _invalid_positions(kind: str, tokens: list[str], label: str | None) -> list[int]:
    """Positions in one field's words that need a human look."""
    used: set[int] = set()
    for size in range(min(_MAX_VALUE_WORDS[kind], len(tokens)), 0, -1):
        for start in range(len(tokens) - size + 1):
            window = range(start, start + size)
            if used.isdisjoint(window) and _valid_value(
                kind, " ".join(tokens[start : start + size]), label
            ):
                used.update(window)
    rest = [i for i in range(len(tokens)) if i not in used]
    if used:
        # The value itself is fine; other words on the line are only suspect
        # if they look like a second, broken value.
        return [
            i
            for i in rest
            if rules.rule_flag(tokens[i])
            or (kind == "date" and sum(c.isdigit() for c in tokens[i]) >= 4)
        ]
    suspects = [i for i in rest if any(c.isdigit() for c in tokens[i])] or [
        i for i in rest if any(c.isalnum() for c in tokens[i])
    ]
    if kind == "aadhaar" and len(tokens) == 3:
        # Point at the misread group; if all three are well formed, the
        # checksum failed and any of them may be wrong.
        malformed = [i for i in range(3) if not re.fullmatch(r"\d{4}", tokens[i])]
        return malformed or suspects
    return suspects


def _suggest(kind: str, token: str) -> list[str]:
    """Deterministic look-alike fix for one flagged structured word."""
    if kind in {"pan", "passport"}:
        fixed = rules.fix_by_position(token.upper(), kind)
    elif kind == "gender" or not rules.is_digit_lookalike(token):
        return []
    else:
        fixed = rules.normalize_confusables(token)
    return [fixed] if fixed and fixed != token else []


def _value_groups(words: list[dict], doc_type: str):
    """Yield (kind, label, word indices) for every structured value."""
    for line in group_lines(words):
        runs: list[tuple[str | None, list[int]]] = []
        for i in line:
            if words[i].get("is_label_token"):
                runs.append((None, []))
                continue
            label = words[i].get("field_label")
            if not runs or runs[-1][0] != label:
                runs.append((label, []))
            runs[-1][1].append(i)
        for label, indices in runs:
            kind = field_kind(label, doc_type)
            if kind in STRUCTURED_KINDS and indices:
                yield kind, label, indices
            elif label is None and indices:
                yield from _unlabelled_ids(words, indices, doc_type)


def _unlabelled_ids(words: list[dict], indices: list[int], doc_type: str):
    """Real Aadhaar and PAN cards print the number without a label, so when
    the user told us the document type, look for the number by shape."""
    if doc_type == "pan":
        for i in indices:
            if _PAN_SHAPED.fullmatch(words[i]["text"]):
                yield "pan", None, [i]
    elif doc_type == "aadhaar":
        run: list[int] = []
        for i in [*indices, None]:
            text = words[i]["text"] if i is not None else ""
            if _DIGIT_GROUP.fullmatch(text) and any(c.isdigit() for c in text):
                run.append(i)
                continue
            if len(run) == 3:  # four groups is a 16-digit VID, not an Aadhaar
                yield "aadhaar", None, run
            run = []
            if re.fullmatch(r"\d{12}", text):
                yield "aadhaar", None, [i]


def _has_value(kind: str, tokens: list[str], label: str) -> bool:
    """True if the words after a label are its value, or a misread one. Stray
    marks such as "3%" are neither."""
    if any(
        _valid_value(kind, " ".join(tokens[start : start + size]), label)
        for size in range(1, _MAX_VALUE_WORDS[kind] + 1)
        for start in range(len(tokens) - size + 1)
    ):
        return True
    read = sum(c.isalnum() for t in tokens if any(map(str.isdigit, t)) for c in t)
    return read >= _VALUE_LENGTH[kind] / 2


def _value_on_line(words: list[dict], line: list[int], kind: str, label: str) -> list[int]:
    """The unlabelled words on this line that are a value of this kind."""
    free: list[int] = []
    for i in line:
        if words[i]["is_label_token"]:
            break
        if words[i]["field_label"] is None:
            free.append(i)
    windows = [
        free[start : start + size]
        for size in range(_MAX_VALUE_WORDS[kind], 0, -1)
        for start in range(len(free) - size + 1)
    ]
    for window in windows:
        if _valid_value(kind, " ".join(words[i]["text"] for i in window), label):
            return window
    # A misread value is less certain, so it has to be what the line starts with.
    first = next((i for i in free if any(map(str.isalnum, words[i]["text"]))), None)
    for window in windows:
        text = " ".join(words[i]["text"] for i in window).strip(" .,;:")
        if window[0] == first and _BROKEN_VALUE[kind].fullmatch(text):
            return window
    return []


def attach_values_below(words: list[dict], doc_type: str | None = None) -> list[dict]:
    """Labels values printed on the lines under their label, as on a PAN card.

    Only for labels with nothing like a value beside them: a wrong date next to
    "Date of Birth" is still that field's value. Marks that were taken for the
    value lose the label, and those with digits get "stray_mark" so they are
    still reviewed.
    """
    words = [dict(w) for w in words]
    lines = group_lines(words)
    for number, line in enumerate(lines):
        for position, i in enumerate(line):
            label = words[i].get("label_text")
            kind = field_kind(label, doc_type)
            if kind not in _VALUE_LENGTH:
                continue
            beside = []
            for j in line[position + 1 :]:
                if words[j]["is_label_token"]:
                    break
                beside.append(j)
            if _has_value(kind, [words[j]["text"] for j in beside], label):
                continue
            for below in lines[number + 1 : number + 1 + _LINES_BELOW]:
                value = _value_on_line(words, below, kind, label)
                if value:
                    for j in beside:
                        words[j]["field_label"] = None
                        words[j]["stray_mark"] = any(map(str.isdigit, words[j]["text"]))
                    for j in value:
                        words[j]["field_label"] = label
                    break
                if any(words[j]["is_label_token"] for j in below):
                    break  # what follows belongs to that label
    return words


def check_structured_values(
    words: list[dict], doc_type: str | None = None
) -> tuple[list[bool], dict[int, list[str]]]:
    """Validate every word of a document.

    Returns a rule flag per word, and look-alike fixes for the flagged words
    that belong to a structured field.
    """
    document_type = normalize_document_type(doc_type)
    flags = [
        not w.get("is_label_token") and rules.rule_flag(w["text"]) for w in words
    ]
    suggestions: dict[int, list[str]] = {}
    for kind, label, indices in _value_groups(words, document_type):
        invalid = _invalid_positions(kind, [words[i]["text"] for i in indices], label)
        for position, i in enumerate(indices):
            flags[i] = position in invalid
            if flags[i]:
                suggestions[i] = _suggest(kind, words[i]["text"])
    for i, word in enumerate(words):
        if word.get("stray_mark"):
            flags[i], suggestions[i] = True, []
    return flags, suggestions


def field_rule_flag(
    token: str,
    field_label: str | None = None,
    doc_type: str | None = None,
) -> bool:
    """True if a complete field value breaks the rules for its field."""
    kind = field_kind(field_label, doc_type)
    if kind in STRUCTURED_KINDS:
        return not _valid_value(kind, token, field_label)
    return rules.rule_flag(token)


def should_run_dictionary_check(word: dict, doc_type: str | None = None) -> bool:
    """Dictionary checks suit prose: not identifiers, labels, or personal
    names, which an English dictionary would "correct" (Ramesh -> ramen)."""
    if word.get("is_label_token"):
        return False
    kind = field_kind(word.get("field_label"), doc_type)
    return kind not in STRUCTURED_KINDS and kind != "name"


def should_run_context_model(
    word: dict,
    doc_type: str | None = None,
) -> bool:
    """Use the expensive language model only where language context helps.

    Labels and structured government values are handled by field validators.
    Names, addresses, and free-text values still receive contextual scoring.
    """
    if word.get("is_label_token"):
        return False
    kind = field_kind(word.get("field_label"), doc_type)
    if kind in STRUCTURED_KINDS:
        return False
    if kind is None and not any(char.isalpha() for char in word.get("text", "")):
        return False
    return True
