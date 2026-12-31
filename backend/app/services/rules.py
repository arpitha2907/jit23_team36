"""Layer 1 of error detection: format/regex rules for structured government
document fields (ID numbers, dates, PIN codes), plus a cheap heuristic for
detecting classic OCR glyph confusions (O/0, l/1, S/5, ...) inside fields
that look like they should be pure numbers."""
import re

PATTERNS = {
    "aadhaar": re.compile(r"^\d{4}\s?\d{4}\s?\d{4}$"),
    "pan": re.compile(r"^[A-Z]{5}\d{4}[A-Z]$"),
    "passport": re.compile(r"^[A-Z]\d{7}$"),  # Indian passport: one letter, seven digits
    "pincode": re.compile(r"^[1-9]\d{5}$"),
    "date": re.compile(r"^\d{1,2}[/-]\d{1,2}[/-]\d{2,4}$"),
}

# Characters commonly confused by OCR when the true value is a digit.
CONFUSABLES = {"O": "0", "o": "0", "l": "1", "I": "1", "|": "1", "S": "5", "B": "8"}

# The reverse confusions, for positions where the format demands a letter.
_DIGIT_TO_LETTER = {"0": "O", "1": "I", "5": "S", "8": "B"}
# L = letter, D = digit.
_POSITIONS = {"pan": "LLLLLDDDDL", "passport": "LDDDDDDD"}

# House and file numbers such as "B-12/4" really do start with a letter.
_LETTER_PREFIX = re.compile(r"[A-Z][-/]\d")
_MOSTLY_DIGIT_LOOKALIKE = re.compile(r"^[\dOolI|SB/\-]{4,}$")
_DIGIT_LOOKALIKE = re.compile(r"[\dOolI|SB/.\-]+")

# Verhoeff checksum tables: the last Aadhaar digit is a check digit that
# catches every single-digit misread and almost all adjacent swaps.
_VERHOEFF_D = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 2, 3, 4, 0, 6, 7, 8, 9, 5),
    (2, 3, 4, 0, 1, 7, 8, 9, 5, 6), (3, 4, 0, 1, 2, 8, 9, 5, 6, 7),
    (4, 0, 1, 2, 3, 9, 5, 6, 7, 8), (5, 9, 8, 7, 6, 0, 4, 3, 2, 1),
    (6, 5, 9, 8, 7, 1, 0, 4, 3, 2), (7, 6, 5, 9, 8, 2, 1, 0, 4, 3),
    (8, 7, 6, 5, 9, 3, 2, 1, 0, 4), (9, 8, 7, 6, 5, 4, 3, 2, 1, 0),
)
_VERHOEFF_P = (
    (0, 1, 2, 3, 4, 5, 6, 7, 8, 9), (1, 5, 7, 6, 2, 8, 3, 0, 9, 4),
    (5, 8, 0, 3, 7, 9, 6, 1, 4, 2), (8, 9, 1, 6, 0, 4, 3, 5, 2, 7),
    (9, 4, 5, 3, 1, 2, 6, 8, 7, 0), (4, 2, 8, 6, 5, 7, 3, 9, 0, 1),
    (2, 7, 9, 3, 8, 0, 6, 4, 1, 5), (7, 0, 4, 6, 9, 1, 3, 2, 5, 8),
)


def verhoeff_valid(digits: str) -> bool:
    check = 0
    for i, digit in enumerate(reversed(digits)):
        check = _VERHOEFF_D[check][_VERHOEFF_P[i % 8][int(digit)]]
    return check == 0


def valid_aadhaar(value: str) -> bool:
    """12 digits, not starting with 0 or 1, with a correct check digit.
    Officially masked numbers (XXXX XXXX 1234) are accepted too."""
    if re.fullmatch(r"[Xx*]{8}\d{4}", value):
        return True
    return bool(re.fullmatch(r"[2-9]\d{11}", value)) and verhoeff_valid(value)


def is_digit_lookalike(token: str) -> bool:
    """True if every character is a digit, separator, or digit look-alike."""
    return bool(_DIGIT_LOOKALIKE.fullmatch(token.strip()))


def fix_by_position(token: str, field_type: str) -> str | None:
    """Undo look-alike confusions using the letter/digit layout of a PAN or
    passport number. None if the result still isn't valid."""
    layout = _POSITIONS[field_type]
    if len(token) != len(layout):
        return None
    fixed = "".join(
        (_DIGIT_TO_LETTER if want == "L" else CONFUSABLES).get(ch, ch)
        for ch, want in zip(token, layout)
    )
    return fixed if matches_field(fixed, field_type) else None


def matches_field(token: str, field_type: str) -> bool:
    pattern = PATTERNS.get(field_type)
    if not pattern:
        return True
    return bool(pattern.match(token.strip()))


def normalize_confusables(token: str) -> str:
    return "".join(CONFUSABLES.get(ch, ch) for ch in token)


def rule_flag(token: str) -> bool:
    """True if the token looks like it *should* be a numeric/ID/date field
    (only digits and separators like '/', '-') but actually contains a
    letter look-alike (O/o/l/I/|/S/B) mixed in -- a strong signal of an
    OCR digit/letter confusion. A clean date like '15/08/1998' or a plain
    ID number is NOT flagged; only an actual confusable character trips it.
    """
    stripped = token.strip()
    if len(stripped) < 4:
        return False
    if not _MOSTLY_DIGIT_LOOKALIKE.match(stripped):
        return False
    if not any(ch.isdigit() for ch in stripped):
        return False  # an all-letter word such as "BOSS"
    if _LETTER_PREFIX.match(stripped):
        return False
    return any(ch in CONFUSABLES for ch in stripped)
