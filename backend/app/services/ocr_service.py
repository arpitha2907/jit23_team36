"""Tesseract OCR wrapper that returns per-word text + confidence + position,
which the error-detection layer needs (not just plain text)."""
import re

import numpy as np
import pytesseract
from pytesseract import Output

from app.core.config import settings
from app.services.languages import normalize_language_codes, tesseract_language

pytesseract.pytesseract.tesseract_cmd = settings.tesseract_cmd
# Normal pages take well under a minute. Past this Tesseract is stopped and the
# document fails, so that one bad page can't hold up the queue.
TIMEOUT_SECONDS = 300


# Tesseract often reads the round "m" sign of these scripts as their digit
# zero, which looks the same. (script letters and vowel signs, zero, sign)
_ZERO_FOR_SIGN = [
    (re.compile(f"(?<=[{letters}]){zero}(?![0-9{digits}])"), sign)
    for letters, zero, digits, sign in (
        ("\u0c85-\u0cb9\u0cbe-\u0ccc", "\u0ce6", "\u0ce6-\u0cef", "\u0c82"),  # Kannada
        ("\u0c05-\u0c39\u0c3e-\u0c4c", "\u0c66", "\u0c66-\u0c6f", "\u0c02"),  # Telugu
        ("\u0d05-\u0d39\u0d3e-\u0d4c", "\u0d66", "\u0d66-\u0d6f", "\u0d02"),  # Malayalam
    )
]


def fix_zero_signs(text: str) -> str:
    """Undo that misreading inside words. A zero straight after a letter and
    not followed by a digit isn't a number, so real numbers stay as they are."""
    for misread, sign in _ZERO_FOR_SIGN:
        text = misread.sub(sign, text)
    return text


def validate_languages(languages: str | list[str] | None) -> str:
    """Return the Tesseract language string or raise a useful setup error."""
    codes = normalize_language_codes(languages or settings.ocr_languages)
    try:
        installed = set(pytesseract.get_languages(config=""))
    except Exception as exc:  # pragma: no cover - depends on host installation
        raise ValueError(f"Tesseract language data could not be inspected: {exc}") from exc
    missing = [code for code in codes if code not in installed]
    if missing:
        raise ValueError(
            "Tesseract language data is not installed for: "
            + ", ".join(missing)
            + ". Install the matching tesseract-ocr language packages."
        )
    return tesseract_language(codes)


def run_ocr(image: np.ndarray, languages: str | list[str] | None = None) -> dict:
    lang = validate_languages(languages)
    data = pytesseract.image_to_data(
        image,
        lang=lang,
        # One column of text of varying sizes. Mode 6 (a uniform block) also
        # tries to read the photo and pattern on a card as words.
        config="--psm 4",
        output_type=Output.DICT,
        timeout=TIMEOUT_SECONDS,
    )
    words = []
    n = len(data["text"])
    for i in range(n):
        text = fix_zero_signs(data["text"][i].strip())
        if not text:
            continue
        try:
            conf = float(data["conf"][i])
        except (TypeError, ValueError):
            conf = -1.0
        words.append(
            {
                "text": text,
                "conf": conf,
                "left": data["left"][i],
                "top": data["top"][i],
                "width": data["width"][i],
                "height": data["height"][i],
                "block_num": data["block_num"][i],
                "par_num": data["par_num"][i],
                "line_num": data["line_num"][i],
                "word_num": data["word_num"][i],
            }
        )
    full_text = " ".join(w["text"] for w in words)
    return {"text": full_text, "words": words}
