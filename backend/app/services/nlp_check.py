"""Layer 2 of error detection: dictionary / edit-distance checks. Catches
non-word errors (tokens that aren't valid words at all) and proposes
spelling-correction candidates."""
import unicodedata

from spellchecker import SpellChecker

from app.services.languages import normalize_language_codes

_spell = SpellChecker()
# The dictionary is American. These are correct in Indian government documents.
_spell.word_frequency.load_words(
    """
    aadhaar adhoc analyse analysed anganwadi authorisation authorise authorised behaviour bhavan bhawan bonafide
    centre centres challan cheque cheques collectorate colour computerised defence digitisation favour favourable
    finalisation finalise finalised harbour hobli honble honour honourable jewellery khata kilometre kilometres
    kumari labour labourer litre litres lok mandal manoeuvre marg marksheet marvellous maximise metre metres minimise
    modernisation mould nagar nationalised neighbour notarised offence organisation organisations organise organised
    paediatric paise panchayat panchayats patta penalised pincode programme programmes rajya realise recognise
    recognised regularisation regularised rumour sabha sarpanch sceptical shri smt soudha specialisation specialised
    standardisation subsidised summarise taluka tehsil tehsildar utilisation utilise utilised vidhan woollen zilla
    """.split()
)


def split_punctuation(token: str) -> tuple[str, str, str]:
    """("(", "submited", ",") for "(submited,"."""
    start, end = 0, len(token)
    while start < end and not token[start].isalnum():
        start += 1
    # Marks are part of the word in Indian scripts, e.g. a final vowel sign.
    while end > start and not (
        token[end - 1].isalnum() or unicodedata.category(token[end - 1])[0] == "M"
        or token[end - 1] in "\u200c\u200d"
    ):
        end -= 1
    return token[:start], token[start:end], token[end:]


def _clean(token: str) -> str:
    return "".join(ch for ch in token.lower() if ch.isalpha())


def is_known_word(token: str) -> bool:
    clean = _clean(token)
    if not clean:
        return True  # numbers/symbols aren't handled by this layer
    return clean in _spell


def _contains_non_latin(token: str) -> bool:
    return any(ord(char) > 0x024F for char in token)


def nlp_flag(token: str, languages: str | list[str] | None = None) -> bool:
    """True if the token looks like a word but isn't in the dictionary."""
    codes = normalize_language_codes(languages)
    if _contains_non_latin(token) or "eng" not in codes:
        # pyspellchecker is English-only; never call it an error detector for
        # native-script tokens or a document explicitly marked non-English.
        return False
    _, word, after = split_punctuation(token)
    if word.isupper() and len(word) <= 8:
        # Government abbreviations and initials are common valid values.
        return False
    if after.startswith(".") and len(word) <= 4:
        return False  # "Smt.", "Dist."
    if word.isalpha() and len(word) > 2:
        return not is_known_word(word)
    return False


def spelling_candidates(
    token: str,
    k: int = 5,
    languages: str | list[str] | None = None,
) -> list:
    codes = normalize_language_codes(languages)
    if _contains_non_latin(token) or "eng" not in codes:
        return []
    word = split_punctuation(token)[1]
    if word.isupper() and len(word) <= 8:
        return []
    clean = _clean(token)
    if not clean:
        return []
    candidates = _spell.candidates(clean)
    if not candidates:
        return []
    # The library returns a set, whose order is random. Most common word first,
    # after those that start alike: "adress" is "address", not "dress".
    return sorted(
        candidates, key=lambda c: (c[0] != clean[0], -_spell.word_usage_frequency(c), c)
    )[:k]
