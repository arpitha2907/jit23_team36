import io
import os

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from app.services import render_preview
from app.services.render_preview import render_layout_image

_FONT = render_preview._LATIN_FONTS[False]


def test_layout_preview_preserves_requested_dimensions_and_png_format():
    base = io.BytesIO()
    Image.new("RGB", (120, 80), (238, 236, 226)).save(base, format="JPEG", quality=92)

    rendered = render_layout_image(
        120,
        80,
        [
            {
                "text": "Corrected",
                "left": 20,
                "top": 25,
                "width": 70,
                "height": 18,
                "conf": 85,
            }
        ],
        base_image_bytes=base.getvalue(),
    )

    output = Image.open(io.BytesIO(rendered))
    assert output.format == "PNG"
    assert output.size == (120, 80)


def _scan_with_words(words, ink=(40, 40, 120), paper=(238, 236, 226)):
    """A flat-paper "scan" of space-separated words; returns its PNG bytes
    and each word's tight ink box (what a perfect OCR box would be)."""
    img = Image.new("RGB", (400, 80), paper)
    draw = ImageDraw.Draw(img)
    font = ImageFont.truetype(_FONT, 32)
    boxes, x = [], 20
    for word in words.split():
        left, top, right, bottom = draw.textbbox((x, 20), word, font=font)
        draw.text((x, 20), word, fill=ink, font=font)
        boxes.append({"left": left, "top": top, "width": right - left, "height": bottom - top})
        x = right + 16
    buffer = io.BytesIO()
    img.save(buffer, format="PNG")
    return buffer.getvalue(), boxes


def _render(base, box, text):
    rendered = render_layout_image(400, 80, [{"text": text, **box}], base_image_bytes=base)
    return np.array(Image.open(io.BytesIO(rendered)).convert("RGB")).astype(int)


def _crop(out, left, top, right, bottom):
    return out[top:bottom, left:right]


needs_font = pytest.mark.skipif(not os.path.exists(_FONT), reason="fonts not installed")


@needs_font
def test_correction_uses_original_ink_color_and_erases_old_word():
    ink, paper = (40, 40, 120), (238, 236, 226)
    base, (box,) = _scan_with_words("igsued", ink=ink, paper=paper)
    out = _render(base, box, "issued")
    left, top = box["left"], box["top"]
    right, bottom = left + box["width"], top + box["height"]

    dark = _crop(out, left, top, right, bottom).reshape(-1, 3)
    dark = dark[dark.sum(axis=1) < 400]
    assert len(dark) > 0
    # Replacement strokes take the scanned ink's blue tint, not pure black.
    assert np.abs(np.median(dark, axis=0) - ink).max() < 25

    # The "g" descender has no counterpart in "issued": it must be erased
    # back to flat paper, not left as a stale stroke, a block or speckle.
    # (The underline that marks a correction may cross there.)
    tail = _crop(out, left, bottom - 4, right, bottom)
    assert np.abs(tail[~_marks(tail)] - paper).max() < 10


@needs_font
def test_correction_keeps_original_letter_height():
    base, (box,) = _scan_with_words("Ramesh")
    out = _render(base, box, "Rakesh")

    assert abs(_ink_rows(out) - box["height"]) <= 3


@needs_font
def test_clipped_ocr_box_still_erases_whole_word():
    paper = (238, 236, 226)
    base, (box,) = _scan_with_words("monkey", paper=paper)
    # Tesseract on degraded scans often clips a word's last letter and its
    # descenders -- here the "y" and its tail.
    clipped = dict(box, width=int(box["width"] * 0.8), height=int(box["height"] * 0.75))
    out = _render(base, clipped, "m")

    right = box["left"] + box["width"]
    bottom = box["top"] + box["height"]
    tail = _crop(out, box["left"] + box["width"] // 2, box["top"], right + 2, bottom + 2)
    assert np.abs(tail - paper).max() < 10


@needs_font
def test_neighboring_words_are_kept_and_not_mistaken_for_grain():
    paper = (238, 236, 226)
    base, (kumar, sharma) = _scan_with_words("Kumar Sharma", paper=paper)
    original = np.array(Image.open(io.BytesIO(base)).convert("RGB")).astype(int)
    out = _render(base, sharma, "S")

    # The untouched neighbor stays pixel-identical...
    k = (kumar["left"], kumar["top"], kumar["left"] + kumar["width"], kumar["top"] + kumar["height"])
    assert np.array_equal(_crop(out, *k), _crop(original, *k))
    # ...and its ink doesn't inflate the paper "grain" sprayed over the
    # erased letters of the shortened word.
    tail_left = sharma["left"] + sharma["width"] // 2
    tail = _crop(out, tail_left, sharma["top"], sharma["left"] + sharma["width"], sharma["top"] + sharma["height"])
    assert np.abs(tail - paper).max() < 10


def _marks(out):
    """Pixels of the underline that marks a correction."""
    return (np.abs(out - render_preview._MARK_COLOR) <= 2).all(axis=2)


def _ink_rows(out):
    ink = (out.sum(axis=2) < 400) & ~_marks(out)
    rows = np.where(ink.any(axis=1))[0]
    return rows.max() - rows.min() + 1


@needs_font
def test_longer_word_uses_the_blank_space_after_it_at_full_size():
    base, (box,) = _scan_with_words("Pune")
    out = _render(base, {**box, "old_text": "Pune"}, "Dharwad")
    assert abs(_ink_rows(out) - box["height"]) <= 4


@needs_font
def test_longer_word_never_covers_the_next_one():
    base, (first, second) = _scan_with_words("Pune Nagar")
    original = np.array(Image.open(io.BytesIO(base)).convert("RGB")).astype(int)
    out = _render(base, first, "Thiruvananthapuram")
    area = (second["left"] - 2, 0, 400, 80)
    assert np.array_equal(_crop(out, *area), _crop(original, *area))


@needs_font
def test_corrections_are_marked():
    base, (box,) = _scan_with_words("Ramesh")
    assert _marks(_render(base, box, "Rakesh")).sum() > box["width"] * 0.7
    untouched = render_layout_image(400, 80, [], base_image_bytes=base)
    assert not _marks(np.array(Image.open(io.BytesIO(untouched))).astype(int)).any()


@needs_font
@pytest.mark.parametrize(
    "word", ["నందిగామ", "राम", "রাম", "ਰਾਮ", "રામ", "ରାମ", "ராமன்", "ರಾಮ", "രാമൻ", "رام"]
)
def test_every_supported_script_has_a_font(word):
    family, _ = render_preview._script_font(word)
    assert family
    font = ImageFont.truetype(f"{render_preview._NOTO}{family}-Regular.ttf", 40)
    missing = bytes(font.getmask("\U000F0000"))
    assert all(bytes(font.getmask(ch)) != missing for ch in word)


@needs_font
def test_erased_word_is_marked_even_if_nothing_is_drawn():
    base, (box,) = _scan_with_words("Ramesh")
    assert _marks(_render(base, box, "\u200b")).sum() > box["width"] * 0.7


@needs_font
def test_text_is_clipped_to_the_page_and_freak_sizes_are_not_drawn():
    canvas = Image.new("RGB", (400, 80))
    font = render_preview._get_font(100)
    coverage, (x0, y0, x1, y1) = render_preview._text_coverage(
        canvas, "m" * 20, font, 1.0, 20, 60, 0
    )
    assert coverage.shape == (y1 - y0, x1 - x0)
    assert (x0, y0) >= (0, 0) and x1 <= 400 and y1 <= 80
    piled = "e" + "\u0301" * 400 + "m" * 400
    assert render_preview._text_coverage(canvas, piled, font, 1.0, 20, 60, 0) == (None, None)


@pytest.mark.parametrize("label, value, new", [
    ("DOB:", "31/02/1998", "21/02/1998"), ("Name:", "Rarnesh", "Ramesh"), ("Sex:", "Ma1e", "Male"),
])
def test_correcting_a_value_leaves_a_label_printed_against_it(label, value, new):
    from app.services import field_extraction

    font = render_preview._get_font(34)
    page = Image.new("RGB", (600, 120), "white")
    ImageDraw.Draw(page).text((40, 40), label + value, fill="black", font=font)
    left, top, right, bottom = font.getbbox(label + value)
    word = {"text": label + value, "left": 40 + left, "top": 40 + top,
            "width": right - left, "height": bottom - top}
    split = field_extraction.split_glued_labels([word])[1]
    buffer = io.BytesIO()
    page.save(buffer, "PNG")
    image = render_preview.render_layout_image(
        600, 120, [{**split, "text": new, "old_text": value, "glued_left": True}], buffer.getvalue()
    )
    after = np.array(Image.open(io.BytesIO(image)).convert("L"))
    before = np.array(page.convert("L"))
    label_end = 40 + int(font.getbbox(label)[2])
    assert (after[:, :label_end] == before[:, :label_end]).all()
    assert (after[:, label_end:] != before[:, label_end:]).any()
