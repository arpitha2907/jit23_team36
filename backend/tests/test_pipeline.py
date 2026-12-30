"""Choosing between the cropped document and the whole photo."""
import numpy as np
import pytest

from app.services import pipeline
from app.services.preprocessing import Page


def _words(count: int, conf: float = 90.0) -> list[dict]:
    return [{"text": f"word{i}", "conf": conf} for i in range(count)]


@pytest.fixture
def read(monkeypatch):
    """Read a photo whose crop and whole image give these words."""

    def run(cropped_words, whole_words, cropped=True):
        crops = []

        def preprocess(_path, crop=True):
            crops.append(crop)
            return Page(np.array([[int(crop)]], np.uint8), [], cropped and crop)

        def ocr(image, languages):
            return {"words": cropped_words if image[0, 0] else whole_words}

        monkeypatch.setattr(pipeline.preprocessing, "preprocess_image", preprocess)
        monkeypatch.setattr(pipeline.ocr_service, "run_ocr", ocr)
        page, words = pipeline._read_page("photo.jpg", ["eng"])
        return page.cropped, len(words), len(crops)

    return run


def test_whole_photo_is_used_when_the_crop_has_no_words(read):
    assert read([], _words(20)) == (False, 20, 2)


def test_unclear_words_do_not_count(read):
    assert read(_words(30, conf=20.0), _words(12)) == (False, 12, 2)


def test_crop_is_kept_when_the_whole_photo_is_no_better(read):
    assert read(_words(4), _words(4) + _words(9, conf=20.0)) == (True, 4, 2)


def test_good_crop_is_not_read_twice(read):
    assert read(_words(10), _words(50)) == (True, 10, 1)


def test_uncropped_page_is_not_read_twice(read):
    assert read([], _words(5), cropped=False) == (False, 0, 1)
