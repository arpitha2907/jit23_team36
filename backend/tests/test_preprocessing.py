import cv2
import numpy as np
import pytest

from app.services import preprocessing


def _page(angle: float = 0.0) -> np.ndarray:
    page = np.full((800, 1200), 255, np.uint8)
    for i in range(8):
        cv2.putText(page, "Government record " * (1 + i % 2), (80, 120 + i * 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, 0, 2)
    matrix = cv2.getRotationMatrix2D((600, 400), angle, 1)
    return cv2.warpAffine(page, matrix, (1200, 800), borderValue=255)


def test_straight_page_is_left_alone():
    assert preprocessing.estimate_skew(_page()) == 0.0


@pytest.mark.parametrize("angle", [-8, -3, 3, 8])
def test_tilt_is_measured_in_the_right_direction(angle):
    assert preprocessing.estimate_skew(_page(angle)) == pytest.approx(-angle, abs=0.4)


def test_blank_page_is_left_alone():
    assert preprocessing.estimate_skew(np.full((500, 400), 255, np.uint8)) == 0.0


def test_original_is_straightened_like_the_ocr_image(tmp_path):
    path = str(tmp_path / "tilted.png")
    cv2.imwrite(path, _page(4))
    processed, angle = preprocessing.preprocess_image(path)
    with open(path, "rb") as f:
        straight = preprocessing.straighten_original(f.read(), angle)
    image = cv2.imdecode(np.frombuffer(straight, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image.shape == processed.shape
    # Nearly all OCR ink must sit on ink in the image corrections are drawn on.
    ink = processed[50:-50, 50:-50] == 0
    assert (image[50:-50, 50:-50][ink] < 200).mean() > 0.95
