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


def _photo(background=(60, 90, 130)) -> tuple[np.ndarray, np.ndarray]:
    """A page photographed at an angle on a desk, and its true corners."""
    photo = np.full((1500, 2000, 3), background, np.uint8)
    corners = np.float32([[350, 260], [1650, 330], [1580, 1220], [300, 1130]])
    source = np.float32([[0, 0], [1200, 0], [1200, 800], [0, 800]])
    matrix = cv2.getPerspectiveTransform(source, corners)
    page = cv2.cvtColor(_page(), cv2.COLOR_GRAY2BGR)
    mask = cv2.warpPerspective(np.full((800, 1200), 255, np.uint8), matrix, (2000, 1500))
    photo[mask > 127] = cv2.warpPerspective(page, matrix, (2000, 1500))[mask > 127]
    return photo, corners


def test_document_is_found_in_a_photo():
    photo, corners = _photo()
    found = preprocessing.find_document(photo)
    assert found is not None
    assert np.abs(found - corners).max() < 20


def test_scan_is_not_cropped():
    page = cv2.cvtColor(_page(), cv2.COLOR_GRAY2BGR)
    assert preprocessing.find_document(page) is None


@pytest.mark.parametrize("fill", [(255, 255, 255), (250, 250, 250)])
def test_box_printed_on_a_page_is_not_mistaken_for_the_document(fill):
    page = np.full((1400, 1000, 3), 255, np.uint8)
    cv2.putText(page, "Keep this heading", (80, 120), cv2.FONT_HERSHEY_SIMPLEX, 1.5, 0, 3)
    cv2.rectangle(page, (80, 300), (920, 1000), fill, -1)
    cv2.rectangle(page, (80, 300), (920, 1000), (0, 0, 0), 4)
    assert preprocessing.find_document(page) is None


def test_small_pages_are_enlarged_and_large_ones_shrunk(tmp_path):
    for width in (700, 5000):
        path = str(tmp_path / f"{width}.png")
        cv2.imwrite(path, cv2.resize(_page(), (width, width * 2 // 3)))
        page = preprocessing.preprocess_image(path)
        assert 1800 <= page.image.shape[1] <= 2600


@pytest.mark.parametrize("kind", ["tilted scan", "photo"])
def test_original_matches_the_page_ocr_saw(tmp_path, kind):
    path = str(tmp_path / "in.png")
    cv2.imwrite(path, _page(4) if kind == "tilted scan" else _photo()[0])
    page = preprocessing.preprocess_image(path)
    assert page.cropped == (kind == "photo")
    height, width = page.image.shape
    with open(path, "rb") as f:
        straight = preprocessing.straighten_original(f.read(), page.matrix, (width, height))
    image = cv2.imdecode(np.frombuffer(straight, np.uint8), cv2.IMREAD_GRAYSCALE)
    assert image.shape == page.image.shape
    # Nearly all OCR ink must sit on ink in the image corrections are drawn on.
    ink = page.image[50:-50, 50:-50] < 90
    assert ink.sum() > 1000
    assert (image[50:-50, 50:-50][ink] < 170).mean() > 0.95


def _png(width: int, height: int) -> bytes:
    return cv2.imencode(".png", np.full((height, width), 255, np.uint8))[1].tobytes()


@pytest.mark.parametrize("width, height", [(9000, 8000), (10, 20_001)])
def test_oversized_upload_is_rejected(width, height):
    with pytest.raises(ValueError, match="too large"):
        preprocessing.check_dimensions(_png(width, height))


def test_ordinary_photo_is_accepted_and_damaged_file_is_not():
    preprocessing.check_dimensions(_png(8000, 6000))
    with pytest.raises(ValueError, match="damaged"):
        preprocessing.check_dimensions(b"\x89PNG\r\n\x1a\n junk")


@pytest.mark.parametrize("width, height", [(600, 20_000), (3000, 20_000), (2, 20_000), (20_000, 2)])
def test_long_images_do_not_grow_without_limit(width, height):
    w, h = preprocessing._page_size(width, height)
    assert w >= 1 and 1 <= h <= 20_000 and w * h <= 16_100_000


def test_ordinary_page_size_is_unaffected_by_the_limit():
    assert preprocessing._page_size(2480, 3508) == (2480, 3508)


def test_opencv_itself_refuses_oversized_images(tmp_path):
    """Pillow's reading of the header can't be relied on alone."""
    path = tmp_path / "huge.png"
    path.write_bytes(_png(9000, 8000))
    with pytest.raises(cv2.error, match="MAX_IMAGE_PIXELS"):
        preprocessing.load_image(str(path))


def _card_with_qr_code() -> np.ndarray:
    """A tinted card filling the photo, with a QR code on a white square."""
    card = np.full((800, 1250, 3), (225, 200, 160), np.uint8)
    for i in range(6):
        cv2.putText(card, "Sample record", (50, 150 + i * 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 0), 3)
    code = cv2.QRCodeEncoder_create().encode("SAMPLE ONLY " * 8)
    code = cv2.resize(code, (440, 440), interpolation=cv2.INTER_NEAREST)
    card[150:650, 700:1200] = 255
    card[180:620, 730:1170] = code[:, :, None]
    return card


def test_qr_code_is_not_mistaken_for_the_document(monkeypatch):
    card = _card_with_qr_code()
    assert preprocessing.find_document(card) is None
    # Without the check the white square is chosen, so this card does test it.
    monkeypatch.setattr(preprocessing, "_is_qr_code", lambda *_: False)
    assert preprocessing.find_document(card) is not None


def test_document_with_a_small_qr_code_is_still_found():
    photo, corners = _photo()
    code = cv2.QRCodeEncoder_create().encode("SAMPLE ONLY")
    photo[850:1050, 1300:1500] = cv2.resize(
        code, (200, 200), interpolation=cv2.INTER_NEAREST
    )[:, :, None]
    found = preprocessing.find_document(photo)
    assert found is not None
    assert np.abs(found - corners).max() < 20


def test_whole_photo_can_be_kept(tmp_path):
    path = str(tmp_path / "photo.png")
    cv2.imwrite(path, _photo()[0])
    assert not preprocessing.preprocess_image(path, crop=False).cropped
