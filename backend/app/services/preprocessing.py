"""OpenCV-based image preprocessing to maximize downstream OCR accuracy.

A phone photo is cropped to the document and flattened, a scan is only
levelled; small text is enlarged and shadows are evened out. All geometry is
one 3x3 matrix, saved with the document, because OCR word boxes are relative
to the resulting page.
"""
import io
import math
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

from app import MAX_IMAGE_PIXELS, MAX_IMAGE_SIDE

_SKEW_WORK_SIZE = 1000  # px; plenty to see text lines, and quick to rotate
_MAX_SKEW = 15.0
# Leave a page alone when it is nearly level or the gain isn't clear-cut:
# every rotation softens the text a little.
_MIN_SKEW = 0.3
_MIN_SKEW_GAIN = 1.1
_MIN_CONTRAST = 30

# Tesseract misreads small print, so pages are enlarged to about this width.
# Larger pages are shrunk: more pixels only make them slower.
_MIN_PAGE_WIDTH = 1800
_MAX_PAGE_WIDTH = 2600
_MAX_ENLARGEMENT = 3.0
# A small file can unpack to a huge image, so both the upload and the page
# made from it are capped. An A4 page at full width is about 10 megapixels.
_MAX_PAGE_PIXELS = 16_000_000

_EDGE_WORK_SIZE = 800
_MIN_DOCUMENT_AREA = 0.12  # of the photo
_MAX_DOCUMENT_AREA = 0.92  # more than this is a scan of the page itself
# Colour distance (CIELAB) between the document and what surrounds it. A box
# printed on a page has the same paper on both sides and must not be cropped.
_MIN_SURROUND_CONTRAST = 14
_MAX_QR_AREA = 0.3  # of the outline; more means it is the code, not a document


@dataclass
class Page:
    image: np.ndarray  # grayscale, ready for OCR
    matrix: list[list[float]]  # original photo -> this page
    cropped: bool  # True if surroundings were cut away


def check_dimensions(image_bytes: bytes) -> None:
    """Reject an image that is too large to process, from its header alone.
    Raises ValueError with a message for the person uploading."""
    try:
        with Image.open(io.BytesIO(image_bytes)) as img:
            width, height = img.size
    except Image.DecompressionBombError:
        width = height = MAX_IMAGE_SIDE + 1
    except Exception as exc:  # Pillow raises many types for damaged headers
        raise ValueError("The image is damaged and can't be read") from exc
    if max(width, height) > MAX_IMAGE_SIDE or width * height > MAX_IMAGE_PIXELS:
        raise ValueError(
            f"The image is too large; the limit is {MAX_IMAGE_PIXELS // 1_000_000} "
            f"megapixels and {MAX_IMAGE_SIDE:,} pixels per side"
        )


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image at {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def even_lighting(gray: np.ndarray) -> np.ndarray:
    """Divide by the paper's local brightness, so shadows and tinted paper
    become uniform white while faint print keeps its shape (which hard
    black-and-white thresholding destroys)."""
    small = cv2.resize(gray, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    paper = cv2.medianBlur(cv2.dilate(small, np.ones((7, 7), np.uint8)), 21)
    paper = cv2.resize(paper, gray.shape[::-1], interpolation=cv2.INTER_LINEAR)
    return cv2.divide(gray, np.maximum(paper, 1), scale=255)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, h=7)


def _rotation(width: int, height: int, angle: float) -> np.ndarray:
    return np.vstack([cv2.getRotationMatrix2D((width // 2, height // 2), angle, 1.0), [0, 0, 1]])


def _warp(img: np.ndarray, matrix, size: tuple[int, int]) -> np.ndarray:
    return cv2.warpPerspective(
        img,
        np.asarray(matrix, np.float64),
        size,
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REPLICATE,
    )


def estimate_skew(gray: np.ndarray) -> float:
    """Degrees to rotate by so text lines become horizontal.

    Level text gives a row-by-row ink profile with sharp peaks (lines) and
    gaps, so the best angle is the one with the sharpest profile. This avoids
    cv2.minAreaRect, whose angle convention changes between OpenCV versions
    and could turn a straight page by 90 degrees.
    """
    if int(gray.max()) - int(gray.min()) < _MIN_CONTRAST:
        return 0.0  # blank page: nothing to level
    scale = min(1.0, _SKEW_WORK_SIZE / max(gray.shape))
    small = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    _, ink = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    def sharpness(angle: float) -> float:
        (h, w) = ink.shape
        matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
        profile = cv2.warpAffine(ink, matrix, (w, h)).sum(axis=1, dtype=np.float64)
        return float(np.square(np.diff(profile)).sum())

    level = sharpness(0.0)
    best = max(np.arange(-_MAX_SKEW, _MAX_SKEW + 1, 1.0), key=sharpness)
    best = float(max(np.arange(best - 0.9, best + 0.95, 0.1), key=sharpness))
    if abs(best) < _MIN_SKEW or sharpness(best) < level * _MIN_SKEW_GAIN:
        return 0.0
    return round(best, 2)


def _stands_out(lab: np.ndarray, corners: np.ndarray) -> bool:
    """True if the paper just inside the outline differs from what is just
    outside it, on all four sides."""
    center = corners.mean(axis=0)
    height, width = lab.shape[:2]
    for start, end in zip(corners, np.roll(corners, -1, axis=0)):
        points = start + (end - start) * np.linspace(0.1, 0.9, 40)[:, None]
        sides = []
        for reach in (0.95, 1.05):
            spots = np.round(center + (points - center) * reach).astype(int)
            inside_photo = (spots >= 0).all(axis=1) & (spots < [width, height]).all(axis=1)
            if inside_photo.sum() < 10:
                return False
            spots = spots[inside_photo]
            sides.append(np.median(lab[spots[:, 1], spots[:, 0]], axis=0))
        if np.linalg.norm(sides[0] - sides[1]) < _MIN_SURROUND_CONTRAST:
            return False
    return True


def _is_qr_code(img: np.ndarray, corners: np.ndarray) -> bool:
    """True if the outline holds little but a QR code. Its white square looks
    just like a sheet of paper on a card."""
    size, margin = 600, 60  # the detector needs some white around the code
    square = np.float32([[0, 0], [size, 0], [size, size], [0, size]])
    inside = _warp(img, cv2.getPerspectiveTransform(corners.astype(np.float32), square), (size, size))
    inside = cv2.copyMakeBorder(
        inside, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=(255, 255, 255)
    )
    found, code = cv2.QRCodeDetector().detect(inside)
    return bool(found) and cv2.contourArea(code.astype(np.float32)) > _MAX_QR_AREA * size**2


def find_document(img: np.ndarray) -> np.ndarray | None:
    """Corners (top-left first, clockwise) of the card or sheet in a photo, or
    None when the image already is the page or no clear outline exists."""
    scale = min(1.0, _EDGE_WORK_SIZE / max(img.shape[:2]))
    small = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    small = cv2.GaussianBlur(small, (0, 0), 2)
    lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
    saturation = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[:, :, 1]

    kernel = np.ones((9, 9), np.uint8)
    masks = []
    for channel in (*cv2.split(lab), saturation):
        _, mask = cv2.threshold(channel, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        for side in (mask, 255 - mask):
            closed = cv2.morphologyEx(side, cv2.MORPH_CLOSE, kernel)
            masks.append(cv2.morphologyEx(closed, cv2.MORPH_OPEN, kernel))

    photo_area = small.shape[0] * small.shape[1]
    best_area, best = 0.0, None
    for mask in masks:
        contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            hull = cv2.convexHull(contour)
            area = cv2.contourArea(hull)
            if not _MIN_DOCUMENT_AREA * photo_area < area < _MAX_DOCUMENT_AREA * photo_area:
                continue
            if area <= best_area or cv2.contourArea(contour) < 0.85 * area:
                continue
            quad = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            box_area = cv2.contourArea(cv2.boxPoints(cv2.minAreaRect(hull)))
            if len(quad) != 4 or cv2.contourArea(quad) < 0.93 * area or area < 0.8 * box_area:
                continue
            corners = quad.reshape(4, 2).astype(np.float32)
            if _stands_out(lab.astype(np.float32), corners) and not _is_qr_code(
                img, corners / scale
            ):
                best_area, best = area, corners
    if best is None:
        return None
    around = best - best.mean(axis=0)
    best = best[np.argsort(np.arctan2(around[:, 1], around[:, 0]))]
    return np.roll(best, -int(np.argmin(best.sum(axis=1))), axis=0) / scale


def _page_size(width: float, height: float) -> tuple[int, int]:
    if width > _MAX_PAGE_WIDTH:
        scale = _MAX_PAGE_WIDTH / width
    else:
        scale = min(max(1.0, _MIN_PAGE_WIDTH / width), _MAX_ENLARGEMENT)
    scale = min(
        scale, MAX_IMAGE_SIDE / max(width, height), math.sqrt(_MAX_PAGE_PIXELS / (width * height))
    )
    return max(1, round(width * scale)), max(1, round(height * scale))


def preprocess_image(path: str, crop: bool = True) -> Page:
    """Find the document, flatten and enlarge it, level it, clean it up.
    With crop=False the whole photo is kept."""
    img = load_image(path)
    corners = find_document(img) if crop else None
    if corners is None:
        height, width = img.shape[:2]
        size = _page_size(width, height)
        matrix = np.diag([size[0] / width, size[1] / height, 1.0])
    else:
        top_left, top_right, bottom_right, bottom_left = corners
        width = max(np.linalg.norm(top_right - top_left), np.linalg.norm(bottom_right - bottom_left))
        height = max(np.linalg.norm(bottom_left - top_left), np.linalg.norm(bottom_right - top_right))
        size = _page_size(width, height)
        w, h = size
        matrix = cv2.getPerspectiveTransform(
            corners.astype(np.float32), np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        )

    gray = to_grayscale(img)
    angle = estimate_skew(even_lighting(_warp(gray, matrix, size)))
    if angle:
        matrix = _rotation(*size, angle) @ matrix
    page = denoise(even_lighting(_warp(gray, matrix, size)))
    return Page(page, matrix.tolist(), corners is not None)


def straighten_original(
    image_bytes: bytes, matrix: list[list[float]] | None, size: tuple[int, int]
) -> bytes:
    """The original photo in the geometry OCR saw, so word boxes line up when
    drawn over it. Without a matrix, only the camera's rotation is applied."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode stored image")
    if matrix is not None:
        img = _warp(img, matrix, size)
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode image")
    return encoded.tobytes()


def rotation_matrix(width: int, height: int, angle: float) -> list[list[float]]:
    """For documents processed when only a deskew angle was stored."""
    return _rotation(width, height, angle).tolist()
