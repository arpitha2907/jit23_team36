"""OpenCV-based image preprocessing to maximize downstream OCR accuracy."""
import cv2
import numpy as np

_SKEW_WORK_SIZE = 1000  # px; plenty to see text lines, and quick to rotate
_MAX_SKEW = 15.0
# Leave a page alone when it is nearly level or the gain isn't clear-cut:
# every rotation softens the text a little.
_MIN_SKEW = 0.3
_MIN_SKEW_GAIN = 1.1
_MIN_CONTRAST = 30


def load_image(path: str) -> np.ndarray:
    img = cv2.imread(path)
    if img is None:
        raise ValueError(f"Could not read image at {path}")
    return img


def to_grayscale(img: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def denoise(gray: np.ndarray) -> np.ndarray:
    return cv2.fastNlMeansDenoising(gray, h=10)


def enhance_contrast(gray: np.ndarray) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    return clahe.apply(gray)


def _rotate(img: np.ndarray, angle: float) -> np.ndarray:
    (h, w) = img.shape[:2]
    matrix = cv2.getRotationMatrix2D((w // 2, h // 2), angle, 1.0)
    return cv2.warpAffine(
        img, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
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


def binarize(gray: np.ndarray) -> np.ndarray:
    return cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 11
    )


def preprocess_image(path: str) -> tuple[np.ndarray, float]:
    """Full pipeline: grayscale -> denoise -> contrast -> deskew -> binarize.
    Also returns the deskew rotation, since OCR word boxes are relative to
    the straightened page."""
    img = load_image(path)
    gray = to_grayscale(img)
    gray = denoise(gray)
    gray = enhance_contrast(gray)
    angle = estimate_skew(gray)
    if angle:
        gray = _rotate(gray, angle)
    return binarize(gray), angle


def straighten_original(image_bytes: bytes, angle: float | None) -> bytes:
    """The original scan in the same orientation OCR saw (EXIF rotation and
    deskew applied), so word boxes line up when drawn over it."""
    img = cv2.imdecode(np.frombuffer(image_bytes, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("Could not decode stored image")
    if angle:
        img = _rotate(img, angle)
    ok, encoded = cv2.imencode(".png", img)
    if not ok:
        raise ValueError("Could not encode image")
    return encoded.tobytes()
