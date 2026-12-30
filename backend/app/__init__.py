"""OCR review backend."""
import os

# OpenCV reads these once, when it is first imported, so they are set before
# any module can do that. Uploads are also checked with Pillow, but a crafted
# file can report one size to Pillow and another to OpenCV.
MAX_IMAGE_PIXELS = 64_000_000
MAX_IMAGE_SIDE = 20_000
os.environ["OPENCV_IO_MAX_IMAGE_PIXELS"] = str(MAX_IMAGE_PIXELS)
os.environ["OPENCV_IO_MAX_IMAGE_WIDTH"] = str(MAX_IMAGE_SIDE)
os.environ["OPENCV_IO_MAX_IMAGE_HEIGHT"] = str(MAX_IMAGE_SIDE)
