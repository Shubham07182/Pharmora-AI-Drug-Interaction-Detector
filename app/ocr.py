import os

import cv2
import numpy as np
import pytesseract
from PIL import Image, UnidentifiedImageError



def _load_as_bgr_array(image):
   
    if isinstance(image, str):
        if not os.path.exists(image):
            raise ValueError(f"Image file not found: {image}")
        try:
            with Image.open(image) as probe:
                probe.verify()
            pil_image = Image.open(image).convert("RGB")
        except (UnidentifiedImageError, OSError):
            raise ValueError(
                f"Could not read '{image}' as an image -- it may be "
                f"corrupted, empty, or not an image file at all."
            )
        return cv2.cvtColor(np.array(pil_image), cv2.COLOR_RGB2BGR)

    if isinstance(image, Image.Image):
        return cv2.cvtColor(np.array(image.convert("RGB")), cv2.COLOR_RGB2BGR)

    if isinstance(image, np.ndarray):
        return image

    raise ValueError(f"Unsupported image input type: {type(image)}")


def extract_text(image):
    
    bgr = _load_as_bgr_array(image)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    gray = cv2.medianBlur(gray, 3)

    _, binarized = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    return pytesseract.image_to_string(binarized)
