import os
import glob
from pathlib import Path
from typing import List

import cv2
import numpy as np

# Optional environment variable to override data root
DATA_ROOT = os.getenv("DATA_PATH", "data")

def find_data_files(pattern: str) -> List[Path]:
    """Return a list of Path objects matching *pattern* under ``DATA_ROOT``.

    The function mirrors the helper used in the original notebook but is
    completely self‑contained and does not rely on any hard‑coded absolute
    paths.
    """
    search_path = Path(DATA_ROOT)
    return sorted(search_path.glob(pattern))

def get_exdark_images() -> List[Path]:
    """Convenience wrapper for the ExDark image set used in the notebook.

    Returns a list of image file paths (``*.jpg``) located under
    ``<DATA_ROOT>/exdark/images``.  If the directory does not exist an empty
    list is returned – the calling code can decide how to handle that case.
    """
    return find_data_files("exdark/images/*.jpg")

def load_image(path: Path) -> np.ndarray:
    """Load an image with OpenCV in BGR format.

    The function raises ``FileNotFoundError`` if the file does not exist so
    that callers get a clear error instead of silently receiving ``None``.
    """
    if not path.is_file():
        raise FileNotFoundError(path)
    img = cv2.imread(str(path))
    if img is None:
        raise ValueError(f"OpenCV failed to read image: {path}")
    return img
