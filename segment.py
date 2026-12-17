"""Segmentation module for extracting line mask."""

from typing import Callable, Dict
import cv2
import numpy as np
from config import Params


def apply_morphology(mask: np.ndarray, p: Params) -> np.ndarray:
    """Áp dụng phép đóng/mở hình thái học để lọc nhiễu."""
    if p.morph_ksize > 1 and (p.morph_open or p.morph_close):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (p.morph_ksize, p.morph_ksize))
        if p.morph_open:
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        if p.morph_close:
            mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return mask


def segment_otsu(gray: np.ndarray, roi_bgr: np.ndarray, p: Params) -> np.ndarray:
    """Phân đoạn ảnh bằng thuật toán Otsu thresholding."""
    thresh_type = cv2.THRESH_BINARY_INV if p.invert_binary else cv2.THRESH_BINARY
    _, mask = cv2.threshold(gray, 0, 255, thresh_type + cv2.THRESH_OTSU)
    return apply_morphology(mask, p)


def segment_adaptive(gray: np.ndarray, roi_bgr: np.ndarray, p: Params) -> np.ndarray:
    """Phân đoạn ảnh bằng Adaptive Thresholding."""
    block_size = p.adaptive_block_size
    if block_size % 2 == 0:
        block_size += 1
    if block_size < 3:
        block_size = 3

    thresh_type = cv2.THRESH_BINARY_INV if p.invert_binary else cv2.THRESH_BINARY
    mask = cv2.adaptiveThreshold(
        gray,
        255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        thresh_type,
        block_size,
        p.adaptive_c
    )
    return apply_morphology(mask, p)


def segment_hsv(gray: np.ndarray, roi_bgr: np.ndarray, p: Params) -> np.ndarray:
    """Phân đoạn ảnh dựa trên dải màu HSV."""
    hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
    lower = np.array(p.hsv_lower, dtype=np.uint8)
    upper = np.array(p.hsv_upper, dtype=np.uint8)
    mask = cv2.inRange(hsv, lower, upper)
    return apply_morphology(mask, p)


# Bảng tra cứu các giải thuật phân đoạn
SEGMENTERS: Dict[str, Callable[[np.ndarray, np.ndarray, Params], np.ndarray]] = {
    "otsu": segment_otsu,
    "adaptive": segment_adaptive,
    "hsv": segment_hsv,
}

