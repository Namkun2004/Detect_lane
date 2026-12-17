"""Preprocessing module for line following."""

from typing import Tuple
import cv2
import numpy as np
from config import Params


def preprocess(frame: np.ndarray, p: Params) -> Tuple[np.ndarray, np.ndarray]:
    """Cắt vùng quan tâm (ROI), làm xám và làm mịn ảnh.

    Args:
        frame: Khung hình BGR gốc từ camera hoặc video.
        p: Cấu hình tham số Params.

    Returns:
        roi_bgr: Ảnh con trong vùng ROI (BGR).
        gray: Ảnh con ROI đã chuyển xám và áp dụng blur / cân bằng sáng.
    """
    if frame is None or frame.size == 0:
        raise ValueError("Khung hình rỗng hoặc không hợp lệ.")

    # Resize nếu có cấu hình
    if p.resize_width is not None and p.resize_height is not None:
        if (frame.shape[1], frame.shape[0]) != (p.resize_width, p.resize_height):
            frame = cv2.resize(frame, (p.resize_width, p.resize_height), interpolation=cv2.INTER_LINEAR)

    h, w = frame.shape[:2]

    # Tính toạ độ cắt ROI
    top = int(np.clip(p.roi_top * h, 0, h - 1))
    bottom = int(np.clip(p.roi_bottom * h, top + 1, h))
    left = int(np.clip(p.roi_left * w, 0, w - 1))
    right = int(np.clip(p.roi_right * w, left + 1, w))

    roi_bgr = frame[top:bottom, left:right].copy()

    # Chuyển grayscale
    gray = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2GRAY)

    # Áp dụng CLAHE nếu bật
    if p.clahe:
        clahe_obj = cv2.createCLAHE(
            clipLimit=p.clahe_clip_limit,
            tileGridSize=p.clahe_grid_size
        )
        gray = clahe_obj.apply(gray)

    # Làm mịn Gaussian Blur
    k = p.blur_ksize
    if k > 1:
        if k % 2 == 0:
            k += 1  # Kernel size phải là số lẻ
        gray = cv2.GaussianBlur(gray, (k, k), 0)

    return roi_bgr, gray

