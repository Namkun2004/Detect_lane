"""Visualization and debugging utilities for line following."""

from typing import Optional
import cv2
import numpy as np

from config import Params
from detector import Result


def draw_overlay(frame: np.ndarray, result: Result, p: Params) -> np.ndarray:
    """Vẽ thông tin debug, bounding box ROI, tâm line và độ lệch lên frame gốc."""
    vis = frame.copy()
    h, w = vis.shape[:2]

    # Tính toạ độ ROI
    top = int(np.clip(p.roi_top * h, 0, h - 1))
    bottom = int(np.clip(p.roi_bottom * h, top + 1, h))
    left = int(np.clip(p.roi_left * w, 0, w - 1))
    right = int(np.clip(p.roi_right * w, left + 1, w))

    # Vẽ khung ROI (màu vàng)
    cv2.rectangle(vis, (left, top), (right, bottom), (0, 255, 255), 2)
    cv2.putText(vis, "ROI", (left + 5, top + 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)

    roi_w = right - left
    target_cx_roi = p.target_cx if p.target_cx is not None else (roi_w / 2.0)
    target_cx_global = int(left + target_cx_roi)

    # Đường mốc mục tiêu ở giữa (màu xanh dương nhạt)
    cv2.line(vis, (target_cx_global, top), (target_cx_global, bottom), (255, 200, 0), 1)

    if result.detected and result.cx_global is not None and result.cy_global is not None:
        cgx = int(result.cx_global)
        cgy = int(result.cy_global)

        # Vẽ tâm line phát hiện được (chấm tròn đỏ, viền xanh lá)
        cv2.circle(vis, (cgx, cgy), 7, (0, 0, 255), -1)
        cv2.circle(vis, (cgx, cgy), 9, (0, 255, 0), 2)

        # Mũi tên lệch hướng từ target tới tâm line
        cv2.arrowedLine(vis, (target_cx_global, cgy), (cgx, cgy), (0, 0, 255), 2, tipLength=0.2)

        # Text trạng thái
        status_text = "TRACKING"
        status_color = (0, 255, 0)
        err_val = f"{result.error:+.1f}px" if result.error is not None else "N/A"
    else:
        status_text = "LOST LINE"
        status_color = (0, 0, 255)
        err_val = "N/A"

    # Bảng HUD hiển thị thông tin góc trái trên
    hud_bg_w, hud_bg_h = 240, 80
    overlay_layer = vis.copy()
    cv2.rectangle(overlay_layer, (10, 10), (10 + hud_bg_w, 10 + hud_bg_h), (30, 30, 30), -1)
    cv2.addWeighted(overlay_layer, 0.6, vis, 0.4, 0, vis)

    cv2.putText(vis, f"Status: {status_text}", (20, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.55, status_color, 2)
    cv2.putText(vis, f"Error:  {err_val}", (20, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    cv2.putText(vis, f"FPS:    {result.fps:.1f} | Frame: {result.frame_idx}", (20, 72),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (200, 200, 200), 1)

    return vis


def _add_title(img: np.ndarray, title: str) -> np.ndarray:
    """Gắn tiêu đề góc trên cho ảnh con."""
    out = img.copy()
    cv2.rectangle(out, (0, 0), (out.shape[1], 24), (20, 20, 20), -1)
    cv2.putText(out, title, (8, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 255), 1)
    return out


def stack_views(result: Result, overlay: Optional[np.ndarray] = None, layout: str = "grid") -> np.ndarray:
    """Ghép nhiều góc nhìn (Overlay, ROI, Gray, Binary Mask) thành một ảnh duy nhất để giám sát.

    Args:
        result: Đối tượng Result từ LineDetector.
        overlay: Ảnh toàn cảnh đã vẽ overlay (nếu None sẽ dùng ảnh gốc rỗng).
        layout: 'grid' (2x2) hoặc 'horizontal'.

    Returns:
        Ảnh tổng hợp đa khung nhìn.
    """
    view_overlay = overlay if overlay is not None else np.zeros((240, 320, 3), dtype=np.uint8)
    view_overlay = _add_title(view_overlay, "Full Overlay")

    target_h, target_w = 240, 320
    v1 = cv2.resize(view_overlay, (target_w, target_h))

    # ROI BGR
    if result.roi_bgr is not None and result.roi_bgr.size > 0:
        v2 = cv2.resize(result.roi_bgr, (target_w, target_h))
    else:
        v2 = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    v2 = _add_title(v2, "ROI BGR")

    # Gray
    if result.gray is not None and result.gray.size > 0:
        gray_bgr = cv2.cvtColor(result.gray, cv2.COLOR_GRAY2BGR)
        v3 = cv2.resize(gray_bgr, (target_w, target_h))
    else:
        v3 = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    v3 = _add_title(v3, "Preprocessed Gray")

    # Mask
    if result.mask is not None and result.mask.size > 0:
        mask_bgr = cv2.cvtColor(result.mask, cv2.COLOR_GRAY2BGR)
        v4 = cv2.resize(mask_bgr, (target_w, target_h))
    else:
        v4 = np.zeros((target_h, target_w, 3), dtype=np.uint8)
    v4 = _add_title(v4, f"Mask ({result.detected and 'Detected' or 'Empty'})")

    if layout == "horizontal":
        return np.hstack([v1, v2, v3, v4])

    # Mặc định grid 2x2
    row1 = np.hstack([v1, v2])
    row2 = np.hstack([v3, v4])
    return np.vstack([row1, row2])

