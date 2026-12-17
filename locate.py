"""Line localization module to find centroid coordinates."""

from typing import Optional, Tuple, List
import cv2
import numpy as np
from config import Params


def find_line(
    mask: np.ndarray,
    p: Params,
    prev_cx: Optional[float] = None
) -> Optional[Tuple[float, float]]:
    """Xác định toạ độ tâm (cx, cy) của vạch kẻ đường trong mask ROI.

    Args:
        mask: Ảnh nhị phân kích thước ROI (255 cho line, 0 cho nền).
        p: Cấu hình tham số Params.
        prev_cx: Toạ độ cx ở frame trước đó (dùng để duy trì tracking liên tục).

    Returns:
        (cx, cy): Toạ độ tâm trong hệ toạ độ của ROI, hoặc None nếu không tìm thấy.
    """
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    # Lọc các contour thỏa mãn diện tích
    candidates: List[Tuple[np.ndarray, float, float, float]] = []  # (contour, area, cx, cy)
    for c in contours:
        area = cv2.contourArea(c)
        if p.min_contour_area <= area <= p.max_contour_area:
            m = cv2.moments(c)
            if m["m00"] > 1e-5:
                cx = float(m["m10"] / m["m00"])
                cy = float(m["m01"] / m["m00"])
                candidates.append((c, area, cx, cy))

    if not candidates:
        return None

    # Nếu có vị trí cx trước đó, ưu tiên contour gần cx trước nhất (trong ngưỡng max_dx)
    if prev_cx is not None:
        close_candidates = [
            cand for cand in candidates
            if abs(cand[2] - prev_cx) <= p.max_dx
        ]
        if close_candidates:
            # Chọn contour gần prev_cx nhất
            best = min(close_candidates, key=lambda item: abs(item[2] - prev_cx))
            return (best[2], best[3])

    # Nếu không có prev_cx hoặc không có contour nào gần prev_cx, chọn contour có diện tích lớn nhất
    best_by_area = max(candidates, key=lambda item: item[1])
    return (best_by_area[2], best_by_area[3])

