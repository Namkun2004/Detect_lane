"""Configuration module for line following pipeline."""

from dataclasses import dataclass, asdict
from typing import Tuple, Optional
import json


@dataclass
class Params:
    """Toàn bộ tham số cấu hình cho pipeline dò line."""

    # --- ROI (Region of Interest) ---
    # Giá trị tỉ lệ [0.0, 1.0] tương đối theo kích thước frame
    roi_top: float = 0.6       # Cắt từ 60% chiều cao (phần dưới của camera)
    roi_bottom: float = 0.95    # Đến 95% chiều cao (tránh cản trước xe)
    roi_left: float = 0.05      # 5% mép trái
    roi_right: float = 0.95     # 95% mép phải

    # --- Preprocess ---
    blur_ksize: int = 5         # Kích thước kernel Gaussian blur (số lẻ: 3, 5, 7,...)
    clahe: bool = False         # Cân bằng độ tương phản cục bộ thích nghi
    clahe_clip_limit: float = 2.0
    clahe_grid_size: Tuple[int, int] = (8, 8)
    resize_width: Optional[int] = 640   # None để giữ nguyên
    resize_height: Optional[int] = 480  # None để giữ nguyên

    # --- Segmentation ---
    # Phương pháp: "otsu", "adaptive", "hsv"
    segment_method: str = "otsu"
    invert_binary: bool = True  # True: line tối trên nền sáng (hoặc đảo ngược theo yêu cầu)

    # HSV thresholds (dùng khi segment_method == "hsv")
    hsv_lower: Tuple[int, int, int] = (0, 0, 0)
    hsv_upper: Tuple[int, int, int] = (180, 255, 60)  # Mặc định bắt line đen

    # Adaptive threshold params (dùng khi segment_method == "adaptive")
    adaptive_block_size: int = 21  # Số lẻ > 1
    adaptive_c: int = 5

    # Phép toán hình thái học (Morphology)
    morph_open: bool = True     # Lọc nhiễu nhỏ
    morph_close: bool = True    # Lấp lỗ khuyết trên line
    morph_ksize: int = 3

    # --- Locate / Contour Filtering ---
    min_contour_area: float = 80.0
    max_contour_area: float = 200000.0
    max_dx: float = 120.0       # Độ lệch tâm x tối đa so với frame trước để coi là tracking liên tục

    # --- Control / Steering Reference ---
    target_cx: Optional[float] = None  # None: mặc định là tâm của ROI (roi_width / 2)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> "Params":
        return cls(**{k: v for k, v in data.items() if k in cls.__dataclass_fields__})

    def save_json(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=4)

    @classmethod
    def load_json(cls, path: str) -> "Params":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

