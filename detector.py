"""Line detector pipeline orchestration."""

from dataclasses import dataclass
from typing import Optional
import time
import numpy as np

from config import Params
from preprocess import preprocess
from segment import SEGMENTERS
from locate import find_line


@dataclass
class Result:
    """Kết quả xử lý của một frame."""
    frame_idx: int
    timestamp_ms: float
    detected: bool
    cx: Optional[float]           # Tâm x trong ROI
    cy: Optional[float]           # Tâm y trong ROI
    cx_global: Optional[float]    # Tâm x trên toàn bộ frame
    cy_global: Optional[float]    # Tâm y trên toàn bộ frame
    error: Optional[float]        # Độ lệch so với điểm mong muốn (cx - target_cx)
    fps: float
    roi_bgr: Optional[np.ndarray] = None
    gray: Optional[np.ndarray] = None
    mask: Optional[np.ndarray] = None


class LineDetector:
    """Lớp điều phối toàn bộ pipeline phát hiện và bám line."""

    def __init__(self, params: Optional[Params] = None):
        self.params = params if params is not None else Params()
        self.prev_cx: Optional[float] = None
        self.frame_count: int = 0
        self.last_time: float = time.perf_counter()

    def reset(self) -> None:
        """Đặt lại trạng thái tracking."""
        self.prev_cx = None
        self.frame_count = 0
        self.last_time = time.perf_counter()

    def process(self, frame: np.ndarray) -> Result:
        """Thực thi pipeline trên một frame.

        Args:
            frame: Ảnh BGR đầu vào.

        Returns:
            Result chứa toạ độ tâm, độ lệch sai số, fps và các ảnh trung gian.
        """
        now = time.perf_counter()
        dt = now - self.last_time
        fps = 1.0 / dt if dt > 0 else 0.0
        self.last_time = now
        self.frame_count += 1

        # 1. Tiền xử lý (Cắt ROI, chuyển xám, làm mịn)
        roi_bgr, gray = preprocess(frame, self.params)

        # 2. Phân đoạn ảnh (Tạo mask nhị phân)
        segmenter = SEGMENTERS.get(self.params.segment_method)
        if segmenter is None:
            raise ValueError(
                f"Không tìm thấy phương pháp phân đoạn: {self.params.segment_method}. "
                f"Các phương pháp hỗ trợ: {list(SEGMENTERS.keys())}"
            )
        mask = segmenter(gray, roi_bgr, self.params)

        # 3. Định vị tâm line trong ROI
        coords = find_line(mask, self.params, self.prev_cx)

        orig_h, orig_w = frame.shape[:2]
        proc_w = self.params.resize_width if self.params.resize_width is not None else orig_w
        proc_h = self.params.resize_height if self.params.resize_height is not None else orig_h

        roi_top_proc = int(np.clip(self.params.roi_top * proc_h, 0, proc_h - 1))
        roi_left_proc = int(np.clip(self.params.roi_left * proc_w, 0, proc_w - 1))

        roi_w = roi_bgr.shape[1]
        target_cx = self.params.target_cx if self.params.target_cx is not None else (roi_w / 2.0)

        if coords is not None:
            cx, cy = coords
            self.prev_cx = cx
            scale_x = orig_w / float(proc_w)
            scale_y = orig_h / float(proc_h)
            cx_global = (cx + roi_left_proc) * scale_x
            cy_global = (cy + roi_top_proc) * scale_y
            error = cx - target_cx
            detected = True
        else:
            cx = None
            cy = None
            cx_global = None
            cy_global = None
            error = None
            detected = False
            # Nếu mất line trong nhiều frame liên tiếp, có thể giữ hoặc xóa prev_cx
            # Ở đây ta giữ prev_cx nếu tạm thời mất line trong 1 vài khung hình

        return Result(
            frame_idx=self.frame_count,
            timestamp_ms=now * 1000.0,
            detected=detected,
            cx=cx,
            cy=cy,
            cx_global=cx_global,
            cy_global=cy_global,
            error=error,
            fps=fps,
            roi_bgr=roi_bgr,
            gray=gray,
            mask=mask,
        )

