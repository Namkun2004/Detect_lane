"""Virtual Camera Stream Simulator.

Giả lập camera phần cứng từ tệp video (test1.mp4):
1. Đồng bộ thời gian thực theo đúng tốc độ khung hình (Real-time Clock FPS Synchronization).
2. Tự động lặp lại vô hạn (Infinite Loop) khi hết video giống hệt camera thật.
3. Tương thích chuẩn API cv2.VideoCapture (isOpened, read, release, get, set).
"""

import os
import sys
import time
from pathlib import Path
from typing import Optional, Tuple
import cv2
import numpy as np


class VirtualCamera:
    """Lớp giả lập camera xe tự hành từ file video."""

    def __init__(self, source: str, fps: Optional[float] = None, loop: bool = True):
        self.source = str(source)
        self.loop = loop

        if not os.path.exists(self.source):
            raise FileNotFoundError(f"Không tìm thấy nguồn video: '{self.source}'")

        self.cap = cv2.VideoCapture(self.source)
        if not self.cap.isOpened():
            raise RuntimeError(f"Không thể mở nguồn video: '{self.source}'")

        # Đọc thông số video gốc
        self.total_frames = int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT))
        orig_fps = self.cap.get(cv2.CAP_PROP_FPS)
        self.fps = fps if fps is not None and fps > 0 else (orig_fps if orig_fps > 0 else 30.0)
        self.frame_duration = 1.0 / self.fps
        self.width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        self.frame_idx = 0
        self.loop_count = 0
        self.last_frame_time = time.perf_counter()

    def isOpened(self) -> bool:
        return self.cap is not None and self.cap.isOpened()

    def read(self, sync_realtime: bool = True) -> Tuple[bool, Optional[np.ndarray]]:
        """Đọc khung hình tiếp theo.

        Args:
            sync_realtime: Nếu True, sẽ đồng bộ thời gian chờ để tốc độ đọc đúng FPS
                           thực tế của camera, không bị đọc quá nhanh.
        """
        if not self.isOpened():
            return False, None

        if sync_realtime:
            # Chờ đúng khoảng thời gian giữa các frame để giả lập nhịp của camera thật
            elapsed = time.perf_counter() - self.last_frame_time
            sleep_time = self.frame_duration - elapsed
            if sleep_time > 0:
                time.sleep(sleep_time)
            self.last_frame_time = time.perf_counter()

        ret, frame = self.cap.read()

        if not ret or frame is None:
            if self.loop:
                # Tự động tua lại frame 0 để giữ luồng camera liên tục
                self.cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                self.loop_count += 1
                ret, frame = self.cap.read()
                self.frame_idx = 0
            else:
                return False, None

        self.frame_idx += 1
        return ret, frame

    def release(self):
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def get(self, prop_id: int):
        return self.cap.get(prop_id) if self.cap is not None else 0

    def set(self, prop_id: int, value: float) -> bool:
        return self.cap.set(prop_id, value) if self.cap is not None else False


def demo():
    """Chạy thử nghiệm camera ảo trên test1.mp4."""
    video_path = Path(__file__).resolve().parent / "test1.mp4"
    print(f"[INFO] Bắt đầu chạy Camera Ảo từ: {video_path}")

    cam = VirtualCamera(str(video_path), loop=True)
    print(f"[INFO] Độ phân giải: {cam.width}x{cam.height} | FPS: {cam.fps:.1f} | Tổng frame: {cam.total_frames}")
    print("[INFO] Nhấn 'q' để dừng stream camera ảo.\n")

    while True:
        ret, frame = cam.read()
        if not ret:
            break

        # Thu nhỏ để hiển thị vừa màn hình
        disp = cv2.resize(frame, (960, 540))
        cv2.putText(disp, f"VIRTUAL CAMERA - Loop #{cam.loop_count} Frame #{cam.frame_idx}",
                    (20, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.imshow("Virtual Camera Stream", disp)

        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    demo()

