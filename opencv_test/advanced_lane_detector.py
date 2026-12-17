"""Advanced Lane Detection for Autonomous Vehicles.

Nhận diện làn đường xe ô tô tự hành (Lane Keeping & Drivable Corridor):
1. Lọc màu kết hợp (Vạch vàng tim đường trong HSV + Vạch trắng rìa đường trong Gray).
2. Cắt vùng quan tâm hình thang (Trapezoid ROI) theo phối cảnh camera xe hơi.
3. Thuật toán Sliding Windows / Tìm kiếm lân cận (Search Around Poly) để bám vạch.
4. Khớp đa thức bậc 2 (2nd-degree Polynomial: x = a*y^2 + b*y + c) cho 2 vạch trái/phải.
5. Bộ lọc làm mượt chuyển động (Temporal Moving Average) chống giật khi qua vạch đứt.
6. Tô màu phủ xanh lá (Green Drivable Area) cho hành lang làn xe chạy.
7. Tính toán các thông số điều khiển tự hành:
   - Độ lệch tâm xe so với tâm làn đường (Vehicle Offset in px & meters)
   - Bán kính cong của đoạn đường (Curvature Radius in meters)
   - Góc lái khuyến nghị (Steering Guidance).
"""

from collections import deque
from dataclasses import dataclass
from typing import Optional, Tuple
import cv2
import numpy as np


@dataclass
class LaneResult:
    """Kết quả phân tích làn đường của một khung hình."""
    detected: bool
    left_fit: Optional[np.ndarray] = None
    right_fit: Optional[np.ndarray] = None
    lane_center_x: Optional[float] = None
    car_center_x: Optional[float] = None
    offset_px: Optional[float] = None
    offset_meters: Optional[float] = None
    curvature_radius_m: Optional[float] = None
    steering_guidance: str = "SEARCHING"
    binary_mask: Optional[np.ndarray] = None
    annotated_frame: Optional[np.ndarray] = None


class AdvancedLaneDetector:
    """Lớp nhận diện làn đường nâng cao cho xe tự hành."""

    def __init__(
        self,
        history_len: int = 5,
        meter_per_pixel_y: float = 30.0 / 720.0,
        standard_lane_width_m: float = 3.7
    ):
        self.history_len = history_len
        self.left_fits = deque(maxlen=history_len)
        self.right_fits = deque(maxlen=history_len)
        self.ym_per_pix = meter_per_pixel_y
        self.standard_lane_width_m = standard_lane_width_m

    def reset(self):
        """Xóa bộ nhớ lịch sử tracking khi chuyển video."""
        self.left_fits.clear()
        self.right_fits.clear()

    def create_color_binary(self, frame: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Trích xuất vạch kẻ đường vàng (trái) và trắng (phải) độc lập để chống lem làn."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

        # 1. Mặt nạ vạch vàng (Yellow Double line - làn trái)
        # Lọc chính xác tông vàng, loại bỏ nền đường xám/bụi
        lower_yellow = np.array([15, 75, 65], dtype=np.uint8)
        upper_yellow = np.array([28, 255, 255], dtype=np.uint8)
        yellow_mask = cv2.inRange(hsv, lower_yellow, upper_yellow)

        # 2. Mặt nạ vạch trắng (White line - làn phải)
        # Chỉ lấy vùng có độ sáng cao và độ bão hòa màu thấp (không bị lẫn vạch vàng)
        road_brightness = np.median(gray[int(frame.shape[0] * 0.7):, :])
        white_thresh = max(125, int(road_brightness + 45))
        white_cand = cv2.inRange(gray, white_thresh, 255)
        low_saturation = hsv[:, :, 1] < 60
        white_mask = cv2.bitwise_and(white_cand, white_cand, mask=low_saturation.astype(np.uint8) * 255)

        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
        yellow_mask = cv2.morphologyEx(yellow_mask, cv2.MORPH_OPEN, kernel)
        white_mask = cv2.morphologyEx(white_mask, cv2.MORPH_OPEN, kernel)

        combined = cv2.bitwise_or(yellow_mask, white_mask)
        return combined, yellow_mask, white_mask

    def get_trapezoid_roi(self, h: int, w: int) -> np.ndarray:
        """Tạo mặt nạ hình thang (Trapezoid ROI) giới hạn nghiêm ngặt trong làn xe chạy."""
        roi_mask = np.zeros((h, w), dtype=np.uint8)
        trap_pts = np.array([
            [int(w * 0.28), int(h * 0.93)],  # Đáy trái (ngay sát mép vạch vàng, tránh làn ngược chiều)
            [int(w * 0.44), int(h * 0.65)],  # Đỉnh trái (điểm tụ xa)
            [int(w * 0.57), int(h * 0.65)],  # Đỉnh phải
            [int(w * 0.83), int(h * 0.93)]   # Đáy phải (trên nắp capo, tránh lề cỏ bên phải)
        ], dtype=np.int32)
        cv2.fillPoly(roi_mask, [trap_pts], 255)
        return roi_mask

    def fit_polynomials(
        self,
        yellow_roi: np.ndarray,
        white_roi: np.ndarray,
        w: int
    ) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """Khớp đa thức riêng biệt cho vạch trái (vàng) và vạch phải (trắng)."""
        # Vạch trái: Tìm trong mặt nạ vàng (hoặc phần bên trái xe [0.25*w, 0.49*w])
        ly, lx = np.where(yellow_roi > 0)
        valid_left = (lx >= int(w * 0.22)) & (lx <= int(w * 0.49))
        left_y, left_x = ly[valid_left], lx[valid_left]

        # Vạch phải: Tìm trong mặt nạ trắng bên phải xe [0.51*w, 0.86*w]
        ry, rx = np.where(white_roi > 0)
        valid_right = (rx >= int(w * 0.51)) & (rx <= int(w * 0.86))
        right_y, right_x = ry[valid_right], rx[valid_right]

        left_fit, right_fit = None, None

        if len(left_x) >= 50:
            try:
                left_fit = np.polyfit(left_y, left_x, 2)
            except Exception:
                left_fit = None

        if len(right_x) >= 50:
            try:
                right_fit = np.polyfit(right_y, right_x, 2)
            except Exception:
                right_fit = None

        # Sử dụng lịch sử làm mượt
        if left_fit is not None:
            self.left_fits.append(left_fit)
        elif len(self.left_fits) > 0:
            left_fit = self.left_fits[-1]

        if right_fit is not None:
            self.right_fits.append(right_fit)
        elif len(self.right_fits) > 0:
            right_fit = self.right_fits[-1]

        smoothed_left = np.mean(self.left_fits, axis=0) if len(self.left_fits) > 0 else None
        smoothed_right = np.mean(self.right_fits, axis=0) if len(self.right_fits) > 0 else None

        return smoothed_left, smoothed_right

    def compute_telemetry(
        self,
        left_fit: np.ndarray,
        right_fit: np.ndarray,
        h: int,
        w: int
    ) -> Tuple[float, float, float, float, float, str]:
        """Tính toán toạ độ tâm làn, độ lệch xe, bán kính cong và hướng lái."""
        y_eval = float(h * 0.95)

        # Tính toạ độ x của 2 vạch tại đáy xe
        left_x = float(left_fit[0] * (y_eval ** 2) + left_fit[1] * y_eval + left_fit[2])
        right_x = float(right_fit[0] * (y_eval ** 2) + right_fit[1] * y_eval + right_fit[2])

        lane_center_x = (left_x + right_x) / 2.0
        car_center_x = float(w / 2.0)
        offset_px = car_center_x - lane_center_x

        # Tỉ lệ quy đổi từ pixel sang mét dựa trên chiều rộng làn đường tiêu chuẩn 3.7m
        lane_width_px = max(100.0, right_x - left_x)
        xm_per_pix = self.standard_lane_width_m / lane_width_px
        offset_meters = offset_px * xm_per_pix

        # Tính bán kính cong tại đáy xe (đơn vị: mét)
        # R = ((1 + (2*A*y*xm/ym + B*xm)^2)^1.5) / |2*A*xm/(ym^2)|
        avg_a = (left_fit[0] + right_fit[0]) / 2.0
        avg_b = (left_fit[1] + right_fit[1]) / 2.0

        if abs(avg_a) > 1e-7:
            a_world = avg_a * (xm_per_pix / (self.ym_per_pix ** 2))
            b_world = avg_b * (xm_per_pix / self.ym_per_pix)
            curv_rad = ((1.0 + (2.0 * a_world * y_eval * self.ym_per_pix + b_world) ** 2) ** 1.5) / (2.0 * abs(a_world))
        else:
            curv_rad = 9999.0  # Đường thẳng gần như tuyệt đối

        # Đề xuất điều khiển góc lái
        if abs(offset_meters) < 0.15:
            guidance = "GIỮ THẲNG (CENTERED)"
        elif offset_meters < -0.15:
            guidance = f"LỆCH TRÁI -> ĐÁNH LÁI PHẢI ({abs(offset_meters):.2f}m)"
        else:
            guidance = f"LỆCH PHẢI -> ĐÁNH LÁI TRÁI ({abs(offset_meters):.2f}m)"

        return lane_center_x, car_center_x, offset_px, offset_meters, curv_rad, guidance

    def draw_lane_corridor(
        self,
        frame: np.ndarray,
        left_fit: np.ndarray,
        right_fit: np.ndarray,
        lane_center_x: float,
        car_center_x: float,
        offset_meters: float,
        curv_rad: float,
        guidance: str,
        fps: float
    ) -> np.ndarray:
        """Vẽ hành lang màu xanh lá nghiêm ngặt giữa 2 vạch đường và HUD hiển thị."""
        h, w = frame.shape[:2]
        vis = frame.copy()

        # 1. Giới hạn tầm nhìn dọc: từ 66% h (dưới điểm tụ xa) đến 93% h (trên nắp ca-pô)
        y_min = int(h * 0.66)
        y_max = int(h * 0.93)
        plot_y = np.linspace(y_min, y_max, num=60)

        left_fit_x = left_fit[0] * (plot_y ** 2) + left_fit[1] * plot_y + left_fit[2]
        right_fit_x = right_fit[0] * (plot_y ** 2) + right_fit[1] * plot_y + right_fit[2]

        # Kiểm tra điều kiện nghiêm ngặt: vạch phải luôn nằm bên phải vạch trái tối thiểu 40px
        # Loại bỏ các đoạn phía xa nếu hai vạch hội tụ quá gần nhau (tránh tràn/đảo chiều)
        valid = right_fit_x > (left_fit_x + 40)
        if not np.any(valid):
            return frame

        plot_y = plot_y[valid]
        left_fit_x = left_fit_x[valid]
        right_fit_x = right_fit_x[valid]

        # Thu hẹp biên vào phía trong lòng làn đường (Inset Margin)
        # Giúp thảm xanh nằm lọt thỏm giữa 2 vạch kẻ, KHÔNG BAO GIỜ đè lên hoặc lem ra ngoài vạch
        margin = 10.0  # px
        left_carpet_x = left_fit_x + margin
        right_carpet_x = right_fit_x - margin

        # 2. Tạo polygon cho hành lang làn đường (Drivable Area)
        pts_left_carpet = np.array([np.transpose(np.vstack([left_carpet_x, plot_y]))])
        pts_right_carpet = np.array([np.flipud(np.transpose(np.vstack([right_carpet_x, plot_y])))])
        pts_carpet = np.hstack((pts_left_carpet, pts_right_carpet))

        overlay = np.zeros_like(frame)
        # Tô màu xanh lá tươi (mô phỏng hệ thống tự lái)
        cv2.fillPoly(overlay, np.int_([pts_carpet]), (0, 235, 60))

        # Vẽ đường biên bám sát vạch kẻ thực tế
        pts_left_line = np.array([np.transpose(np.vstack([left_fit_x, plot_y]))])
        pts_right_line = np.array([np.transpose(np.vstack([right_fit_x, plot_y]))])
        cv2.polylines(overlay, np.int_([pts_left_line]), isClosed=False, color=(0, 235, 255), thickness=8)
        cv2.polylines(overlay, np.int_([pts_right_line]), isClosed=False, color=(255, 255, 255), thickness=8)

        # Trộn màu bán trong suốt với frame gốc (alpha = 0.40)
        vis = cv2.addWeighted(vis, 1.0, overlay, 0.40, 0)

        # 3. Vẽ vạch chỉ thị tâm xe vs tâm làn đường
        cv2.line(vis, (int(car_center_x), int(h * 0.88)), (int(car_center_x), int(h * 0.95)), (0, 0, 255), 4) # Đỏ: Tâm xe
        cv2.line(vis, (int(lane_center_x), int(h * 0.88)), (int(lane_center_x), int(h * 0.95)), (0, 255, 0), 4) # Xanh: Tâm làn

        # 4. Vẽ bảng HUD điều khiển thời gian thực ở góc trên bên trái
        hud_w, hud_h = 560, 150
        hud_bg = vis.copy()
        cv2.rectangle(hud_bg, (20, 20), (20 + hud_w, 20 + hud_h), (20, 20, 20), -1)
        vis = cv2.addWeighted(hud_bg, 0.65, vis, 0.35, 0)

        # Viền neon trang trí cho HUD
        cv2.rectangle(vis, (20, 20), (20 + hud_w, 20 + hud_h), (0, 220, 100), 2)

        # Nội dung chữ HUD
        cv2.putText(vis, "AUTONOMOUS DRIVING - LANE DETECTION", (35, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 255, 120), 2, cv2.LINE_AA)

        # Bán kính cong
        curv_str = f"{curv_rad:.0f} m" if curv_rad < 5000 else "Đoạn thẳng (Straight)"
        cv2.putText(vis, f"Bán kính cong (Curvature): {curv_str}", (35, 78),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)

        # Độ lệch xe
        side = "bên trái" if offset_meters < 0 else "bên phải"
        cv2.putText(vis, f"Độ lệch tâm (Offset):    {abs(offset_meters):.2f}m ({side})", (35, 106),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (240, 240, 240), 1, cv2.LINE_AA)

        # Góc lái & FPS
        color_guidance = (0, 255, 0) if "GIỮ THẲNG" in guidance else (0, 165, 255)
        cv2.putText(vis, f"Hướng lái: {guidance}", (35, 140),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, color_guidance, 2, cv2.LINE_AA)
        cv2.putText(vis, f"FPS: {fps:.1f}", (450, 48),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 255, 255), 2, cv2.LINE_AA)

        return vis

    def process(self, frame: np.ndarray, fps: float = 30.0) -> LaneResult:
        """Xử lý toàn bộ chuỗi nhận diện làn đường trên một khung hình."""
        h, w = frame.shape[:2]

        # 1. Trích xuất vạch kẻ màu (Yellow + White độc lập)
        binary, yellow_mask, white_mask = self.create_color_binary(frame)

        # 2. Cắt theo mặt nạ hình thang ROI
        roi_mask = self.get_trapezoid_roi(h, w)
        yellow_roi = cv2.bitwise_and(yellow_mask, roi_mask)
        white_roi = cv2.bitwise_and(white_mask, roi_mask)
        masked_binary = cv2.bitwise_and(binary, roi_mask)

        # 3. Khớp đa thức riêng biệt cho vạch vàng và vạch trắng
        left_fit, right_fit = self.fit_polynomials(yellow_roi, white_roi, w)

        if left_fit is not None and right_fit is not None:
            lane_center_x, car_center_x, offset_px, offset_m, curv_rad, guidance = self.compute_telemetry(
                left_fit, right_fit, h, w
            )
            annotated = self.draw_lane_corridor(
                frame, left_fit, right_fit, lane_center_x, car_center_x,
                offset_m, curv_rad, guidance, fps
            )
            return LaneResult(
                detected=True,
                left_fit=left_fit,
                right_fit=right_fit,
                lane_center_x=lane_center_x,
                car_center_x=car_center_x,
                offset_px=offset_px,
                offset_meters=offset_m,
                curvature_radius_m=curv_rad,
                steering_guidance=guidance,
                binary_mask=masked_binary,
                annotated_frame=annotated
            )
        else:
            # Trường hợp mất dấu làn đường
            vis = frame.copy()
            cv2.putText(vis, "LANE SEARCHING / LOST", (50, 60),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2)
            return LaneResult(
                detected=False,
                binary_mask=masked_binary,
                annotated_frame=vis
            )

