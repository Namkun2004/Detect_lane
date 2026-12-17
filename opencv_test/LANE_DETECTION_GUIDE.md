# Hệ Thống Nhận Diện Làn Đường Xe Ô Tô Tự Hành (Autonomous Vehicle Lane Detection)

Hệ thống được thiết kế dành riêng cho bài toán xe ô tô tự lái (Self-Driving Car Lane Keeping / Centering), giải quyết bài toán phức tạp hơn nhiều so với việc chỉ dò 1 vạch đơn trắng/đen.

---

## 🎯 So Sánh Giữa 2 Bài Toán

| Tiêu chí | Dò vạch đơn truyền thống (Line Following) | Nhận diện làn đường tự hành (Lane Detection) |
| :--- | :--- | :--- |
| **Đối tượng nhận diện** | 1 vạch kẻ duy nhất (thường là vạch đen trên sàn trắng của robot nhỏ) | **Cả 2 vạch biên**: Vạch kép vàng (tim đường trái) + Vạch trắng (rìa đường phải) |
| **Vùng an toàn (Drivable Corridor)** | Không có | **Tô phủ thảm màu xanh lá (Green Polygon)** giữa 2 vạch đường cho xe chạy |
| **Dạng đường** | Đường thẳng hoặc cua nhẹ, không xét phối cảnh | **Phối cảnh xa gần 3D (Perspective)**: Đường thu hẹp dần về điểm tụ chân trời |
| **Mô hình toán học** | Tìm tâm (Moments / Centroid) | **Khớp đường cong đa thức bậc 2:** $x = Ay^2 + By + C$ cho từng vạch |
| **Chỉ số điều khiển (Telemetry)** | Sai số lệch tâm $e = cx - \text{target}$ | • Độ lệch tâm làn tính bằng mét ($m$)<br/>• Bán kính cong đoạn đường ($R_{curve}$)<br/>• Hướng đánh lái khuyến nghị (Steering Guidance) |

---

## 🔬 Sơ Đồ Kiến Trúc Pipeline Xử Lý

```mermaid
flowchart TD
    A["Camera Xe / Video Đầu Vào"] --> B["1. Lọc màu kết hợp<br/>(HSV Vàng + Gray/HLS Trắng)"]
    B --> C["2. Cắt vùng hình thang ROI<br/>(Trapezoid Road Region)"]
    C --> D["3. Tách tập điểm 2 bên vạch<br/>(Left Line & Right Line)"]
    D --> E["4. Khớp đa thức bậc 2<br/>x = A*y² + B*y + C"]
    E --> F["5. Bộ lọc làm mượt Moving Average<br/>(Chống giật khi gặp vạch đứt nét)"]
    F --> G["6. Trải thảm xanh lá Drivable Corridor<br/>(cv2.fillPoly + Alpha Blending)"]
    G --> H["7. Tính toán Telemetry<br/>(Offset cm/m, Bán kính cong, Góc lái)"]
```

---

## 💻 Hướng Dẫn Sử Dụng Trong `opencv_test/`

### 1. Chạy trên video đường bộ (Mặc định video Utah Byway):
```bash
python opencv_test/run_lane_detection.py
```

### 2. Xem trực tiếp thời gian thực trên màn hình:
```bash
python opencv_test/run_lane_detection.py --display
```
* **`SPACE`**: Tạm dừng (Pause) / Chạy tiếp (Play).
* **`q`** hoặc **`ESC`**: Dừng và lưu video.

### 3. Bật chế độ hiển thị Debug (Kèm cửa sổ con hiển thị mặt nạ nhị phân):
```bash
python opencv_test/run_lane_detection.py --display --debug-view
```

### 4. Chạy trực tiếp từ Webcam / Camera USB gắn trên đầu xe thật:
```bash
python opencv_test/run_lane_detection.py --camera 0 --display
```

---

## 📈 Kết Quả Xuất Ra
* **Video thành phẩm AR Lane:** `out/lane_detection_utah.mp4`
* **File dữ liệu đo lường Telemetry:** `out/lane_telemetry.csv` (ghi lại độ lệch tâm mét, bán kính cong và hướng lái theo từng mili-giây).

