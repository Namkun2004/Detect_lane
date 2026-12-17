# Hướng Dẫn Kiểm Thử Thực Tế (OpenCV Line Follower Test Suite)

Thư mục này cung cấp trọn bộ công cụ để bạn **kiểm thử, căn chỉnh và đánh giá** thuật toán thị giác máy tính OpenCV trên video thực tế (quay bằng điện thoại hoặc camera xe robot) **mà không cần huấn luyện bất kỳ mô hình AI nào**.

---

## 🚀 Quy Trình 3 Bước Kiểm Thử Video Thực Tế

```mermaid
flowchart LR
    A["Bước 1: Quay video<br/>(Điện thoại / Camera USB)"] --> B["Bước 2: Căn chỉnh GUI<br/>(tune_gui.py & lưu JSON)"]
    B --> C["Bước 3: Chạy test & Báo cáo<br/>(run_real_test.py)"]
```

---

### Bước 1: Chuẩn Bị Video Thực Tế

Bạn có 2 cách để lấy video thực tế:

* **Cách A - Quay bằng điện thoại:**
  1. Cầm điện thoại nghiêng một góc khoảng **45° – 60°** hướng xuống sàn nhà (mô phỏng đúng góc nhìn của camera gắn trên đầu xe robot).
  2. Đi bộ chậm men theo vạch kẻ đường/dây trong 10 đến 30 giây (đi qua cả đoạn thẳng và khúc cua).
  3. Chép video vào thư mục `data/` của dự án (ví dụ: `data/my_real_video.mp4`).

* **Cách B - Quay trực tiếp bằng Webcam/Camera USB kết nối máy tính:**
  ```bash
  python opencv_test/record_camera.py --camera 0 --out data/my_real_video.mp4
  ```
  *(Nhấn phím `SPACE` để Bắt đầu/Tạm dừng ghi, nhấn `q` để hoàn tất).*

---

### Bước 2: Căn Chỉnh Tham Số Trực Quan Bằng GUI (`tune_gui.py`)

Do sàn nhà thực tế có ánh sáng, màu gạch và độ bóng khác nhau, bạn dùng công cụ GUI này để kéo thanh trượt trực tiếp trên video thực tế:

```bash
python opencv_test/tune_gui.py --input data/my_real_video.mp4 --save config_real.json
```

#### Phím tắt trên màn hình:
* **`SPACE`**: Tạm dừng (Pause) tại frame khó (ví dụ đoạn có bóng đổ hoặc khúc cua gắt) để căn chỉnh.
* **`a` / `d`**: Lùi / Tiến từng khung hình khi đang tạm dừng.
* **`s`**: **LƯU TOÀN BỘ CẤU HÌNH VÀO FILE `config_real.json`**.
* **`q`** hoặc **`ESC`**: Thoát chương trình.

#### Các tham số cần chú ý khi kéo thanh trượt:
1. **`Method` (0: Otsu | 1: Adaptive | 2: HSV):**
   * **Otsu (0):** Tốt nhất khi ánh sáng đều, vạch đen rõ trên nền trắng.
   * **Adaptive (1):** Tốt nhất khi có **bóng đổ loang lổ** hoặc ánh sáng không đều.
   * **HSV (2):** Tốt nhất khi vạch/dây có màu sắc đặc trưng (đỏ, vàng, xanh dương...).
2. **`ROI Top / Bottom`:** Cắt lấy vùng mặt sàn phía trước mũi xe (thường từ 60% đến 90% chiều cao ảnh) để loại bỏ trần nhà và tường.
3. **`Invert Binary`:**
   * Bật `1`: Nếu line **tối màu** trên nền sàn **sáng màu**.
   * Bật `0`: Nếu line **sáng màu** (ví dụ băng keo trắng) trên nền gạch **tối**.

---

### Bước 3: Chạy Kiểm Thử Tự Động & Xem Báo Cáo (`run_real_test.py`)

Sau khi đã lưu file `config_real.json` ở Bước 2, bạn chạy lệnh sau để hệ thống tự động quét toàn bộ video:

```bash
python opencv_test/run_real_test.py --input data/my_real_video.mp4 --config config_real.json
```

*(Nếu muốn xem dạng lưới 4 màn hình trực quan Debug, thêm cờ `--stack-debug`)*:
```bash
python opencv_test/run_real_test.py --input data/my_real_video.mp4 --config config_real.json --stack-debug
```

#### Kết quả tự động xuất ra thư mục `out/real_test/`:
1. **Video kết quả có HUD đồ họa:** `out/real_test/my_real_video_annotated.mp4` (hiển thị tâm bám, mũi tên sai số, FPS).
2. **Báo cáo chất lượng Markdown:** `out/real_test/my_real_video_report.md` (đánh giá Tỷ lệ bám vạch %, thống kê số frame bị mất dấu, chỉ rõ các đoạn bị trượt line).
3. **File dữ liệu đo lường:** `out/real_test/my_real_video_metrics.csv`.

---

## 💡 Kinh Nghiệm Xử Lý Các Tình Huống Thực Tế

| Hiện tượng thực tế | Nguyên nhân | Cách khắc phục trên `tune_gui.py` |
| :--- | :--- | :--- |
| **Sàn gạch men phản chiếu bóng đèn tuýp** | Vết lóa trắng bị nhầm thành vạch | Dùng `Method = adaptive` hoặc tăng `Min Area` để lọc vết lóa nhỏ. |
| **Bóng người/thân xe in lên line** | Thuật toán Otsu bị kéo lệch ngưỡng | Chuyển sang `Method = adaptive` (chỉnh `Adp BlockSize` lên 25-35, `Adp C` khoảng 5-10). |
| **Line có màu (đỏ, xanh, vàng)** | Ảnh mức xám Grayscale không phân biệt được | Chuyển sang `Method = hsv`, kéo các dải `HSV H/S/V Min/Max` bao phủ đúng màu của dây. |
| **Vào cua gắt bị mất vạch** | Vạch chạy ra ngoài phạm vi quan sát | Kéo `ROI Left` về 0% và `ROI Right` lên 100% để mở rộng tầm nhìn ngang. |
| **Vạch bị đứt đoạn** | Băng keo mòn hoặc đường kẻ đứt nét | Code tự động áp dụng `morph_close` để nối liền các đốm đứt đoạn. |

