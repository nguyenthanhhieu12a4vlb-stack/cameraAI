# Hướng dẫn Build File APK — Phone Camera Pro AI (Kivy + Buildozer)

Thư mục này là phiên bản **Android APK (Kivy)** đã được đóng gói sẵn cùng toàn bộ lõi xử lý AI & **chống rung 3 trục Action Mode (X, Y + Roll)** kiểu iPhone.

## Cách 1: Build APK tự động trên GitHub Actions (Khuyên dùng — Không cần cài Linux)
1. Tạo 1 repository mới trên [GitHub](https://github.com/new) (ví dụ: `phone-camera-pro-ai`).
2. Upload **toàn bộ nội dung thư mục `PhoneCamera_Android_APK`** (bao gồm cả thư mục ẩn `.github/workflows/build_apk.yml` và `buildozer.spec`) lên branch `main`.
3. Vào tab **Actions** trên GitHub → chọn workflow **Build Android APK** → chờ khoảng 15–25 phút.
4. Khi hoàn tất (dấu tích xanh), cuộn xuống mục **Artifacts** → tải **`PhoneCameraProAI-apk`**, giải nén để lấy file `.apk` và cài lên điện thoại Android.

## Cách 2: Build trực tiếp bằng WSL Ubuntu trên Windows
```bash
sudo apt-get update
sudo apt-get install -y git zip unzip openjdk-17-jdk autoconf libtool pkg-config zlib1g-dev libncurses5-dev libncursesw5-dev libtinfo5 cmake libffi-dev libssl-dev ccache
pip install buildozer cython==0.29.36
cd "/mnt/d/dự án nhỏ/PhoneCamera_PhoneUI_v3/PhoneCamera_Android_APK"
buildozer -v android debug
```
File APK sẽ xuất hiện trong thư mục `bin/`.

## Tính năng nổi bật trong bản APK
- **Chống rung 3 trục (X, Y + Góc nghiêng Roll) — Action Mode mặc định BẬT**: Bấm nút **`EIS ACT`** trên thanh trên để chuyển đổi nhanh `EIS ACT` (mạnh nhất, kiểu iPhone Action Mode) → `EIS Std` (chuẩn mượt) → `EIS Tắt`.
- **Chống rung ảnh chụp đa khung hình (`stabilize_photo_burst`)**: Tự động lấy nét nhất làm gốc, căn chỉnh và khử rung/nhiễu cho ảnh sắc nét.
- **Đầy đủ 7 chế độ Mobile**: `Ảnh`, `Chân dung` (Depth Control), `Đêm` (Night Stacking), `Đường phố` (`35mm • F2.0`, Snap Focus, B&W), `Thiên văn` (Astro Stacking), `Pro` (Hist/Zebra/Peaking đỏ + Sáng/Tương phản/Bão hòa), `Quét TL` (`B&W` / **Xuất PDF**).
- **Photographic Styles 2D**: Preset (`Standard`, `Cool Rose`, `Warm Gold`, `Dramatic`, `Natural`) + thanh trượt `Tone`, `Color`, `Cường độ %`.
- **Cài đặt & Thư viện**: Watermark, Tối ưu AI, 7 bộ lọc màu LUT, xem lại ảnh đã chụp.
