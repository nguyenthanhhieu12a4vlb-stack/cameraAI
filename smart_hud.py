# -*- coding: utf-8 -*-
"""Tính năng Thông minh AI & HUD: Quét tài liệu khử bóng, Rảnh tay (Tay/Cười), Blink/Blur Check, Magic Eraser, Watermark."""
import time
import cv2
import numpy as np

# Optional EXIF support
try:
    import piexif
    EXIF_AVAILABLE = True
except ImportError:
    EXIF_AVAILABLE = False

GRID_MODES = ["Tắt", "3x3", "4x4", "Tỷ lệ vàng", "Chéo"]
FLASH_MODES = ["Off", "On", "Auto", "Torch"]


def _order_quad(pts):
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1)
    return np.array([
        pts[np.argmin(s)],
        pts[np.argmin(diff)],
        pts[np.argmax(s)],
        pts[np.argmax(diff)],
    ], dtype=np.float32)


def scan_document(img, bw=False):
    """Tự động tìm 4 góc giấy/bảng trắng, cắt phẳng phối cảnh, khử bóng đổ và làm sắc nét chữ."""
    h, w = img.shape[:2]
    ratio = h / 500.0
    small = cv2.resize(img, (max(100, int(w / ratio)), 500), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    edged = cv2.Canny(blur, 50, 160)
    edged = cv2.dilate(edged, np.ones((3, 3), np.uint8), iterations=1)
    cnts, _ = cv2.findContours(edged, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:6]

    doc_cnt = None
    for c in cnts:
        peri = cv2.arcLength(c, True)
        approx = cv2.approxPolyDP(c, 0.025 * peri, True)
        if len(approx) == 4 and cv2.contourArea(approx) > (small.shape[0] * small.shape[1] * 0.14):
            doc_cnt = approx.reshape(4, 2) * ratio
            break

    if doc_cnt is not None:
        rect = _order_quad(doc_cnt)
        tl, tr, br, bl = rect
        mw = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
        mh = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
        if mw > 60 and mh > 60:
            dst = np.array([[0, 0], [mw - 1, 0], [mw - 1, mh - 1], [0, mh - 1]], dtype=np.float32)
            M = cv2.getPerspectiveTransform(rect, dst)
            warped = cv2.warpPerspective(img, M, (mw, mh))
        else:
            warped = img
    else:
        warped = img

    # Khử bóng đèn/bóng tay bằng chia nền hình thái học trên kênh sáng L
    lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    k_sz = max(21, (min(warped.shape[:2]) // 18) | 1)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sz, k_sz))
    bg = cv2.dilate(l, kern)
    bg = cv2.GaussianBlur(bg, (15, 15), 0)
    l_flat = cv2.divide(l, np.maximum(bg, 1), scale=248)
    # Kéo tương phản chữ rõ ràng nhưng giữ màu tự nhiên (giữ mực bút màu/đóng dấu)
    l_flat = np.clip((l_flat.astype(np.float32) - 128.0) * 1.18 + 132.0, 0, 255).astype(np.uint8)
    if bw:
        # Chế độ B&W tăng tương phản chữ cho hóa đơn / tài liệu in
        thr = cv2.adaptiveThreshold(l_flat, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 25, 11)
        return cv2.cvtColor(thr, cv2.COLOR_GRAY2BGR)
    return cv2.cvtColor(cv2.merge((l_flat, a, b)), cv2.COLOR_LAB2BGR)


def save_document_pdf(img, folder, prefix="SCAN"):
    """Xuất tài liệu đã quét ra file PDF bằng Pillow."""
    import os
    from PIL import Image
    os.makedirs(folder, exist_ok=True)
    name = f"{prefix}_{time.strftime('%Y%m%d_%H%M%S')}.pdf"
    path = os.path.join(folder, name)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    Image.fromarray(rgb).save(path, "PDF", resolution=200.0)
    return path


def ocr_document_text(img):
    """Trích xuất văn bản (OCR) từ ảnh tài liệu nếu có pytesseract."""
    try:
        import pytesseract
    except ImportError:
        return False, "Chưa cài pytesseract (pip install pytesseract)"
    try:
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        txt = pytesseract.image_to_string(rgb, lang="vie+eng").strip()
        if not txt:
            txt = pytesseract.image_to_string(rgb).strip()
        return bool(txt), txt or "Không nhận diện được chữ rõ ràng"
    except Exception as e:
        return False, f"Lỗi OCR: {e}"


def check_blur_and_blink(img, ai_vision=None):
    """Kiểm tra rung nhòe (Laplacian) và nhắm mắt (YuNet 5-Landmark) sau khi chụp."""
    warnings = []
    h, w = img.shape[:2]
    small = cv2.resize(img, (320, max(120, int(320 * h / max(1, w)))), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lap = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    if lap < 42.0:
        warnings.append("Ảnh có thể bị rung nhòe")

    if ai_vision is not None:
        try:
            ai_vision.detect_faces(img)
            if ai_vision.check_eyes_closed(img):
                warnings.append("Phát hiện có thể đang nhắm mắt")
        except Exception:
            pass
    return " · ".join(warnings)


def add_watermark(img, text):
    """Chèn Watermark thông số góc dưới trái ảnh kiểu Flagship Camera."""
    if not text:
        return img
    out = img.copy()
    h, w = out.shape[:2]
    scale = max(0.55, min(w, h) / 1150.0)
    thick = max(1, int(scale * 2))
    pos = (int(w * 0.035), int(h * 0.962))
    cv2.putText(out, text, (pos[0] + 2, pos[1] + 2), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), thick + 2, cv2.LINE_AA)
    cv2.putText(out, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (245, 245, 248), thick, cv2.LINE_AA)
    return out


def embed_exif_metadata(img, focal_length_mm=24.0, f_number=1.8, iso=100, exposure_time=0.008, model="PhoneCamera Pro"):
    """
    Nhúng EXIF metadata vào JPEG (tương thích Flagship Camera).
    Trả về bytes JPEG đã có EXIF, hoặc None nếu piexif không khả dụng.
    """
    if not EXIF_AVAILABLE:
        return None
    try:
        import piexif
        import tempfile
        import os
        # Encode image to JPEG bytes first
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        if not ok:
            return None
        
        exif_dict = {
            "0th": {
                piexif.ImageIFD.Make: "PhoneCamera Pro",
                piexif.ImageIFD.Model: model,
                piexif.ImageIFD.Software: "PhoneCamera Pro AI v3",
            },
            "Exif": {
                piexif.ExifIFD.FocalLength: (int(focal_length_mm * 100), 100),
                piexif.ExifIFD.FNumber: (int(f_number * 100), 100),
                piexif.ExifIFD.ISOSpeedRatings: int(iso),
                piexif.ExifIFD.ExposureTime: (int(exposure_time * 1000000), 1000000),
                piexif.ExifIFD.DateTimeOriginal: time.strftime("%Y:%m:%d %H:%M:%S"),
            },
            "GPS": {},
            "1st": {},
            "thumbnail": None,
        }
        exif_bytes = piexif.dump(exif_dict)
        # piexif.insert requires a filename, so write to temp file first
        with tempfile.NamedTemporaryFile(suffix='.jpg', delete=False) as tmp_in:
            tmp_in.write(buf.tobytes())
            tmp_in_path = tmp_in.name
        tmp_out_path = tmp_in_path + '.out.jpg'
        try:
            piexif.insert(exif_bytes, tmp_in_path, tmp_out_path)
            with open(tmp_out_path, 'rb') as f:
                result = f.read()
            return result
        finally:
            try:
                os.unlink(tmp_in_path)
            except Exception:
                pass
            try:
                os.unlink(tmp_out_path)
            except Exception:
                pass
    except Exception:
        return None


def magic_erase(img, mask_u8):
    """AI Magic Eraser đa tầng: kết hợp Navier-Stokes + Telea + tái tạo hạt nhiễu tự nhiên."""
    if mask_u8 is None or not np.any(mask_u8):
        return img
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    dilated = cv2.dilate(mask_u8, k, iterations=1)
    telea = cv2.inpaint(img, dilated, 7, cv2.INPAINT_TELEA)
    ns = cv2.inpaint(img, dilated, 7, cv2.INPAINT_NS)
    blended = cv2.addWeighted(telea, 0.55, ns, 0.45, 0)

    # Bổ sung nhẹ hạt tự nhiên khớp với vùng lân cận để vùng xóa không bị bệt nhựa
    ring = cv2.dilate(dilated, np.ones((15, 15), np.uint8)) - dilated
    if np.any(ring):
        hp = img.astype(np.float32) - cv2.GaussianBlur(img, (0, 0), 1.5).astype(np.float32)
        sigma = float(np.std(hp[ring > 0]))
        if 0.5 < sigma < 14.0:
            noise = np.random.normal(0, sigma * 0.65, img.shape).astype(np.float32)
            m = (cv2.GaussianBlur(dilated, (7, 7), 0).astype(np.float32) / 255.0)[..., None]
            res = img.astype(np.float32) * (1.0 - m) + (blended.astype(np.float32) + noise) * m
            return np.clip(res, 0, 255).astype(np.uint8)
    return blended


class SmartDetector:
    """Nhận diện cử chỉ rảnh tay (Giơ bàn tay Palm ONNX + Nụ cười YuNet)."""

    def __init__(self):
        self._last_trigger = 0.0
        self._palm_n = 0

    def detect_handsfree_trigger(self, img, ai_vision):
        """Trả về 'palm' hoặc 'smile' nếu kích hoạt rảnh tay (cooldown 4.5s), ngược lại ''."""
        if ai_vision is None:
            return ""
        now = time.time()
        if now - self._last_trigger < 4.5:
            return ""
        self._palm_n += 1
        # Quét bàn tay mỗi 2 lượt kiểm tra (nhẹ CPU)
        if self._palm_n % 2 == 1:
            palms = ai_vision.detect_palm(img)
            if palms:
                self._last_trigger = now
                return "palm"
        if ai_vision.is_smiling():
            self._last_trigger = now
            return "smile"
        return ""
