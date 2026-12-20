# -*- coding: utf-8 -*-
"""Xử lý màu & hình ảnh nâng cao: Trilinear 3D LUT (.cube), Bộ lọc Flagship, Night Stacking, Multi-Frame HDR, AEB."""
import os
import cv2
import numpy as np

BUILTIN_LUTS = ["Gốc", "Sống động", "Điện ảnh", "Leica", "Nhật Bản", "Phim Kodak", "Đen trắng"]


def load_cube_lut(path):
    """Đọc file .cube (3D LUT) trả về (size, array uint8 shape (N,N,N,3) BGR)."""
    size = 0
    rows = []
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            s = line.strip()
            if not s or s.startswith("#") or s.startswith("TITLE") or s.startswith("DOMAIN"):
                continue
            if s.startswith("LUT_3D_SIZE"):
                size = int(s.split()[1])
                continue
            parts = s.split()
            if len(parts) == 3:
                try:
                    rows.append([float(parts[0]), float(parts[1]), float(parts[2])])
                except ValueError:
                    pass
    if size <= 1 or len(rows) != size ** 3:
        raise ValueError("File .cube không hợp lệ")
    arr = np.array(rows, dtype=np.float32).reshape((size, size, size, 3))
    arr_bgr = arr[..., ::-1]  # RGB -> BGR
    return size, np.clip(arr_bgr * 255.0, 0, 255).astype(np.uint8)


def apply_3d_lut(img, size, lut_bgr):
    """Áp 3D LUT nội suy tam tuyến tính (Trilinear) không bị bệt dải màu trời/da."""
    scale = (size - 1) / 255.0
    fb = img[..., 0].astype(np.float32) * scale
    fg = img[..., 1].astype(np.float32) * scale
    fr = img[..., 2].astype(np.float32) * scale

    b0 = np.clip(np.floor(fb).astype(np.int32), 0, size - 2)
    g0 = np.clip(np.floor(fg).astype(np.int32), 0, size - 2)
    r0 = np.clip(np.floor(fr).astype(np.int32), 0, size - 2)
    db = (fb - b0)[..., None]
    dg = (fg - g0)[..., None]
    dr = (fr - r0)[..., None]

    c000 = lut_bgr[b0, g0, r0].astype(np.float32)
    c100 = lut_bgr[b0 + 1, g0, r0].astype(np.float32)
    c010 = lut_bgr[b0, g0 + 1, r0].astype(np.float32)
    c110 = lut_bgr[b0 + 1, g0 + 1, r0].astype(np.float32)
    c001 = lut_bgr[b0, g0, r0 + 1].astype(np.float32)
    c101 = lut_bgr[b0 + 1, g0, r0 + 1].astype(np.float32)
    c011 = lut_bgr[b0, g0 + 1, r0 + 1].astype(np.float32)
    c111 = lut_bgr[b0 + 1, g0 + 1, r0 + 1].astype(np.float32)

    c00 = c000 * (1.0 - db) + c100 * db
    c10 = c010 * (1.0 - db) + c110 * db
    c01 = c001 * (1.0 - db) + c101 * db
    c11 = c011 * (1.0 - db) + c111 * db
    c0 = c00 * (1.0 - dg) + c10 * dg
    c1 = c01 * (1.0 - dg) + c11 * dg
    return np.clip(c0 * (1.0 - dr) + c1 * dr, 0, 255).astype(np.uint8)


def apply_builtin_look(img, name):
    """Bộ lọc màu Flagship tốc độ cao."""
    if not name or name == "Gốc":
        return img
    if name == "Đen trắng":
        # Monochrome Leica có độ sâu tương phản & nổi hạt mịn
        g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        g = cv2.convertScaleAbs(g, alpha=1.22, beta=-12)
        return cv2.cvtColor(g, cv2.COLOR_GRAY2BGR)
    if name == "Sống động":
        # Phong cách iPhone Photographic Style Vibrant
        hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * 1.24, 0, 255)
        hsv[..., 2] = np.clip(hsv[..., 2] * 1.05, 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    if name == "Leica":
        # Leica Vibrant/Contrast: bóng tối sâu, màu ấm trung tính, nổi khối
        out = img.astype(np.float32)
        x = out / 255.0
        # S-curve nhẹ giữ highlight
        s_curve = np.clip(x + 0.08 * np.sin(2.0 * np.pi * x - np.pi), 0.0, 1.0)
        out = s_curve * 255.0
        out[..., 0] = np.clip(out[..., 0] * 0.96, 0, 255)
        out[..., 2] = np.clip(out[..., 2] * 1.04, 0, 255)
        return out.astype(np.uint8)
    if name == "Điện ảnh":
        # Teal & Orange điện ảnh
        out = img.astype(np.int16)
        b, g, r = out[..., 0], out[..., 1], out[..., 2]
        luma = (r + g + b) // 3
        dark = luma < 112
        b[dark] = np.clip(b[dark] + 16, 0, 255)
        g[dark] = np.clip(g[dark] + 5, 0, 255)
        r[~dark] = np.clip(r[~dark] + 14, 0, 255)
        return cv2.convertScaleAbs(out.astype(np.uint8), alpha=1.10, beta=-6)
    if name == "Nhật Bản":
        # Tông sáng dịu nhẹ, xanh trời trong, giảm gắt bão hòa
        out = cv2.convertScaleAbs(img, alpha=0.94, beta=14)
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] *= 0.84
        out = cv2.cvtColor(np.clip(hsv, 0, 255).astype(np.uint8), cv2.COLOR_HSV2BGR)
        out[..., 0] = np.clip(out[..., 0].astype(np.int16) + 10, 0, 255).astype(np.uint8)
        return out
    if name == "Phim Kodak":
        sepia = cv2.transform(img, np.array([[0.131, 0.534, 0.272],
                                             [0.168, 0.686, 0.349],
                                             [0.189, 0.769, 0.393]], dtype=np.float32))
        sepia = np.clip(sepia, 0, 255).astype(np.uint8)
        warm = cv2.addWeighted(img, 0.58, sepia, 0.42, 4)
        # Vùng đen nâng nhẹ kiểu phim nhựa Kodak Portra
        return np.clip(warm.astype(np.int16) + 6, 8, 252).astype(np.uint8)
    return img


def apply_color_recipe(img, temp=0.0, tint=0.0, grain=0.0):
    """Áp nhiệt độ màu, sắc độ và hạt phim Grain."""
    if abs(temp) >= 1.0 or abs(tint) >= 1.0:
        b, g, r = cv2.split(img.astype(np.int16))
        r = np.clip(r + int(temp * 0.7), 0, 255)
        b = np.clip(b - int(temp * 0.7), 0, 255)
        g = np.clip(g + int(tint * 0.6), 0, 255)
        img = cv2.merge([b, g, r]).astype(np.uint8)
    if grain >= 2.0:
        h, w = img.shape[:2]
        gh, gw = max(32, h // 4), max(32, w // 4)
        noise = np.random.normal(0, grain * 0.22, (gh, gw, 1)).astype(np.int16)
        noise = cv2.resize(noise, (w, h), interpolation=cv2.INTER_NEAREST)
        if noise.ndim == 2:
            noise = noise[..., None]
        img = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return img


def smart_hdr(img):
    """Smart HDR cân bằng vùng sáng/tối gắt khi ngược sáng."""
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.2, tileGridSize=(8, 8))
    cl = clahe.apply(l)
    merged = cv2.merge((cl, a, b))
    hdr = cv2.cvtColor(merged, cv2.COLOR_LAB2BGR)
    return cv2.addWeighted(img, 0.35, hdr, 0.65, 0)


def _align_frames(frames):
    """Căn chỉnh đa khung hình bằng phaseCorrelate khử dịch chuyển tay."""
    ref = frames[0]
    h, w = ref.shape[:2]
    scale = min(1.0, 320.0 / max(1, w))
    sw, sh = max(32, int(w * scale)), max(32, int(h * scale))
    ref_g = cv2.cvtColor(cv2.resize(ref, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32)

    aligned = [ref]
    for f in frames[1:]:
        if f.shape[:2] != (h, w):
            f = cv2.resize(f, (w, h))
        cur_g = cv2.cvtColor(cv2.resize(f, (sw, sh)), cv2.COLOR_BGR2GRAY).astype(np.float32)
        try:
            (dx, dy), resp = cv2.phaseCorrelate(ref_g, cur_g)
            if resp > 0.15 and abs(dx) < sw * 0.15 and abs(dy) < sh * 0.15:
                M = np.float32([[1, 0, -dx / scale], [0, 1, -dy / scale]])
                f = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        except Exception:
            pass
        aligned.append(f)
    return aligned


def night_stack(frames):
    """Chụp đêm đa khung hình (căn chỉnh + gộp chống bóng ma + giảm nhiễu + phục hồi sáng)."""
    if not frames:
        return None
    aligned = _align_frames(frames)
    ref = aligned[0].astype(np.float32)
    acc = ref.copy()
    w_sum = np.ones(ref.shape[:2], dtype=np.float32)

    # Trọng số chống bóng ma (Ghost Rejection): giảm trọng số điểm ảnh lệch nhiều so với khung chuẩn
    for f in aligned[1:]:
        ff = f.astype(np.float32)
        diff = np.mean(np.abs(ff - ref), axis=2)
        w = np.exp(-(diff * diff) / (2.0 * 28.0 * 28.0)).astype(np.float32)
        acc += ff * w[..., None]
        w_sum += w

    avg = np.clip(acc / np.maximum(w_sum[..., None], 1.0), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(avg, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    l = cv2.createCLAHE(clipLimit=2.6, tileGridSize=(8, 8)).apply(l)
    out = cv2.cvtColor(cv2.merge((l, a, b)), cv2.COLOR_LAB2BGR)
    h, w = out.shape[:2]
    if max(h, w) > 1400:
        k = 1400.0 / max(h, w)
        sm = cv2.resize(out, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        den = cv2.fastNlMeansDenoisingColored(sm, None, 5, 5, 7, 15)
        return cv2.resize(den, (w, h), interpolation=cv2.INTER_CUBIC)
    return cv2.fastNlMeansDenoisingColored(out, None, 5, 5, 7, 15)


def make_aeb_brackets(img):
    """Tạo 3 mức phơi sáng AEB: -1.0 EV, 0 EV, +1.0 EV dùng đường cong gamma thực tế."""
    x = np.arange(256, dtype=np.float32) / 255.0
    lut_m1 = np.clip(np.power(x, 1.55) * 255.0, 0, 255).astype(np.uint8)
    lut_p1 = np.clip(np.power(x, 0.65) * 255.0, 0, 255).astype(np.uint8)
    return [("-1EV", cv2.LUT(img, lut_m1)), ("0EV", img.copy()), ("+1EV", cv2.LUT(img, lut_p1))]


class ColorEngine:
    def __init__(self):
        self.cube_path = None
        self.cube_size = 0
        self.cube_lut = None

    def load_cube(self, path):
        sz, lut = load_cube_lut(path)
        self.cube_path = path
        self.cube_size = sz
        self.cube_lut = lut
        return os.path.basename(path)

    def clear_cube(self):
        self.cube_path = None
        self.cube_size = 0
        self.cube_lut = None

    def process(self, img, p):
        if p.hdr_on:
            img = smart_hdr(img)
        if self.cube_lut is not None and p.lut_name == "Custom .cube":
            img = apply_3d_lut(img, self.cube_size, self.cube_lut)
        elif p.lut_name != "Gốc":
            img = apply_builtin_look(img, p.lut_name)
        img = apply_color_recipe(img, p.temp, p.tint, p.grain)
        return img
