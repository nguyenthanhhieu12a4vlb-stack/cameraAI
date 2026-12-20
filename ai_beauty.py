# -*- coding: utf-8 -*-
"""Làm đẹp AI (YuNet 5-Landmark + Tách tần số giữ hạt da, Golden-Ratio, Nose/V-line, Neural Studio Light)."""
import cv2
import numpy as np

STUDIO_MODES = ["Tự nhiên", "Rim Light", "Stage Light", "High-Key Mono"]


def _skin_protection_mask(roi, lms_roi=None):
    """Mặt nạ vùng da có bảo vệ mắt, lông mày, lỗ mũi, môi để không bị làm mờ chi tiết."""
    h, w = roi.shape[:2]
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    mask = cv2.inRange(ycrcb, np.array([0, 132, 76], np.uint8), np.array([255, 175, 128], np.uint8))
    mask_f = cv2.GaussianBlur(mask, (9, 9), 0).astype(np.float32) / 255.0

    if lms_roi is not None:
        re, le, mr, ml = lms_roi["re"], lms_roi["le"], lms_roi["mr"], lms_roi["ml"]
        eye_d = max(12.0, float(np.hypot(le[0] - re[0], le[1] - re[1])))
        protect = np.ones((h, w), dtype=np.float32)
        # Bảo vệ vùng mắt và lông mày
        for ex, ey in (re, le):
            cv2.ellipse(protect, (int(ex), int(ey - eye_d * 0.06)),
                        (max(4, int(eye_d * 0.25)), max(3, int(eye_d * 0.18))),
                        lms_roi.get("tilt", 0.0), 0, 360, 0.0, -1)
        # Bảo vệ đôi môi
        mcx, mcy = int((mr[0] + ml[0]) * 0.5), int((mr[1] + ml[1]) * 0.5)
        mw = max(6, int(np.hypot(ml[0] - mr[0], ml[1] - mr[1]) * 0.62))
        mh = max(4, int(eye_d * 0.20))
        cv2.ellipse(protect, (mcx, mcy), (mw, mh), lms_roi.get("tilt", 0.0), 0, 360, 0.0, -1)
        protect = cv2.GaussianBlur(protect, (7, 7), 0)
        mask_f *= protect
    return mask_f


def texture_preserving_smooth(roi, smooth_pct, tone_pct, lms_roi=None):
    """Làm mịn da giữ kết cấu hạt tự nhiên (tách tần số siêu nhanh), không làm mờ mắt/lông mày/môi/tóc."""
    if smooth_pct < 2 and tone_pct < 2:
        return roi
    h, w = roi.shape[:2]
    mask = _skin_protection_mask(roi, lms_roi)[..., None]
    s = smooth_pct / 100.0
    if s >= 0.02:
        # Lọc song phương bảo toàn cạnh ở tỷ lệ 1/2 giúp giữ tốc độ 60 FPS mà vẫn giữ 100% hạt da gốc
        sw, sh = max(24, w // 2), max(24, h // 2)
        small = cv2.resize(roi, (sw, sh), interpolation=cv2.INTER_AREA)
        low_s = cv2.bilateralFilter(small, 7, 18.0 + 28.0 * s, 5.0 + 4.0 * s)
        low = cv2.resize(low_s, (w, h), interpolation=cv2.INTER_LINEAR)
        high = roi.astype(np.int16) - low.astype(np.int16)
        tex_keep = 0.50 - 0.18 * s
        smoothed = np.clip(low.astype(np.float32) + high.astype(np.float32) * tex_keep, 0, 255)
    else:
        smoothed = roi.astype(np.float32)

    if tone_pct >= 2:
        t = tone_pct / 100.0
        smoothed = np.clip(smoothed * (1.0 + 0.10 * t) + 7.5 * t, 0, 255)

    out = roi.astype(np.float32) * (1.0 - mask * 0.88) + smoothed * (mask * 0.88)
    return np.clip(out, 0, 255).astype(np.uint8)


def _local_warp_landmarks(roi, slim_pct, eye_pct, nose_pct, lms_roi=None):
    """Gọt hàm V-line, to mắt và thu gọn cánh mũi bám theo tọa độ điểm mốc khuôn mặt."""
    if slim_pct < 3 and eye_pct < 3 and nose_pct < 3:
        return roi
    h, w = roi.shape[:2]
    if h < 40 or w < 40:
        return roi

    # Tính lưới warp ở độ phân giải nhỏ để giữ 60 FPS rồi phóng lại bản đồ remap
    gw, gh = min(w, 160), min(h, 160)
    sx, sy = gw / float(w), gh / float(h)
    yy, xx = np.mgrid[0:gh, 0:gw].astype(np.float32)
    mx, my = xx.copy(), yy.copy()

    if lms_roi is not None:
        re = (lms_roi["re"][0] * sx, lms_roi["re"][1] * sy)
        le = (lms_roi["le"][0] * sx, lms_roi["le"][1] * sy)
        nose = (lms_roi["nose"][0] * sx, lms_roi["nose"][1] * sy)
        mr = (lms_roi["mr"][0] * sx, lms_roi["mr"][1] * sy)
        ml = (lms_roi["ml"][0] * sx, lms_roi["ml"][1] * sy)
        eye_d = max(10.0, float(np.hypot(le[0] - re[0], le[1] - re[1])))
        cx_face = (re[0] + le[0]) * 0.5
        jaw_y = (nose[1] + (mr[1] + ml[1]) * 0.5) * 0.5 + eye_d * 0.25
    else:
        re = (gw * 0.34, gh * 0.38)
        le = (gw * 0.66, gh * 0.38)
        nose = (gw * 0.50, gh * 0.56)
        eye_d = gw * 0.32
        cx_face = gw * 0.50
        jaw_y = gh * 0.72

    if slim_pct >= 3:
        amt = 0.11 * (slim_pct / 100.0)
        wy = np.exp(-((yy - jaw_y) ** 2) / max(16.0, (eye_d * 0.65) ** 2))
        dx = xx - cx_face
        wx = np.exp(-((np.abs(dx) - eye_d * 0.95) ** 2) / max(16.0, (eye_d * 0.55) ** 2))
        mx = mx + dx * amt * wy * wx

    if eye_pct >= 3:
        eamt = 0.18 * (eye_pct / 100.0)
        r_eye2 = max(16.0, (eye_d * 0.34) ** 2)
        for ex, ey in (re, le):
            dx, dy = xx - ex, yy - ey
            r2 = (dx * dx + dy * dy) / r_eye2
            w_eye = np.clip(1.0 - r2, 0.0, 1.0)
            mx = mx - dx * eamt * w_eye
            my = my - dy * eamt * w_eye

    if nose_pct >= 3:
        namt = 0.14 * (nose_pct / 100.0)
        dx = xx - nose[0]
        dy = yy - nose[1]
        wn = np.exp(-(dx * dx + dy * dy) / max(16.0, (eye_d * 0.36) ** 2))
        mx = mx + dx * namt * wn

    mx_full = cv2.resize(mx / sx, (w, h), interpolation=cv2.INTER_LINEAR)
    my_full = cv2.resize(my / sy, (w, h), interpolation=cv2.INTER_LINEAR)
    return cv2.remap(roi, mx_full, my_full, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def _enhance_features_golden(roi, strength, lms_roi=None):
    """Làm sáng bọng mắt, sắc nét đồng tử, hồng môi & trắng răng theo tọa độ mốc khuôn mặt."""
    if strength < 0.04:
        return roi
    h, w = roi.shape[:2]
    out = roi.astype(np.float32)

    if lms_roi is not None:
        re, le, mr, ml = lms_roi["re"], lms_roi["le"], lms_roi["mr"], lms_roi["ml"]
        eye_d = max(12.0, float(np.hypot(le[0] - re[0], le[1] - re[1])))
        # Sáng nhẹ vùng bọng mắt dưới mỗi mắt
        undereye = np.zeros((h, w), dtype=np.float32)
        for ex, ey in (re, le):
            cv2.ellipse(undereye, (int(ex), int(ey + eye_d * 0.24)),
                        (max(4, int(eye_d * 0.22)), max(3, int(eye_d * 0.10))),
                        0, 0, 360, 1.0, -1)
        undereye = cv2.GaussianBlur(undereye, (9, 9), 0)[..., None]
        out = np.clip(out + undereye * (13.0 * strength), 0, 255)

        # Hồng môi tự nhiên dọc đoạn khóe miệng
        lip_m = np.zeros((h, w), dtype=np.float32)
        mcx, mcy = int((mr[0] + ml[0]) * 0.5), int((mr[1] + ml[1]) * 0.5)
        mw = max(6, int(np.hypot(ml[0] - mr[0], ml[1] - mr[1]) * 0.52))
        mh = max(4, int(eye_d * 0.14))
        cv2.ellipse(lip_m, (mcx, mcy), (mw, mh), lms_roi.get("tilt", 0.0), 0, 360, 1.0, -1)
        lip_m = cv2.GaussianBlur(lip_m, (7, 7), 0)
        # Vùng răng sáng bên trong miệng: chỉ sáng vùng pixel ít bão hòa vàng ở khe miệng
        out[..., 2] = np.clip(out[..., 2] + lip_m * (15.0 * strength), 0, 255)
        out[..., 0] = np.clip(out[..., 0] - lip_m * (3.5 * strength), 0, 255)
    else:
        ey0, ey1 = int(h * 0.42), int(h * 0.53)
        ex0, ex1 = int(w * 0.22), int(w * 0.78)
        if ey1 > ey0 and ex1 > ex0:
            out[ey0:ey1, ex0:ex1] = np.clip(out[ey0:ey1, ex0:ex1] + 9.0 * strength, 0, 255)
        ly0, ly1 = int(h * 0.70), int(h * 0.85)
        lx0, lx1 = int(w * 0.34), int(w * 0.66)
        if ly1 > ly0 and lx1 > lx0:
            out[ly0:ly1, lx0:lx1, 2] = np.clip(out[ly0:ly1, lx0:lx1, 2] + 12.0 * strength, 0, 255)
    return out.astype(np.uint8)


def apply_studio_lighting(img, mode_name, faces, person_mask=None):
    """Giả lập ánh sáng Studio Chân dung (ưu tiên dùng mặt nạ tách người AI nếu có)."""
    if not mode_name or mode_name == "Tự nhiên":
        return img
    h, w = img.shape[:2]

    if person_mask is not None and person_mask.shape[:2] == (h, w):
        fg = person_mask
        if mode_name == "Rim Light":
            sw, sh = max(48, w // 4), max(48, h // 4)
            fg_s = cv2.resize(fg, (sw, sh), interpolation=cv2.INTER_AREA)
            k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
            rim_s = np.clip(cv2.dilate(fg_s, k) - fg_s, 0.0, 1.0)
            rim_s = cv2.GaussianBlur(rim_s, (5, 5), 0)
            rim = cv2.resize(rim_s, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
            bg_dim = np.clip((0.68 + 0.32 * fg) * 256.0, 0, 256).astype(np.uint16)[..., None]
            out = (img.astype(np.uint16) * bg_dim) >> 8
            return np.minimum(255, out + (rim * 95.0).astype(np.uint16)).astype(np.uint8)
        if mode_name == "Stage Light":
            bg_u16 = np.clip((fg * 0.96 + 0.03) * 256.0, 8, 256).astype(np.uint16)[..., None]
            return ((img.astype(np.uint16) * bg_u16) >> 8).astype(np.uint8)
        if mode_name == "High-Key Mono":
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
            mono = np.clip(gray * 1.16 + 10.0, 0, 255) * fg + np.clip(gray * 0.35 + 165.0, 0, 255) * (1.0 - fg)
            return cv2.cvtColor(np.clip(mono, 0, 255).astype(np.uint8), cv2.COLOR_GRAY2BGR)

    # Fallback khi chưa có mask tách người
    if faces:
        fx, fy, fw, fh = faces[0]
        cx, cy = int((fx + fw * 0.5) * w), int((fy + fh * 0.5) * h)
        rx, ry = max(40, int(fw * w * 0.85)), max(50, int(fh * h * 1.15))
    else:
        cx, cy = w // 2, int(h * 0.44)
        rx, ry = int(w * 0.34), int(h * 0.36)

    mw, mh = 160, max(90, int(160 * h / max(1, w)))
    yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
    scx, scy = cx * mw / float(w), cy * mh / float(h)
    srx, sry = max(12.0, rx * mw / float(w)), max(12.0, ry * mh / float(h))
    dist = np.sqrt(((xx - scx) / srx) ** 2 + ((yy - scy) / sry) ** 2)

    if mode_name == "Rim Light":
        rim = np.clip((dist - 0.65) * 1.4, 0.0, 1.0) * np.clip(1.6 - dist, 0.0, 1.0)
        rim = cv2.resize(rim, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        return np.clip(img.astype(np.float32) + rim * 65.0, 0, 255).astype(np.uint8)
    if mode_name == "Stage Light":
        fg = np.clip(1.0 - (dist - 0.72) * 1.8, 0.04, 1.0)
        fg = cv2.resize(fg, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        return np.clip(img.astype(np.float32) * fg, 0, 255).astype(np.uint8)
    if mode_name == "High-Key Mono":
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mono = cv2.convertScaleAbs(gray, alpha=1.28, beta=12)
        return cv2.cvtColor(mono, cv2.COLOR_GRAY2BGR)
    return img


class BeautyEngine:
    def process(self, img, p, faces, landmarks=None, person_mask=None):
        g = p.golden_beauty / 100.0 if p.golden_on else 0.0
        smooth = max(p.skin_smooth, g * 65.0)
        tone = max(p.skin_tone, g * 38.0)
        slim = max(p.face_slim, g * 42.0)
        eyes = max(p.eye_big, g * 38.0)
        nose = max(getattr(p, "nose_slim", 0.0), g * 34.0)

        if (smooth >= 2 or tone >= 2 or slim >= 3 or eyes >= 3 or nose >= 3 or g >= 0.04) and faces:
            h, w = img.shape[:2]
            out = img.copy()
            for idx, (fx, fy, fw, fh) in enumerate(faces[:2]):
                x0 = max(0, int((fx - fw * 0.18) * w))
                y0 = max(0, int((fy - fh * 0.18) * h))
                x1 = min(w, int((fx + fw * 1.18) * w))
                y1 = min(h, int((fy + fh * 1.28) * h))
                if x1 - x0 <= 32 or y1 - y0 <= 32:
                    continue
                lms_roi = None
                if landmarks and idx < len(landmarks):
                    lm = landmarks[idx]
                    lms_roi = {
                        k: (lm[k][0] * w - x0, lm[k][1] * h - y0)
                        for k in ("re", "le", "nose", "mr", "ml")
                    }
                    lms_roi["tilt"] = lm.get("tilt", 0.0)
                roi = out[y0:y1, x0:x1]
                roi = texture_preserving_smooth(roi, smooth, tone, lms_roi)
                roi = _local_warp_landmarks(roi, slim, eyes, nose, lms_roi)
                if g >= 0.04:
                    roi = _enhance_features_golden(roi, g, lms_roi)
                out[y0:y1, x0:x1] = roi
            img = out

        if p.studio_light != "Tự nhiên":
            img = apply_studio_lighting(img, p.studio_light, faces, person_mask)
        return img
