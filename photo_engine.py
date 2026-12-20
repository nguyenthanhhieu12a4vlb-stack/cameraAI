# -*- coding: utf-8 -*-
"""Photo Engine: hoàn thiện ảnh tĩnh kiểu nhiếp ảnh tính toán (Smart HDR cục bộ, giảm nhiễu, làm nét, màu sắc).

finish_still(img, strength) -> (ảnh, ghi_chú)
  1. Phân tích cảnh: độ sáng, dải tương phản, vùng cháy sáng/tối đen, mức nhiễu.
  2. Tone mapping cục bộ: nâng vùng tối (mặt ngược sáng), nén vùng sáng, giữ chi tiết & độ tương phản.
  3. Cân bằng trắng mềm khi lệch màu rõ, Vibrance (chỉ tăng màu nhạt, không làm cháy màu da).
  4. Giảm nhiễu thích ứng (chỉ khi cần) rồi làm nét theo vùng cạnh (không khuếch đại nhiễu).
"""
import cv2
import numpy as np


def analyze(img):
    h, w = img.shape[:2]
    k = 360.0 / max(h, w)
    small = cv2.resize(img, (max(8, int(w * k)), max(8, int(h * k))), interpolation=cv2.INTER_AREA)
    g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    p = np.percentile(g, [2, 10, 50, 90, 98])
    # nhiễu: độ lệch chuẩn robust (MAD) của thành phần tần số cao ở vùng phẳng
    hp = g.astype(np.float32) - cv2.GaussianBlur(g, (0, 0), 1.2).astype(np.float32)
    grad = cv2.GaussianBlur(np.abs(cv2.Laplacian(g, cv2.CV_32F)), (0, 0), 2.0)
    flat = grad < np.percentile(grad, 40)
    sigma = float(1.4826 * np.median(np.abs(hp[flat]))) if flat.any() else 0.0
    return {
        "mean": float(g.mean()), "p2": float(p[0]), "p10": float(p[1]), "p50": float(p[2]),
        "p90": float(p[3]), "p98": float(p[4]),
        "clip_hi": float((g >= 250).mean()), "clip_lo": float((g <= 4).mean()),
        "noise": sigma,
    }


def _local_tone(L, strength, st):
    """L: float32 0..255. Nén base (tần số thấp), giữ nguyên chi tiết -> HDR cục bộ tự nhiên, không viền sáng."""
    h, w = L.shape
    k = 400.0 / max(h, w)
    sm = cv2.resize(L, (max(8, int(w * k)), max(8, int(h * k))), interpolation=cv2.INTER_AREA)
    # base bảo toàn cạnh mạnh (cửa sổ sáng / mặt người) -> lọc bilateral nhiều lượt, KHÔNG làm mờ thêm
    base_s = sm
    for _ in range(3):
        base_s = cv2.bilateralFilter(base_s, 9, 24, 10)
    base = cv2.resize(base_s, (w, h), interpolation=cv2.INTER_LINEAR)
    base = cv2.GaussianBlur(base, (0, 0), max(1.0, 0.002 * max(h, w)))
    b = np.clip(base, 1.0, 255.0) / 255.0
    dyn = max(0.0, min(1.0, (st["p98"] - st["p2"]) / 255.0))
    dark = max(0.0, min(1.0, (118.0 - st["p50"]) / 118.0))
    backlit = 1.0 if (st["clip_hi"] > 0.04 and st["p50"] < 160) else 0.0
    lift = strength * (0.10 + 0.30 * dark + 0.22 * backlit * dyn)
    comp = strength * (0.10 + 0.20 * min(1.0, st["clip_hi"] * 6.0))
    b2 = np.power(b, 1.0 - lift)                          # nâng vùng tối (gamma < 1)
    # nén vùng sáng-vừa (0.55..0.95), giữ nguyên trắng tuyệt đối để không bị xám
    t = np.clip((b2 - 0.55) / 0.40, 0.0, 1.0)
    b2 = b2 - comp * 0.25 * np.sin(np.pi * t)
    b2 = np.clip(b2, 0, 1) * 255.0
    gain = (b2 + 1.0) / (base + 1.0)
    gain = np.clip(gain, 0.85, 2.0)
    return np.clip(L * gain, 0, 255), (lift > 0.20 or comp > 0.14)


def _soft_awb(img, strength):
    b, g, r = [float(c.mean()) for c in cv2.split(img)]
    m = (b + g + r) / 3.0
    if m < 20 or m > 235:
        return img, False
    gains = np.array([m / max(b, 1.0), m / max(g, 1.0), m / max(r, 1.0)], np.float32)
    dev = float(np.abs(gains - 1.0).max())
    if dev < 0.14:               # chỉ chỉnh khi lệch màu rõ rệt
        return img, False
    gains = 1.0 + (gains - 1.0) * 0.45 * strength
    gains = np.clip(gains, 0.8, 1.25)
    return np.clip(img.astype(np.float32) * gains, 0, 255).astype(np.uint8), True


def _vibrance(img, amount):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV).astype(np.float32)
    s = hsv[..., 1] / 255.0
    h = hsv[..., 0]                                     # 0..180
    # bảo vệ tông da (đỏ-cam, 0..25) để không bị đỏ gắt
    skin = np.exp(-((h - 12.0) ** 2) / (2 * 9.0 ** 2)) * 0.6
    gain = amount * (1.0 - s) * (1.0 - skin)
    hsv[..., 1] = np.clip(hsv[..., 1] * (1.0 + gain), 0, 255)
    return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)


def _denoise(img, sigma, strength):
    """Giảm nhiễu thích ứng: màu (a,b) mạnh, độ sáng (L) vừa phải giữ chi tiết."""
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    amt = min(1.0, max(0.0, (sigma - 1.2) / 5.0)) * strength
    if amt <= 0.02:
        return img
    r = 3 + int(5 * amt)
    a = cv2.bilateralFilter(a, 0, 14 + 20 * amt, r)
    b = cv2.bilateralFilter(b, 0, 14 + 20 * amt, r)
    hl = 2.0 + 7.0 * amt
    if max(h, w) > 1400:                                # NLM trên toàn ảnh quá chậm -> làm trên bản 1400px rồi trộn chi tiết
        k = 1400.0 / max(h, w)
        Ls = cv2.resize(L, (int(w * k), int(h * k)), interpolation=cv2.INTER_AREA)
        Ld = cv2.fastNlMeansDenoising(Ls, None, hl, 5, 15)
        Ld = cv2.resize(Ld, (w, h), interpolation=cv2.INTER_CUBIC)
        # giữ lại một phần chi tiết gốc để ảnh không bị "sáp"
        low = cv2.GaussianBlur(L, (0, 0), 1.6).astype(np.float32)
        det = L.astype(np.float32) - low
        L = np.clip(Ld.astype(np.float32) + det * (0.35 * (1.0 - amt) + 0.15), 0, 255).astype(np.uint8)
    else:
        L = cv2.fastNlMeansDenoising(L, None, hl, 5, 15)
    return cv2.cvtColor(cv2.merge((L, a, b)), cv2.COLOR_LAB2BGR)


def _sharpen(img, sigma, strength, skin_protect=False):
    h, w = img.shape[:2]
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    L, a, b = cv2.split(lab)
    Lf = L.astype(np.float32)
    rad = max(0.9, 0.0011 * max(h, w))
    blur = cv2.GaussianBlur(Lf, (0, 0), rad)
    det = Lf - blur
    noise_pen = 1.0 - min(0.6, max(0.0, (sigma - 2.0) / 8.0))     # nhiễu cao -> làm nét nhẹ hơn
    amount = 0.65 * strength * noise_pen
    th = 3.0 + sigma * 1.2
    mask = np.clip((np.abs(det) - th) / (th * 2.0), 0.0, 1.0)      # chỉ làm nét vùng có cạnh thật
    if skin_protect:
        ycrcb = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb)
        skin = cv2.inRange(ycrcb, np.array([0, 133, 77], np.uint8), np.array([255, 173, 127], np.uint8))
        skin_f = cv2.GaussianBlur(skin, (9, 9), 0).astype(np.float32) / 255.0
        mask = mask * (1.0 - 0.65 * skin_f)
    L2 = np.clip(Lf + det * amount * mask, 0, 255).astype(np.uint8)
    # clarity nhẹ (tương phản vi mô bán kính lớn)
    big = cv2.GaussianBlur(L2.astype(np.float32), (0, 0), max(6.0, 0.012 * max(h, w)))
    L3 = np.clip(L2.astype(np.float32) + (L2.astype(np.float32) - big) * 0.07 * strength, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((L3, a, b)), cv2.COLOR_LAB2BGR)


def finish_still(img, strength=1.0, tone=True, report=True, portrait=False):
    """Trả về (ảnh_đã_hoàn_thiện, ghi_chú). strength 0..1.5."""
    if img is None or strength <= 0:
        return img, ""
    notes = []
    st = analyze(img)
    out = img

    if tone:
        lab = cv2.cvtColor(out, cv2.COLOR_BGR2LAB)
        L, a, b = cv2.split(lab)
        L2, changed = _local_tone(L.astype(np.float32), strength, st)
        if changed:
            notes.append("HDR cục bộ")
            # giữ màu tự nhiên khi nâng sáng: tăng nhẹ sắc độ theo mức nâng
            ratio = (L2 + 1.0) / (L.astype(np.float32) + 1.0)
            boost = np.clip(1.0 + (ratio - 1.0) * 0.35, 0.9, 1.35)
            a = np.clip((a.astype(np.float32) - 128.0) * boost + 128.0, 0, 255).astype(np.uint8)
            b = np.clip((b.astype(np.float32) - 128.0) * boost + 128.0, 0, 255).astype(np.uint8)
        out = cv2.cvtColor(cv2.merge((np.clip(L2, 0, 255).astype(np.uint8), a, b)), cv2.COLOR_LAB2BGR)

    out, awb = _soft_awb(out, strength)
    if awb:
        notes.append("Cân bằng trắng")
    out = _vibrance(out, 0.16 * strength)

    # ước lượng nhiễu SAU khi nâng vùng tối (nhiễu bị khuếch đại ở vùng được nâng sáng)
    sigma = max(st["noise"], analyze(out)["noise"])
    if "HDR cục bộ" in notes:
        sigma = max(sigma, 2.2)
    if sigma > 1.4:
        out = _denoise(out, sigma, strength)
        notes.append("Giảm nhiễu")
    out = _sharpen(out, sigma, strength, skin_protect=portrait)
    return out, " · ".join(notes)
