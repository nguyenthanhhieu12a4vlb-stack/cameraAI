# -*- coding: utf-8 -*-
"""Pro HUD: Live RGB Histogram, Zebra Stripes (cháy sáng), Focus Peaking (viền nét)."""
import cv2
import numpy as np


def render_histogram_img(frame, w=120, h=48):
    """Tạo ảnh RGB/Luma Histogram thu gọn (BGR) kiểu Flagship có nền mờ và vùng tô."""
    small = cv2.resize(frame, (120, 90), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((h, w, 3), dtype=np.uint8)
    canvas[:] = (22, 22, 28)
    # Vùng tô luma mờ phía sau giống Pro RAW HUD
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    lhist = cv2.calcHist([gray], [0], None, [w], [0, 256]).ravel()
    lm = lhist.max()
    if lm > 0:
        lhist = (lhist / lm * (h - 7)).astype(np.int32)
        poly = np.vstack([
            [[0, h - 2]],
            np.column_stack([np.arange(w, dtype=np.int32), h - 2 - lhist]),
            [[w - 1, h - 2]],
        ]).astype(np.int32)
        cv2.fillPoly(canvas, [poly], (68, 68, 76))
    colors = ((255, 115, 85), (95, 235, 125), (85, 115, 255))  # B, G, R
    for ch, col in enumerate(colors):
        hist = cv2.calcHist([small], [ch], None, [w], [0, 256]).ravel()
        m = hist.max()
        if m > 0:
            hist = (hist / m * (h - 7)).astype(np.int32)
        pts = np.column_stack([np.arange(w, dtype=np.int32), h - 2 - hist]).reshape((-1, 1, 2))
        cv2.polylines(canvas, [pts], False, col, 1, cv2.LINE_AA)
    cv2.rectangle(canvas, (0, 0), (w - 1, h - 1), (86, 86, 96), 1)
    return canvas


def apply_zebra_preview(img, thresh=244):
    """Vẽ sọc Zebra lên vùng cháy sáng trên bản preview."""
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = gray >= thresh
    if not np.any(mask):
        return img
    out = img.copy()
    yy, xx = np.ogrid[:h, :w]
    stripes = ((xx + yy) // 6) % 2 == 0
    zmask = mask & stripes
    out[zmask] = (40, 210, 255)
    return out


def apply_focus_peaking_preview(img, thresh=55, color=(55, 75, 255)):
    """Tô viền đỏ (chuẩn máy ảnh Pro RAW) lên vùng đang lấy nét sắc nét trên bản preview."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_16S, ksize=3))
    mask = lap > thresh
    if not np.any(mask):
        return img
    out = img.copy()
    out[mask] = color
    return out
