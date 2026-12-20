# -*- coding: utf-8 -*-
"""Chụp Sáng tạo: Live Photo (1.5s+1.5s), Phơi sáng kép, Phơi sáng dài (2-10s), Panorama."""
from collections import deque
import os
import threading
import time

import cv2
import numpy as np

from capture_handler import finish_writer, open_writer

# Optional HEIC support for Live Photo
try:
    from pillow_heif import register_heif_opener
    register_heif_opener()
    HEIC_AVAILABLE = True
except ImportError:
    HEIC_AVAILABLE = False

BLEND_MODES = ["Screen", "Multiply", "Overlay"]
LONG_EXP_SECS = [2, 4, 6, 10]


def blend_double_exposure(img1, img2, mode="Screen", alpha=0.55):
    """Hòa trộn Phơi sáng kép giữa ảnh 1 và ảnh 2."""
    h, w = img1.shape[:2]
    if img2.shape[:2] != (h, w):
        img2 = cv2.resize(img2, (w, h))
    a = img1.astype(np.float32) / 255.0
    b = img2.astype(np.float32) / 255.0
    if mode == "Multiply":
        res = a * b
    elif mode == "Overlay":
        res = np.where(a < 0.5, 2.0 * a * b, 1.0 - 2.0 * (1.0 - a) * (1.0 - b))
    else:  # Screen
        res = 1.0 - (1.0 - a) * (1.0 - b)
    out = a * (1.0 - alpha) + res * alpha
    return np.clip(out * 255.0, 0, 255).astype(np.uint8)


class LivePhotoBuffer:
    """Bộ đệm vòng lưu 1.5s trước khi bấm chụp để xuất Motion Photo (.jpg + .mp4)."""

    def __init__(self, sec=1.5, fps=15):
        self.fps = fps
        self._buf = deque(maxlen=max(10, int(sec * fps)))
        self._lock = threading.Lock()
        self._last_t = 0.0

    def push(self, frame):
        if frame is None:
            return
        now = time.time()
        if now - self._last_t < 1.0 / self.fps:
            return
        self._last_t = now
        with self._lock:
            self._buf.append(frame.copy())

    def snapshot(self):
        with self._lock:
            return list(self._buf)


def save_live_photo_clip(pre_frames, get_frame, out_dir, base_name, post_sec=1.5, fps=15):
    """Ghi nối 1.5s trước + 1.5s sau thành file MP4 đi kèm ảnh Live Photo.
    Cũng xuất HEIC nếu pillow-heif khả dụng (Flagship format)."""
    frames = list(pre_frames)
    t_end = time.time() + post_sec
    dt = 1.0 / fps
    while time.time() < t_end:
        f = get_frame()
        if f is not None:
            frames.append(f.copy())
        time.sleep(dt)
    if not frames:
        return None
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, base_name + "_LIVE.mp4")
    h, w = frames[0].shape[:2]
    w, h = w - w % 2, h - h % 2
    try:
        vw, wpath = open_writer(path, fps, (w, h))   # an toàn với đường dẫn có dấu
    except Exception:
        return None
    for fr in frames:
        if fr.shape[:2] != (h, w):
            fr = cv2.resize(fr, (w, h))
        vw.write(fr)
    finish_writer(vw, wpath, path)
    
    # Xuất HEIC key frame (frame giữa) nếu khả dụng
    if HEIC_AVAILABLE:
        try:
            from PIL import Image
            key_idx = len(frames) // 2
            key_frame = frames[key_idx]
            heic_path = os.path.join(out_dir, base_name + "_LIVE.heic")
            img_rgb = cv2.cvtColor(key_frame, cv2.COLOR_BGR2RGB)
            pil_img = Image.fromarray(img_rgb)
            pil_img.save(heic_path, "HEIC", quality=90)
            return (path, heic_path)
        except Exception:
            pass
    return path


class LongExposureSession:
    """Phơi sáng dài giả lập (2-10s): làm mịn dòng nước, kéo vệt đèn, xóa đám đông."""

    def __init__(self, get_frame, duration_s, on_done):
        self.get_frame = get_frame
        self.duration_s = float(duration_s)
        self.on_done = on_done
        self.running = False
        self.progress = 0.0
        self._thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.progress = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    def _run(self):
        t0 = time.time()
        acc = None
        cnt = 0
        while self.running and (time.time() - t0) < self.duration_s:
            f = self.get_frame()
            if f is not None:
                if acc is None:
                    acc = f.astype(np.float32)
                else:
                    if f.shape[:2] != acc.shape[:2]:
                        f = cv2.resize(f, (acc.shape[1], acc.shape[0]))
                    acc += f.astype(np.float32)
                cnt += 1
            self.progress = min(1.0, (time.time() - t0) / self.duration_s)
            time.sleep(0.04)
        self.running = False
        out = np.clip(acc / max(1, cnt), 0, 255).astype(np.uint8) if acc is not None else None
        if self.on_done:
            self.on_done(out)


class PanoramaSession:
    """Chụp toàn cảnh thông minh (Guided Panorama)."""

    def __init__(self):
        self.frames = []
        self.active = False

    def start(self):
        self.frames = []
        self.active = True

    def add_frame(self, frame):
        if not self.active or frame is None:
            return 0
        self.frames.append(frame.copy())
        return len(self.frames)

    def finish(self):
        self.active = False
        if len(self.frames) < 2:
            return self.frames[0] if self.frames else None
        try:
            stitcher = cv2.Stitcher_create(cv2.Stitcher_PANORAMA)
            status, pano = stitcher.stitch(self.frames)
            if status == cv2.Stitcher_OK and pano is not None:
                return pano
        except Exception:
            pass
        # Fallback ghép ngang nhanh nếu cảnh ít chi tiết
        h = min(f.shape[0] for f in self.frames)
        resized = [cv2.resize(f, (int(f.shape[1] * h / f.shape[0]), h)) for f in self.frames]
        return np.hstack(resized)
