# -*- coding: utf-8 -*-
"""Chống rung đa tầng (Ring Buffer ZSL + Laplacian), Action 1/500s, Tỷ lệ khung hình, Burst & Intervalometer."""
from collections import deque
import os
import threading
import time

import cv2
import numpy as np

ASPECT_OPTS = ["Full", "4:3", "16:9", "1:1"]
TIMER_OPTS = [0, 3, 5, 10]
INTERVAL_COUNTS = [5, 10, 20, 50]
INTERVAL_SECS = [2, 3, 5, 10]


class FrameRingBuffer:
    """Bộ đệm vòng (ZSL) lưu N frame gần nhất để chọn frame sắc nét nhất khi chụp."""

    def __init__(self, maxlen=5):
        self._buf = deque(maxlen=maxlen)
        self._lock = threading.Lock()

    def push(self, frame):
        if frame is None:
            return
        with self._lock:
            self._buf.append(frame)

    def clear(self):
        with self._lock:
            self._buf.clear()

    def snapshot(self):
        with self._lock:
            return list(self._buf)


def sharpness_score(img):
    """Đo độ nét biên cạnh bằng phương sai Laplacian trên ảnh thu nhỏ."""
    h, w = img.shape[:2]
    tw = 320
    th = max(120, int(tw * h / max(1, w)))
    small = cv2.resize(img, (tw, th), interpolation=cv2.INTER_AREA)
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def select_sharpest_frame(frames):
    """Chọn khung hình sắc nét nhất từ Ring Buffer (khử nhòe rung tay)."""
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    best = frames[-1]
    best_s = -1.0
    for f in frames:
        s = sharpness_score(f)
        if s > best_s:
            best_s = s
            best = f
    return best


def crop_aspect(img, ratio_name):
    """Cắt ảnh theo tỷ lệ khung hình 4:3, 16:9, 1:1 hoặc giữ nguyên (Full)."""
    if not ratio_name or ratio_name == "Full":
        return img
    h, w = img.shape[:2]
    portrait = h >= w
    if ratio_name == "1:1":
        tgt = 1.0
    elif ratio_name == "4:3":
        tgt = (3.0 / 4.0) if portrait else (4.0 / 3.0)
    elif ratio_name == "16:9":
        tgt = (9.0 / 16.0) if portrait else (16.0 / 9.0)
    else:
        return img

    cur = w / float(h)
    if abs(cur - tgt) < 0.01:
        return img
    if cur > tgt:
        nw = max(16, int(h * tgt))
        x0 = (w - nw) // 2
        return img[:, x0:x0 + nw]
    nh = max(16, int(w / tgt))
    y0 = (h - nh) // 2
    return img[y0:y0 + nh, :]


class BurstSession:
    """Chụp liên thanh tốc độ cao (10-20 ảnh/giây) khi nhấn giữ nút chụp."""

    def __init__(self, get_frame, out_dir, aspect, on_done, max_fps=15):
        self.get_frame = get_frame
        self.out_dir = out_dir
        self.aspect = aspect
        self.on_done = on_done
        self.delay = 1.0 / max(1, max_fps)
        self.running = False
        self.count = 0
        self.last_img = None
        self.last_path = None
        self._thread = None

    def start(self):
        if self.running:
            return
        self.running = True
        self.count = 0
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self):
        self.running = False

    def _run(self):
        stamp = time.strftime("%Y%m%d_%H%M%S")
        os.makedirs(self.out_dir, exist_ok=True)
        prev_id = None
        while self.running:
            t0 = time.time()
            f = self.get_frame()
            if f is not None and id(f) != prev_id:
                prev_id = id(f)
                img = crop_aspect(f, self.aspect)
                self.count += 1
                path = os.path.join(self.out_dir, f"BURST_{stamp}_{self.count:03d}.jpg")
                try:
                    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
                    if ok:
                        buf.tofile(path)   # an toàn với đường dẫn có dấu tiếng Việt
                except Exception:
                    self.count -= 1
                    continue
                self.last_img = img
                self.last_path = path
            dt = time.time() - t0
            if dt < self.delay:
                time.sleep(self.delay - dt)
        if self.on_done:
            self.on_done(self.count, self.last_path, self.last_img)


class VideoStabilizer:
    """Chống rung điện tử 3 trục (X, Y + Góc nghiêng Roll) kiểu iPhone Action Mode / Cinematic EIS."""

    MODES = {
        "standard": {"margin": 0.06, "damp": 0.84, "gain": 0.82, "roll_gain": 0.72},
        "action":   {"margin": 0.12, "damp": 0.92, "gain": 0.95, "roll_gain": 0.90},
    }

    def __init__(self, margin=0.08, mode="action"):
        self.margin = margin
        self.mode = mode if mode in self.MODES else "action"
        self._prev_g = None
        self._off_x = 0.0
        self._off_y = 0.0
        self._off_a = 0.0  # radians (roll angle compensation)

    def set_mode(self, mode):
        if mode in self.MODES:
            self.mode = mode
            self.margin = self.MODES[mode]["margin"]

    def reset(self):
        self._prev_g = None
        self._off_x = 0.0
        self._off_y = 0.0
        self._off_a = 0.0

    def _estimate_motion(self, prev_g, cur_g, scale_x, scale_y):
        """Ước lượng chuyển động 3 trục (dx, dy, da) bằng Lucas-Kanade + RANSAC, fallback phaseCorrelate."""
        try:
            pts_prev = cv2.goodFeaturesToTrack(
                prev_g, maxCorners=90, qualityLevel=0.02, minDistance=8, blockSize=5
            )
            if pts_prev is not None and len(pts_prev) >= 8:
                pts_cur, status, _ = cv2.calcOpticalFlowPyrLK(
                    prev_g, cur_g, pts_prev, None, winSize=(15, 15), maxLevel=2
                )
                good = status.ravel() == 1
                if int(good.sum()) >= 6:
                    m, _ = cv2.estimateAffinePartial2D(
                        pts_prev[good], pts_cur[good], method=cv2.RANSAC, ransacReprojThreshold=2.5
                    )
                    if m is not None:
                        dx = float(m[0, 2]) * scale_x
                        dy = float(m[1, 2]) * scale_y
                        da = float(np.arctan2(m[1, 0], m[0, 0]))
                        if abs(da) < 0.25:
                            return dx, dy, da, 1.0
        except Exception:
            pass
        try:
            (dx, dy), resp = cv2.phaseCorrelate(prev_g.astype(np.float32), cur_g.astype(np.float32))
            return float(dx) * scale_x, float(dy) * scale_y, 0.0, float(resp)
        except Exception:
            return 0.0, 0.0, 0.0, 0.0

    def stabilize(self, img):
        h, w = img.shape[:2]
        cfg = self.MODES.get(self.mode, self.MODES["action"])
        margin = cfg["margin"]
        damp = cfg["damp"]
        gain = cfg["gain"]
        roll_gain = cfg["roll_gain"]

        sw = 160
        sh = max(48, int(sw * h / max(1, w)))
        cur_g = cv2.cvtColor(cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA),
                             cv2.COLOR_BGR2GRAY)
        if self._prev_g is None or self._prev_g.shape != cur_g.shape:
            self._prev_g = cur_g
            self._off_x = self._off_y = self._off_a = 0.0
            return img

        dx, dy, da, resp = self._estimate_motion(self._prev_g, cur_g, w / float(sw), h / float(sh))
        self._prev_g = cur_g

        if resp > 0.22:
            # Bộ lọc ổn định thích ứng: khử rung nhanh nhưng lia máy mượt không giật
            self._off_x = self._off_x * damp - dx * gain
            self._off_y = self._off_y * damp - dy * gain
            self._off_a = self._off_a * damp - da * roll_gain
        else:
            self._off_x *= 0.80
            self._off_y *= 0.80
            self._off_a *= 0.80

        mx, my = w * margin, h * margin
        max_a = np.radians(5.5 if self.mode == "action" else 3.0)
        self._off_x = float(np.clip(self._off_x, -mx, mx))
        self._off_y = float(np.clip(self._off_y, -my, my))
        self._off_a = float(np.clip(self._off_a, -max_a, max_a))

        # Áp dụng phép biến đổi cứng 3 trục quanh tâm khung hình
        M = cv2.getRotationMatrix2D((w * 0.5, h * 0.5), float(np.degrees(self._off_a)), 1.0)
        M[0, 2] += self._off_x
        M[1, 2] += self._off_y
        warped = cv2.warpAffine(img, M, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        # Cắt bỏ viền bù trừ và phóng mượt lại để không bao giờ hở biên
        cx, cy = int(mx), int(my)
        if w - 2 * cx > 32 and h - 2 * cy > 32:
            cropped = warped[cy:h - cy, cx:w - cx]
            return cv2.resize(cropped, (w, h), interpolation=cv2.INTER_LINEAR)
        return warped


def stabilize_photo_burst(frames, max_frames=5):
    """Chống rung ảnh chụp đa khung hình kiểu Apple Smart HDR / Night Fusion."""
    if not frames:
        return None
    if len(frames) == 1:
        return frames[0]
    scored = sorted(((sharpness_score(f), f) for f in frames), key=lambda kv: kv[0], reverse=True)
    ref = scored[0][1]
    h, w = ref.shape[:2]
    ref_g = cv2.cvtColor(cv2.resize(ref, (min(320, w), min(240, h))), cv2.COLOR_BGR2GRAY).astype(np.float32)
    acc = ref.astype(np.float32)
    used = 1.0
    for _sc, fr in scored[1:max_frames]:
        if fr.shape[:2] != (h, w):
            continue
        fr_g = cv2.cvtColor(cv2.resize(fr, (ref_g.shape[1], ref_g.shape[0])), cv2.COLOR_BGR2GRAY).astype(np.float32)
        try:
            (dx, dy), resp = cv2.phaseCorrelate(ref_g, fr_g)
        except Exception:
            continue
        if resp < 0.25:
            continue
        sx = dx * (w / float(ref_g.shape[1]))
        sy = dy * (h / float(ref_g.shape[0]))
        if abs(sx) > w * 0.08 or abs(sy) > h * 0.08:
            continue
        M = np.float32([[1, 0, -sx], [0, 1, -sy]])
        aligned = cv2.warpAffine(fr, M, (w, h), borderMode=cv2.BORDER_REPLICATE)
        # Chỉ hòa trộn vùng tĩnh để tránh bóng ma (ghost rejection)
        diff = np.mean(np.abs(aligned.astype(np.float32) - ref.astype(np.float32)), axis=2, keepdims=True)
        w_map = np.clip(1.0 - diff / 28.0, 0.0, 1.0)
        acc += aligned.astype(np.float32) * w_map
        used += w_map
    return np.clip(acc / np.maximum(used, 1.0), 0, 255).astype(np.uint8)
