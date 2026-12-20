# -*- coding: utf-8 -*-
"""Hiệu ứng hình ảnh & Pipeline AI: Quang học, Chống rung, Tách nền Neural PPHumanSeg, Làm đẹp 5-Landmark, LUT."""
import copy
import threading

import cv2
import numpy as np

from ai_beauty import BeautyEngine
from ai_vision import AIVisionEngine
from color_lut import ColorEngine
from optics_lens import OpticsEngine
from smart_hud import SmartDetector
from stability_capture import VideoStabilizer


class Params:
    """Tham số xử lý hình, UI ghi - luồng camera đọc qua snapshot() an toàn luồng."""

    def __init__(self):
        self.zoom = 1.0
        self.rot = 0            # 0 / 90 / 180 / 270
        self.flipH = False
        self.flipV = False
        self.bright = 0.0       # -100 .. 100
        self.contrast = 1.0     # 0.5 .. 2.0
        self.sat = 1.0          # 0 .. 2
        self.portrait = False   # bật hiệu ứng xóa phông
        self.blur = 60          # 0 .. 100
        # --- Quang học & Đa ống kính
        self.distortion = 0.0   # 0 .. 100% khử méo 0.5x
        self.aperture = 2.8     # f/1.2 .. f/16
        self.aperture_on = False
        self.auto_macro = False
        self.af_xy = (0.5, 0.5)
        self.ae_xy = (0.5, 0.5)
        self.ae_split = False
        self.ev_comp = 0.0      # -2.0 .. +2.0 EV (kéo dọc cạnh ô lấy nét)
        # --- Làm đẹp AI & Studio
        self.golden_on = False
        self.golden_beauty = 50.0
        self.skin_smooth = 0.0
        self.skin_tone = 0.0
        self.face_slim = 0.0
        self.eye_big = 0.0
        self.nose_slim = 0.0
        self.studio_light = "Tự nhiên"
        # --- Màu sắc & LUT + Photographic Styles 2D Grid
        self.lut_name = "Gốc"
        self.hdr_on = False
        self.temp = 0.0
        self.tint = 0.0
        self.grain = 0.0
        self.style_name = "Standard"
        self.style_tone = 0.0       # -100 (Richer) .. +100 (Lighter)
        self.style_color = 0.0      # -100 (Cooler) .. +100 (Warmer)
        self.style_intensity = 75.0 # 0 .. 100%
        # --- AI Thông minh, Rảnh tay & EIS
        self.ai_auto = True
        self.doc_scan_hint = False
        self.handsfree = False
        self.eis_on = False
        self.rack_focus_on = False
        self.rack_focus_xy = (0.5, 0.5)

    def snapshot(self):
        return copy.copy(self)


def apply_orientation(img, rot=0, flipH=False, flipV=False):
    rot = int(rot) % 360
    if rot == 90:
        img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    elif rot == 180:
        img = cv2.rotate(img, cv2.ROTATE_180)
    elif rot == 270:
        img = cv2.rotate(img, cv2.ROTATE_90_COUNTERCLOCKWISE)
    if flipH and flipV:
        img = cv2.flip(img, -1)
    elif flipH:
        img = cv2.flip(img, 1)
    elif flipV:
        img = cv2.flip(img, 0)
    return img


def adjust(img, bright, contrast, sat):
    if abs(bright) < 1 and abs(contrast - 1) < 0.01 and abs(sat - 1) < 0.01:
        return img
    out = cv2.convertScaleAbs(img, alpha=contrast, beta=bright)
    if abs(sat - 1) >= 0.01:
        hsv = cv2.cvtColor(out, cv2.COLOR_BGR2HSV).astype(np.float32)
        hsv[..., 1] = np.clip(hsv[..., 1] * sat, 0, 255)
        out = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2BGR)
    return out


class FrameProcessor:
    def __init__(self, params):
        self.p = params
        self.ai = AIVisionEngine()
        self.optics = OpticsEngine()
        self.beauty = BeautyEngine()
        self.color = ColorEngine()
        self.smart = SmartDetector()
        self.eis = VideoStabilizer()
        self.handsfree_trigger = ""  # "" | "palm" | "smile"
        self.preview_max = 900
        self.faces = []              # bản sao an toàn cho UI đọc
        self._n = 0
        self._lock = threading.Lock()

    def process(self, img, detect_now=False, preview=False):
        p = self.p.snapshot()
        pm = int(self.preview_max or 0)
        # Khi chạy tác vụ nặng (Chân dung / EIS) trên preview, giữ cạnh dài <= 768 để luôn đạt 30+ FPS
        if preview:
            eff_pm = min(pm, 768) if (p.portrait or p.eis_on) and pm > 0 else pm
            if eff_pm > 0 and max(img.shape[:2]) > eff_pm:
                k = float(eff_pm) / max(img.shape[:2])
                img = cv2.resize(img, (max(2, int(img.shape[1] * k)), max(2, int(img.shape[0] * k))),
                                 interpolation=cv2.INTER_AREA)

        img = apply_orientation(img, p.rot, p.flipH, p.flipV)

        self._n += 1
        # Chạy AI Scene Brain định kỳ mỗi 6 khung hình (~1ms)
        scene = self.ai.scene_info
        if detect_now or (preview and self._n % 6 == 1):
            try:
                scene = self.ai.analyze_scene(img, detect_doc=p.doc_scan_hint)
            except Exception:
                pass

        macro_hint = scene.get("macro") if p.auto_macro else None
        img = self.optics.process(img, p, macro_hint=macro_hint)

        if p.eis_on and preview:
            img = self.eis.stabilize(img)

        need_beauty = (p.golden_on or p.skin_smooth >= 2 or p.skin_tone >= 2
                       or p.face_slim >= 3 or p.eye_big >= 3 or p.nose_slim >= 3)
        need_face = (p.portrait or need_beauty or p.studio_light != "Tự nhiên"
                     or p.handsfree or p.ai_auto)

        faces, landmarks = self.ai.faces, self.ai.landmarks
        if need_face:
            freq = 3 if (p.portrait or need_beauty or p.handsfree) else 8
            if detect_now or self._n % freq == 1:
                try:
                    faces, landmarks = self.ai.detect_faces(img)
                except Exception:
                    faces, landmarks = [], []
        else:
            faces, landmarks = [], []
            self.ai.faces = []
            self.ai.landmarks = []

        with self._lock:
            self.faces = list(faces)

        if p.handsfree and preview and self._n % 3 == 1:
            trig = self.smart.detect_handsfree_trigger(img, self.ai)
            if trig:
                self.handsfree_trigger = trig

        # Tách nền AI PPHumanSeg cho Chân dung, Studio Light hoặc Bokeh khẩu độ có người
        person_mask = None
        need_seg = (p.portrait and p.blur >= 2) or (p.studio_light != "Tự nhiên") or (p.aperture_on and bool(faces))
        if need_seg:
            person_mask = self.ai.segment_person(img, preview=preview)

        # Áp AI Auto Optimization tinh tế nếu đang bật AI Auto
        if p.ai_auto and not p.hdr_on and scene.get("backlit"):
            p.hdr_on = True

        img = self.beauty.process(img, p, faces, landmarks=landmarks, person_mask=person_mask)
        img = self.color.process(img, p)
        # Áp Photographic Styles 2D (Tone × Color × Intensity) nếu có tinh chỉnh
        st_k = float(getattr(p, "style_intensity", 0.0)) / 100.0
        st_tone = float(getattr(p, "style_tone", 0.0)) * st_k
        st_color = float(getattr(p, "style_color", 0.0)) * st_k
        if st_k > 0.01 and (abs(st_tone) > 1.0 or abs(st_color) > 1.0):
            eff_b = float(p.bright) + st_tone * 0.28
            eff_c = max(0.5, min(2.0, float(p.contrast) - st_tone * 0.0022))
            eff_s = max(0.0, min(2.0, float(p.sat) + abs(st_color) * 0.0025))
            img = adjust(img, eff_b, eff_c, eff_s)
            if abs(st_color) > 1.0:
                delta = int(st_color * 0.22)
                b_ch, g_ch, r_ch = cv2.split(img)
                r_ch = cv2.add(r_ch, delta) if delta >= 0 else cv2.subtract(r_ch, -delta)
                b_ch = cv2.subtract(b_ch, delta) if delta >= 0 else cv2.add(b_ch, -delta)
                img = cv2.merge((b_ch, g_ch, r_ch))
        else:
            img = adjust(img, float(p.bright), float(p.contrast), float(p.sat))

        if p.portrait and p.blur >= 1:
            img = self._portrait(img, p.blur, faces, person_mask)
        elif p.rack_focus_on:
            img = self.optics.apply_aperture_dof(img, min(2.8, p.aperture), p.rack_focus_xy, person_mask=person_mask)
        elif p.aperture_on and person_mask is not None:
            img = self.optics.apply_aperture_dof(img, p.aperture, p.af_xy, person_mask=person_mask)
        return img

    def _portrait(self, img, strength, faces, person_mask=None):
        strength = float(strength)
        if strength < 1:
            return img
        h, w = img.shape[:2]

        if person_mask is None or person_mask.shape[:2] != (h, w):
            # Fallback mặt nạ mềm khi chưa tải xong model segment
            scale = min(1.0, 400.0 / max(w, h))
            sw, sh = max(int(w * scale), 2), max(int(h * scale), 2)
            mask = np.zeros((sh, sw), np.float32)
            if faces:
                for fx, fy, fw, fh in faces:
                    cx, cy = (fx + fw / 2) * sw, (fy + fh / 2) * sh
                    fw_px, fh_px = fw * sw, fh * sh
                    cv2.ellipse(mask, (int(cx), int(cy)), (int(fw_px * 0.85), int(fh_px * 0.95)), 0, 0, 360, 1.0, -1)
                    cv2.ellipse(mask, (int(cx), int(cy + fh_px * 2.2)),
                                (int(fw_px * 1.9), int(fh_px * 2.4)), 0, 0, 360, 1.0, -1)
            else:
                cv2.ellipse(mask, (sw // 2, sh // 2), (int(sw * 0.34), int(sh * 0.46)), 0, 0, 360, 1.0, -1)
            mask = cv2.GaussianBlur(mask, (0, 0), max(sw, sh) * 0.03)
            person_mask = cv2.resize(mask, (w, h), interpolation=cv2.INTER_LINEAR)

        # Tạo bokeh đĩa tròn quang học siêu nhanh theo độ mờ nền 0..100
        sw, sh = max(64, w // 4), max(64, h // 4)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        r = max(2, int(strength / 100.0 * 7))
        kern = self.optics._get_disk_kernel(r)
        blurred = cv2.filter2D(small, -1, kern)
        blurred = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)

        fg_u8 = np.clip(person_mask * 255.0, 0, 255).astype(np.uint8)[..., None]
        bg_u8 = 255 - fg_u8
        return ((img.astype(np.uint16) * fg_u8 + blurred.astype(np.uint16) * bg_u8) >> 8).astype(np.uint8)
