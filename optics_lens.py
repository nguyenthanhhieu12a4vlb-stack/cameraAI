# -*- coding: utf-8 -*-
"""Quang học & Đa ống kính: 0.5x/1x/2x/5x, Super-Res, khử méo 0.5x, Auto Super Macro, Khẩu độ f/, AE/AF Split & EV."""
import cv2
import numpy as np

LENS_STOPS = [0.5, 1.0, 2.0, 5.0]
APERTURE_STOPS = [1.2, 1.4, 1.8, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0]


def aperture_to_blur(f_stop):
    """Chuyển khẩu độ f/1.2..f/16 sang độ mờ hậu cảnh (0..100)."""
    f = max(1.2, min(16.0, float(f_stop)))
    frac = (np.log(16.0) - np.log(f)) / (np.log(16.0) - np.log(1.2))
    return float(np.clip(frac * 95.0, 0.0, 100.0))


def map_to_camera2_aperture(f_stop, supported=None):
    """Ánh xạ sang lá khẩu vật lý LENS_APERTURE trên Android Camera2 (Giai đoạn 2 APK)."""
    pool = supported or APERTURE_STOPS
    return min(pool, key=lambda a: abs(a - float(f_stop)))


class OpticsEngine:
    def __init__(self):
        self._map_key = None
        self._map1 = None
        self._map2 = None
        self._wide_key = None
        self._wmap1 = None
        self._wmap2 = None
        self._dof_key = None
        self._dof_m = None
        self._dof_inv = None
        self._disk_cache = {}
        self._ev_key = None
        self._ev_lut = None
        self._frame_n = 0
        self.macro_active = False
        self.ae_ev_offset = 0.0

    def _get_undistort_maps(self, w, h, strength_pct):
        key = (w, h, round(float(strength_pct), 1))
        if key == self._map_key and self._map1 is not None:
            return self._map1, self._map2
        k1 = -0.36 * (float(strength_pct) / 100.0)
        f = max(w, h) * 0.85
        K = np.array([[f, 0.0, w / 2.0],
                      [0.0, f, h / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
        D = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float32)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0.0, (w, h))
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, new_K, (w, h), cv2.CV_16SC2)
        self._map_key, self._map1, self._map2 = key, m1, m2
        return m1, m2

    def _get_wide_maps(self, w, h, zoom):
        """Giả lập góc siêu rộng (0.5x..0.99x) trên luồng 1 ống kính PC."""
        key = (w, h, round(float(zoom), 2))
        if key == self._wide_key and self._wmap1 is not None:
            return self._wmap1, self._wmap2
        t = (1.0 - float(zoom)) / 0.5
        k1 = 0.22 * t
        f = max(w, h) * (0.95 - 0.18 * t)
        K = np.array([[f, 0.0, w / 2.0],
                      [0.0, f, h / 2.0],
                      [0.0, 0.0, 1.0]], dtype=np.float32)
        D = np.array([k1, 0.0, 0.0, 0.0], dtype=np.float32)
        new_K, _ = cv2.getOptimalNewCameraMatrix(K, D, (w, h), 0.0, (w, h))
        m1, m2 = cv2.initUndistortRectifyMap(K, D, None, new_K, (w, h), cv2.CV_16SC2)
        self._wide_key, self._wmap1, self._wmap2 = key, m1, m2
        return m1, m2

    def apply_distortion_correction(self, img, strength_pct):
        if strength_pct <= 1.0:
            return img
        h, w = img.shape[:2]
        m1, m2 = self._get_undistort_maps(w, h, strength_pct)
        return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def _detect_macro(self, img):
        h, w = img.shape[:2]
        small = cv2.resize(img, (240, max(120, int(240 * h / max(1, w)))), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        sh, sw = gray.shape
        cy0, cy1 = int(sh * 0.30), int(sh * 0.70)
        cx0, cx1 = int(sw * 0.30), int(sw * 0.70)
        center_lap = cv2.Laplacian(gray[cy0:cy1, cx0:cx1], cv2.CV_64F).var()
        full_lap = cv2.Laplacian(gray, cv2.CV_64F).var()
        return center_lap > 180.0 and center_lap > full_lap * 1.45

    def apply_zoom_and_lens(self, img, zoom, auto_macro=False, macro_hint=None):
        h, w = img.shape[:2]
        z = float(zoom)

        if auto_macro and z < 1.8:
            if macro_hint is not None:
                self.macro_active = bool(macro_hint)
            else:
                self._frame_n += 1
                if self._frame_n % 10 == 1:
                    self.macro_active = self._detect_macro(img)
        else:
            self.macro_active = False

        eff_z = max(z, 1.8) if self.macro_active else z

        if eff_z < 0.99:
            m1, m2 = self._get_wide_maps(w, h, max(0.5, eff_z))
            return cv2.remap(img, m1, m2, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

        if eff_z > 1.01:
            nw, nh = max(16, int(w / eff_z)), max(16, int(h / eff_z))
            x0, y0 = (w - nw) // 2, (h - nh) // 2
            crop = img[y0:y0 + nh, x0:x0 + nw]
            interp = cv2.INTER_CUBIC if eff_z >= 2.0 else cv2.INTER_LINEAR
            out = cv2.resize(crop, (w, h), interpolation=interp)
            if eff_z >= 2.0 or self.macro_active:
                blur = cv2.GaussianBlur(out, (0, 0), 1.15)
                out = cv2.addWeighted(out, 1.30, blur, -0.30, 0)
            return out
        return img

    def apply_ae_split(self, img, ae_xy):
        h, w = img.shape[:2]
        ax = int(np.clip(ae_xy[0], 0.05, 0.95) * w)
        ay = int(np.clip(ae_xy[1], 0.05, 0.95) * h)
        r = max(12, min(w, h) // 14)
        patch = img[max(0, ay - r):min(h, ay + r), max(0, ax - r):min(w, ax + r)]
        if patch.size == 0:
            return img
        luma = float(np.mean(cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)))
        target_ev = float(np.clip((122.0 - luma) * 0.55, -45.0, 45.0))
        self.ae_ev_offset = self.ae_ev_offset * 0.7 + target_ev * 0.3
        if abs(self.ae_ev_offset) < 1.5:
            return img
        return cv2.convertScaleAbs(img, alpha=1.0, beta=self.ae_ev_offset)

    def apply_ev_comp(self, img, ev_comp):
        """Bù trừ phơi sáng mượt bằng LUT đường cong Gamma (không cháy gắt vùng sáng)."""
        ev = float(ev_comp)
        if abs(ev) < 0.05:
            return img
        key = round(ev, 2)
        if key != self._ev_key or self._ev_lut is None:
            gamma = 2.0 ** (-ev * 0.55)
            x = np.arange(256, dtype=np.float32) / 255.0
            y = np.power(x, gamma)
            self._ev_lut = np.clip(y * 255.0, 0, 255).astype(np.uint8)
            self._ev_key = key
        return cv2.LUT(img, self._ev_lut)

    def _get_dof_masks(self, w, h, af_xy):
        key = (w, h, round(float(af_xy[0]), 2), round(float(af_xy[1]), 2))
        if key == self._dof_key and self._dof_m is not None:
            return self._dof_m, self._dof_inv
        mw, mh = 160, max(90, int(160 * h / max(1, w)))
        yy, xx = np.mgrid[0:mh, 0:mw].astype(np.float32)
        cx, cy = float(af_xy[0]) * mw, float(af_xy[1]) * mh
        rx, ry = mw * 0.30, mh * 0.24
        dist = np.sqrt(((xx - cx) / max(1.0, rx)) ** 2 + ((yy - cy) / max(1.0, ry)) ** 2)
        small_m = (np.clip((dist - 0.55) / 0.85, 0.0, 1.0) * 255.0).astype(np.uint8)
        m = cv2.resize(small_m, (w, h), interpolation=cv2.INTER_LINEAR)[..., None]
        inv = (255 - m)
        self._dof_key, self._dof_m, self._dof_inv = key, m, inv
        return m, inv

    def _get_disk_kernel(self, r):
        if r in self._disk_cache:
            return self._disk_cache[r]
        yy, xx = np.ogrid[-r:r + 1, -r:r + 1]
        k = ((xx * xx + yy * yy) <= r * r).astype(np.float32)
        k /= max(1.0, k.sum())
        self._disk_cache[r] = k
        return k

    def apply_aperture_dof(self, img, f_stop, af_xy=(0.5, 0.5), person_mask=None):
        """Bokeh đĩa tròn quang học + bloom điểm sáng, ưu tiên dùng mặt nạ tách người AI nếu có."""
        strength = aperture_to_blur(f_stop)
        if strength < 4.0:
            return img
        h, w = img.shape[:2]
        sw, sh = max(64, w // 4), max(64, h // 4)
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        r = max(2, int(strength / 100.0 * 8))
        kern = self._get_disk_kernel(r)
        hi = np.where(small > 212, np.minimum(255, small.astype(np.uint16) + 32).astype(np.uint8), small)
        blurred = cv2.filter2D(hi, -1, kern)
        blurred = cv2.resize(blurred, (w, h), interpolation=cv2.INTER_LINEAR)

        if person_mask is not None and person_mask.shape[:2] == (h, w):
            # person_mask = 1 ở chủ thể (rõ), 0 ở nền (mờ) -> m = độ mờ nền = 1 - person_mask
            m = np.clip((1.0 - person_mask) * 255.0, 0, 255).astype(np.uint8)[..., None]
            inv = 255 - m
        else:
            m, inv = self._get_dof_masks(w, h, af_xy)
        return ((img.astype(np.uint16) * inv + blurred.astype(np.uint16) * m) >> 8).astype(np.uint8)

    def process(self, img, p, macro_hint=None):
        if p.distortion > 1.0:
            img = self.apply_distortion_correction(img, p.distortion)
        img = self.apply_zoom_and_lens(img, p.zoom, p.auto_macro, macro_hint=macro_hint)
        if p.ae_split:
            img = self.apply_ae_split(img, p.ae_xy)
        else:
            self.ae_ev_offset = 0.0
        if abs(getattr(p, "ev_comp", 0.0)) >= 0.05:
            img = self.apply_ev_comp(img, p.ev_comp)
        if p.aperture_on and not p.portrait:
            img = self.apply_aperture_dof(img, p.aperture, p.af_xy)
        return img
