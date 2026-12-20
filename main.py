# -*- coding: utf-8 -*-
"""Phone Camera Pro AI - Kivy Flagship Mobile Edition (Android APK).

Tái sử dụng trực tiếp lõi xử lý Python: effects, color_lut, smart_hud,
pro_hud, optics_lens, ai_beauty, ai_vision, photo_engine, stability_capture.
"""
import json
import os
import time

import cv2
import numpy as np
from kivy.app import App
from kivy.clock import Clock
from kivy.core.window import Window
from kivy.graphics import Color, Line, RoundedRectangle
from kivy.graphics.texture import Texture
from kivy.metrics import dp
from kivy.uix.boxlayout import BoxLayout
from kivy.uix.button import Button
from kivy.uix.floatlayout import FloatLayout
from kivy.uix.image import Image
from kivy.uix.label import Label
from kivy.uix.popup import Popup
from kivy.uix.scrollview import ScrollView
from kivy.uix.slider import Slider
from kivy.uix.togglebutton import ToggleButton
from kivy.utils import platform

from color_lut import BUILTIN_LUTS, night_stack
from effects import FrameProcessor, Params
from photo_engine import finish_still
from pro_hud import apply_focus_peaking_preview, apply_zebra_preview, render_histogram_img
from smart_hud import GRID_MODES, add_watermark, save_document_pdf, scan_document
from stability_capture import ASPECT_OPTS, crop_aspect, stabilize_photo_burst

Window.clearcolor = (0, 0, 0, 1)

MODES = ["Ảnh", "Chân dung", "Đêm", "Đường phố", "Thiên văn", "Pro", "Quét TL"]
LENS_STOPS = [(0.5, "0.5×", "13mm"), (1.0, "1×", "24mm"), (2.0, "2×", "50mm"), (3.0, "3×", "70mm"), (5.0, "5×", "120mm")]
F_STOPS = [1.2, 1.4, 1.8, 2.0, 2.8, 4.0, 5.6, 8.0, 11.0, 16.0]
SNAP_FOCUS_OPTS = [("1m", "0.8 - 1.3m"), ("2m", "1.6 - 2.8m"), ("3m", "2.2 - 4.5m"), ("5m", "3.4 - 9.0m"), ("∞", "5.0m - ∞")]
NIGHT_OPTS = [("Auto", 4), ("1s", 3), ("3s", 5), ("5s", 7), ("10s", 9)]
ASTRO_OPTS = [("Auto", 6), ("1m", 8), ("2m", 10), ("3m", 12), ("4m", 16), ("5m", 20)]
STYLE_PRESETS = [
    ("Standard", 0.0, 0.0, 0.0),
    ("Cool Rose", 12.0, -32.0, 70.0),
    ("Warm Gold", 38.0, 45.0, 75.0),
    ("Dramatic", -45.0, 8.0, 85.0),
    ("Natural", 10.0, 10.0, 50.0),
]

YEL = (1.0, 0.84, 0.04, 1.0)
DARK_GLASS = (0.08, 0.08, 0.11, 0.84)
BTN_BG = (0.16, 0.16, 0.20, 0.90)
WHITE = (0.96, 0.96, 0.98, 1.0)
MUTED = (0.62, 0.62, 0.68, 1.0)
GREEN = (0.20, 0.78, 0.35, 1.0)


def _bgr_to_texture(bgr):
    """Chuyển mảng OpenCV BGR sang Kivy Texture hiển thị mượt."""
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    rgb = np.flipud(rgb)
    h, w = rgb.shape[:2]
    tex = Texture.create(size=(w, h), colorfmt="rgb")
    tex.blit_buffer(rgb.tobytes(), colorfmt="rgb", bufferfmt="ubyte")
    return tex


def _zoom_to_mm(z):
    z = float(z)
    if z < 0.75:
        return int(round(13 + (z - 0.5) / 0.25 * 5))
    return int(round(z * 24))


class GlassButton(Button):
    def __init__(self, active=False, **kwargs):
        super().__init__(**kwargs)
        self.background_normal = ""
        self.background_down = ""
        self.background_color = (0, 0, 0, 0)
        self.active = active
        self.color = (0, 0, 0, 1) if active else WHITE
        self.font_size = kwargs.get("font_size", dp(12))
        self.bind(pos=self._redraw, size=self._redraw)
        self._redraw()

    def set_active(self, active):
        self.active = active
        self.color = (0, 0, 0, 1) if active else WHITE
        self._redraw()

    def _redraw(self, *_):
        self.canvas.before.clear()
        with self.canvas.before:
            Color(*(YEL if self.active else BTN_BG))
            RoundedRectangle(pos=self.pos, size=self.size, radius=[dp(14)])


class CameraRoot(FloatLayout):
    def __init__(self, app, **kwargs):
        super().__init__(**kwargs)
        self.app = app
        self.params = Params()
        self.proc = FrameProcessor(self.params)
        self.params.eis_on = True
        self.proc.eis.set_mode("action")
        self.eis_mode_idx = 2  # 0=Tắt, 1=Chuẩn, 2=Action Mode (như iPhone)
        self.mode_idx = 0
        self.grid_idx = 0
        self.aspect_idx = 0
        self.snap_idx = 1
        self.night_idx = 0
        self.astro_idx = 3
        self.street_bw = False
        self.doc_bw = False
        self.doc_pdf = True
        self.hist_on = True
        self.zebra_on = False
        self.peaking_on = False
        self.cam_index = 0
        self.front_cam = False
        self.cap = None
        self.last_raw = None
        self.last_proc = None
        self.last_photo = None
        self.toast_ev = None
        self.styles_open = False
        self.cfg = app.cfg
        self.save_dir = app.get_save_dir()

        # 1. Khung ngắm full màn hình
        self.preview = Image(allow_stretch=True, keep_ratio=False, size_hint=(1, 1), pos_hint={"x": 0, "y": 0})
        self.add_widget(self.preview)

        # 2. Lớp phủ lưới / khung Street / la bàn Astro
        self.overlay = FloatLayout(size_hint=(1, 1))
        self.add_widget(self.overlay)

        # 3. Histogram thu gọn góc trên phải (Pro mode)
        self.hist_img = Image(size_hint=(None, None), size=(dp(110), dp(42)),
                              pos_hint={"right": 0.97, "top": 0.87}, opacity=0)
        self.add_widget(self.hist_img)

        # 4. Thanh trạng thái & nút trên cùng
        self.top_box = BoxLayout(orientation="vertical", size_hint=(1, None), height=dp(84),
                                 pos_hint={"x": 0, "top": 1}, padding=[dp(10), dp(6), dp(10), dp(4)], spacing=dp(4))
        with self.top_box.canvas.before:
            Color(0, 0, 0, 0.58)
            self._top_bg = RoundedRectangle(pos=self.top_box.pos, size=self.top_box.size, radius=[0])
        self.top_box.bind(pos=lambda w, v: setattr(self._top_bg, "pos", v),
                          size=lambda w, v: setattr(self._top_bg, "size", v))

        status_row = BoxLayout(size_hint=(1, None), height=dp(20))
        self.lbl_clock = Label(text=time.strftime("%H:%M"), font_size=dp(11), color=WHITE, halign="left")
        self.lbl_clock.bind(size=lambda w, s: setattr(w, "text_size", s))
        self.lbl_status = Label(text="● READY", font_size=dp(11), bold=True, color=GREEN, halign="center")
        self.lbl_badge = Label(text="AI", font_size=dp(11), bold=True, color=YEL, halign="right")
        self.lbl_badge.bind(size=lambda w, s: setattr(w, "text_size", s))
        status_row.add_widget(self.lbl_clock)
        status_row.add_widget(self.lbl_status)
        status_row.add_widget(self.lbl_badge)
        self.top_box.add_widget(status_row)

        tool_row = BoxLayout(size_hint=(1, None), height=dp(42), spacing=dp(5))
        self.btn_eis = GlassButton(text="EIS ACT", active=True, font_size=dp(11), on_release=lambda *_: self.cycle_eis())
        self.btn_grid = GlassButton(text="Lưới", font_size=dp(11), on_release=lambda *_: self.cycle_grid())
        self.btn_asp = GlassButton(text="Full", font_size=dp(11), on_release=lambda *_: self.cycle_aspect())
        self.btn_style = GlassButton(text="Màu", font_size=dp(11), on_release=lambda *_: self.toggle_styles())
        self.btn_set = GlassButton(text="Cài đặt", font_size=dp(11), on_release=lambda *_: self.open_settings())
        for b in (self.btn_eis, self.btn_grid, self.btn_asp, self.btn_style, self.btn_set):
            tool_row.add_widget(b)
        self.top_box.add_widget(tool_row)
        self.add_widget(self.top_box)

        # 5. Nhãn thông báo Toast nổi
        self.lbl_toast = Label(text="", size_hint=(0.86, None), height=dp(32),
                               pos_hint={"center_x": 0.5, "top": 0.80},
                               font_size=dp(12), color=WHITE, opacity=0)
        with self.lbl_toast.canvas.before:
            Color(0.06, 0.06, 0.08, 0.88)
            self._toast_bg = RoundedRectangle(pos=self.lbl_toast.pos, size=self.lbl_toast.size, radius=[dp(14)])
        self.lbl_toast.bind(pos=lambda w, v: setattr(self._toast_bg, "pos", v),
                            size=lambda w, v: setattr(self._toast_bg, "size", v))
        self.add_widget(self.lbl_toast)

        # 6. Cụm Zoom nổi
        self.zoom_row = BoxLayout(size_hint=(0.9, None), height=dp(36), spacing=dp(6),
                                  pos_hint={"center_x": 0.5, "y": 0.255})
        self.zoom_btns = []
        for zv, zlab, _mm in LENS_STOPS:
            zb = GlassButton(text=zlab, active=(zv == 1.0), font_size=dp(11),
                             on_release=lambda _b, v=zv: self.set_zoom(v))
            self.zoom_btns.append((zv, zb))
            self.zoom_row.add_widget(zb)
        self.add_widget(self.zoom_row)

        # 7. Khu vực Panel động theo từng chế độ
        self.panel_box = BoxLayout(orientation="vertical", size_hint=(0.94, None), height=dp(106),
                                   pos_hint={"center_x": 0.5, "y": 0.305}, padding=dp(8), spacing=dp(4), opacity=0)
        with self.panel_box.canvas.before:
            Color(*DARK_GLASS)
            self._panel_bg = RoundedRectangle(pos=self.panel_box.pos, size=self.panel_box.size, radius=[dp(16)])
        self.panel_box.bind(pos=lambda w, v: setattr(self._panel_bg, "pos", v),
                            size=lambda w, v: setattr(self._panel_bg, "size", v))
        self.add_widget(self.panel_box)

        # 8. Khu vực đáy: Mode Carousel + Gallery / Shutter / Flip
        self.bot_box = BoxLayout(orientation="vertical", size_hint=(1, None), height=dp(156),
                                 pos_hint={"x": 0, "y": 0}, padding=[dp(10), dp(6), dp(10), dp(12)], spacing=dp(8))
        with self.bot_box.canvas.before:
            Color(0, 0, 0, 0.72)
            self._bot_bg = RoundedRectangle(pos=self.bot_box.pos, size=self.bot_box.size, radius=[0])
        self.bot_box.bind(pos=lambda w, v: setattr(self._bot_bg, "pos", v),
                          size=lambda w, v: setattr(self._bot_bg, "size", v))

        sv = ScrollView(size_hint=(1, None), height=dp(36), do_scroll_y=False, bar_width=0)
        self.mode_strip = BoxLayout(size_hint=(None, 1), spacing=dp(8))
        self.mode_strip.bind(minimum_width=self.mode_strip.setter("width"))
        self.mode_btns = []
        for i, m in enumerate(MODES):
            mb = GlassButton(text=m, active=(i == 0), size_hint=(None, 1), width=dp(86),
                             font_size=dp(12), on_release=lambda _b, ii=i: self.set_mode(ii))
            self.mode_btns.append(mb)
            self.mode_strip.add_widget(mb)
        sv.add_widget(self.mode_strip)
        self.bot_box.add_widget(sv)

        cap_row = BoxLayout(size_hint=(1, None), height=dp(84), padding=[dp(18), dp(4), dp(18), dp(4)], spacing=dp(16))
        self.btn_gallery = GlassButton(text="Ảnh", size_hint=(None, None), size=(dp(58), dp(58)),
                                       pos_hint={"center_y": 0.5}, on_release=lambda *_: self.open_gallery())
        self.btn_shutter = Button(text="●", font_size=dp(44), color=(1, 1, 1, 1),
                                  size_hint=(None, None), size=(dp(76), dp(76)),
                                  pos_hint={"center_y": 0.5}, background_normal="", background_color=(0, 0, 0, 0),
                                  on_release=lambda *_: self.take_photo())
        with self.btn_shutter.canvas.before:
            Color(1, 1, 1, 0.96)
            self._sh_outer = Line(circle=(self.btn_shutter.center_x, self.btn_shutter.center_y, dp(36)), width=dp(3))
        self.btn_shutter.bind(pos=self._draw_shutter, size=self._draw_shutter)
        self.btn_flip = GlassButton(text="Đổi cam", size_hint=(None, None), size=(dp(66), dp(58)),
                                    pos_hint={"center_y": 0.5}, on_release=lambda *_: self.switch_camera())

        cap_row.add_widget(FloatLayout())
        cap_row.add_widget(self.btn_gallery)
        cap_row.add_widget(self.btn_shutter)
        cap_row.add_widget(self.btn_flip)
        cap_row.add_widget(FloatLayout())
        self.bot_box.add_widget(cap_row)
        self.add_widget(self.bot_box)

        self._rebuild_panel()
        self._open_camera(0)
        Clock.schedule_interval(self._update_frame, 1.0 / 24.0)
        Clock.schedule_interval(self._tick_clock, 5.0)

    def _draw_shutter(self, *_):
        self._sh_outer.circle = (self.btn_shutter.center_x, self.btn_shutter.center_y, dp(35))

    def _tick_clock(self, *_):
        self.lbl_clock.text = time.strftime("%H:%M")

    def toast(self, msg, sec=2.8):
        self.lbl_toast.text = msg
        self.lbl_toast.opacity = 1
        if self.toast_ev is not None:
            self.toast_ev.cancel()
        self.toast_ev = Clock.schedule_once(lambda *_: setattr(self.lbl_toast, "opacity", 0), sec)

    # ------------------------------------------------------------ Camera
    def _open_camera(self, index=0):
        try:
            if self.cap is not None:
                self.cap.release()
            self.cap = cv2.VideoCapture(index)
            if self.cap.isOpened():
                self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
                self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
                self.lbl_status.text = "● LIVE"
                self.lbl_status.color = GREEN
                return
        except Exception:
            pass
        self.cap = None
        self.lbl_status.text = "● SIM"
        self.lbl_status.color = YEL

    def _make_demo_frame(self):
        fr = np.zeros((720, 480, 3), dtype=np.uint8)
        for y in range(720):
            v = int(20 + 48 * y / 720.0)
            fr[y, :] = (v + 12, v, max(0, v - 6))
        cv2.circle(fr, (240, 290), 90, (70, 95, 130), 2)
        cv2.putText(fr, "Phone Camera Pro AI", (62, 300), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (255, 220, 80), 2, cv2.LINE_AA)
        cv2.putText(fr, MODES[self.mode_idx], (170, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (235, 235, 240), 1, cv2.LINE_AA)
        return fr

    def _update_frame(self, *_):
        raw = None
        if self.cap is not None and self.cap.isOpened():
            ok, fr = self.cap.read()
            if ok and fr is not None:
                if platform == "android":
                    fr = cv2.rotate(fr, cv2.ROTATE_90_COUNTERCLOCKWISE if self.front_cam else cv2.ROTATE_90_CLOCKWISE)
                if self.front_cam:
                    fr = cv2.flip(fr, 1)
                raw = fr
        if raw is None:
            raw = self._make_demo_frame()
        self.last_raw = raw

        try:
            proc = self.proc.process(raw, preview=True)
        except Exception:
            proc = raw
        asp = ASPECT_OPTS[self.aspect_idx]
        if asp != "Full":
            proc = crop_aspect(proc, asp)
        if self.zebra_on:
            proc = apply_zebra_preview(proc)
        if self.peaking_on:
            proc = apply_focus_peaking_preview(proc)
        self.last_proc = proc

        self.preview.texture = _bgr_to_texture(proc)
        if MODES[self.mode_idx] == "Pro" and self.hist_on:
            h_bgr = render_histogram_img(proc, 110, 42)
            self.hist_img.texture = _bgr_to_texture(h_bgr)
            self.hist_img.opacity = 1
        else:
            self.hist_img.opacity = 0
        self._redraw_overlay()

    def _redraw_overlay(self):
        self.overlay.canvas.clear()
        w, h = self.width, self.height
        if w < 10 or h < 10:
            return
        gm = GRID_MODES[self.grid_idx]
        mode = MODES[self.mode_idx]
        with self.overlay.canvas:
            if gm == "3x3":
                Color(0.85, 0.85, 0.90, 0.45)
                for i in (1, 2):
                    Line(points=[w * i / 3.0, 0, w * i / 3.0, h], width=1)
                    Line(points=[0, h * i / 3.0, w, h * i / 3.0], width=1)
            elif gm == "Tỷ lệ vàng":
                Color(0.95, 0.82, 0.30, 0.55)
                for f in (0.382, 0.618):
                    Line(points=[w * f, 0, w * f, h], width=1)
                    Line(points=[0, h * f, w, h * f], width=1)
            if mode == "Đường phố":
                Color(*YEL)
                bx0, bx1, by0, by1 = w * 0.22, w * 0.78, h * 0.34, h * 0.72
                ln = dp(20)
                for pts in (
                    [bx0, by0, bx0 + ln, by0], [bx0, by0, bx0, by0 + ln],
                    [bx1, by0, bx1 - ln, by0], [bx1, by0, bx1, by0 + ln],
                    [bx0, by1, bx0 + ln, by1], [bx0, by1, bx0, by1 - ln],
                    [bx1, by1, bx1 - ln, by1], [bx1, by1, bx1, by1 - ln],
                ):
                    Line(points=pts, width=dp(1.6))
            elif mode == "Thiên văn":
                Color(0.95, 0.85, 0.40, 0.65)
                Line(circle=(w * 0.5, h * 0.56, dp(48)), width=dp(1.1))
                Line(circle=(w * 0.5, h * 0.56, dp(32)), width=dp(0.8))

    # ------------------------------------------------------------ Điều khiển
    def set_mode(self, idx):
        self.mode_idx = max(0, min(len(MODES) - 1, idx))
        self.styles_open = False
        mode = MODES[self.mode_idx]
        self.params.portrait = (mode == "Chân dung")
        self.params.doc_scan_hint = (mode == "Quét TL")
        self.lbl_badge.text = "RAW" if mode == "Pro" else ("DOC" if mode == "Quét TL" else "AI")
        for i, b in enumerate(self.mode_btns):
            b.set_active(i == self.mode_idx)
        self._rebuild_panel()

    def set_zoom(self, v):
        self.params.zoom = float(v)
        for zv, zb in self.zoom_btns:
            zb.set_active(abs(zv - v) < 0.01)
        self.toast(f"Zoom {v:g}× ({_zoom_to_mm(v)}mm)", 1.4)

    def cycle_eis(self):
        self.eis_mode_idx = (self.eis_mode_idx + 1) % 3
        if self.eis_mode_idx == 0:
            self.params.eis_on = False
            self.btn_eis.text = "EIS Tắt"
            self.btn_eis.set_active(False)
            self.toast("Chống rung: Tắt")
        elif self.eis_mode_idx == 1:
            self.params.eis_on = True
            self.proc.eis.set_mode("standard")
            self.proc.eis.reset()
            self.btn_eis.text = "EIS Std"
            self.btn_eis.set_active(True)
            self.toast("Chống rung 3 trục: Chuẩn")
        else:
            self.params.eis_on = True
            self.proc.eis.set_mode("action")
            self.proc.eis.reset()
            self.btn_eis.text = "EIS ACT"
            self.btn_eis.set_active(True)
            self.toast("Chống rung 3 trục: ACTION MODE")

    def cycle_grid(self):
        self.grid_idx = (self.grid_idx + 1) % len(GRID_MODES)
        self.btn_grid.text = "Lưới" if self.grid_idx == 0 else GRID_MODES[self.grid_idx]
        self.btn_grid.set_active(self.grid_idx != 0)

    def cycle_aspect(self):
        self.aspect_idx = (self.aspect_idx + 1) % len(ASPECT_OPTS)
        asp = ASPECT_OPTS[self.aspect_idx]
        self.btn_asp.text = asp
        self.btn_asp.set_active(asp != "Full")

    def toggle_styles(self):
        self.styles_open = not self.styles_open
        self.btn_style.set_active(self.styles_open or self.params.style_name != "Standard")
        self._rebuild_panel()

    def switch_camera(self):
        self.front_cam = not self.front_cam
        self.cam_index = 1 if self.front_cam else 0
        self.btn_flip.set_active(self.front_cam)
        self._open_camera(self.cam_index)
        self.toast("Camera trước" if self.front_cam else "Camera sau")

    # ------------------------------------------------------------ Panels
    def _rebuild_panel(self):
        self.panel_box.clear_widgets()
        mode = MODES[self.mode_idx]
        p = self.params

        if self.styles_open:
            self.panel_box.height = dp(148)
            self.panel_box.opacity = 1
            pr = BoxLayout(size_hint=(1, None), height=dp(30), spacing=dp(4))
            for nm, tn, cl, inten in STYLE_PRESETS:
                b = GlassButton(text=nm.split()[0], active=(p.style_name == nm), font_size=dp(10))
                b.bind(on_release=lambda _b, n=nm, t=tn, c=cl, iv=inten: self._apply_style(n, t, c, iv))
                pr.add_widget(b)
            self.panel_box.add_widget(pr)
            self._add_slider("Tone", p.style_tone, -100, 100, lambda v: setattr(p, "style_tone", v))
            self._add_slider("Color", p.style_color, -100, 100, lambda v: setattr(p, "style_color", v))
            self._add_slider("Cường độ %", p.style_intensity, 0, 100, lambda v: setattr(p, "style_intensity", v))
            return

        if mode == "Chân dung":
            self.panel_box.height = dp(76)
            self.panel_box.opacity = 1
            self.panel_box.add_widget(Label(text="Depth Control (Khẩu độ f/1.2 – f/16)", font_size=dp(11), color=YEL, size_hint=(1, None), height=dp(20)))
            self._add_slider("Bokeh", p.blur, 0, 100, lambda v: setattr(p, "blur", v))
        elif mode == "Đêm":
            self.panel_box.height = dp(66)
            self.panel_box.opacity = 1
            row = BoxLayout(spacing=dp(5))
            for i, (lbl, nf) in enumerate(NIGHT_OPTS):
                b = GlassButton(text=f"{lbl} ({nf}f)", active=(i == self.night_idx), font_size=dp(10),
                                on_release=lambda _b, ii=i: self._set_night(ii))
                row.add_widget(b)
            self.panel_box.add_widget(row)
        elif mode == "Đường phố":
            self.panel_box.height = dp(82)
            self.panel_box.opacity = 1
            row = BoxLayout(size_hint=(1, None), height=dp(32), spacing=dp(5))
            for i, (lbl, _z) in enumerate(SNAP_FOCUS_OPTS):
                b = GlassButton(text=lbl, active=(i == self.snap_idx), font_size=dp(11),
                                on_release=lambda _b, ii=i: self._set_snap(ii))
                row.add_widget(b)
            bw = GlassButton(text="B&W", active=self.street_bw, font_size=dp(11), on_release=lambda *_: self._toggle_street_bw())
            row.add_widget(bw)
            self.panel_box.add_widget(row)
            self.panel_box.add_widget(Label(text=f"35mm • F2.0  |  ZONE: {SNAP_FOCUS_OPTS[self.snap_idx][1]}",
                                            font_size=dp(11), color=YEL))
        elif mode == "Thiên văn":
            self.panel_box.height = dp(66)
            self.panel_box.opacity = 1
            row = BoxLayout(spacing=dp(4))
            for i, (lbl, _nf) in enumerate(ASTRO_OPTS):
                b = GlassButton(text=lbl, active=(i == self.astro_idx), font_size=dp(10),
                                on_release=lambda _b, ii=i: self._set_astro(ii))
                row.add_widget(b)
            self.panel_box.add_widget(row)
        elif mode == "Pro":
            self.panel_box.height = dp(136)
            self.panel_box.opacity = 1
            row = BoxLayout(size_hint=(1, None), height=dp(30), spacing=dp(6))
            row.add_widget(GlassButton(text="Hist", active=self.hist_on, font_size=dp(10),
                                       on_release=lambda *_: self._flip_flag("hist_on")))
            row.add_widget(GlassButton(text="Zebra", active=self.zebra_on, font_size=dp(10),
                                       on_release=lambda *_: self._flip_flag("zebra_on")))
            row.add_widget(GlassButton(text="Peaking", active=self.peaking_on, font_size=dp(10),
                                       on_release=lambda *_: self._flip_flag("peaking_on")))
            self.panel_box.add_widget(row)
            self._add_slider("Sáng", p.bright, -100, 100, lambda v: setattr(p, "bright", v))
            self._add_slider("T.phản", p.contrast, 0.5, 2.0, lambda v: setattr(p, "contrast", v))
            self._add_slider("Bão hòa", p.sat, 0.0, 2.0, lambda v: setattr(p, "sat", v))
        elif mode == "Quét TL":
            self.panel_box.height = dp(66)
            self.panel_box.opacity = 1
            row = BoxLayout(spacing=dp(6))
            row.add_widget(GlassButton(text="B&W" if self.doc_bw else "Màu", active=self.doc_bw,
                                       on_release=lambda *_: self._toggle_doc_bw()))
            row.add_widget(GlassButton(text="Xuất PDF", active=self.doc_pdf,
                                       on_release=lambda *_: self._toggle_doc_pdf()))
            self.panel_box.add_widget(row)
        else:
            self.panel_box.opacity = 0

    def _add_slider(self, name, val, lo, hi, setter):
        row = BoxLayout(size_hint=(1, None), height=dp(26), spacing=dp(6))
        row.add_widget(Label(text=name, size_hint=(None, 1), width=dp(62), font_size=dp(11), color=WHITE))
        sl = Slider(min=lo, max=hi, value=val)
        sl.bind(value=lambda _s, v: setter(float(v)))
        row.add_widget(sl)
        self.panel_box.add_widget(row)

    def _apply_style(self, nm, tn, cl, inten):
        self.params.style_name = nm
        self.params.style_tone = tn
        self.params.style_color = cl
        self.params.style_intensity = inten
        self.btn_style.set_active(nm != "Standard")
        self._rebuild_panel()

    def _set_night(self, i):
        self.night_idx = i
        self._rebuild_panel()

    def _set_snap(self, i):
        self.snap_idx = i
        self._rebuild_panel()

    def _toggle_street_bw(self):
        self.street_bw = not self.street_bw
        self.params.lut_name = "Đen trắng" if self.street_bw else "Gốc"
        self._rebuild_panel()

    def _set_astro(self, i):
        self.astro_idx = i
        self._rebuild_panel()

    def _flip_flag(self, attr):
        setattr(self, attr, not getattr(self, attr))
        self._rebuild_panel()

    def _toggle_doc_bw(self):
        self.doc_bw = not self.doc_bw
        self._rebuild_panel()

    def _toggle_doc_pdf(self):
        self.doc_pdf = not self.doc_pdf
        self._rebuild_panel()

    # ------------------------------------------------------------ Chụp ảnh
    def take_photo(self):
        if self.last_raw is None:
            self.toast("Chưa có khung hình để chụp")
            return
        mode = MODES[self.mode_idx]
        os.makedirs(self.save_dir, exist_ok=True)

        if mode in ("Đêm", "Thiên văn"):
            nf = NIGHT_OPTS[self.night_idx][1] if mode == "Đêm" else ASTRO_OPTS[self.astro_idx][1]
            frames = [self.last_raw.copy()]
            if self.cap is not None and self.cap.isOpened():
                for _ in range(nf - 1):
                    ok, fr = self.cap.read()
                    if ok and fr is not None:
                        frames.append(fr)
            stacked = night_stack(frames)
            img = self.proc.process(stacked if stacked is not None else self.last_raw, detect_now=True, preview=False)
        else:
            frames = [self.last_raw.copy()]
            if self.eis_mode_idx > 0 and self.cap is not None and self.cap.isOpened():
                for _ in range(3):
                    ok, fr = self.cap.read()
                    if ok and fr is not None:
                        frames.append(fr)
            base_raw = stabilize_photo_burst(frames) if len(frames) > 1 else self.last_raw.copy()
            img = self.proc.process(base_raw, detect_now=True, preview=False)

        if mode == "Quét TL":
            img = scan_document(img, bw=self.doc_bw)
            if self.doc_pdf:
                try:
                    pdf_p = save_document_pdf(img, os.path.join(self.save_dir, "PDF"))
                    self.toast("Đã xuất PDF: " + os.path.basename(pdf_p), 3.2)
                except Exception as e:
                    self.toast(f"Lỗi PDF: {e}")

        img = crop_aspect(img, ASPECT_OPTS[self.aspect_idx])
        if self.cfg.get("enhance", True) and mode in ("Ảnh", "Chân dung", "Đêm"):
            try:
                img, _ = finish_still(img, 1.12 if mode == "Đêm" else 1.0, portrait=(mode == "Chân dung"))
            except Exception:
                pass
        if self.cfg.get("watermark", False):
            wm = f"{self.cfg.get('wm_name', 'FLAGSHIP CAM')}  |  {_zoom_to_mm(self.params.zoom)}mm f/{self.params.aperture:.1f}  |  {time.strftime('%Y.%m.%d')}"
            img = add_watermark(img, wm)

        name = f"IMG_{time.strftime('%Y%m%d_%H%M%S')}.jpg"
        path = os.path.join(self.save_dir, name)
        cv2.imwrite(path, img, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
        self.last_photo = path
        self.toast("Đã lưu: " + name)

    # ------------------------------------------------------------ Gallery & Cài đặt
    def open_gallery(self):
        photos = []
        if os.path.isdir(self.save_dir):
            photos = sorted(
                [os.path.join(self.save_dir, f) for f in os.listdir(self.save_dir) if f.lower().endswith((".jpg", ".png"))],
                key=os.path.getmtime, reverse=True,
            )
        if not photos:
            self.toast("Chưa có ảnh nào trong thư viện")
            return
        box = BoxLayout(orientation="vertical", spacing=dp(8), padding=dp(8))
        im_w = Image(allow_stretch=True, keep_ratio=True)
        lbl = Label(text=os.path.basename(photos[0]), size_hint=(1, None), height=dp(24), font_size=dp(12))
        state = {"i": 0}

        def show_cur():
            p = photos[state["i"]]
            bgr = cv2.imread(p)
            if bgr is not None:
                im_w.texture = _bgr_to_texture(bgr)
            lbl.text = f"{state['i'] + 1}/{len(photos)} · {os.path.basename(p)}"

        def step(d):
            state["i"] = (state["i"] + d) % len(photos)
            show_cur()

        bar = BoxLayout(size_hint=(1, None), height=dp(40), spacing=dp(8))
        bar.add_widget(GlassButton(text="◀ Trước", on_release=lambda *_: step(-1)))
        bar.add_widget(GlassButton(text="Sau ▶", on_release=lambda *_: step(1)))
        pop = Popup(title="Thư viện ảnh", content=box, size_hint=(0.94, 0.86))
        bar.add_widget(GlassButton(text="Đóng", on_release=lambda *_: pop.dismiss()))
        box.add_widget(lbl)
        box.add_widget(im_w)
        box.add_widget(bar)
        show_cur()
        pop.open()

    def open_settings(self):
        box = BoxLayout(orientation="vertical", spacing=dp(10), padding=dp(12))
        wm_btn = ToggleButton(text="Watermark: " + ("BẬT" if self.cfg.get("watermark") else "TẮT"),
                              state="down" if self.cfg.get("watermark") else "normal",
                              size_hint=(1, None), height=dp(42))
        enh_btn = ToggleButton(text="Tối ưu AI: " + ("BẬT" if self.cfg.get("enhance", True) else "TẮT"),
                               state="down" if self.cfg.get("enhance", True) else "normal",
                               size_hint=(1, None), height=dp(42))
        lut_btn = GlassButton(text="Bộ lọc màu: " + self.params.lut_name, size_hint=(1, None), height=dp(42))

        def cycle_lut(*_):
            i = (BUILTIN_LUTS.index(self.params.lut_name) + 1) % len(BUILTIN_LUTS) if self.params.lut_name in BUILTIN_LUTS else 0
            self.params.lut_name = BUILTIN_LUTS[i]
            lut_btn.text = "Bộ lọc màu: " + self.params.lut_name

        lut_btn.bind(on_release=cycle_lut)
        wm_btn.bind(state=lambda _b, s: setattr(wm_btn, "text", "Watermark: " + ("BẬT" if s == "down" else "TẮT")))
        enh_btn.bind(state=lambda _b, s: setattr(enh_btn, "text", "Tối ưu AI: " + ("BẬT" if s == "down" else "TẮT")))

        pop = Popup(title="Cài đặt Flagship Camera", content=box, size_hint=(0.9, 0.56))

        def save_and_close(*_):
            self.cfg["watermark"] = (wm_btn.state == "down")
            self.cfg["enhance"] = (enh_btn.state == "down")
            self.app.save_cfg()
            pop.dismiss()

        box.add_widget(wm_btn)
        box.add_widget(enh_btn)
        box.add_widget(lut_btn)
        box.add_widget(Label(text=f"Lưu ảnh tại: {self.save_dir}", font_size=dp(11), color=MUTED))
        box.add_widget(GlassButton(text="Lưu & Đóng", active=True, size_hint=(1, None), height=dp(44), on_release=save_and_close))
        pop.open()

    def stop(self):
        if self.cap is not None:
            try:
                self.cap.release()
            except Exception:
                pass


class PhoneCameraApp(App):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.cfg_path = os.path.join(self.user_data_dir if platform == "android" else os.path.dirname(os.path.abspath(__file__)), "mobile_settings.json")
        self.cfg = {"watermark": False, "enhance": True, "wm_name": "FLAGSHIP CAM"}
        try:
            if os.path.isfile(self.cfg_path):
                with open(self.cfg_path, "r", encoding="utf-8") as f:
                    self.cfg.update(json.load(f))
        except Exception:
            pass

    def save_cfg(self):
        try:
            os.makedirs(os.path.dirname(self.cfg_path), exist_ok=True)
            with open(self.cfg_path, "w", encoding="utf-8") as f:
                json.dump(self.cfg, f, ensure_ascii=False, indent=2)
        except Exception:
            pass

    def get_save_dir(self):
        if platform == "android":
            try:
                from android.storage import primary_external_storage_path
                return os.path.join(primary_external_storage_path(), "DCIM", "PhoneCameraProAI")
            except Exception:
                return os.path.join(self.user_data_dir, "photos")
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), "output", "photos")

    def build(self):
        self.title = "Phone Camera Pro AI"
        if platform == "android":
            try:
                from android.permissions import Permission, request_permissions
                request_permissions([
                    Permission.CAMERA,
                    Permission.READ_EXTERNAL_STORAGE,
                    Permission.WRITE_EXTERNAL_STORAGE,
                ])
            except Exception:
                pass
        self.root_ui = CameraRoot(self)
        return self.root_ui

    def on_stop(self):
        if hasattr(self, "root_ui"):
            self.root_ui.stop()


if __name__ == "__main__":
    PhoneCameraApp().run()
