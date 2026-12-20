# -*- coding: utf-8 -*-
"""AI Vision Core: YuNet Face+5-Landmark, PPHumanSeg Portrait Matting, MediaPipe Palm Gesture, Scene AI."""
import os
import threading
import time
import urllib.request

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(HERE, "models")

MODEL_URLS = {
    "yunet.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx",
    "pphumanseg.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/human_segmentation_pphumanseg/human_segmentation_pphumanseg_2023mar.onnx",
    "palm.onnx": "https://github.com/opencv/opencv_zoo/raw/main/models/palm_detection_mediapipe/palm_detection_mediapipe_2023feb.onnx",
}


def _build_palm_anchors():
    """Tạo đúng 2016 SSD anchor chuẩn cho MediaPipe Palm Detection (24x24x2 + 12x12x6)."""
    g24_y, g24_x = np.mgrid[0:24, 0:24]
    a24 = np.stack([(g24_x + 0.5) / 24.0, (g24_y + 0.5) / 24.0], axis=-1).reshape(-1, 2)
    a24 = np.repeat(a24, 2, axis=0)

    g12_y, g12_x = np.mgrid[0:12, 0:12]
    a12 = np.stack([(g12_x + 0.5) / 12.0, (g12_y + 0.5) / 12.0], axis=-1).reshape(-1, 2)
    a12 = np.repeat(a12, 6, axis=0)
    return np.vstack([a24, a12]).astype(np.float32)


class AIVisionEngine:
    """Bộ não AI thị giác hợp nhất (chạy thuần OpenCV 5 DNN, tự tải model nền nếu thiếu)."""

    def __init__(self):
        self._lock = threading.Lock()
        self._yunet = None
        self._yunet_size = (0, 0)
        self._seg_net = None
        self._palm_net = None
        self._palm_anchors = _build_palm_anchors()
        self._seg_ema = None
        self._seg_n = 0
        self._scene_n = 0
        self._prev_gray = None
        self._horizon_ema = 0.0
        self._downloading = False

        # Trạng thái suy luận mới nhất (tọa độ chuẩn hóa 0..1)
        self.faces = []          # [(fx, fy, fw, fh)]
        self.landmarks = []      # [dict(re, le, nose, mr, ml, tilt, score)]
        self.palms = []          # [(px, py, pw, ph, score)]
        self.scene_info = {
            "label": "Chuẩn",
            "icon": "🤖",
            "luma": 120.0,
            "backlit": False,
            "low_light": False,
            "macro": False,
            "motion": 0.0,
            "horizon": 0.0,
            "compose": None,     # (cx, cy, tx, ty, aligned_bool)
            "doc_quad": None,    # [(x,y)x4] normalized 0..1
        }
        self._load_models()

    def _model_path(self, fname):
        return os.path.join(MODELS_DIR, fname)

    def _load_models(self):
        os.makedirs(MODELS_DIR, exist_ok=True)
        yp = self._model_path("yunet.onnx")
        if os.path.isfile(yp) and os.path.getsize(yp) > 10000:
            try:
                self._yunet = cv2.FaceDetectorYN.create(yp, "", (320, 320), 0.62, 0.3, 100)
                self._yunet_size = (320, 320)
            except Exception:
                self._yunet = None
        sp = self._model_path("pphumanseg.onnx")
        if os.path.isfile(sp) and os.path.getsize(sp) > 100000:
            try:
                self._seg_net = cv2.dnn.readNet(sp)
            except Exception:
                self._seg_net = None
        pp = self._model_path("palm.onnx")
        if os.path.isfile(pp) and os.path.getsize(pp) > 100000:
            try:
                self._palm_net = cv2.dnn.readNet(pp)
            except Exception:
                self._palm_net = None

        missing = [k for k in MODEL_URLS if not os.path.isfile(self._model_path(k))]
        if missing and not self._downloading:
            self._downloading = True
            threading.Thread(target=self._download_missing, args=(missing,), daemon=True).start()

    def _download_missing(self, missing):
        try:
            for k in missing:
                p = self._model_path(k)
                if not os.path.isfile(p):
                    data = urllib.request.urlopen(MODEL_URLS[k], timeout=20).read()
                    if len(data) > 10000:
                        with open(p, "wb") as f:
                            f.write(data)
            with self._lock:
                self._load_models()
        except Exception:
            pass
        finally:
            self._downloading = False

    # ------------------------------------------------------------ Khuôn mặt + 5 điểm mốc
    def detect_faces(self, img):
        """Phát hiện khuôn mặt + 5 mốc (mắt phải, mắt trái, mũi, 2 khóe miệng) bằng YuNet."""
        h, w = img.shape[:2]
        if w < 32 or h < 32:
            return [], []
        sw = 240
        sh = max(64, int(sw * h / float(w)))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)

        faces_norm, lms_norm = [], []
        if self._yunet is not None:
            try:
                with self._lock:
                    if self._yunet_size != (sw, sh):
                        self._yunet.setInputSize((sw, sh))
                        self._yunet_size = (sw, sh)
                    _, dets = self._yunet.detect(small)
                if dets is not None and len(dets) > 0:
                    # Sắp xếp mặt lớn & rõ nhất lên đầu
                    dets = sorted(dets, key=lambda d: d[2] * d[3] * d[14], reverse=True)
                    for d in dets[:4]:
                        x, y, fw, fh = d[0] / sw, d[1] / sh, d[2] / sw, d[3] / sh
                        re = (float(d[4] / sw), float(d[5] / sh))
                        le = (float(d[6] / sw), float(d[7] / sh))
                        nose = (float(d[8] / sw), float(d[9] / sh))
                        mr = (float(d[10] / sw), float(d[11] / sh))
                        ml = (float(d[12] / sw), float(d[13] / sh))
                        tilt = float(np.degrees(np.arctan2((le[1] - re[1]) * h, max(1.0, (le[0] - re[0]) * w))))
                        faces_norm.append((float(x), float(y), float(fw), float(fh)))
                        lms_norm.append({
                            "re": re, "le": le, "nose": nose, "mr": mr, "ml": ml,
                            "tilt": tilt, "score": float(d[14]),
                        })
            except Exception:
                pass

        # Fallback nếu chưa có YuNet: dùng vùng da trung tâm thông minh
        if not faces_norm and self._yunet is None:
            ycrcb = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
            mask = cv2.inRange(ycrcb, np.array([30, 133, 77], np.uint8), np.array([255, 173, 127], np.uint8))
            mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
            cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if cnts:
                c = max(cnts, key=cv2.contourArea)
                area = cv2.contourArea(c)
                if area > sw * sh * 0.03:
                    x, y, fw, fh = cv2.boundingRect(c)
                    faces_norm.append((x / float(sw), y / float(sh), fw / float(sw), fh / float(sh)))

        self.faces = faces_norm
        self.landmarks = lms_norm
        return faces_norm, lms_norm

    # ------------------------------------------------------------ Tách nền Chân dung (PPHumanSeg)
    def segment_person(self, img, preview=True):
        """Trả về alpha matte float32 (0..1) tách người, tóc, kính khỏi nền."""
        h, w = img.shape[:2]
        if self._seg_net is None:
            return None
        self._seg_n += 1
        # Khi preview: suy luận mỗi 3 khung + EMA mượt chống nhấp nháy
        if preview and self._seg_ema is not None and self._seg_n % 3 != 1:
            if self._seg_ema.shape == (h, w):
                return self._seg_ema
            return cv2.resize(self._seg_ema, (w, h), interpolation=cv2.INTER_LINEAR)

        try:
            rgb = cv2.cvtColor(cv2.resize(img, (192, 192), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
            norm = (rgb.astype(np.float32) / 255.0 - 0.5) / 0.5
            blob = cv2.dnn.blobFromImage(norm)
            with self._lock:
                self._seg_net.setInput(blob)
                out = self._seg_net.forward()
            # Softmax logit chênh lệch foreground - background để có biên tóc mềm
            diff = np.clip(out[0, 1] - out[0, 0], -10.0, 10.0)
            prob_192 = (1.0 / (1.0 + np.exp(-diff))).astype(np.float32)

            # Lọc biên ở 192x192 rồi phóng về kích thước khung hình
            gray_sm = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
            edges = cv2.Canny(gray_sm, 55, 145)
            prob_blur = cv2.GaussianBlur(prob_192, (0, 0), 1.8)
            edge_w = cv2.GaussianBlur(edges.astype(np.float32) / 255.0, (5, 5), 0)
            refined = prob_192 * (0.45 + 0.55 * edge_w) + prob_blur * (0.55 - 0.55 * edge_w)
            refined = np.clip((refined - 0.12) / 0.76, 0.0, 1.0)

            matte = cv2.resize(refined, (w, h), interpolation=cv2.INTER_LINEAR)
            if preview:
                if self._seg_ema is not None and self._seg_ema.shape == matte.shape:
                    matte = (self._seg_ema * 0.35 + matte * 0.65).astype(np.float32)
                self._seg_ema = matte
            return matte
        except Exception:
            return None

    def reset_temporal(self):
        self._seg_ema = None
        self._prev_gray = None

    # ------------------------------------------------------------ Nhận diện bàn tay (Hands-free)
    def detect_palm(self, img):
        """Nhận diện giơ bàn tay bằng MediaPipe Palm ONNX -> [(px, py, pw, ph, score)]."""
        if self._palm_net is None:
            return []
        h, w = img.shape[:2]
        ratio = 192.0 / max(h, w)
        rh, rw = max(1, int(h * ratio)), max(1, int(w * ratio))
        resized = cv2.resize(img, (rw, rh), interpolation=cv2.INTER_AREA)
        pad_h, pad_w = 192 - rh, 192 - rw
        top, left = pad_h // 2, pad_w // 2
        padded = cv2.copyMakeBorder(resized, top, pad_h - top, left, pad_w - left,
                                    cv2.BORDER_CONSTANT, value=(0, 0, 0))
        inp = (cv2.cvtColor(padded, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0)[None, ...]
        try:
            with self._lock:
                self._palm_net.setInput(inp)
                outs = self._palm_net.forward(self._palm_net.getUnconnectedOutLayersNames())
            # outs có thể đổi thứ tự, phân biệt qua shape (1, 2016, 1) vs (1, 2016, 18)
            if outs[0].shape[-1] == 1:
                scores_raw, boxes_raw = outs[0][0, :, 0], outs[1][0]
            else:
                boxes_raw, scores_raw = outs[0][0], outs[1][0, :, 0]
            scores = 1.0 / (1.0 + np.exp(-np.clip(scores_raw, -15, 15)))
            mask = scores >= 0.65
            if not np.any(mask):
                self.palms = []
                return []
            sc = scores[mask]
            bd = boxes_raw[mask, :4] / 192.0
            anc = self._palm_anchors[mask]
            scale = float(max(h, w))
            cx = (bd[:, 0] + anc[:, 0]) * scale - left / ratio
            cy = (bd[:, 1] + anc[:, 1]) * scale - top / ratio
            bw = bd[:, 2] * scale
            bh = bd[:, 3] * scale
            xywh = np.stack([cx - bw / 2, cy - bh / 2, bw, bh], axis=1)
            keep = cv2.dnn.NMSBoxes(xywh.tolist(), sc.tolist(), 0.65, 0.35)
            palms = []
            if len(keep) > 0:
                for idx in np.array(keep).ravel():
                    bx, by, bww, bhh = xywh[idx]
                    palms.append((float(bx / w), float(by / h), float(bww / w), float(bhh / h), float(sc[idx])))
            self.palms = palms
            return palms
        except Exception:
            self.palms = []
            return []

    # ------------------------------------------------------------ Phân tích Nụ cười & Nhắm mắt
    def is_smiling(self):
        """Ước lượng nụ cười từ tỷ lệ độ rộng miệng / khoảng cách hai mắt của YuNet."""
        if not self.landmarks:
            return False
        lm = self.landmarks[0]
        eye_d = float(np.hypot(lm["le"][0] - lm["re"][0], lm["le"][1] - lm["re"][1]))
        mouth_w = float(np.hypot(lm["ml"][0] - lm["mr"][0], lm["ml"][1] - lm["mr"][1]))
        if eye_d < 0.02:
            return False
        return (mouth_w / eye_d) >= 0.80

    def check_eyes_closed(self, img):
        """Kiểm tra nhắm mắt dựa trên tọa độ mắt YuNet và độ tương phản đồng tử."""
        if not self.landmarks:
            return False
        h, w = img.shape[:2]
        lm = self.landmarks[0]
        eye_d = float(np.hypot((lm["le"][0] - lm["re"][0]) * w, (lm["le"][1] - lm["re"][1]) * h))
        if eye_d < 22.0:
            return False
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        closed_cnt = 0
        for pt in (lm["re"], lm["le"]):
            ex, ey = int(pt[0] * w), int(pt[1] * h)
            rx, ry = max(6, int(eye_d * 0.22)), max(4, int(eye_d * 0.14))
            patch = gray[max(0, ey - ry):min(h, ey + ry), max(0, ex - rx):min(w, ex + rx)]
            if patch.size < 25:
                continue
            # Mắt mở có chênh lệch sáng tối (tròng trắng vs đồng tử) rõ hơn hẳn mắt nhắm
            p10, p90 = np.percentile(patch, [12, 88])
            if (p90 - p10) < 28.0:
                closed_cnt += 1
        return closed_cnt >= 2

    # ------------------------------------------------------------ AI Scene Brain + Horizon + Composition
    def analyze_scene(self, img, detect_doc=False):
        """Phân tích cảnh AI (độ sáng, ngược sáng, đường chân trời, bố cục tỷ lệ vàng, tài liệu)."""
        self._scene_n += 1
        h, w = img.shape[:2]
        sw = 180
        sh = max(90, int(sw * h / float(w)))
        small = cv2.resize(img, (sw, sh), interpolation=cv2.INTER_AREA)
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        luma = float(gray.mean())
        p10, p50, p90 = np.percentile(gray, [10, 50, 90])
        clip_hi = float((gray >= 246).mean())
        backlit = bool(clip_hi > 0.05 and p50 < 125 and (p90 - p10) > 130)
        low_light = bool(luma < 62.0)

        # Năng lượng chuyển động giữa các khung
        motion = 0.0
        if self._prev_gray is not None and self._prev_gray.shape == gray.shape:
            motion = float(np.mean(cv2.absdiff(self._prev_gray, gray)))
        self._prev_gray = gray

        # Đường chân trời (Horizon Leveler) từ các cạnh ngang trội nhất
        edges = cv2.Canny(gray, 55, 155)
        lines = cv2.HoughLinesP(edges, 1, np.pi / 180.0, 38, minLineLength=sw * 0.25, maxLineGap=10)
        angles = []
        if lines is not None:
            for ln in np.asarray(lines).reshape(-1, 4)[:24]:
                x1, y1, x2, y2 = ln
                ang = float(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
                if abs(ang) <= 22.0:
                    angles.append(ang)
        if angles:
            med_ang = float(np.median(angles))
            self._horizon_ema = self._horizon_ema * 0.78 + med_ang * 0.22
        else:
            self._horizon_ema *= 0.85

        # Cận cảnh (Macro): tâm ảnh cực nét trong khi rìa mờ (độ sâu trường ảnh nông)
        c_lap = float(cv2.Laplacian(gray[sh // 4:3 * sh // 4, sw // 4:3 * sw // 4], cv2.CV_32F).var())
        f_lap = float(cv2.Laplacian(gray, cv2.CV_32F).var())
        macro = bool(c_lap > 210.0 and c_lap > f_lap * 1.48)

        # Gợi ý bố cục tỷ lệ vàng (nếu có khuôn mặt hoặc điểm nhấn trung tâm)
        compose = None
        if self.faces:
            fx, fy, fw, fh = self.faces[0]
            sx, sy = fx + fw * 0.5, fy + fh * 0.42
            pts = [(0.382, 0.382), (0.618, 0.382), (0.382, 0.618), (0.618, 0.618)]
            tx, ty = min(pts, key=lambda pt: (pt[0] - sx) ** 2 + (pt[1] - sy) ** 2)
            aligned = (abs(tx - sx) < 0.065 and abs(ty - sy) < 0.065)
            compose = (sx, sy, tx, ty, aligned)

        # Tứ giác tài liệu trực tiếp (khi đang bật Quét tài liệu hoặc nghi ngờ tài liệu)
        doc_quad = None
        if detect_doc:
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            de = cv2.Canny(blur, 50, 150)
            cnts, _ = cv2.findContours(de, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
            cnts = sorted(cnts, key=cv2.contourArea, reverse=True)[:5]
            for c in cnts:
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.025 * peri, True)
                if len(approx) == 4 and cv2.contourArea(approx) > sw * sh * 0.16:
                    pts = approx.reshape(4, 2).astype(np.float32)
                    doc_quad = [(float(px / sw), float(py / sh)) for px, py in pts]
                    break

        if doc_quad is not None:
            label, icon = "Tài liệu", "📄"
        elif low_light:
            label, icon = "Thiếu sáng · Đêm", "🌙"
        elif backlit:
            label, icon = "Ngược sáng · HDR", "☀"
        elif self.faces:
            label, icon = "Chân dung", "👤"
        elif macro:
            label, icon = "Siêu cận cảnh", "✿"
        elif motion > 14.0:
            label, icon = "Chuyển động", "🏃"
        else:
            label, icon = "Chuẩn AI", "🤖"

        self.scene_info = {
            "label": label,
            "icon": icon,
            "luma": luma,
            "backlit": backlit,
            "low_light": low_light,
            "macro": macro,
            "motion": motion,
            "horizon": float(self._horizon_ema),
            "compose": compose,
            "doc_quad": doc_quad,
        }
        return self.scene_info
