import hmac
import os
import threading
import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

# ===================== YAPILANDIRMA (ENV DEĞİŞKENLERİ) =====================
API_KEY = os.getenv("API_KEY", "plotter-gizli-anahtar-2026")

A5_WIDTH_MM = float(os.getenv("A5_WIDTH_MM", "210.0"))
A5_HEIGHT_MM = float(os.getenv("A5_HEIGHT_MM", "148.0"))
PX_PER_MM = float(os.getenv("PX_PER_MM", "4.0"))

WARP_W = int(round(A5_WIDTH_MM * PX_PER_MM))   # 840 px
WARP_H = int(round(A5_HEIGHT_MM * PX_PER_MM))  # 592 px

INVERT_X = os.getenv("INVERT_X", "0") == "1"
INVERT_Y = os.getenv("INVERT_Y", "0") == "1"

# Görüntü işleme eşikleri
INK_DIFF_THRESH = int(os.getenv("INK_DIFF_THRESH", "34"))
INK_NORM_MAX = int(os.getenv("INK_NORM_MAX", "212"))
MIN_COMPONENT_AREA = int(os.getenv("MIN_COMPONENT_AREA", "6"))
MIN_POLYLINE_PTS = int(os.getenv("MIN_POLYLINE_PTS", "3"))
SIMPLIFY_EPS_PX = float(os.getenv("SIMPLIFY_EPS_PX", "1.1"))
COMMIT_DILATE_PX = int(os.getenv("COMMIT_DILATE_PX", "4"))
BORDER_MARGIN_PX = int(os.getenv("BORDER_MARGIN_PX", "10"))

# El / hareket / kalın gölge reddetme eşikleri
MAX_SKIN_RATIO = float(os.getenv("MAX_SKIN_RATIO", "0.008"))
MAX_MOTION_RATIO = float(os.getenv("MAX_MOTION_RATIO", "0.018"))
MAX_THICK_DARK_RATIO = float(os.getenv("MAX_THICK_DARK_RATIO", "0.003"))
MAX_NEW_INK_RATIO = float(os.getenv("MAX_NEW_INK_RATIO", "0.075"))
MAX_SKELETON_PIXELS = int(os.getenv("MAX_SKELETON_PIXELS", "24000"))
REQUIRED_STABLE_FRAMES = int(os.getenv("REQUIRED_STABLE_FRAMES", "1"))

# Mantıksal G-code parametreleri (fiziksel X/Y ofseti ve Z yüksekliği ESP32U'da uygulanır)
RAPID_FEED = int(os.getenv("RAPID_FEED", "3600"))
DRAW_FEED = int(os.getenv("DRAW_FEED", "1200"))
Z_FEED = int(os.getenv("Z_FEED", "1500"))
LOGICAL_Z_UP = 5.0
LOGICAL_Z_DOWN = 0.0
MAX_QUEUE_LINES = int(os.getenv("MAX_QUEUE_LINES", "25000"))

app = FastAPI(title="Bulut El Yazisi Plotter API", version="1.0.0")


class CornersPayload(BaseModel):
    # [[x,y], [x,y], [x,y], [x,y]] -> TL, TR, BR, BL (0.0 .. 1.0 normalize)
    corners: List[List[float]]


# ===================== YARDIMCI GÖRÜNTÜ FONKSİYONLARI =====================
def verify_key(provided: Optional[str]) -> None:
    if not provided or not hmac.compare_digest(provided, API_KEY):
        raise HTTPException(status_code=401, detail="Gecersiz X-API-Key")


def order_quad_points(pts: np.ndarray) -> Optional[np.ndarray]:
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    s = pts.sum(axis=1)
    diff = np.diff(pts, axis=1).reshape(4)
    idx = [
        int(np.argmin(s)),     # Sol-üst
        int(np.argmin(diff)),  # Sağ-üst
        int(np.argmax(s)),     # Sağ-alt
        int(np.argmax(diff)),  # Sol-alt
    ]
    if len(set(idx)) != 4:
        return None
    return pts[idx]


def detect_paper_quad(img: np.ndarray) -> Optional[np.ndarray]:
    h, w = img.shape[:2]
    scale = 1.0
    if w > 640:
        scale = 640.0 / float(w)
        small = cv2.resize(img, (640, int(round(h * scale))), interpolation=cv2.INTER_AREA)
    else:
        small = img

    sh, sw = small.shape[:2]
    gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k_close = cv2.getStructuringElement(cv2.MORPH_RECT, (9, 9))
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, k_close)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k_open)

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    min_area = float(sw * sh) * 0.18

    for cnt in contours[:5]:
        area = cv2.contourArea(cnt)
        if area < min_area:
            break
        peri = cv2.arcLength(cnt, True)
        for eps in (0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                ordered = order_quad_points(approx)
                if ordered is None:
                    continue
                top_w = np.linalg.norm(ordered[1] - ordered[0])
                bot_w = np.linalg.norm(ordered[2] - ordered[3])
                left_h = np.linalg.norm(ordered[3] - ordered[0])
                right_h = np.linalg.norm(ordered[2] - ordered[1])
                avg_w = (top_w + bot_w) * 0.5
                avg_h = (left_h + right_h) * 0.5
                if avg_h < 20 or avg_w < 20:
                    continue
                aspect = avg_w / avg_h
                if 0.55 <= aspect <= 2.3:
                    return ordered / scale
    return None


def warp_paper(img: np.ndarray, corners: np.ndarray) -> np.ndarray:
    dst = np.array(
        [[0, 0], [WARP_W - 1, 0], [WARP_W - 1, WARP_H - 1], [0, WARP_H - 1]],
        dtype=np.float32,
    )
    mat = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(img, mat, (WARP_W, WARP_H), flags=cv2.INTER_LINEAR)


def compute_normalized_gray(gray: np.ndarray) -> np.ndarray:
    h, w = gray.shape
    small = cv2.resize(gray, (max(1, w // 2), max(1, h // 2)), interpolation=cv2.INTER_AREA)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    bg_small = cv2.morphologyEx(small, cv2.MORPH_CLOSE, kernel)
    bg_small = cv2.GaussianBlur(bg_small, (11, 11), 0)
    bg = cv2.resize(bg_small, (w, h), interpolation=cv2.INTER_LINEAR)
    bg = np.maximum(bg, 15)
    return cv2.divide(gray, bg, scale=255)


def compute_skin_ratio(bgr: np.ndarray) -> float:
    ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
    lower = np.array([40, 133, 77], dtype=np.uint8)
    upper = np.array([255, 175, 127], dtype=np.uint8)
    skin = cv2.inRange(ycrcb, lower, upper)
    # 1-2 px gürültüyü temizle
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, k)
    return float(cv2.countNonZero(skin)) / float(bgr.shape[0] * bgr.shape[1])


def remove_small_components(mask: np.ndarray, min_area: int) -> np.ndarray:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for idx in range(1, num_labels):
        if stats[idx, cv2.CC_STAT_AREA] >= min_area:
            out[labels == idx] = 255
    return out


def skeletonize_binary(mask: np.ndarray) -> np.ndarray:
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    # Yedek morfolojik iskeletleştirme
    skel = np.zeros(mask.shape, np.uint8)
    element = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
    work = mask.copy()
    for _ in range(40):
        eroded = cv2.erode(work, element)
        opened = cv2.dilate(eroded, element)
        temp = cv2.subtract(work, opened)
        skel = cv2.bitwise_or(skel, temp)
        work = eroded
        if cv2.countNonZero(work) == 0:
            break
    return skel


def trace_skeleton_to_polylines(
    skel: np.ndarray, min_pts: int = MIN_POLYLINE_PTS, eps_px: float = SIMPLIFY_EPS_PX
) -> List[np.ndarray]:
    h, w = skel.shape
    bw = (skel > 0).astype(np.uint8)
    if cv2.countNonZero(bw) == 0:
        return []

    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    deg = cv2.filter2D(bw, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT) * bw
    visited = np.zeros((h, w), dtype=np.uint8)
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]

    def walk(sr: int, sc: int, attach_visited_neighbor: bool) -> List[Tuple[int, int]]:
        path: List[Tuple[int, int]] = []
        if attach_visited_neighbor:
            for dr, dc in neighbors:
                nr, nc = sr + dr, sc + dc
                if 0 <= nr < h and 0 <= nc < w and visited[nr, nc] == 1:
                    path.append((nc, nr))
                    break

        r, c = sr, sc
        visited[r, c] = 1
        path.append((c, r))
        prev_dr, prev_dc = 0, 0

        while True:
            best = None
            best_score = -999
            for dr, dc in neighbors:
                nr, nc = r + dr, c + dc
                if 0 <= nr < h and 0 <= nc < w and bw[nr, nc] == 1 and visited[nr, nc] == 0:
                    if prev_dr == 0 and prev_dc == 0:
                        score = 2 if (abs(dr) + abs(dc) == 1) else 1
                    else:
                        dot = dr * prev_dr + dc * prev_dc
                        ortho = 1 if (abs(dr) + abs(dc) == 1) else 0
                        score = dot * 10 + ortho
                    if score > best_score:
                        best_score = score
                        best = (nr, nc, dr, dc)
            if best is None:
                break
            nr, nc, dr, dc = best
            visited[nr, nc] = 1
            path.append((nc, nr))
            prev_dr, prev_dc = dr, dc
            r, c = nr, nc

        return path

    polylines: List[np.ndarray] = []

    # 1. Geçiş: Uç noktalardan (derece == 1) başla
    for r, c in np.argwhere(deg == 1):
        if visited[r, c] == 0:
            path = walk(int(r), int(c), attach_visited_neighbor=False)
            if len(path) >= min_pts:
                arr = np.array(path, dtype=np.float32).reshape(-1, 1, 2)
                approx = cv2.approxPolyDP(arr, eps_px, False)
                if len(approx) >= 2:
                    polylines.append(approx.reshape(-1, 2))

    # 2. Geçiş: Kalan kapalı döngüler (o, 0, e...) ve kavşak dalları
    for r, c in np.argwhere((bw == 1) & (visited == 0)):
        if visited[r, c] == 0:
            is_dot = int(deg[r, c]) == 0
            path = walk(int(r), int(c), attach_visited_neighbor=(not is_dot))
            if is_dot:
                x, y = float(c), float(r)
                polylines.append(np.array([[x, y], [x + 0.4, y]], dtype=np.float32))
            elif len(path) >= min_pts:
                sx, sy = path[0]
                ex, ey = path[-1]
                closed = abs(sx - ex) <= 1 and abs(sy - ey) <= 1 and len(path) >= 8
                arr = np.array(path, dtype=np.float32).reshape(-1, 1, 2)
                approx = cv2.approxPolyDP(arr, eps_px, closed)
                pts = approx.reshape(-1, 2)
                if closed and len(pts) >= 3:
                    pts = np.vstack([pts, pts[0:1]])
                if len(pts) >= 2:
                    polylines.append(pts)

    return polylines


def order_polylines_nearest(
    polylines: List[np.ndarray], start_xy: Tuple[float, float]
) -> List[np.ndarray]:
    if len(polylines) <= 1:
        return polylines
    remaining = list(polylines)
    ordered: List[np.ndarray] = []
    cur_x, cur_y = start_xy
    while remaining:
        best_i = 0
        best_rev = False
        best_d2 = float("inf")
        for i, pl in enumerate(remaining):
            dx0, dy0 = float(pl[0, 0]) - cur_x, float(pl[0, 1]) - cur_y
            d0 = dx0 * dx0 + dy0 * dy0
            if d0 < best_d2:
                best_d2, best_i, best_rev = d0, i, False
            dx1, dy1 = float(pl[-1, 0]) - cur_x, float(pl[-1, 1]) - cur_y
            d1 = dx1 * dx1 + dy1 * dy1
            if d1 < best_d2:
                best_d2, best_i, best_rev = d1, i, True
        chosen = remaining.pop(best_i)
        if best_rev:
            chosen = chosen[::-1]
        ordered.append(chosen)
        cur_x, cur_y = float(chosen[-1, 0]), float(chosen[-1, 1])
    return ordered


def px_to_mm(px: float, py: float) -> Tuple[float, float]:
    nx = float(px) / float(WARP_W)
    ny = 1.0 - (float(py) / float(WARP_H))
    if INVERT_X:
        nx = 1.0 - nx
    if INVERT_Y:
        ny = 1.0 - ny
    x_mm = max(0.0, min(A5_WIDTH_MM, nx * A5_WIDTH_MM))
    y_mm = max(0.0, min(A5_HEIGHT_MM, ny * A5_HEIGHT_MM))
    return x_mm, y_mm


def encode_jpg(img: np.ndarray, quality: int = 80) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


# ===================== DURUM YÖNETİCİSİ =====================
class PlotterState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.queue: deque[str] = deque()

        self.started_at: float = time.time()
        self.last_frame_at: float = 0.0
        self.last_poll_at: float = 0.0
        self.last_status: str = "BEKLENIYOR"
        self.paper_mode: str = "YOK"

        self.manual_corners_norm: Optional[np.ndarray] = None
        self.locked_corners: Optional[np.ndarray] = None

        self.baseline_gray: Optional[np.ndarray] = None
        self.baseline_norm: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.committed_mask: np.ndarray = np.zeros((WARP_H, WARP_W), dtype=np.uint8)
        self.last_pen_px: Tuple[float, float] = (0.0, float(WARP_H))
        self.stable_streak: int = 0

        self.frames_received: int = 0
        self.frames_skipped: int = 0
        self.total_strokes: int = 0
        self.total_lines_queued: int = 0
        self.total_lines_pulled: int = 0

        self.debug_raw_jpg: bytes = b""
        self.debug_warped_jpg: bytes = b""
        self.debug_ink_jpg: bytes = b""

    def _enqueue_lines_unlocked(self, lines: List[str]) -> int:
        added = 0
        for line in lines:
            if len(self.queue) >= MAX_QUEUE_LINES:
                break
            self.queue.append(line)
            added += 1
        self.total_lines_queued += added
        return added

    def _build_ink_preview(self, warped: np.ndarray, polylines: List[np.ndarray]) -> bytes:
        vis = (warped.astype(np.float32) * 0.65).astype(np.uint8)
        # Önceden gönderilmiş mürekkep: hafif mavi
        vis[self.committed_mask > 0] = (
            vis[self.committed_mask > 0].astype(np.float32) * 0.5 + np.array([130, 60, 0])
        ).astype(np.uint8)
        # Yeni çıkarılan çizgiler: parlak yeşil + başlangıç kırmızı nokta
        for pl in polylines:
            pts_i = np.round(pl).astype(np.int32).reshape(-1, 1, 2)
            cv2.polylines(vis, [pts_i], False, (0, 255, 70), 2, cv2.LINE_AA)
            cv2.circle(vis, (int(pl[0, 0]), int(pl[0, 1])), 3, (0, 0, 255), -1)
        return encode_jpg(vis, 82)

    def process_frame(self, img: np.ndarray, force: bool = False) -> Dict:
        with self.lock:
            now = time.time()
            self.frames_received += 1
            self.last_frame_at = now
            self.debug_raw_jpg = encode_jpg(img, 75)

            h, w = img.shape[:2]

            # 1) Kağıt köşeleri (manuel > kilitli > otomatik tespit > tam kadraj)
            if self.manual_corners_norm is not None:
                corners = self.manual_corners_norm.copy()
                corners[:, 0] *= w
                corners[:, 1] *= h
                self.locked_corners = corners
                self.paper_mode = "MANUEL_KOSE"
            elif self.locked_corners is not None:
                corners = self.locked_corners
            else:
                detected = detect_paper_quad(img)
                if detected is not None:
                    self.locked_corners = detected
                    corners = detected
                    self.paper_mode = "OTO_A5"
                else:
                    corners = np.array(
                        [[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]],
                        dtype=np.float32,
                    )
                    self.paper_mode = "TAM_KADRAJ"

            warped = warp_paper(img, corners)
            self.debug_warped_jpg = encode_jpg(warped, 78)

            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            norm = compute_normalized_gray(gray)
            skin_ratio = compute_skin_ratio(warped)

            # 2) El / ten rengi kontrolü
            if not force and skin_ratio > MAX_SKIN_RATIO:
                self.prev_gray = gray
                self.stable_streak = 0
                self.frames_skipped += 1
                self.last_status = "ATLANDI_EL"
                return {
                    "status": self.last_status,
                    "skin_ratio": round(skin_ratio, 4),
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            # 3) İlk temiz referans kare (baseline)
            if self.baseline_gray is None or self.baseline_norm is None:
                self.baseline_gray = gray.copy()
                self.baseline_norm = norm.copy()
                self.prev_gray = gray.copy()
                self.committed_mask = np.zeros((WARP_H, WARP_W), dtype=np.uint8)
                self.stable_streak = 0
                self.debug_ink_jpg = self._build_ink_preview(warped, [])
                self.last_status = "REFERANS_KAYDEDILDI"
                return {
                    "status": self.last_status,
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            # 4) Ardışık kare hareket kontrolü
            motion_ratio = 0.0
            if self.prev_gray is not None:
                frame_diff = cv2.absdiff(gray, self.prev_gray)
                motion_ratio = float(np.count_nonzero(frame_diff > 22)) / float(WARP_W * WARP_H)
            self.prev_gray = gray.copy()

            if not force and motion_ratio > MAX_MOTION_RATIO:
                self.stable_streak = 0
                self.frames_skipped += 1
                self.last_status = "ATLANDI_HAREKET"
                return {
                    "status": self.last_status,
                    "motion_ratio": round(motion_ratio, 4),
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            # 5) Kalın koyu nesne (kalem gövdesi, kol, sert gölge) kontrolü
            raw_dark = ((self.baseline_gray.astype(np.int16) - gray.astype(np.int16)) > 48).astype(np.uint8) * 255
            k_thick = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
            thick_obj = cv2.erode(raw_dark, k_thick)
            thick_ratio = float(cv2.countNonZero(thick_obj)) / float(WARP_W * WARP_H)

            if not force and thick_ratio > MAX_THICK_DARK_RATIO:
                self.stable_streak = 0
                self.frames_skipped += 1
                self.last_status = "ATLANDI_KOYU_NESNE"
                return {
                    "status": self.last_status,
                    "thick_ratio": round(thick_ratio, 4),
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            self.stable_streak += 1
            if not force and self.stable_streak < REQUIRED_STABLE_FRAMES:
                self.last_status = "STABILITE_BEKLENIYOR"
                return {
                    "status": self.last_status,
                    "stable_streak": self.stable_streak,
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            # 6) Yalnızca yeni eklenen mürekkebin çıkarılması
            norm_diff = self.baseline_norm.astype(np.int16) - norm.astype(np.int16)
            ink_mask = ((norm_diff > INK_DIFF_THRESH) & (norm < INK_NORM_MAX)).astype(np.uint8) * 255

            # Kenar taşma bandını sıfırla
            m = BORDER_MARGIN_PX
            ink_mask[:m, :] = 0
            ink_mask[-m:, :] = 0
            ink_mask[:, :m] = 0
            ink_mask[:, -m:] = 0

            new_ink = cv2.bitwise_and(ink_mask, cv2.bitwise_not(self.committed_mask))
            new_ink = remove_small_components(new_ink, MIN_COMPONENT_AREA)

            new_ink_ratio = float(cv2.countNonZero(new_ink)) / float(WARP_W * WARP_H)
            if new_ink_ratio == 0.0:
                self.last_status = "YENI_YAZI_YOK"
                return {
                    "status": self.last_status,
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            if not force and new_ink_ratio > MAX_NEW_INK_RATIO:
                self.frames_skipped += 1
                self.last_status = "ATLANDI_ASIRI_DEGISIM"
                return {
                    "status": self.last_status,
                    "new_ink_ratio": round(new_ink_ratio, 4),
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            # 7) İskeletleştirme ve vektörleştirme
            skel = skeletonize_binary(new_ink)
            if cv2.countNonZero(skel) > MAX_SKELETON_PIXELS:
                self.frames_skipped += 1
                self.last_status = "ATLANDI_COK_YOGUN"
                return {
                    "status": self.last_status,
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            polylines = trace_skeleton_to_polylines(skel)
            if not polylines:
                self.last_status = "CIZGI_CIKMIYOR"
                return {
                    "status": self.last_status,
                    "paper_mode": self.paper_mode,
                    "queue_len": len(self.queue),
                }

            ordered = order_polylines_nearest(polylines, self.last_pen_px)
            gcode_lines: List[str] = []
            for pl in ordered:
                sx, sy = px_to_mm(pl[0, 0], pl[0, 1])
                gcode_lines.append(f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}")
                gcode_lines.append(f"G0 X{sx:.2f} Y{sy:.2f} F{RAPID_FEED}")
                gcode_lines.append(f"G1 Z{LOGICAL_Z_DOWN:.2f} F{Z_FEED}")
                for pt in pl[1:]:
                    px_mm, py_mm = px_to_mm(pt[0], pt[1])
                    gcode_lines.append(f"G1 X{px_mm:.2f} Y{py_mm:.2f} F{DRAW_FEED}")
            gcode_lines.append(f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}")

            added = self._enqueue_lines_unlocked(gcode_lines)
            self.last_pen_px = (float(ordered[-1][-1, 0]), float(ordered[-1][-1, 1]))
            self.total_strokes += len(ordered)

            # İşlenen mürekkebi tekrar çizmemek için hafif genişleterek işaretle
            d_k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (COMMIT_DILATE_PX * 2 + 1, COMMIT_DILATE_PX * 2 + 1))
            committed_add = cv2.dilate(new_ink, d_k)
            self.committed_mask = cv2.bitwise_or(self.committed_mask, committed_add)
            self.debug_ink_jpg = self._build_ink_preview(warped, ordered)
            self.last_status = "OK"

            return {
                "status": "OK",
                "strokes": len(ordered),
                "queued_lines": added,
                "queue_len": len(self.queue),
                "paper_mode": self.paper_mode,
            }

    def pull_lines(self, max_n: int) -> List[str]:
        with self.lock:
            self.last_poll_at = time.time()
            out: List[str] = []
            for _ in range(max_n):
                if not self.queue:
                    break
                out.append(self.queue.popleft())
            self.total_lines_pulled += len(out)
            return out

    def queue_test_square(self) -> int:
        with self.lock:
            cx, cy = A5_WIDTH_MM * 0.5, A5_HEIGHT_MM * 0.5
            s = 20.0
            lines = [
                f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}",
                f"G0 X{cx - s:.2f} Y{cy - s:.2f} F{RAPID_FEED}",
                f"G1 Z{LOGICAL_Z_DOWN:.2f} F{Z_FEED}",
                f"G1 X{cx + s:.2f} Y{cy - s:.2f} F{DRAW_FEED}",
                f"G1 X{cx + s:.2f} Y{cy + s:.2f} F{DRAW_FEED}",
                f"G1 X{cx - s:.2f} Y{cy + s:.2f} F{DRAW_FEED}",
                f"G1 X{cx - s:.2f} Y{cy - s:.2f} F{DRAW_FEED}",
                f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}",
                f"G0 X{cx - s:.2f} Y{cy + s:.2f} F{RAPID_FEED}",
                f"G1 Z{LOGICAL_Z_DOWN:.2f} F{Z_FEED}",
                f"G1 X{cx + s:.2f} Y{cy - s:.2f} F{DRAW_FEED}",
                f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}",
            ]
            return self._enqueue_lines_unlocked(lines)
    def queue_manual_action(self, action: str) -> int:
        with self.lock:
            if action == "up":
                if len(self.queue) >= MAX_QUEUE_LINES:
                    return 0
                self.queue.appendleft(f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}")
                self.total_lines_queued += 1
                return 1
            if action == "down":
                if len(self.queue) >= MAX_QUEUE_LINES:
                    return 0
                self.queue.appendleft(f"G0 Z{LOGICAL_Z_DOWN:.2f} F{Z_FEED}")
                self.total_lines_queued += 1
                return 1
            if action == "corners":
                lines = [
                    f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}",
                    "G0 X0.00 Y0.00 F3000",
                    f"G0 X{A5_WIDTH_MM:.2f} Y0.00 F3000",
                    f"G0 X{A5_WIDTH_MM:.2f} Y{A5_HEIGHT_MM:.2f} F3000",
                    f"G0 X0.00 Y{A5_HEIGHT_MM:.2f} F3000",
                    "G0 X0.00 Y0.00 F3000",
                ]
                return self._enqueue_lines_unlocked(lines)
            if action == "home":
                lines = [
                    "G28",
                    f"G0 Z{LOGICAL_Z_UP:.2f} F{Z_FEED}",
                ]
                return self._enqueue_lines_unlocked(lines)
            return 0

    def reset(self, mode: str) -> None:
        with self.lock:
            if mode in ("queue", "all"):
                self.queue.clear()
            if mode in ("baseline", "all"):
                self.baseline_gray = None
                self.baseline_norm = None
                self.prev_gray = None
                self.committed_mask = np.zeros((WARP_H, WARP_W), dtype=np.uint8)
                self.stable_streak = 0
                self.last_status = "REFERANS_SIFIRLANDI"
            if mode in ("corners", "all"):
                self.manual_corners_norm = None
                self.locked_corners = None
                self.paper_mode = "YOK"

    def set_manual_corners(self, pts: List[List[float]]) -> None:
        ordered = order_quad_points(np.array(pts, dtype=np.float32))
        if ordered is None:
            raise HTTPException(status_code=400, detail="Gecersiz 4 kose")
        ordered = np.clip(ordered, 0.0, 1.0)
        with self.lock:
            self.manual_corners_norm = ordered
            self.locked_corners = None
            self.baseline_gray = None
            self.baseline_norm = None
            self.prev_gray = None
            self.committed_mask = np.zeros((WARP_H, WARP_W), dtype=np.uint8)
            self.stable_streak = 0
            self.paper_mode = "MANUEL_KOSE"
            self.last_status = "MANUEL_KOSE_KAYDEDILDI"

    def status(self) -> Dict:
        with self.lock:
            now = time.time()
            return {
                "status": self.last_status,
                "paper_mode": self.paper_mode,
                "has_baseline": self.baseline_gray is not None,
                "queue_len": len(self.queue),
                "frames_received": self.frames_received,
                "frames_skipped": self.frames_skipped,
                "total_strokes": self.total_strokes,
                "total_lines_queued": self.total_lines_queued,
                "total_lines_pulled": self.total_lines_pulled,
                "last_frame_age_s": round(now - self.last_frame_at, 1) if self.last_frame_at else None,
                "last_poll_age_s": round(now - self.last_poll_at, 1) if self.last_poll_at else None,
                "uptime_s": int(now - self.started_at),
                "a5_mm": [A5_WIDTH_MM, A5_HEIGHT_MM],
            }


state = PlotterState()


# ===================== API UÇ NOKTALARI =====================
@app.get("/health")
def health() -> Dict:
    return {"ok": True}


@app.post("/api/frame")
async def upload_frame(
    request: Request,
    force: int = Query(default=0),
    x_api_key: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_key(x_api_key)
    raw = await request.body()
    if not raw or len(raw) > 2 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Bos veya cok buyuk JPEG")
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="JPEG cozulemedi")
    res = state.process_frame(img, force=(force == 1))
    return JSONResponse(res)


@app.get("/api/next")
def get_next_gcode(
    n: int = Query(default=24, ge=1, le=100),
    x_api_key: Optional[str] = Header(default=None),
) -> Response:
    verify_key(x_api_key)
    lines = state.pull_lines(n)
    if not lines:
        return Response(status_code=204)
    return PlainTextResponse("\n".join(lines) + "\n")


@app.post("/api/reset")
def reset_state(
    mode: str = Query(default="all"),
    x_api_key: Optional[str] = Header(default=None),
) -> Dict:
    verify_key(x_api_key)
    if mode not in ("queue", "baseline", "corners", "all"):
        raise HTTPException(status_code=400, detail="Gecersiz mode")
    state.reset(mode)
    return {"ok": True, "mode": mode}


@app.post("/api/corners")
def set_corners(
    payload: CornersPayload,
    x_api_key: Optional[str] = Header(default=None),
) -> Dict:
    verify_key(x_api_key)
    if len(payload.corners) != 4 or any(len(p) != 2 for p in payload.corners):
        raise HTTPException(status_code=400, detail="Tam 4 adet [x,y] gerekli")
    state.set_manual_corners(payload.corners)
    return {"ok": True}


@app.post("/api/test_square")
def queue_test_square(x_api_key: Optional[str] = Header(default=None)) -> Dict:
    verify_key(x_api_key)
    added = state.queue_test_square()
    return {"ok": True, "queued_lines": added}


@app.get("/api/status")
def get_status(x_api_key: Optional[str] = Header(default=None)) -> Dict:
    verify_key(x_api_key)
    return state.status()


@app.get("/api/debug/{kind}")
def get_debug_image(
    kind: str,
    x_api_key: Optional[str] = Header(default=None),
) -> Response:
    verify_key(x_api_key)
    with state.lock:
        data = {
            "raw": state.debug_raw_jpg,
            "warped": state.debug_warped_jpg,
            "ink": state.debug_ink_jpg,
        }.get(kind)
    if not data:
        return Response(status_code=204)
    return Response(content=data, media_type="image/jpeg")


# ===================== WEB KONTROL PANELİ (/) =====================
DASHBOARD_HTML = """<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bulut El Yazisi Plotter Paneli</title>
<style>
  body{font-family:system-ui,-apple-system,sans-serif;background:#111;color:#eee;margin:0;padding:16px}
  .top{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:14px}
  input,button{background:#222;color:#eee;border:1px solid #444;border-radius:6px;padding:7px 11px;font-size:14px}
  button{cursor:pointer}button:hover{background:#333}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:12px}
  .card{background:#1b1b1b;border:1px solid #333;border-radius:8px;padding:10px}
  .card h3{margin:0 0 8px;font-size:14px;color:#aaa}
  canvas,img{width:100%;height:auto;border-radius:4px;background:#000;display:block}
  pre{background:#161616;border:1px solid #333;border-radius:6px;padding:10px;overflow:auto;font-size:13px;margin:12px 0 0}
</style>
</head>
<body>
<div class="top">
  <input id="apiKey" type="password" placeholder="API_KEY girin" style="min-width:220px">
  <button onclick="saveKey()">Kaydet ve Yenile</button>
  <button onclick="post('/api/reset?mode=baseline')">Referansi Sifirla</button>
  <button onclick="post('/api/reset?mode=queue')">Kuyrugu Temizle</button>
  <button onclick="post('/api/reset?mode=all')">Tam Sifirla</button>
  <button onclick="post('/api/test_square')">Test Karesi Ekle</button>
  <input id="fileIn" type="file" accept="image/*" onchange="uploadTest(event)">
</div>
<div class="grid">
  <div class="card">
    <h3>1. Ham Kare (Manuel kose icin sirayla 4 kose tikla: Sol-Ust, Sag-Ust, Sag-Alt, Sol-Alt)</h3>
    <canvas id="rawCanvas" width="640" height="480"></canvas>
    <div style="margin-top:6px;font-size:12px;color:#bbb" id="cornerInfo">Secili kose: 0/4</div>
  </div>
  <div class="card"><h3>2. Perspektifi Duzeltilmis A5</h3><img id="warpedImg" alt=""></div>
  <div class="card"><h3>3. Tespit Edilen Yeni Cizgiler</h3><img id="inkImg" alt=""></div>
</div>
<pre id="stats">Durum bekleniyor...</pre>
<script>
const keyEl = document.getElementById('apiKey');
keyEl.value = localStorage.getItem('plotter_api_key') || '';
let rawImgObj = null;
let pts = [];

function getKey(){ return keyEl.value.trim(); }
function saveKey(){ localStorage.setItem('plotter_api_key', getKey()); refreshAll(); }
async function post(url, body){
  const r = await fetch(url, {method:'POST', headers:{'X-API-Key':getKey(),'Content-Type':'application/json'}, body: body ? JSON.stringify(body) : undefined});
  const t = await r.text();
  document.getElementById('stats').textContent = url + ' -> ' + r.status + ' ' + t;
  refreshAll();
}
async function uploadTest(ev){
  const f = ev.target.files[0]; if(!f) return;
  const r = await fetch('/api/frame?force=1', {method:'POST', headers:{'X-API-Key':getKey(),'Content-Type':'image/jpeg'}, body:f});
  document.getElementById('stats').textContent = await r.text();
  ev.target.value = '';
  refreshAll();
}
async function loadImg(kind){
  const r = await fetch('/api/debug/' + kind + '?t=' + Date.now(), {headers:{'X-API-Key':getKey()}});
  if(r.status !== 200) return null;
  const blob = await r.blob();
  return URL.createObjectURL(blob);
}
function drawRaw(){
  const cv = document.getElementById('rawCanvas');
  const ctx = cv.getContext('2d');
  if(!rawImgObj){ ctx.fillStyle='#000'; ctx.fillRect(0,0,cv.width,cv.height); return; }
  cv.width = rawImgObj.naturalWidth; cv.height = rawImgObj.naturalHeight;
  ctx.drawImage(rawImgObj, 0, 0);
  ctx.strokeStyle='#00ff66'; ctx.lineWidth=3;
  if(pts.length){
    ctx.beginPath();
    pts.forEach((p,i)=>{ const x=p[0]*cv.width, y=p[1]*cv.height; i?ctx.lineTo(x,y):ctx.moveTo(x,y); });
    if(pts.length===4) ctx.closePath();
    ctx.stroke();
    pts.forEach((p,i)=>{ ctx.fillStyle='#ff3333'; ctx.beginPath(); ctx.arc(p[0]*cv.width,p[1]*cv.height,6,0,7); ctx.fill(); });
  }
}
document.getElementById('rawCanvas').addEventListener('click', async (ev)=>{
  if(!rawImgObj) return;
  const rect = ev.target.getBoundingClientRect();
  pts.push([(ev.clientX-rect.left)/rect.width, (ev.clientY-rect.top)/rect.height]);
  document.getElementById('cornerInfo').textContent = 'Secili kose: ' + pts.length + '/4';
  drawRaw();
  if(pts.length === 4){
    const sendPts = pts.slice(); pts = [];
    await post('/api/corners', {corners: sendPts});
    document.getElementById('cornerInfo').textContent = 'Secili kose: 0/4 (kaydedildi)';
  }
});
async function refreshAll(){
  if(!getKey()) return;
  const sr = await fetch('/api/status', {headers:{'X-API-Key':getKey()}});
  if(sr.ok) document.getElementById('stats').textContent = JSON.stringify(await sr.json(), null, 2);
  else { document.getElementById('stats').textContent = 'Yetki hatasi: ' + sr.status; return; }
  const uRaw = await loadImg('raw');
  if(uRaw){ const im = new Image(); im.onload=()=>{ rawImgObj=im; drawRaw(); URL.revokeObjectURL(uRaw); }; im.src=uRaw; }
  const uW = await loadImg('warped');
  if(uW){ const el=document.getElementById('warpedImg'); if(el.dataset.u) URL.revokeObjectURL(el.dataset.u); el.src=uW; el.dataset.u=uW; }
  const uI = await loadImg('ink');
  if(uI){ const el=document.getElementById('inkImg'); if(el.dataset.u) URL.revokeObjectURL(el.dataset.u); el.src=uI; el.dataset.u=uI; }
}
setInterval(refreshAll, 3000);
refreshAll();
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def dashboard() -> str:
    return DASHBOARD_HTML
