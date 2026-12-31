import hmac
import math
import os
import re
import threading
import time
from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

# ===================== TEMEL YAPILANDIRMA =====================
API_KEY = os.getenv("API_KEY", "plotter-gizli-anahtar-2026")
PX_PER_MM = float(os.getenv("PX_PER_MM", "8.0"))  # Dikey A5: 1184x1680 px

INVERT_X = os.getenv("INVERT_X", "0") == "1"
INVERT_Y = os.getenv("INVERT_Y", "0") == "1"

BED_SIZE_MM = 220.0
BED_MIN_MM = 2.0
BED_MAX_MM = 218.0

RAPID_FEED = int(os.getenv("RAPID_FEED", "3600"))
DRAW_FEED = int(os.getenv("DRAW_FEED", "1200"))
Z_FEED = int(os.getenv("Z_FEED", "300"))
Z_MIN_HARD = 0.0
Z_MAX_HARD = 40.0
PROBE_Z_MIN = -6.0
PROBE_Z_MAX = 0.5
MAX_QUEUE_LINES = int(os.getenv("MAX_QUEUE_LINES", "40000"))

app = FastAPI(title="Bulut El Yazisi Plotter API", version="3.0.0")


class CornersPayload(BaseModel):
    corners: List[List[float]]


class MarlinReportPayload(BaseModel):
    msg: str


class ProbeZPayload(BaseModel):
    action: str  # "read" | "set" | "save"
    z_offset_mm: Optional[float] = None


class SettingsPayload(BaseModel):
    px_per_mm: Optional[float] = None
    orientation: Optional[str] = None      # "portrait" | "landscape"
    detection_mode: Optional[str] = None   # "diff" | "single"
    ink_high: Optional[int] = None
    ink_low_ratio: Optional[float] = None
    shadow_kernel: Optional[int] = None
    border_margin_px: Optional[int] = None
    bridge_px: Optional[int] = None
    spur_len: Optional[int] = None
    stitch_mm: Optional[float] = None
    simplify_mm: Optional[float] = None
    smooth_passes: Optional[int] = None
    min_stroke_mm: Optional[float] = None
    min_area: Optional[int] = None
    skin_filter: Optional[bool] = None
    shadow_suppress: Optional[bool] = None
    object_filter: Optional[bool] = None
    obj_diff_thresh: Optional[int] = None
    obj_thick_r: Optional[float] = None
    obj_min_core_px: Optional[int] = None
    confirm_frames: Optional[int] = None
    z_down_mm: Optional[float] = None
    z_up_mm: Optional[float] = None
    bed_origin_x: Optional[float] = None
    bed_origin_y: Optional[float] = None
    move_now: Optional[str] = None         # "up" | "down" | None


# ===================== YARDIMCI FONKSİYONLAR =====================
def verify_key(provided: Optional[str]) -> None:
    if not provided or not hmac.compare_digest(provided, API_KEY):
        raise HTTPException(status_code=401, detail="Gecersiz X-API-Key")


def clamp_f(val: float, lo: float, hi: float) -> float:
    return max(lo, min(hi, float(val)))


def clamp_i(val: int, lo: int, hi: int) -> int:
    return max(lo, min(hi, int(val)))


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
    # Tam cozunurlukte kagit kose tespiti (640px kucultme yok)
    h, w = img.shape[:2]
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur_k = max(5, (min(h, w) // 160) | 1)
    blur = cv2.GaussianBlur(gray, (blur_k, blur_k), 0)
    _, thresh = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)

    k_close = max(9, (min(h, w) // 80) | 1)
    k_open = max(5, (min(h, w) // 160) | 1)
    mask = cv2.morphologyEx(thresh, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (k_close, k_close)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (k_open, k_open)))

    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = sorted(contours, key=cv2.contourArea, reverse=True)
    min_area = float(w * h) * 0.14

    for cnt in contours[:8]:
        if cv2.contourArea(cnt) < min_area:
            break
        peri = cv2.arcLength(cnt, True)
        for eps in (0.015, 0.02, 0.03, 0.04, 0.05):
            approx = cv2.approxPolyDP(cnt, eps * peri, True)
            if len(approx) == 4 and cv2.isContourConvex(approx):
                ordered = order_quad_points(approx)
                if ordered is None:
                    continue
                aw = (np.linalg.norm(ordered[1] - ordered[0]) + np.linalg.norm(ordered[2] - ordered[3])) * 0.5
                ah = (np.linalg.norm(ordered[3] - ordered[0]) + np.linalg.norm(ordered[2] - ordered[1])) * 0.5
                if aw < 40 or ah < 40:
                    continue
                if 0.50 <= (aw / ah) <= 2.2:
                    return ordered
    return None


def warp_paper(img: np.ndarray, corners: np.ndarray, warp_w: int, warp_h: int) -> np.ndarray:
    dst = np.array([[0, 0], [warp_w - 1, 0], [warp_w - 1, warp_h - 1], [0, warp_h - 1]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(corners.astype(np.float32), dst)
    return cv2.warpPerspective(img, mat, (warp_w, warp_h), flags=cv2.INTER_CUBIC)


def compute_shadow_free_bgr(bgr: np.ndarray, bg_kernel: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Tam cozunurlukte 3-kanal (BGR) golge bolumu: kucultme ve murekkep bulaniklastirma yok.
    # Mavi/kirmizi/siyah/kursun kalemlerin tamami en yuksek kanal dususunde yakalanir.
    k = max(13, bg_kernel | 1)
    se = cv2.getStructuringElement(cv2.MORPH_RECT, (k, k))
    bg_bgr = cv2.morphologyEx(bgr, cv2.MORPH_CLOSE, se)
    bg_safe = np.maximum(bg_bgr, 20).astype(np.float32)
    flat_bgr = np.clip((bgr.astype(np.float32) * 255.0) / bg_safe, 0.0, 255.0).astype(np.uint8)
    flat_gray = cv2.cvtColor(flat_bgr, cv2.COLOR_BGR2GRAY)
    bg_gray = cv2.cvtColor(bg_bgr, cv2.COLOR_BGR2GRAY)
    return flat_bgr, flat_gray, bg_gray


def fit_quadratic_surface_lab(lab: np.ndarray, margin: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    # Her piksel dahil edilerek blok-normal-denklem ile tam cozunurluklu en kucuk kareler yuzeyi
    # (atlamanin/alt-orneklemenin aksine matematiksel olarak birebir tam cozum verir, RAM tuketimi dusuktur)
    h, w = lab.shape[:2]
    m = min(margin, h // 4, w // 4)
    r0, r1 = m, max(m + 1, h - m)
    c0, c1 = m, max(m + 1, w - m)
    ys = np.linspace(-1.0, 1.0, h, dtype=np.float32)
    xs = np.linspace(-1.0, 1.0, w, dtype=np.float32)
    x_in = xs[c0:c1]

    p45 = float(np.percentile(lab[r0:r1, c0:c1, 0], 45))

    def accum(use_resid: bool, coef_l1: Optional[np.ndarray]) -> Tuple[np.ndarray, np.ndarray, int]:
        ata = np.zeros((6, 6), dtype=np.float64)
        aty = np.zeros((6, 3), dtype=np.float64)
        cnt = 0
        for ry in range(r0, r1, 128):
            re_y = min(r1, ry + 128)
            strip = lab[ry:re_y, c0:c1].astype(np.float32)
            yy_s = np.broadcast_to(ys[ry:re_y, None], (re_y - ry, c1 - c0))
            xx_s = np.broadcast_to(x_in[None, :], (re_y - ry, c1 - c0))
            if use_resid and coef_l1 is not None:
                l_pred = (
                    coef_l1[0]
                    + coef_l1[1] * xx_s
                    + coef_l1[2] * yy_s
                    + coef_l1[3] * (xx_s * xx_s)
                    + coef_l1[4] * (xx_s * yy_s)
                    + coef_l1[5] * (yy_s * yy_s)
                )
                resid = strip[:, :, 0] - l_pred
                sel = (resid > -10.0) & (resid < 16.0)
            else:
                sel = strip[:, :, 0] >= p45
            if not np.any(sel):
                continue
            xv = xx_s[sel]
            yv = yy_s[sel]
            d = np.column_stack([np.ones_like(xv), xv, yv, xv * xv, xv * yv, yv * yv]).astype(np.float64)
            vals = strip[sel].astype(np.float64)
            ata += d.T @ d
            aty += d.T @ vals
            cnt += d.shape[0]
        return ata, aty, cnt

    ata1, aty1, cnt1 = accum(False, None)
    if cnt1 < 20:
        means = np.mean(lab[r0:r1, c0:c1].reshape(-1, 3), axis=0).astype(np.float32)
        return (
            np.full((h, w), means[0], dtype=np.float32),
            np.full((h, w), means[1], dtype=np.float32),
            np.full((h, w), means[2], dtype=np.float32),
        )
    reg = np.eye(6, dtype=np.float64) * 1e-6
    coef_l1 = np.linalg.solve(ata1 + reg, aty1[:, 0])
    ata2, aty2, cnt2 = accum(True, coef_l1)
    coef = np.linalg.solve(ata2 + reg, aty2) if cnt2 >= 40 else np.linalg.solve(ata1 + reg, aty1)
    coef = coef.astype(np.float32)

    s0 = np.empty((h, w), dtype=np.float32)
    s1 = np.empty((h, w), dtype=np.float32)
    s2 = np.empty((h, w), dtype=np.float32)
    x2_full = xs * xs
    for ry in range(0, h, 128):
        re_y = min(h, ry + 128)
        yy = ys[ry:re_y, None]
        xx = xs[None, :]
        y2 = yy * yy
        xy = xx * yy
        for out_arr, ch_i in ((s0, 0), (s1, 1), (s2, 2)):
            cf = coef[:, ch_i]
            out_arr[ry:re_y, :] = (
                cf[0] + cf[1] * xx + cf[2] * yy + cf[3] * x2_full[None, :] + cf[4] * xy + cf[5] * y2
            )
    return s0, s1, s2


def detect_foreign_object(
    lab: np.ndarray,
    margin: int,
    mode: str,
    baseline_lab: Optional[np.ndarray],
    obj_diff_thresh: int,
    obj_thick_r: float,
    obj_min_core_px: int,
    res_scale: float = 1.0,
    committed_mask: Optional[np.ndarray] = None,
) -> Tuple[bool, np.ndarray, Dict[str, Any]]:
    h, w = lab.shape[:2]
    m = min(margin, h // 4, w // 4)
    curr_f = lab.astype(np.float32)

    if mode == "diff" and baseline_lab is not None and baseline_lab.shape == lab.shape:
        base_f = baseline_lab.astype(np.float32)
        b_in = base_f[m:h - m, m:w - m]
        c_in = curr_f[m:h - m, m:w - m]
        p75_b = float(np.percentile(b_in[:, :, 0], 75))
        p75_c = float(np.percentile(c_in[:, :, 0], 75))
        l_ratio = clamp_f(p75_c / max(20.0, p75_b), 0.65, 1.45)
        a_shift = clamp_f(float(np.median(c_in[:, :, 1] - b_in[:, :, 1])), -18.0, 18.0)
        b_shift = clamp_f(float(np.median(c_in[:, :, 2] - b_in[:, :, 2])), -18.0, 18.0)
        l_exp = np.clip(base_f[:, :, 0] * l_ratio, 0.0, 255.0)
        abs_dl = np.abs(l_exp - curr_f[:, :, 0])
        chroma_diff = np.hypot(
            curr_f[:, :, 1] - (base_f[:, :, 1] + a_shift),
            curr_f[:, :, 2] - (base_f[:, :, 2] + b_shift),
        )
    else:
        l_surf, a_surf, b_surf = fit_quadratic_surface_lab(lab, m)
        abs_dl = np.abs(curr_f[:, :, 0] - l_surf)
        chroma_diff = np.hypot(curr_f[:, :, 1] - a_surf, curr_f[:, :, 2] - b_surf)

    obj_raw = ((abs_dl >= float(obj_diff_thresh)) | (chroma_diff >= 12.0)).astype(np.uint8) * 255
    obj_raw[:m, :] = 0
    obj_raw[h - m:, :] = 0
    obj_raw[:, :m] = 0
    obj_raw[:, w - m:] = 0

    if mode == "diff" and committed_mask is not None and committed_mask.shape == obj_raw.shape:
        obj_raw[committed_mask > 0] = 0

    # Kapatma (MORPH_CLOSE) uygulanmaz: M / a / h gibi yakin harfler tek blok gibi yapismaz
    dist = cv2.distanceTransform(obj_raw, cv2.DIST_L2, 5)
    max_r = float(dist.max()) if dist.size else 0.0
    thick_core = (dist >= float(obj_thick_r)).astype(np.uint8) * 255
    core_px = int(cv2.countNonZero(thick_core))

    blocked = core_px >= int(obj_min_core_px)
    vis_mask = np.zeros((h, w), dtype=np.uint8)
    if blocked:
        dil_r = max(int(round(9 * res_scale)), int(math.ceil(obj_thick_r * 2.0)) + int(round(5 * res_scale)))
        k_vis = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (dil_r | 1, dil_r | 1))
        grown = cv2.dilate(thick_core, k_vis)
        k_vclose = max(5, int(round(7 * res_scale)) | 1)
        soft_obj = cv2.dilate(obj_raw, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_vclose, k_vclose)))
        vis_mask = cv2.bitwise_and(grown, soft_obj)
        if cv2.countNonZero(vis_mask) == 0:
            vis_mask = thick_core

    info = {
        "core_px": core_px,
        "max_thick_px": round(max_r * 2.0, 1),
        "area_ratio": round(float(cv2.countNonZero(obj_raw)) / float(max(1, h * w)), 4),
    }
    return blocked, vis_mask, info


def compute_skin_ratio(bgr: np.ndarray, margin: int, res_scale: float = 1.0) -> float:
    h, w = bgr.shape[:2]
    m = min(margin, h // 4, w // 4)
    crop = bgr[m:h - m, m:w - m]
    if crop.size == 0:
        return 0.0
    ycrcb = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask_y = cv2.inRange(ycrcb, np.array([50, 136, 77], np.uint8), np.array([255, 178, 127], np.uint8))
    mask_s = hsv[:, :, 1] >= 48
    mask_h = (hsv[:, :, 0] <= 26) | (hsv[:, :, 0] >= 165)
    skin = np.where((mask_y > 0) & mask_s & mask_h, 255, 0).astype(np.uint8)
    k5 = max(3, int(round(5 * res_scale)) | 1)
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k5, k5)))
    return float(cv2.countNonZero(skin)) / float(crop.shape[0] * crop.shape[1])


def hysteresis_threshold(score: np.ndarray, low_th: float, high_th: float) -> np.ndarray:
    low_mask = (score >= low_th).astype(np.uint8) * 255
    high_mask = score >= high_th
    if not np.any(high_mask):
        return np.zeros_like(low_mask)
    num_labels, labels = cv2.connectedComponents(low_mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(low_mask)
    hits = np.unique(labels[high_mask])
    hits = hits[hits > 0]
    if hits.size == 0:
        return np.zeros_like(low_mask)
    keep = np.zeros(num_labels, dtype=np.uint8)
    keep[hits] = 255
    return keep[labels]


def filter_components(mask: np.ndarray, min_area: int) -> Tuple[np.ndarray, List[int]]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(mask), []
    areas = stats[:, cv2.CC_STAT_AREA]
    keep = np.where(areas >= max(1, min_area), 255, 0).astype(np.uint8)
    keep[0] = 0
    kept_areas = [int(areas[i]) for i in range(1, num_labels) if areas[i] >= max(1, min_area)]
    return keep[labels], kept_areas


def skeletonize_binary(mask: np.ndarray) -> np.ndarray:
    # Tam yakinsayana kadar calisan saf NumPy Zhang-Suen inceltmesi (iterasyon siniri yok)
    if hasattr(cv2, "ximgproc") and hasattr(cv2.ximgproc, "thinning"):
        return cv2.ximgproc.thinning(mask, thinningType=cv2.ximgproc.THINNING_ZHANGSUEN)
    nz = cv2.findNonZero(mask)
    if nz is None:
        return np.zeros_like(mask)

    x, y, w, h = cv2.boundingRect(nz)
    roi = (mask[y:y + h, x:x + w] > 0).astype(np.uint8)
    img = np.pad(roi, 1, mode="constant", constant_values=0)

    while True:
        changed = False
        for step in (0, 1):
            p1 = img[1:-1, 1:-1]
            p2 = img[:-2, 1:-1]
            p3 = img[:-2, 2:]
            p4 = img[1:-1, 2:]
            p5 = img[2:, 2:]
            p6 = img[2:, 1:-1]
            p7 = img[2:, :-2]
            p8 = img[1:-1, :-2]
            p9 = img[:-2, :-2]

            n = p2 + p3 + p4 + p5 + p6 + p7 + p8 + p9
            t = (
                ((1 - p2) & p3) + ((1 - p3) & p4) + ((1 - p4) & p5) + ((1 - p5) & p6)
                + ((1 - p6) & p7) + ((1 - p7) & p8) + ((1 - p8) & p9) + ((1 - p9) & p2)
            )
            cond = (p1 == 1) & (n >= 2) & (n <= 6) & (t == 1)
            if step == 0:
                rem = cond & ((p2 & p4 & p6) == 0) & ((p4 & p6 & p8) == 0)
            else:
                rem = cond & ((p2 & p4 & p8) == 0) & ((p2 & p6 & p8) == 0)
            if np.any(rem):
                p1[rem] = 0
                changed = True
        if not changed:
            break

    # 8-baglantiyi koruyarak gereksiz 90 derece L-dirsek piksellerini temizle
    inner = img[1:-1, 1:-1]
    p2, p3, p4 = img[:-2, 1:-1], img[:-2, 2:], img[1:-1, 2:]
    p5, p6, p7 = img[2:, 2:], img[2:, 1:-1], img[2:, :-2]
    p8, p9 = img[1:-1, :-2], img[:-2, :-2]
    l_cand = (inner == 1) & (
        ((p2 & p4 & (1 - p6) & (1 - p7) & (1 - p8)) == 1)
        | ((p4 & p6 & (1 - p8) & (1 - p9) & (1 - p2)) == 1)
        | ((p6 & p8 & (1 - p2) & (1 - p3) & (1 - p4)) == 1)
        | ((p8 & p2 & (1 - p4) & (1 - p5) & (1 - p6)) == 1)
    )
    for r, c in np.argwhere(l_cand):
        rr, cc = int(r) + 1, int(c) + 1
        q2, q3, q4 = img[rr - 1, cc], img[rr - 1, cc + 1], img[rr, cc + 1]
        q5, q6, q7 = img[rr + 1, cc + 1], img[rr + 1, cc], img[rr + 1, cc - 1]
        q8, q9 = img[rr, cc - 1], img[rr - 1, cc - 1]
        if (
            (q2 & q4 & (1 - q6) & (1 - q7) & (1 - q8))
            or (q4 & q6 & (1 - q8) & (1 - q9) & (1 - q2))
            or (q6 & q8 & (1 - q2) & (1 - q3) & (1 - q4))
            or (q8 & q2 & (1 - q4) & (1 - q5) & (1 - q6))
        ):
            img[rr, cc] = 0

    out = np.zeros_like(mask)
    out[y:y + h, x:x + w] = inner * 255
    return out


def prune_skeleton_spurs(skel: np.ndarray, max_spur_len: int) -> np.ndarray:
    if max_spur_len <= 0:
        return skel
    h, w = skel.shape
    bw = (skel > 0).astype(np.uint8)
    kernel = np.array([[1, 1, 1], [1, 0, 1], [1, 1, 1]], dtype=np.uint8)
    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    for _ in range(2):
        deg = cv2.filter2D(bw, cv2.CV_8U, kernel, borderType=cv2.BORDER_CONSTANT) * bw
        endpoints = np.argwhere((bw == 1) & (deg == 1))
        to_remove: List[Tuple[int, int]] = []
        for er, ec in endpoints:
            r, c = int(er), int(ec)
            path = [(r, c)]
            prev = (-1, -1)
            hit_junc = False
            for _s in range(max_spur_len):
                nxt = None
                for dr, dc in neighbors:
                    nr, nc = r + dr, c + dc
                    if 0 <= nr < h and 0 <= nc < w and bw[nr, nc] == 1 and (nr, nc) != prev:
                        nxt = (nr, nc)
                        break
                if nxt is None:
                    break
                nr, nc = nxt
                if deg[nr, nc] >= 3:
                    hit_junc = True
                    break
                path.append((nr, nc))
                prev = (r, c)
                r, c = nr, nc
            if hit_junc:
                to_remove.extend(path)
        if not to_remove:
            break
        for rr, cc in to_remove:
            bw[rr, cc] = 0
    return (bw * 255).astype(np.uint8)


def trace_skeleton_to_polylines(skel: np.ndarray) -> List[np.ndarray]:
    # Kenar bazli ve 5-adimli aci sureklilikli izleyici + tek piksellik nokta (i, İ, .) destegi
    h, w = skel.shape
    bw = (skel > 0).astype(np.uint8)
    pts = np.argwhere(bw == 1)
    if pts.size == 0:
        return []

    neighbors = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (-1, 1), (1, -1), (1, 1)]
    adj: Dict[Tuple[int, int], List[Tuple[int, int]]] = {}
    for pr, pc in pts:
        r, c = int(pr), int(pc)
        nbs: List[Tuple[int, int]] = []
        for dr, dc in neighbors:
            nr, nc = r + dr, c + dc
            if 0 <= nr < h and 0 <= nc < w and bw[nr, nc] == 1:
                if dr != 0 and dc != 0 and bw[r + dr, c] == 1 and bw[r, c + dc] == 1:
                    continue
                nbs.append((nr, nc))
        adj[(r, c)] = nbs

    visited_edges: Set[Tuple[Tuple[int, int], Tuple[int, int]]] = set()

    def edge_key(u: Tuple[int, int], v: Tuple[int, int]) -> Tuple[Tuple[int, int], Tuple[int, int]]:
        return (u, v) if u < v else (v, u)

    def walk_from(start: Tuple[int, int], first_nb: Tuple[int, int]) -> List[Tuple[int, int]]:
        visited_edges.add(edge_key(start, first_nb))
        path: List[Tuple[int, int]] = [start, first_nb]
        cur = first_nb
        while True:
            cands = [nb for nb in adj[cur] if edge_key(cur, nb) not in visited_edges]
            if not cands:
                break
            if len(cands) == 1 and len(adj[cur]) < 3:
                nxt = cands[0]
            else:
                back_idx = max(0, len(path) - 1 - 5)
                dr_in = cur[0] - path[back_idx][0]
                dc_in = cur[1] - path[back_idx][1]
                norm_in = math.hypot(dr_in, dc_in)
                best_nb = cands[0]
                best_score = -999.0
                for nb in cands:
                    dr = nb[0] - cur[0]
                    dc = nb[1] - cur[1]
                    norm_o = math.hypot(dr, dc)
                    dot = (dr_in * dr + dc_in * dc) / (norm_in * norm_o) if norm_in > 1e-4 else 0.0
                    ortho_bonus = 0.02 if (abs(dr) + abs(dc) == 1) else 0.0
                    sc = dot + ortho_bonus
                    if sc > best_score:
                        best_score = sc
                        best_nb = nb
                if len(adj[cur]) >= 3 and best_score < -0.20:
                    break
                nxt = best_nb
            visited_edges.add(edge_key(cur, nxt))
            path.append(nxt)
            cur = nxt
        return [(c, r) for (r, c) in path]

    polylines: List[np.ndarray] = []
    for u, nbs in adj.items():
        if len(nbs) == 0:
            polylines.append(np.array([[u[1], u[0]], [u[1], u[0]]], dtype=np.float32))

    ordered_nodes = (
        [u for u, nbs in adj.items() if len(nbs) == 1]
        + [u for u, nbs in adj.items() if len(nbs) >= 3]
        + [u for u, nbs in adj.items() if len(nbs) == 2]
    )
    for u in ordered_nodes:
        for nb in adj[u]:
            if edge_key(u, nb) not in visited_edges:
                path = walk_from(u, nb)
                if len(path) >= 2:
                    polylines.append(np.array(path, dtype=np.float32))
    return polylines


def polyline_length_px(pl: np.ndarray) -> float:
    if len(pl) < 2:
        return 0.0
    d = np.diff(pl, axis=0)
    return float(np.sum(np.hypot(d[:, 0], d[:, 1])))


def is_dot_polyline(pl: np.ndarray) -> bool:
    return len(pl) == 2 and polyline_length_px(pl) < 1e-3


def _end_tangent(pl: np.ndarray, at_end: bool, lookback: int = 5) -> np.ndarray:
    if len(pl) < 2:
        return np.array([0.0, 0.0], dtype=np.float32)
    k = min(lookback, len(pl) - 1)
    v = (pl[-1] - pl[-1 - k]) if at_end else (pl[0] - pl[k])
    n = float(np.hypot(v[0], v[1]))
    return (v / n).astype(np.float32) if n > 1e-4 else np.array([0.0, 0.0], dtype=np.float32)


def stitch_polylines(
    polylines: List[np.ndarray], max_gap_px: float, hard_gap_px: float = 1.5
) -> List[np.ndarray]:
    if max_gap_px <= 0.1 or len(polylines) <= 1:
        return polylines
    max_d2 = max_gap_px * max_gap_px
    hard_d2 = hard_gap_px * hard_gap_px
    dots = [pl for pl in polylines if is_dot_polyline(pl)]
    work = [pl.copy() for pl in polylines if not is_dot_polyline(pl)]
    merged = True
    while merged and len(work) > 1:
        merged = False
        best_d2 = max_d2
        best_pair: Optional[Tuple[int, int, int]] = None
        for i in range(len(work)):
            a = work[i]
            a0, a1 = a[0], a[-1]
            for j in range(i + 1, len(work)):
                b = work[j]
                b0, b1 = b[0], b[-1]
                candidates = (
                    (a1, b0, True, False, 0),
                    (a1, b1, True, True, 1),
                    (a0, b0, False, False, 2),
                    (a0, b1, False, True, 3),
                )
                for pa, pb, a_end, b_end, mode in candidates:
                    dx = float(pb[0] - pa[0])
                    dy = float(pb[1] - pa[1])
                    d2 = dx * dx + dy * dy
                    if d2 > best_d2:
                        continue
                    if d2 > hard_d2:
                        d = math.sqrt(d2)
                        gx, gy = dx / d, dy / d
                        ta = _end_tangent(a, a_end)
                        tb = _end_tangent(b, b_end)
                        da = float(ta[0] * gx + ta[1] * gy)
                        db = float(tb[0] * (-gx) + tb[1] * (-gy))
                        if da < 0.45 or db < 0.45:
                            continue
                    best_d2 = d2
                    best_pair = (i, j, mode)
        if best_pair is not None:
            i, j, mode = best_pair
            a = work[i]
            b = work.pop(j)
            if mode == 0:
                work[i] = np.vstack([a, b])
            elif mode == 1:
                work[i] = np.vstack([a, b[::-1]])
            elif mode == 2:
                work[i] = np.vstack([a[::-1], b])
            else:
                work[i] = np.vstack([b, a])
            merged = True
    return work + dots


def smooth_and_simplify(
    pl: np.ndarray, eps_px: float, passes: int = 0, res_scale: float = 1.0
) -> np.ndarray:
    if is_dot_polyline(pl):
        return pl
    pts = pl.astype(np.float32).copy()
    for _ in range(passes):
        if len(pts) < 3:
            break
        nxt = pts.copy()
        nxt[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        pts = nxt
    closed = (
        len(pts) >= 10
        and float(np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1])) <= 3.0 * res_scale
    )
    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), max(0.05, eps_px), closed).reshape(-1, 2)
    if closed and len(approx) >= 3:
        approx = np.vstack([approx, approx[0:1]])
    return approx


def order_polylines_nearest(polylines: List[np.ndarray], start_xy: Tuple[float, float]) -> List[np.ndarray]:
    if len(polylines) <= 1:
        return polylines
    remaining = list(polylines)
    ordered: List[np.ndarray] = []
    cx, cy = start_xy
    while remaining:
        best_i = 0
        best_rev = False
        best_d2 = float("inf")
        for i, pl in enumerate(remaining):
            d0 = float((pl[0, 0] - cx) ** 2 + (pl[0, 1] - cy) ** 2)
            if d0 < best_d2:
                best_d2, best_i, best_rev = d0, i, False
            d1 = float((pl[-1, 0] - cx) ** 2 + (pl[-1, 1] - cy) ** 2)
            if d1 < best_d2:
                best_d2, best_i, best_rev = d1, i, True
        chosen = remaining.pop(best_i)
        if best_rev:
            chosen = chosen[::-1]
        ordered.append(chosen)
        cx, cy = float(chosen[-1, 0]), float(chosen[-1, 1])
    return ordered


def encode_jpg(img: np.ndarray, quality: int = 90) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


# ===================== DURUM YÖNETİCİSİ =====================
class PlotterState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.queue: deque[str] = deque()
        self.queue_epoch: int = 1

        self.px_per_mm: float = round(clamp_f(PX_PER_MM, 4.0, 10.0), 1)
        self.orientation: str = os.getenv("A5_ORIENTATION", "portrait")
        self.a5_w: float = 148.0 if self.orientation == "portrait" else 210.0
        self.a5_h: float = 210.0 if self.orientation == "portrait" else 148.0
        self.warp_w: int = int(round(self.a5_w * self.px_per_mm))
        self.warp_h: int = int(round(self.a5_h * self.px_per_mm))
        self.bed_origin_x: float = round((BED_SIZE_MM - self.a5_w) * 0.5, 1)
        self.bed_origin_y: float = round((BED_SIZE_MM - self.a5_h) * 0.5, 1)

        # Görüntü işleme ayarları (piksel değerleri 4.0 px/mm referans ölçeğindedir, otomatik ölçeklenir)
        self.detection_mode: str = os.getenv("DETECTION_MODE", "diff")
        self.ink_high: int = int(os.getenv("INK_HIGH", "16"))
        self.ink_low_ratio: float = float(os.getenv("INK_LOW_RATIO", "0.55"))
        self.shadow_kernel: int = int(os.getenv("SHADOW_KERNEL", "31"))
        self.border_margin_px: int = int(os.getenv("BORDER_MARGIN_PX", "16"))
        self.bridge_px: int = int(os.getenv("BRIDGE_PX", "1"))
        self.spur_len: int = int(os.getenv("SPUR_LEN", "0"))
        self.stitch_mm: float = float(os.getenv("STITCH_MM", "0.0"))
        self.simplify_mm: float = float(os.getenv("SIMPLIFY_MM", "0.05"))
        self.smooth_passes: int = int(os.getenv("SMOOTH_PASSES", "0"))
        self.min_stroke_mm: float = float(os.getenv("MIN_STROKE_MM", "0.3"))
        self.min_area: int = int(os.getenv("MIN_AREA", "4"))
        self.skin_filter: bool = True
        self.shadow_suppress: bool = True

        # Kalem / yabancı nesne / kararlılık kilidi
        self.object_filter: bool = True
        self.obj_diff_thresh: int = int(os.getenv("OBJ_DIFF_THRESH", "26"))
        self.obj_thick_r: float = float(os.getenv("OBJ_THICK_R", "10.0"))
        self.obj_min_core_px: int = int(os.getenv("OBJ_MIN_CORE_PX", "400"))
        self.confirm_frames: int = int(os.getenv("CONFIRM_FRAMES", "2"))

        # Z yüksekliği ve Marlin probe offset
        self.z_down_mm: float = round(clamp_f(float(os.getenv("Z_DOWN_MM", "0.2")), Z_MIN_HARD, Z_MAX_HARD - 1.0), 2)
        self.z_up_mm: float = round(clamp_f(float(os.getenv("Z_UP_MM", "5.0")), self.z_down_mm + 0.5, Z_MAX_HARD), 2)
        self.probe_z_offset: Optional[float] = None
        self.last_marlin_msg: str = ""

        # Kamera / kuyruk sayaçları
        self.started_at: float = time.time()
        self.last_frame_at: float = 0.0
        self.last_poll_at: float = 0.0
        self.last_status: str = "BEKLENIYOR"
        self.paper_mode: str = "YOK"
        self.last_obj_info: Dict[str, Any] = {}

        self.manual_corners_norm: Optional[np.ndarray] = None
        self.locked_corners: Optional[np.ndarray] = None
        self.last_raw_img: Optional[np.ndarray] = None

        self.baseline_flat_bgr: Optional[np.ndarray] = None
        self.baseline_bg_gray: Optional[np.ndarray] = None
        self.baseline_lab: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.committed_mask: np.ndarray = np.zeros((self.warp_h, self.warp_w), dtype=np.uint8)
        self.pending_ink_mask: Optional[np.ndarray] = None
        self.pending_count: int = 0
        self.last_pen_px: Tuple[float, float] = (0.0, float(self.warp_h))

        self.frames_received: int = 0
        self.frames_skipped: int = 0
        self.total_strokes: int = 0
        self.total_lines_queued: int = 0
        self.total_lines_pulled: int = 0
        self.last_preview_strokes: int = 0
        self.last_preview_lines: int = 0
        self.last_gcode_preview: str = ""

        self.debug_raw_jpg: bytes = b""
        self.debug_warped_jpg: bytes = b""
        self.debug_flat_jpg: bytes = b""
        self.debug_ink_jpg: bytes = b""
        self.debug_ink_clean_jpg: bytes = b""

    def _res_scale(self) -> float:
        return self.px_per_mm / 4.0

    def _apply_orientation_unlocked(self, orient: str) -> None:
        self.orientation = "landscape" if orient == "landscape" else "portrait"
        self.a5_w = 148.0 if self.orientation == "portrait" else 210.0
        self.a5_h = 210.0 if self.orientation == "portrait" else 148.0
        self.warp_w = int(round(self.a5_w * self.px_per_mm))
        self.warp_h = int(round(self.a5_h * self.px_per_mm))
        self.bed_origin_x = round((BED_SIZE_MM - self.a5_w) * 0.5, 1)
        self.bed_origin_y = round((BED_SIZE_MM - self.a5_h) * 0.5, 1)
        self._clear_baseline_unlocked()
        self.locked_corners = None

    def _clear_baseline_unlocked(self) -> None:
        self.baseline_flat_bgr = None
        self.baseline_bg_gray = None
        self.baseline_lab = None
        self.prev_gray = None
        self.committed_mask = np.zeros((self.warp_h, self.warp_w), dtype=np.uint8)
        self.pending_ink_mask = None
        self.pending_count = 0
        self.last_pen_px = (0.0, float(self.warp_h))
        self.last_obj_info = {}

    def _enqueue_lines_unlocked(self, lines: List[str]) -> int:
        added = 0
        for line in lines:
            if len(self.queue) >= MAX_QUEUE_LINES:
                break
            self.queue.append(line)
            added += 1
        self.total_lines_queued += added
        return added

    def _push_front_unlocked(self, lines: List[str]) -> int:
        added = 0
        for line in reversed(lines):
            if len(self.queue) >= MAX_QUEUE_LINES:
                break
            self.queue.appendleft(line)
            added += 1
        self.total_lines_queued += added
        return added

    def px_to_bed_mm(self, px: float, py: float) -> Tuple[float, float]:
        nx = clamp_f(float(px) / float(self.warp_w), 0.0, 1.0)
        ny = clamp_f(1.0 - (float(py) / float(self.warp_h)), 0.0, 1.0)
        if INVERT_X:
            nx = 1.0 - nx
        if INVERT_Y:
            ny = 1.0 - ny
        xm = clamp_f(self.bed_origin_x + nx * self.a5_w, BED_MIN_MM, BED_MAX_MM)
        ym = clamp_f(self.bed_origin_y + ny * self.a5_h, BED_MIN_MM, BED_MAX_MM)
        return xm, ym

    def build_gcode(self, ordered: List[np.ndarray]) -> List[str]:
        lines: List[str] = []
        pen_down = False
        last_f = -1
        last_x = -999.0
        last_y = -999.0

        def emit_z(z_val: float, is_draw: bool) -> None:
            nonlocal last_f, pen_down
            cmd = "G1" if is_draw else "G0"
            if last_f != Z_FEED:
                lines.append(f"{cmd} Z{z_val:.2f} F{Z_FEED}")
                last_f = Z_FEED
            else:
                lines.append(f"{cmd} Z{z_val:.2f}")
            pen_down = is_draw

        for pl in ordered:
            if is_dot_polyline(pl):
                xm, ym = self.px_to_bed_mm(float(pl[0, 0]), float(pl[0, 1]))
                if pen_down or not lines:
                    emit_z(self.z_up_mm, False)
                if last_f != RAPID_FEED:
                    lines.append(f"G0 X{xm:.2f} Y{ym:.2f} F{RAPID_FEED}")
                    last_f = RAPID_FEED
                else:
                    lines.append(f"G0 X{xm:.2f} Y{ym:.2f}")
                emit_z(self.z_down_mm, True)
                emit_z(self.z_up_mm, False)
                last_x, last_y = xm, ym
                continue

            pts_mm: List[Tuple[float, float]] = []
            for pt in pl:
                xm, ym = self.px_to_bed_mm(float(pt[0]), float(pt[1]))
                if not pts_mm or ((xm - pts_mm[-1][0]) ** 2 + (ym - pts_mm[-1][1]) ** 2) >= (0.05 ** 2):
                    pts_mm.append((xm, ym))
            if len(pts_mm) < 2:
                continue

            sx, sy = pts_mm[0]
            if pen_down and math.hypot(sx - last_x, sy - last_y) <= 0.25:
                pass
            else:
                if pen_down or not lines:
                    emit_z(self.z_up_mm, False)
                if last_f != RAPID_FEED:
                    lines.append(f"G0 X{sx:.2f} Y{sy:.2f} F{RAPID_FEED}")
                    last_f = RAPID_FEED
                else:
                    lines.append(f"G0 X{sx:.2f} Y{sy:.2f}")
                emit_z(self.z_down_mm, True)

            for xm, ym in pts_mm[1:]:
                if last_f != DRAW_FEED:
                    lines.append(f"G1 X{xm:.2f} Y{ym:.2f} F{DRAW_FEED}")
                    last_f = DRAW_FEED
                else:
                    lines.append(f"G1 X{xm:.2f} Y{ym:.2f}")
            last_x, last_y = pts_mm[-1]

        if pen_down:
            emit_z(self.z_up_mm, False)
        return lines

    def _build_ink_preview(
        self,
        flat_gray: np.ndarray,
        polylines: List[np.ndarray],
        obj_mask: Optional[np.ndarray] = None,
        pending_mask: Optional[np.ndarray] = None,
        banner: str = "",
    ) -> Tuple[bytes, bytes]:
        rs = self._res_scale()
        m = min(int(round(self.border_margin_px * rs)), self.warp_h // 4, self.warp_w // 4)
        lw = max(2, int(round(1.4 * rs)))
        rad = max(2, int(round(2.0 * rs)))

        vis = cv2.cvtColor(flat_gray, cv2.COLOR_GRAY2BGR)
        vis = (vis.astype(np.float32) * 0.88).astype(np.uint8)
        if self.committed_mask.shape == flat_gray.shape:
            cm = self.committed_mask > 0
            vis[cm] = (vis[cm].astype(np.float32) * 0.80 + np.array([56, 30, 0])).astype(np.uint8)
        if pending_mask is not None and pending_mask.shape == flat_gray.shape:
            pm = pending_mask > 0
            vis[pm] = (vis[pm].astype(np.float32) * 0.45 + np.array([0, 140, 210])).astype(np.uint8)
        if obj_mask is not None and obj_mask.shape == flat_gray.shape:
            om = obj_mask > 0
            vis[om] = (vis[om].astype(np.float32) * 0.35 + np.array([25, 25, 220])).astype(np.uint8)

        cv2.rectangle(vis, (m, m), (self.warp_w - 1 - m, self.warp_h - 1 - m), (0, 200, 255), max(1, int(round(rs * 0.8))))
        for pl in polylines:
            if is_dot_polyline(pl):
                cv2.circle(vis, (int(round(pl[0, 0])), int(round(pl[0, 1]))), rad + 1, (0, 235, 65), -1)
            else:
                pts_i = np.round(pl).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(vis, [pts_i], False, (0, 235, 65), lw, cv2.LINE_AA)
                cv2.circle(vis, (int(round(pl[0, 0])), int(round(pl[0, 1]))), rad, (0, 0, 255), -1)
        if banner:
            bar_h = int(round(30 * rs))
            cv2.rectangle(vis, (0, 0), (self.warp_w, bar_h), (15, 15, 20), -1)
            cv2.putText(
                vis,
                banner[:64],
                (int(round(10 * rs)), int(round(21 * rs))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * rs,
                (80, 220, 255),
                max(2, int(round(1.5 * rs))),
                cv2.LINE_AA,
            )

        clean = np.full((self.warp_h, self.warp_w, 3), 248, dtype=np.uint8)
        cv2.rectangle(clean, (m, m), (self.warp_w - 1 - m, self.warp_h - 1 - m), (205, 205, 205), 1)
        for pl in polylines:
            if is_dot_polyline(pl):
                cv2.circle(clean, (int(round(pl[0, 0])), int(round(pl[0, 1]))), rad + 1, (18, 95, 45), -1)
            else:
                pts_i = np.round(pl).astype(np.int32).reshape(-1, 1, 2)
                cv2.polylines(clean, [pts_i], False, (18, 95, 45), lw, cv2.LINE_AA)
                cv2.circle(clean, (int(round(pl[0, 0])), int(round(pl[0, 1]))), rad, (0, 0, 220), -1)
        if not polylines and banner:
            bar_h = int(round(30 * rs))
            cv2.rectangle(clean, (0, 0), (self.warp_w, bar_h), (25, 25, 30), -1)
            cv2.putText(
                clean,
                banner[:64],
                (int(round(10 * rs)), int(round(21 * rs))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55 * rs,
                (100, 220, 255),
                max(2, int(round(1.5 * rs))),
                cv2.LINE_AA,
            )
        return encode_jpg(vis, 90), encode_jpg(clean, 90)

    def _get_corners_unlocked(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        if self.manual_corners_norm is not None:
            c = self.manual_corners_norm.copy()
            c[:, 0] *= w
            c[:, 1] *= h
            self.locked_corners = c
            self.paper_mode = "MANUEL_KOSE"
            return c
        if self.locked_corners is not None:
            return self.locked_corners
        detected = detect_paper_quad(img)
        if detected is not None:
            self.locked_corners = detected
            self.paper_mode = "OTO_A5"
            return detected
        self.paper_mode = "TAM_KADRAJ"
        return np.array([[0, 0], [w - 1, 0], [w - 1, h - 1], [0, h - 1]], dtype=np.float32)

    def _run_pipeline_unlocked(
        self, img: np.ndarray, force: bool, enqueue: bool, save_as_last: bool
    ) -> Dict[str, Any]:
        if save_as_last:
            self.last_raw_img = img.copy()
            self.frames_received += 1
            self.last_frame_at = time.time()
            self.debug_raw_jpg = encode_jpg(img, 86)

        rs = self._res_scale()
        margin_eff = min(int(round(self.border_margin_px * rs)), self.warp_h // 4, self.warp_w // 4)
        shadow_k_eff = int(round(self.shadow_kernel * rs)) | 1
        bridge_eff = (int(round(self.bridge_px * rs)) | 1) if self.bridge_px >= 3 else 1
        spur_eff = int(round(self.spur_len * rs))
        min_area_eff = max(2, int(round(self.min_area * rs * rs)))
        obj_thick_eff = self.obj_thick_r * rs
        obj_core_eff = max(80, int(round(self.obj_min_core_px * rs * rs)))
        k_sh = max(5, int(round(7 * rs)) | 1)
        k_pend = max(3, int(round(3 * rs)) | 1)
        k_comm = max(3, int(round(3 * rs)) | 1)
        tiny_area_eff = int(round(28 * rs * rs))
        min_seed_eff = max(2, int(round(2 * rs * rs)))

        corners = self._get_corners_unlocked(img)
        warped = warp_paper(img, corners, self.warp_w, self.warp_h)
        self.debug_warped_jpg = encode_jpg(warped, 88)

        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
        lab = cv2.cvtColor(warped, cv2.COLOR_BGR2LAB)
        flat_bgr, flat_gray, bg_gray = compute_shadow_free_bgr(warped, shadow_k_eff)
        self.debug_flat_jpg = encode_jpg(flat_gray, 90)

        if self.committed_mask.shape != gray.shape:
            self.committed_mask = np.zeros(gray.shape, dtype=np.uint8)
            self.pending_ink_mask = None
            self.pending_count = 0

        # El filtresi
        if not force and self.skin_filter:
            skin_ratio = compute_skin_ratio(warped, margin_eff, res_scale=rs)
            if skin_ratio > 0.025:
                self.prev_gray = gray
                self.pending_ink_mask = None
                self.pending_count = 0
                self.frames_skipped += 1
                self.last_preview_strokes = 0
                self.last_preview_lines = 0
                self.last_status = "ATLANDI_EL"
                self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                    flat_gray, [], banner=f"ATLANDI_EL ({skin_ratio*100:.1f}%)"
                )
                return {"status": self.last_status, "skin_ratio": round(skin_ratio, 4), "queue_len": len(self.queue)}

        # Referans modu ("diff") için ilk temiz kare
        if self.detection_mode == "diff" and (
            self.baseline_flat_bgr is None
            or self.baseline_lab is None
            or self.baseline_flat_bgr.shape != flat_bgr.shape
            or self.baseline_lab.shape != lab.shape
        ):
            self.baseline_flat_bgr = flat_bgr.copy()
            self.baseline_bg_gray = bg_gray.copy()
            self.baseline_lab = lab.copy()
            self.prev_gray = gray.copy()
            self.committed_mask = np.zeros(flat_gray.shape, dtype=np.uint8)
            self.pending_ink_mask = None
            self.pending_count = 0
            self.last_preview_strokes = 0
            self.last_preview_lines = 0
            self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                flat_gray, [], banner="REFERANS KAYDEDILDI"
            )
            self.last_status = "REFERANS_KAYDEDILDI"
            return {"status": self.last_status, "paper_mode": self.paper_mode, "queue_len": len(self.queue)}

        # Hareket kontrolü (canlı "diff" modunda)
        if not force and self.detection_mode == "diff" and self.prev_gray is not None and self.prev_gray.shape == gray.shape:
            g_in = gray[margin_eff:self.warp_h - margin_eff, margin_eff:self.warp_w - margin_eff]
            p_in = self.prev_gray[margin_eff:self.warp_h - margin_eff, margin_eff:self.warp_w - margin_eff]
            motion_ratio = float(np.count_nonzero(cv2.absdiff(g_in, p_in) > 22)) / float(max(1, g_in.size))
            self.prev_gray = gray.copy()
            if motion_ratio > 0.025:
                self.pending_ink_mask = None
                self.pending_count = 0
                self.frames_skipped += 1
                self.last_preview_strokes = 0
                self.last_preview_lines = 0
                self.last_status = "ATLANDI_HAREKET"
                self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                    flat_gray, [], banner=f"ATLANDI_HAREKET ({motion_ratio*100:.1f}%)"
                )
                return {"status": self.last_status, "motion_ratio": round(motion_ratio, 4), "queue_len": len(self.queue)}
        else:
            self.prev_gray = gray.copy()

        # Yabancı nesne / kalem kilidi (MORPH_CLOSE yok, ince yazi harfleri bloklanmaz)
        if self.object_filter:
            blocked, obj_vis, obj_info = detect_foreign_object(
                lab=lab,
                margin=margin_eff,
                mode=self.detection_mode,
                baseline_lab=self.baseline_lab,
                obj_diff_thresh=self.obj_diff_thresh,
                obj_thick_r=obj_thick_eff,
                obj_min_core_px=obj_core_eff,
                res_scale=rs,
                committed_mask=self.committed_mask if self.detection_mode == "diff" else None,
            )
            self.last_obj_info = obj_info
            if blocked:
                self.pending_ink_mask = None
                self.pending_count = 0
                self.frames_skipped += 1
                self.last_preview_strokes = 0
                self.last_preview_lines = 0
                self.last_status = "ATLANDI_NESNE"
                banner = f"ATLANDI_NESNE: {obj_info['max_thick_px']}px / cekirdek:{obj_info['core_px']}px"
                self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                    flat_gray, [], obj_mask=obj_vis, banner=banner
                )
                return {"status": self.last_status, "object": obj_info, "queue_len": len(self.queue)}

        # Geniş yumuşak gölge haritası (tam cozunurlukte diff modunda)
        shadow_mask = np.zeros(flat_gray.shape, dtype=np.uint8)
        if (
            self.shadow_suppress
            and self.detection_mode == "diff"
            and self.baseline_bg_gray is not None
            and self.baseline_bg_gray.shape == bg_gray.shape
        ):
            bg_in = bg_gray[margin_eff:self.warp_h - margin_eff, margin_eff:self.warp_w - margin_eff]
            base_bg_in = self.baseline_bg_gray[margin_eff:self.warp_h - margin_eff, margin_eff:self.warp_w - margin_eff]
            ratio = float(np.percentile(bg_in, 75)) / max(1.0, float(np.percentile(base_bg_in, 75)))
            ratio = clamp_f(ratio, 0.65, 1.45)
            bg_expected = np.clip(self.baseline_bg_gray.astype(np.float32) * ratio, 0, 255)
            illum_drop = bg_expected - bg_gray.astype(np.float32)
            shadow_mask = (illum_drop > 34.0).astype(np.uint8) * 255
            shadow_mask[:margin_eff, :] = 0
            shadow_mask[-margin_eff:, :] = 0
            shadow_mask[:, :margin_eff] = 0
            shadow_mask[:, -margin_eff:] = 0
            sh_ratio = float(cv2.countNonZero(shadow_mask)) / float(max(1, self.warp_w * self.warp_h))
            if not force and sh_ratio > 0.14:
                self.pending_ink_mask = None
                self.pending_count = 0
                self.frames_skipped += 1
                self.last_preview_strokes = 0
                self.last_preview_lines = 0
                self.last_status = "ATLANDI_GOLGE"
                self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                    flat_gray, [], obj_mask=shadow_mask, banner=f"ATLANDI_GOLGE ({sh_ratio*100:.1f}%)"
                )
                return {"status": self.last_status, "shadow_ratio": round(sh_ratio, 4), "queue_len": len(self.queue)}

        # 3-kanal BGR en yuksek kontrast skor haritasi
        if self.detection_mode == "diff" and self.baseline_flat_bgr is not None:
            delta_bgr = np.clip(
                self.baseline_flat_bgr.astype(np.float32) - flat_bgr.astype(np.float32), 0.0, 255.0
            )
            score = np.max(delta_bgr, axis=2)
        else:
            score = np.max(255.0 - flat_bgr.astype(np.float32), axis=2)

        score[bg_gray < 48] = 0.0
        score[:margin_eff, :] = 0.0
        score[-margin_eff:, :] = 0.0
        score[:, :margin_eff] = 0.0
        score[:, -margin_eff:] = 0.0

        if self.shadow_suppress and np.any(shadow_mask):
            dil_sh = cv2.dilate(shadow_mask, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_sh, k_sh)))
            score[dil_sh > 0] = 0.0

        if self.detection_mode == "diff" and self.committed_mask.shape == score.shape:
            score[self.committed_mask > 0] = 0.0

        high_th = float(self.ink_high)
        low_th = max(2.0, high_th * self.ink_low_ratio)
        ink_mask = hysteresis_threshold(score, low_th, high_th)

        if self.bridge_px >= 3:
            ink_mask = cv2.morphologyEx(
                ink_mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (bridge_eff, bridge_eff))
            )

        if self.detection_mode == "diff" and self.committed_mask.shape == ink_mask.shape:
            ink_mask[self.committed_mask > 0] = 0

        if self.detection_mode == "diff" and np.any(ink_mask):
            nl, lb = cv2.connectedComponents(ink_mask, connectivity=8)
            seed_counts = np.bincount(lb[score >= high_th], minlength=nl)
            keep_seed = (seed_counts >= min_seed_eff).astype(np.uint8) * 255
            keep_seed[0] = 0
            ink_mask = keep_seed[lb]

        ink_mask, kept_areas = filter_components(ink_mask, min_area_eff)

        ink_ratio = float(cv2.countNonZero(ink_mask)) / float(self.warp_w * self.warp_h)
        if ink_ratio == 0.0 or not kept_areas:
            self.pending_ink_mask = None
            self.pending_count = 0
            self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(flat_gray, [])
            self.last_preview_strokes = 0
            self.last_preview_lines = 0
            self.last_status = "YENI_YAZI_YOK"
            return {"status": self.last_status, "paper_mode": self.paper_mode, "queue_len": len(self.queue)}

        # Konfeti / yansıma benekleri koruması
        if self.object_filter and len(kept_areas) >= 40:
            tiny_n = sum(1 for a in kept_areas if a < tiny_area_eff)
            if (float(tiny_n) / float(len(kept_areas))) >= 0.72:
                self.pending_ink_mask = None
                self.pending_count = 0
                self.frames_skipped += 1
                self.last_preview_strokes = 0
                self.last_preview_lines = 0
                self.last_status = "ATLANDI_PARAZIT"
                self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                    flat_gray, [], obj_mask=ink_mask, banner=f"ATLANDI_PARAZIT ({tiny_n}/{len(kept_areas)} benek)"
                )
                return {"status": self.last_status, "tiny": tiny_n, "total": len(kept_areas), "queue_len": len(self.queue)}

        if not force and ink_ratio > 0.14:
            self.pending_ink_mask = None
            self.pending_count = 0
            self.frames_skipped += 1
            self.last_preview_strokes = 0
            self.last_preview_lines = 0
            self.last_status = "ATLANDI_ASIRI_DEGISIM"
            self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                flat_gray, [], obj_mask=ink_mask, banner="ATLANDI_ASIRI_DEGISIM"
            )
            return {"status": self.last_status, "ink_ratio": round(ink_ratio, 4), "queue_len": len(self.queue)}

        # Canlı "diff" modunda ardışık kare onayı
        if not force and enqueue and self.detection_mode == "diff" and self.confirm_frames > 1:
            if self.pending_ink_mask is not None and self.pending_ink_mask.shape == ink_mask.shape:
                dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_pend, k_pend))
                a_d = cv2.dilate(ink_mask, dk)
                b_d = cv2.dilate(self.pending_ink_mask, dk)
                inter = cv2.countNonZero(cv2.bitwise_and(a_d, b_d))
                union = max(1, cv2.countNonZero(cv2.bitwise_or(a_d, b_d)))
                if (float(inter) / float(union)) >= 0.50:
                    self.pending_count += 1
                else:
                    self.pending_count = 1
            else:
                self.pending_count = 1
            self.pending_ink_mask = ink_mask.copy()

            if self.pending_count < self.confirm_frames:
                self.last_preview_strokes = 0
                self.last_preview_lines = 0
                self.last_status = "ONAY_BEKLENIYOR"
                self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(
                    flat_gray,
                    [],
                    pending_mask=ink_mask,
                    banner=f"ONAY BEKLENIYOR ({self.pending_count}/{self.confirm_frames})",
                )
                return {
                    "status": self.last_status,
                    "pending": self.pending_count,
                    "required": self.confirm_frames,
                    "queue_len": len(self.queue),
                }

        # Tam Zhang-Suen -> opsiyonel sacak budama -> kenar bazli izleme -> opsiyonel dikme -> sadelestirme
        skel = skeletonize_binary(ink_mask)
        if spur_eff > 0:
            skel = prune_skeleton_spurs(skel, spur_eff)

        raw_polys = trace_skeleton_to_polylines(skel)
        stitched = stitch_polylines(
            raw_polys,
            self.stitch_mm * self.px_per_mm,
            hard_gap_px=0.25 * self.px_per_mm,
        )
        min_len_px = self.min_stroke_mm * self.px_per_mm
        eps_px = self.simplify_mm * self.px_per_mm

        clean_polys: List[np.ndarray] = []
        for pl in stitched:
            if not is_dot_polyline(pl) and polyline_length_px(pl) < min_len_px:
                continue
            sp = smooth_and_simplify(pl, eps_px, passes=self.smooth_passes, res_scale=rs)
            if len(sp) >= 2:
                clean_polys.append(sp)

        if not clean_polys:
            self.pending_ink_mask = None
            self.pending_count = 0
            self.last_preview_strokes = 0
            self.last_preview_lines = 0
            self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(flat_gray, [])
            self.last_status = "CIZGI_CIKMIYOR"
            return {"status": self.last_status, "queue_len": len(self.queue)}

        ordered = order_polylines_nearest(clean_polys, self.last_pen_px)
        gcode_lines = self.build_gcode(ordered)

        self.last_preview_strokes = len(ordered)
        self.last_preview_lines = len(gcode_lines)
        self.last_gcode_preview = "\n".join(gcode_lines[:40]) + (
            f"\n... (+{len(gcode_lines) - 40} satir)" if len(gcode_lines) > 40 else ""
        )

        added = 0
        if enqueue and gcode_lines:
            added = self._enqueue_lines_unlocked(gcode_lines)
            self.last_pen_px = (float(ordered[-1][-1, 0]), float(ordered[-1][-1, 1]))
            self.total_strokes += len(ordered)
            self.pending_ink_mask = None
            self.pending_count = 0
            if self.detection_mode == "diff":
                dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k_comm, k_comm))
                new_cm = cv2.dilate(ink_mask, dk)
                self.committed_mask = cv2.bitwise_or(self.committed_mask, new_cm)
                cm_bool = new_cm > 0
                if self.baseline_flat_bgr is not None and self.baseline_flat_bgr.shape == flat_bgr.shape:
                    self.baseline_flat_bgr[cm_bool] = flat_bgr[cm_bool]
                if self.baseline_lab is not None and self.baseline_lab.shape == lab.shape:
                    self.baseline_lab[cm_bool] = lab[cm_bool]
            self.last_status = "OK"
        else:
            self.last_status = "ONIZLEME_HAZIR"

        self.debug_ink_jpg, self.debug_ink_clean_jpg = self._build_ink_preview(flat_gray, ordered)
        return {
            "status": self.last_status,
            "strokes": len(ordered),
            "queued_lines": added,
            "preview_lines": len(gcode_lines),
            "queue_len": len(self.queue),
            "paper_mode": self.paper_mode,
        }

    def process_frame(self, img: np.ndarray, force: bool = False) -> Dict[str, Any]:
        with self.lock:
            auto_enqueue = (self.detection_mode == "diff") or force
            return self._run_pipeline_unlocked(img, force=force, enqueue=auto_enqueue, save_as_last=True)

    def reprocess_last(self, enqueue: bool) -> Dict[str, Any]:
        with self.lock:
            if self.last_raw_img is None:
                return {"status": "SON_KARE_YOK"}
            return self._run_pipeline_unlocked(self.last_raw_img, force=True, enqueue=enqueue, save_as_last=False)

    def pull_lines(self, max_n: int) -> Tuple[List[str], int]:
        with self.lock:
            self.last_poll_at = time.time()
            out: List[str] = []
            for _ in range(max_n):
                if not self.queue:
                    break
                out.append(self.queue.popleft())
            self.total_lines_pulled += len(out)
            return out, self.queue_epoch

    def queue_test_square(self) -> int:
        with self.lock:
            cx = self.bed_origin_x + self.a5_w * 0.5
            cy = self.bed_origin_y + self.a5_h * 0.5
            s = 20.0
            lines = [
                f"G0 Z{self.z_up_mm:.2f} F{Z_FEED}",
                f"G0 X{cx - s:.2f} Y{cy - s:.2f} F{RAPID_FEED}",
                f"G1 Z{self.z_down_mm:.2f} F{Z_FEED}",
                f"G1 X{cx + s:.2f} Y{cy - s:.2f} F{DRAW_FEED}",
                f"G1 X{cx + s:.2f} Y{cy + s:.2f}",
                f"G1 X{cx - s:.2f} Y{cy + s:.2f}",
                f"G1 X{cx - s:.2f} Y{cy - s:.2f}",
                f"G0 Z{self.z_up_mm:.2f} F{Z_FEED}",
                f"G0 X{cx - s:.2f} Y{cy + s:.2f} F{RAPID_FEED}",
                f"G1 Z{self.z_down_mm:.2f} F{Z_FEED}",
                f"G1 X{cx + s:.2f} Y{cy - s:.2f} F{DRAW_FEED}",
                f"G0 Z{self.z_up_mm:.2f} F{Z_FEED}",
            ]
            return self._enqueue_lines_unlocked(lines)

    def queue_manual_action(self, action: str) -> int:
        with self.lock:
            if action == "up":
                return self._push_front_unlocked([f"G0 Z{self.z_up_mm:.2f} F{Z_FEED}"])
            if action == "down":
                return self._push_front_unlocked([f"G0 Z{self.z_down_mm:.2f} F{Z_FEED}"])
            if action == "corners":
                x0 = clamp_f(self.bed_origin_x, BED_MIN_MM, BED_MAX_MM)
                y0 = clamp_f(self.bed_origin_y, BED_MIN_MM, BED_MAX_MM)
                x1 = clamp_f(self.bed_origin_x + self.a5_w, BED_MIN_MM, BED_MAX_MM)
                y1 = clamp_f(self.bed_origin_y + self.a5_h, BED_MIN_MM, BED_MAX_MM)
                lines = [
                    f"G0 Z{self.z_up_mm:.2f} F{Z_FEED}",
                    f"G0 X{x0:.2f} Y{y0:.2f} F3000",
                    f"G0 X{x1:.2f} Y{y0:.2f}",
                    f"G0 X{x1:.2f} Y{y1:.2f}",
                    f"G0 X{x0:.2f} Y{y1:.2f}",
                    f"G0 X{x0:.2f} Y{y0:.2f}",
                ]
                return self._enqueue_lines_unlocked(lines)
            if action == "home":
                if "G28" in self.queue:
                    return 0
                return self._enqueue_lines_unlocked(["G28", f"G0 Z{self.z_up_mm:.2f} F{Z_FEED}"])
            return 0

    def handle_probe_z(self, action: str, z_val: Optional[float]) -> Dict[str, Any]:
        with self.lock:
            if action == "read":
                added = self._push_front_unlocked(["M851"])
                return {"ok": added > 0, "cmd": "M851"}
            if action == "save":
                added = self._push_front_unlocked(["M500"])
                return {"ok": added > 0, "cmd": "M500"}
            if action == "set":
                if z_val is None or not math.isfinite(z_val):
                    raise HTTPException(status_code=400, detail="Gecersiz z_offset_mm")
                clamped = round(clamp_f(z_val, PROBE_Z_MIN, PROBE_Z_MAX), 2)
                cmd = f"M851 Z{clamped:.2f}"
                added = self._push_front_unlocked([cmd, "M851"])
                return {"ok": added > 0, "cmd": cmd, "z_offset_mm": clamped}
            raise HTTPException(status_code=400, detail="Gecersiz action")

    def record_marlin_msg(self, msg: str) -> None:
        with self.lock:
            clean = msg.strip()[:160]
            self.last_marlin_msg = clean
            m = re.search(r"(?:M851|Probe\s*Z\s*Offset).*?Z\s*[:=]?\s*([-+]?\d+(?:\.\d+)?)", clean, re.IGNORECASE)
            if m:
                try:
                    self.probe_z_offset = float(m.group(1))
                except ValueError:
                    pass

    def update_settings(self, p: SettingsPayload) -> Dict[str, Any]:
        with self.lock:
            res_changed = False
            if p.px_per_mm is not None:
                new_ppm = round(clamp_f(p.px_per_mm, 4.0, 10.0), 1)
                if abs(new_ppm - self.px_per_mm) >= 0.1:
                    self.px_per_mm = new_ppm
                    self.warp_w = int(round(self.a5_w * self.px_per_mm))
                    self.warp_h = int(round(self.a5_h * self.px_per_mm))
                    self._clear_baseline_unlocked()
                    res_changed = True
            orient_changed = False
            if p.orientation in ("portrait", "landscape") and p.orientation != self.orientation:
                self._apply_orientation_unlocked(p.orientation)
                orient_changed = True
            if p.detection_mode in ("diff", "single"):
                if p.detection_mode != self.detection_mode:
                    self.detection_mode = p.detection_mode
                    if p.detection_mode == "diff":
                        self._clear_baseline_unlocked()
            if p.ink_high is not None:
                self.ink_high = clamp_i(p.ink_high, 4, 60)
            if p.ink_low_ratio is not None:
                self.ink_low_ratio = round(clamp_f(p.ink_low_ratio, 0.30, 0.90), 2)
            if p.shadow_kernel is not None:
                self.shadow_kernel = clamp_i(p.shadow_kernel, 13, 61) | 1
            if p.border_margin_px is not None:
                self.border_margin_px = clamp_i(p.border_margin_px, 4, 80)
            if p.bridge_px is not None:
                self.bridge_px = clamp_i(p.bridge_px, 1, 7)
            if p.spur_len is not None:
                self.spur_len = clamp_i(p.spur_len, 0, 14)
            if p.stitch_mm is not None:
                self.stitch_mm = round(clamp_f(p.stitch_mm, 0.0, 5.0), 2)
            if p.simplify_mm is not None:
                self.simplify_mm = round(clamp_f(p.simplify_mm, 0.01, 1.2), 2)
            if p.smooth_passes is not None:
                self.smooth_passes = clamp_i(p.smooth_passes, 0, 3)
            if p.min_stroke_mm is not None:
                self.min_stroke_mm = round(clamp_f(p.min_stroke_mm, 0.1, 8.0), 2)
            if p.min_area is not None:
                self.min_area = clamp_i(p.min_area, 1, 120)
            if p.skin_filter is not None:
                self.skin_filter = bool(p.skin_filter)
            if p.shadow_suppress is not None:
                self.shadow_suppress = bool(p.shadow_suppress)
            if p.object_filter is not None:
                self.object_filter = bool(p.object_filter)
            if p.obj_diff_thresh is not None:
                self.obj_diff_thresh = clamp_i(p.obj_diff_thresh, 10, 55)
            if p.obj_thick_r is not None:
                self.obj_thick_r = round(clamp_f(p.obj_thick_r, 4.0, 20.0), 1)
            if p.obj_min_core_px is not None:
                self.obj_min_core_px = clamp_i(p.obj_min_core_px, 40, 2000)
            if p.confirm_frames is not None:
                self.confirm_frames = clamp_i(p.confirm_frames, 1, 4)
            if p.z_down_mm is not None:
                self.z_down_mm = round(clamp_f(p.z_down_mm, Z_MIN_HARD, Z_MAX_HARD - 0.5), 2)
            if p.z_up_mm is not None:
                self.z_up_mm = round(clamp_f(p.z_up_mm, self.z_down_mm + 0.5, Z_MAX_HARD), 2)
            if p.z_up_mm is None and self.z_up_mm < self.z_down_mm + 0.5:
                self.z_up_mm = round(clamp_f(self.z_down_mm + 1.0, Z_MIN_HARD, Z_MAX_HARD), 2)
            if not orient_changed:
                if p.bed_origin_x is not None:
                    self.bed_origin_x = round(clamp_f(p.bed_origin_x, 0.0, BED_SIZE_MM - 20.0), 1)
                if p.bed_origin_y is not None:
                    self.bed_origin_y = round(clamp_f(p.bed_origin_y, 0.0, BED_SIZE_MM - 20.0), 1)

            if p.move_now == "down":
                self._push_front_unlocked([f"G0 Z{self.z_down_mm:.2f} F{Z_FEED}"])
            elif p.move_now == "up":
                self._push_front_unlocked([f"G0 Z{self.z_up_mm:.2f} F{Z_FEED}"])

            if (orient_changed or res_changed) and self.last_raw_img is not None:
                self._run_pipeline_unlocked(self.last_raw_img, force=True, enqueue=False, save_as_last=False)

            return self._settings_dict_unlocked()

    def _settings_dict_unlocked(self) -> Dict[str, Any]:
        return {
            "px_per_mm": self.px_per_mm,
            "orientation": self.orientation,
            "detection_mode": self.detection_mode,
            "ink_high": self.ink_high,
            "ink_low_ratio": self.ink_low_ratio,
            "shadow_kernel": self.shadow_kernel,
            "border_margin_px": self.border_margin_px,
            "bridge_px": self.bridge_px,
            "spur_len": self.spur_len,
            "stitch_mm": self.stitch_mm,
            "simplify_mm": self.simplify_mm,
            "smooth_passes": self.smooth_passes,
            "min_stroke_mm": self.min_stroke_mm,
            "min_area": self.min_area,
            "skin_filter": self.skin_filter,
            "shadow_suppress": self.shadow_suppress,
            "object_filter": self.object_filter,
            "obj_diff_thresh": self.obj_diff_thresh,
            "obj_thick_r": self.obj_thick_r,
            "obj_min_core_px": self.obj_min_core_px,
            "confirm_frames": self.confirm_frames,
            "z_down_mm": self.z_down_mm,
            "z_up_mm": self.z_up_mm,
            "bed_origin_x": self.bed_origin_x,
            "bed_origin_y": self.bed_origin_y,
        }

    def reset(self, mode: str) -> None:
        with self.lock:
            if mode in ("queue", "all"):
                self.queue.clear()
                self.queue_epoch += 1
            if mode in ("baseline", "all"):
                self._clear_baseline_unlocked()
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
            self._clear_baseline_unlocked()
            self.paper_mode = "MANUEL_KOSE"
            self.last_status = "MANUEL_KOSE_KAYDEDILDI"
            if self.last_raw_img is not None:
                self._run_pipeline_unlocked(self.last_raw_img, force=True, enqueue=False, save_as_last=False)

    def status(self) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            return {
                "status": self.last_status,
                "paper_mode": self.paper_mode,
                "has_baseline": self.baseline_flat_bgr is not None,
                "queue_len": len(self.queue),
                "queue_epoch": self.queue_epoch,
                "pending_count": self.pending_count,
                "last_obj_info": self.last_obj_info,
                "frames_received": self.frames_received,
                "frames_skipped": self.frames_skipped,
                "total_strokes": self.total_strokes,
                "total_lines_queued": self.total_lines_queued,
                "total_lines_pulled": self.total_lines_pulled,
                "last_preview_strokes": self.last_preview_strokes,
                "last_preview_lines": self.last_preview_lines,
                "last_frame_age_s": round(now - self.last_frame_at, 1) if self.last_frame_at else None,
                "last_poll_age_s": round(now - self.last_poll_at, 1) if self.last_poll_at else None,
                "uptime_s": int(now - self.started_at),
                "a5_mm": [self.a5_w, self.a5_h],
                "warp_px": [self.warp_w, self.warp_h],
                "probe_z_offset": self.probe_z_offset,
                "last_marlin_msg": self.last_marlin_msg,
                "manual_corners_norm": self.manual_corners_norm.tolist() if self.manual_corners_norm is not None else None,
                "last_gcode_preview": self.last_gcode_preview,
                "settings": self._settings_dict_unlocked(),
            }


state = PlotterState()


# ===================== API UÇ NOKTALARI =====================
@app.get("/health")
def health() -> Dict[str, bool]:
    return {"ok": True}


@app.post("/api/frame")
async def upload_frame(
    request: Request,
    force: int = Query(default=0),
    x_api_key: Optional[str] = Header(default=None),
) -> JSONResponse:
    verify_key(x_api_key)
    raw = await request.body()
    if not raw or len(raw) > 5 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Bos veya cok buyuk JPEG")
    img = cv2.imdecode(np.frombuffer(raw, dtype=np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        raise HTTPException(status_code=400, detail="JPEG cozulemedi")
    return JSONResponse(state.process_frame(img, force=(force == 1)))


@app.get("/api/next")
def get_next_gcode(
    n: int = Query(default=24, ge=1, le=100),
    x_api_key: Optional[str] = Header(default=None),
) -> Response:
    verify_key(x_api_key)
    lines, epoch = state.pull_lines(n)
    headers = {"X-Queue-Epoch": str(epoch)}
    if not lines:
        return Response(status_code=204, headers=headers)
    return PlainTextResponse("\n".join(lines) + "\n", headers=headers)


@app.post("/api/marlin_report")
def marlin_report(payload: MarlinReportPayload, x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    state.record_marlin_msg(payload.msg)
    return {"ok": True, "probe_z_offset": state.probe_z_offset}


@app.post("/api/reprocess")
def reprocess(enqueue: int = Query(default=0), x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    return state.reprocess_last(enqueue=(enqueue == 1))


@app.get("/api/settings")
def get_settings(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    return state.status()["settings"]


@app.post("/api/settings")
def set_settings(payload: SettingsPayload, x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    return state.update_settings(payload)


@app.post("/api/probe_z")
def probe_z(payload: ProbeZPayload, x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    return state.handle_probe_z(payload.action, payload.z_offset_mm)


@app.post("/api/reset")
def reset_state(mode: str = Query(default="all"), x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    if mode not in ("queue", "baseline", "corners", "all"):
        raise HTTPException(status_code=400, detail="Gecersiz mode")
    state.reset(mode)
    return {"ok": True, "mode": mode}


@app.post("/api/corners")
def set_corners(payload: CornersPayload, x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    if len(payload.corners) != 4 or any(len(p) != 2 for p in payload.corners):
        raise HTTPException(status_code=400, detail="Tam 4 adet [x,y] gerekli")
    state.set_manual_corners(payload.corners)
    return {"ok": True}


@app.post("/api/test_square")
def queue_test_square(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    return {"ok": True, "queued_lines": state.queue_test_square()}


@app.post("/api/action/{action}")
def queue_action(action: str, x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    if action not in ("up", "down", "corners", "home"):
        raise HTTPException(status_code=400, detail="Gecersiz action")
    added = state.queue_manual_action(action)
    if action == "home" and added == 0:
        return {"ok": False, "action": action, "detail": "G28 zaten kuyrukta"}
    return {"ok": added > 0, "action": action, "queued_lines": added}


@app.get("/api/status")
def get_status(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    return state.status()


@app.get("/api/debug/{kind}")
def get_debug_image(kind: str, x_api_key: Optional[str] = Header(default=None)) -> Response:
    verify_key(x_api_key)
    with state.lock:
        data = {
            "raw": state.debug_raw_jpg,
            "warped": state.debug_warped_jpg,
            "flat": state.debug_flat_jpg,
            "ink": state.debug_ink_jpg,
            "ink_clean": state.debug_ink_clean_jpg,
        }.get(kind)
    if not data:
        return Response(status_code=204)
    return Response(content=data, media_type="image/jpeg")


# ===================== WEB KONTROL PANELİ (/) =====================
DASHBOARD_HTML = r"""<!doctype html>
<html lang="tr">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Bulut El Yazisi Plotter Paneli</title>
<style>
  body{font-family:system-ui,-apple-system,sans-serif;background:#101012;color:#ececec;margin:0;padding:14px;font-size:13px}
  .bar{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin-bottom:12px}
  input,select,button{background:#1f1f24;color:#eee;border:1px solid #3c3c46;border-radius:6px;padding:6px 10px;font-size:13px}
  input[type=number]{width:68px}
  input[type=range]{padding:0;accent-color:#26d07c;width:130px}
  button{cursor:pointer}button:hover{background:#2d2d35}button:disabled{opacity:.45;cursor:not-allowed}
  .primary{background:#1d5e41;border-color:#2c8a60}.primary:hover{background:#247551}
  .warn{background:#5d2525;border-color:#8a3636}.warn:hover{background:#732d2d}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px}
  .card{background:#18181c;border:1px solid #2e2e36;border-radius:8px;padding:10px}
  .card h3{margin:0 0 8px;font-size:13px;color:#b8b8c2;display:flex;justify-content:space-between;align-items:center;gap:6px}
  canvas,img{width:100%;height:auto;border-radius:4px;background:#000;display:block}
  .ctrl-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(270px,1fr));gap:10px;margin-top:10px}
  .row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:6px 0}
  .row label{color:#c9c9d4;white-space:nowrap}
  .val{min-width:38px;text-align:right;font-variant-numeric:tabular-nums;color:#26d07c}
  pre{background:#141418;border:1px solid #2e2e36;border-radius:6px;padding:9px;overflow:auto;font-size:12px;margin:8px 0 0;max-height:220px}
  .badge{color:#26d07c;font-weight:600}
</style>
</head>
<body>
<div class="bar">
  <input id="apiKey" type="password" placeholder="API_KEY girin" style="min-width:190px">
  <button onclick="saveKey()">Kaydet ve Yenile</button>
  <button onclick="post('/api/reset?mode=baseline')">Referansi Sifirla</button>
  <button class="warn" onclick="post('/api/reset?mode=queue')">Kuyrugu Temizle</button>
  <button onclick="post('/api/reset?mode=all')">Tam Sifirla</button>
  <button onclick="post('/api/test_square')">Test Karesi</button>
  <button id="btnHome" onclick="sendHome()">Home (h)</button>
  <button onclick="post('/api/action/up')">Kalem Yukari (u)</button>
  <button onclick="post('/api/action/down')">Kalem Asagi (d)</button>
  <button onclick="post('/api/action/corners')">4 Kose (c)</button>
  <input id="fileIn" type="file" accept="image/*" onchange="uploadTest(event)">
</div>

<div class="grid">
  <div class="card">
    <h3>1. Ham Kare (4 kose tikla: Sol-Ust, Sag-Ust, Sag-Alt, Sol-Alt)</h3>
    <canvas id="rawCanvas" width="640" height="480"></canvas>
    <div style="margin-top:5px;color:#aaa" id="cornerInfo">Secili kose: 0/4</div>
  </div>
  <div class="card">
    <h3><span id="midTitle">2. Golgesiz A5</span>
      <select id="viewMode" onchange="refreshImgs()">
        <option value="flat">Golgesiz</option>
        <option value="warped">Duzeltilmis</option>
      </select>
    </h3>
    <img id="midImg" alt="">
  </div>
  <div class="card">
    <h3>3. Algilanan Yazi &amp; G-code Yolu
      <span>
        <span class="badge" id="strokeBadge" style="margin-right:6px"></span>
        <select id="inkView" onchange="refreshImgs()">
          <option value="ink">Detayli</option>
          <option value="ink_clean">Sadece G-code</option>
        </select>
      </span>
    </h3>
    <img id="inkImg" alt="">
  </div>
</div>

<div class="ctrl-grid">
  <div class="card">
    <h3>Tam Cozunurluk Yazi &amp; Filtre Ayarlari</h3>
    <div class="row"><label>Kagit Yonu</label>
      <select id="orientation" onchange="pushSettings()">
        <option value="portrait">Dikey A5 (148x210)</option>
        <option value="landscape">Yatay A5 (210x148)</option>
      </select>
    </div>
    <div class="row"><label>Cozunurluk (px/mm)</label>
      <select id="pxPerMm" onchange="pushSettings()">
        <option value="4">4.0 (592x840)</option>
        <option value="6">6.0 (888x1260)</option>
        <option value="8">8.0 (1184x1680 - Varsayilan)</option>
        <option value="10">10.0 (1480x2100 - Maksimum)</option>
      </select>
    </div>
    <div class="row"><label>Algilama Modu</label>
      <select id="detMode" onchange="pushSettings()">
        <option value="diff">Yeni Yazi (Referans Farki)</option>
        <option value="single">Tek Kare (Tum Yaziyi Oku)</option>
      </select>
    </div>
    <div class="row"><label>Murekkep Esigi</label><input id="inkHigh" type="range" min="4" max="60" oninput="updLbl('inkHigh')"><span class="val" id="inkHighVal">16</span></div>
    <div class="row"><label>Alt Esik Orani</label><input id="inkLowRatio" type="range" min="0.30" max="0.90" step="0.05" oninput="updLbl('inkLowRatio')"><span class="val" id="inkLowRatioVal">0.55</span></div>
    <div class="row"><label>Golge Cekirdegi*</label><input id="shadowKernel" type="range" min="13" max="61" step="2" oninput="updLbl('shadowKernel')"><span class="val" id="shadowKernelVal">31</span></div>
    <div class="row"><label>Kenar Boslugu (px)*</label><input id="borderMargin" type="range" min="4" max="50" oninput="updLbl('borderMargin')"><span class="val" id="borderMarginVal">16</span></div>
    <div class="row"><label>Kopruleme (px)*</label>
      <select id="bridgePx"><option value="1">1 (Kapali)</option><option value="3">3 (Hafif)</option><option value="5">5 (Guclu)</option></select>
    </div>
    <div class="row"><label>Sacak Budama (px)*</label><input id="spurLen" type="range" min="0" max="12" oninput="updLbl('spurLen')"><span class="val" id="spurLenVal">0</span></div>
    <div class="row"><label>Uc Dikme (mm)</label><input id="stitchMm" type="range" min="0" max="4.0" step="0.1" oninput="updLbl('stitchMm')"><span class="val" id="stitchMmVal">0.0</span></div>
    <div class="row"><label>Sadelestirme (mm)</label><input id="simplifyMm" type="range" min="0.01" max="0.90" step="0.01" oninput="updLbl('simplifyMm')"><span class="val" id="simplifyMmVal">0.05</span></div>
    <div class="row"><label>Yumusatma Gecisi</label><input id="smoothPasses" type="range" min="0" max="3" step="1" oninput="updLbl('smoothPasses')"><span class="val" id="smoothPassesVal">0</span></div>
    <div class="row"><label>Min Cizgi (mm)</label><input id="minStrokeMm" type="range" min="0.1" max="5.0" step="0.1" oninput="updLbl('minStrokeMm')"><span class="val" id="minStrokeMmVal">0.3</span></div>
    <div class="row"><label>Min Alan (px)*</label><input id="minArea" type="range" min="1" max="60" oninput="updLbl('minArea')"><span class="val" id="minAreaVal">4</span></div>
    <hr style="border:0;border-top:1px solid #2e2e36;margin:8px 0">
    <div class="row"><label>Nesne/Kalem Esigi</label><input id="objDiffThresh" type="range" min="10" max="55" oninput="updLbl('objDiffThresh')"><span class="val" id="objDiffThreshVal">26</span></div>
    <div class="row"><label>Kalinlik Yaricapi*</label><input id="objThickR" type="range" min="4.0" max="20.0" step="0.5" oninput="updLbl('objThickR')"><span class="val" id="objThickRVal">10.0</span></div>
    <div class="row"><label>Min Cekirdek (px)*</label><input id="objMinCorePx" type="range" min="40" max="2000" step="20" oninput="updLbl('objMinCorePx')"><span class="val" id="objMinCorePxVal">400</span></div>
    <div class="row"><label>Onay Karesi</label><input id="confirmFrames" type="range" min="1" max="4" step="1" oninput="updLbl('confirmFrames')"><span class="val" id="confirmFramesVal">2</span></div>
    <div style="color:#8d8d99;font-size:11px;margin:2px 0 6px">* 4.0 px/mm referans olcegidir; secilen cozunurluge gore otomatik olceklenir.</div>
    <div class="row" style="flex-wrap:wrap">
      <label><input id="objectFilter" type="checkbox"> Kalem/Nesne Kilidi</label>
      <label><input id="skinFilter" type="checkbox"> El Filtresi</label>
      <label><input id="shadowSuppress" type="checkbox"> Golge Bastirma</label>
    </div>
    <div class="bar" style="margin:8px 0 0">
      <button onclick="previewLast()">Onizle (Kuyruga Atma)</button>
      <button class="primary" onclick="sendPreviewToQueue()">Onizlenen Yaziyi Cizdir</button>
    </div>
  </div>

  <div class="card">
    <h3>Kalem Z Yuksekligi &amp; CR Touch Z-Offset (M851)</h3>
    <div class="row"><label>Z Cizim (mm)</label>
      <div>
        <button onclick="stepZ('zDown',-0.5)">-0.5</button>
        <button onclick="stepZ('zDown',-0.1)">-0.1</button>
        <input id="zDown" type="number" step="0.05" min="0" max="39">
        <button onclick="stepZ('zDown',0.1)">+0.1</button>
        <button onclick="stepZ('zDown',0.5)">+0.5</button>
      </div>
    </div>
    <div class="row"><label>Z Kalkis (mm)</label>
      <div>
        <input id="zUp" type="number" step="0.5" min="0.5" max="40">
        <button onclick="pushSettings('down')">Kaydet &amp; Indir</button>
        <button onclick="pushSettings('up')">Kaydet &amp; Kaldir</button>
      </div>
    </div>
    <div class="row"><label>Tabla Origin X / Y (mm)</label>
      <div>
        <input id="originX" type="number" step="1" min="0" max="150">
        <input id="originY" type="number" step="1" min="0" max="150">
        <button onclick="pushSettings()">Kaydet</button>
      </div>
    </div>
    <hr style="border:0;border-top:1px solid #2e2e36;margin:10px 0">
    <div class="row"><label>Okunan M851 Z</label><span class="badge" id="probeReadout">bilinmiyor</span></div>
    <div class="row"><label>CR Touch M851 Z</label>
      <div>
        <button onclick="stepProbe(-0.1)">-0.1</button>
        <input id="probeVal" type="number" step="0.05" min="-6" max="0.5" placeholder="-2.10">
        <button onclick="stepProbe(0.1)">+0.1</button>
      </div>
    </div>
    <div class="bar" style="margin:6px 0">
      <button onclick="probeAction('read')">Mevcut Oku (M851)</button>
      <button onclick="probeAction('set')">Uygula (M851)</button>
      <button class="primary" onclick="probeAction('save')">EEPROM Kaydet (M500)</button>
    </div>
    <div style="color:#aaa;font-size:12px">Son Marlin: <span id="marlinMsg">-</span></div>
    <div style="color:#aaa;font-size:12px;margin-top:4px">Renkler: <span style="color:#45b6ff">Mavi=Islendi</span> · <span style="color:#ff5252">Kirmizi=Engellenen Nesne/Kalem</span> · <span style="color:#ffbb33">Turuncu=Onay Bekliyor</span> · <span style="color:#26d07c">Yesil=Cizim Yolu</span></div>
    <pre id="gcodeBox">G-code onizlemesi bekleniyor...</pre>
  </div>
</div>

<pre id="stats">Durum bekleniyor...</pre>

<script>
const keyEl = document.getElementById('apiKey');
keyEl.value = localStorage.getItem('plotter_api_key') || '';
let rawImgObj = null;
let pts = [];
let savedCorners = null;
let settingsLoaded = false;

function getKey(){ return keyEl.value.trim(); }
function saveKey(){ localStorage.setItem('plotter_api_key', getKey()); settingsLoaded = false; refreshAll(); }
function updLbl(id){ document.getElementById(id + 'Val').textContent = document.getElementById(id).value; }

async function post(url, body){
  const r = await fetch(url, {
    method:'POST',
    headers:{'X-API-Key':getKey(),'Content-Type':'application/json'},
    body: body ? JSON.stringify(body) : undefined
  });
  const t = await r.text();
  document.getElementById('stats').textContent = url + ' -> ' + r.status + ' ' + t;
  refreshAll();
  return r;
}

async function sendHome(){
  const b = document.getElementById('btnHome');
  b.disabled = true;
  await post('/api/action/home');
  setTimeout(()=>{ b.disabled = false; }, 3500);
}

function collectSettings(moveNow){
  return {
    px_per_mm: parseFloat(document.getElementById('pxPerMm').value),
    orientation: document.getElementById('orientation').value,
    detection_mode: document.getElementById('detMode').value,
    ink_high: parseInt(document.getElementById('inkHigh').value, 10),
    ink_low_ratio: parseFloat(document.getElementById('inkLowRatio').value),
    shadow_kernel: parseInt(document.getElementById('shadowKernel').value, 10),
    border_margin_px: parseInt(document.getElementById('borderMargin').value, 10),
    bridge_px: parseInt(document.getElementById('bridgePx').value, 10),
    spur_len: parseInt(document.getElementById('spurLen').value, 10),
    stitch_mm: parseFloat(document.getElementById('stitchMm').value),
    simplify_mm: parseFloat(document.getElementById('simplifyMm').value),
    smooth_passes: parseInt(document.getElementById('smoothPasses').value, 10),
    min_stroke_mm: parseFloat(document.getElementById('minStrokeMm').value),
    min_area: parseInt(document.getElementById('minArea').value, 10),
    skin_filter: document.getElementById('skinFilter').checked,
    shadow_suppress: document.getElementById('shadowSuppress').checked,
    object_filter: document.getElementById('objectFilter').checked,
    obj_diff_thresh: parseInt(document.getElementById('objDiffThresh').value, 10),
    obj_thick_r: parseFloat(document.getElementById('objThickR').value),
    obj_min_core_px: parseInt(document.getElementById('objMinCorePx').value, 10),
    confirm_frames: parseInt(document.getElementById('confirmFrames').value, 10),
    z_down_mm: parseFloat(document.getElementById('zDown').value),
    z_up_mm: parseFloat(document.getElementById('zUp').value),
    bed_origin_x: parseFloat(document.getElementById('originX').value),
    bed_origin_y: parseFloat(document.getElementById('originY').value),
    move_now: moveNow || null
  };
}

function applySettingsToUi(s){
  document.getElementById('pxPerMm').value = String(Math.round(s.px_per_mm));
  document.getElementById('orientation').value = s.orientation;
  document.getElementById('detMode').value = s.detection_mode;
  const map = {
    inkHigh:'ink_high', inkLowRatio:'ink_low_ratio', shadowKernel:'shadow_kernel',
    borderMargin:'border_margin_px', spurLen:'spur_len', stitchMm:'stitch_mm',
    simplifyMm:'simplify_mm', smoothPasses:'smooth_passes', minStrokeMm:'min_stroke_mm',
    minArea:'min_area', objDiffThresh:'obj_diff_thresh', objThickR:'obj_thick_r',
    objMinCorePx:'obj_min_core_px', confirmFrames:'confirm_frames'
  };
  Object.keys(map).forEach(k=>{
    document.getElementById(k).value = s[map[k]];
    updLbl(k);
  });
  document.getElementById('bridgePx').value = String(s.bridge_px);
  document.getElementById('skinFilter').checked = !!s.skin_filter;
  document.getElementById('shadowSuppress').checked = !!s.shadow_suppress;
  document.getElementById('objectFilter').checked = !!s.object_filter;
  document.getElementById('zDown').value = s.z_down_mm;
  document.getElementById('zUp').value = s.z_up_mm;
  document.getElementById('originX').value = s.bed_origin_x;
  document.getElementById('originY').value = s.bed_origin_y;
}

async function pushSettings(moveNow){
  const r = await fetch('/api/settings', {
    method:'POST',
    headers:{'X-API-Key':getKey(),'Content-Type':'application/json'},
    body: JSON.stringify(collectSettings(moveNow))
  });
  if(r.ok){
    const s = await r.json();
    applySettingsToUi(s);
  }
  await refreshAll();
}

async function previewLast(){
  await pushSettings();
  await post('/api/reprocess?enqueue=0');
}

async function sendPreviewToQueue(){
  await pushSettings();
  await post('/api/reprocess?enqueue=1');
}

async function stepZ(id, delta){
  const el = document.getElementById(id);
  const v = Math.max(0, Math.min(40, (parseFloat(el.value) || 0) + delta));
  el.value = v.toFixed(2);
  await pushSettings(id === 'zDown' ? 'down' : 'up');
}

async function stepProbe(delta){
  const el = document.getElementById('probeVal');
  if(!el.value && document.getElementById('probeReadout').textContent !== 'bilinmiyor'){
    el.value = document.getElementById('probeReadout').textContent.replace(' mm','');
  }
  const cur = parseFloat(el.value);
  if(isNaN(cur)){ alert('Once Mevcut Oku (M851) yapin veya bir deger girin.'); return; }
  const v = Math.max(-6, Math.min(0.5, cur + delta));
  el.value = v.toFixed(2);
  await post('/api/probe_z', {action:'set', z_offset_mm: parseFloat(el.value)});
}

async function probeAction(act){
  if(act === 'set'){
    const v = parseFloat(document.getElementById('probeVal').value);
    if(isNaN(v)){ alert('Gecerli M851 Z degeri girin.'); return; }
    await post('/api/probe_z', {action:'set', z_offset_mm: v});
  } else {
    await post('/api/probe_z', {action: act});
  }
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
  return URL.createObjectURL(await r.blob());
}

function drawPoly(ctx, cv, arr, color, lw){
  if(!arr || !arr.length) return;
  ctx.strokeStyle = color; ctx.lineWidth = lw;
  ctx.beginPath();
  arr.forEach((p,i)=>{ const x=p[0]*cv.width, y=p[1]*cv.height; i?ctx.lineTo(x,y):ctx.moveTo(x,y); });
  if(arr.length===4) ctx.closePath();
  ctx.stroke();
  arr.forEach((p)=>{ ctx.fillStyle = color; ctx.beginPath(); ctx.arc(p[0]*cv.width,p[1]*cv.height,5,0,7); ctx.fill(); });
}

function drawRaw(){
  const cv = document.getElementById('rawCanvas');
  const ctx = cv.getContext('2d');
  if(!rawImgObj){ ctx.fillStyle='#000'; ctx.fillRect(0,0,cv.width,cv.height); return; }
  cv.width = rawImgObj.naturalWidth; cv.height = rawImgObj.naturalHeight;
  ctx.drawImage(rawImgObj, 0, 0);
  if(savedCorners) drawPoly(ctx, cv, savedCorners, '#00d9ff', 2);
  if(pts.length) drawPoly(ctx, cv, pts, '#ff4040', 3);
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

async function refreshImgs(){
  if(!getKey()) return;
  const vm = document.getElementById('viewMode').value;
  document.getElementById('midTitle').textContent = vm === 'flat' ? '2. Golgesiz A5' : '2. Duzeltilmis A5';
  const uRaw = await loadImg('raw');
  if(uRaw){ const im = new Image(); im.onload=()=>{ rawImgObj=im; drawRaw(); URL.revokeObjectURL(uRaw); }; im.src=uRaw; }
  const uMid = await loadImg(vm);
  if(uMid){ const el=document.getElementById('midImg'); if(el.dataset.u) URL.revokeObjectURL(el.dataset.u); el.src=uMid; el.dataset.u=uMid; }
  const imv = document.getElementById('inkView').value;
  const uInk = await loadImg(imv);
  if(uInk){ const el=document.getElementById('inkImg'); if(el.dataset.u) URL.revokeObjectURL(el.dataset.u); el.src=uInk; el.dataset.u=uInk; }
}

async function refreshAll(){
  if(!getKey()) return;
  const sr = await fetch('/api/status', {headers:{'X-API-Key':getKey()}});
  if(!sr.ok){ document.getElementById('stats').textContent = 'Yetki hatasi: ' + sr.status; return; }
  const data = await sr.json();
  savedCorners = data.manual_corners_norm;
  if(!settingsLoaded && data.settings){ applySettingsToUi(data.settings); settingsLoaded = true; }
  document.getElementById('probeReadout').textContent = (data.probe_z_offset !== null && data.probe_z_offset !== undefined) ? data.probe_z_offset.toFixed(2) + ' mm' : 'bilinmiyor';
  document.getElementById('marlinMsg').textContent = data.last_marlin_msg || '-';
  document.getElementById('strokeBadge').textContent = data.last_preview_strokes + ' cizgi / ' + data.last_preview_lines + ' satir';
  document.getElementById('gcodeBox').textContent = data.last_gcode_preview || 'G-code onizlemesi bekleniyor...';
  const clean = Object.assign({}, data);
  delete clean.last_gcode_preview;
  delete clean.manual_corners_norm;
  document.getElementById('stats').textContent = JSON.stringify(clean, null, 2);
  await refreshImgs();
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