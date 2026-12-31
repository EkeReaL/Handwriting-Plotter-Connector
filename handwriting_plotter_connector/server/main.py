import hmac
import math
import os
import re
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Set, Tuple

import cv2
import numpy as np
from fastapi import FastAPI, Header, HTTPException, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, PlainTextResponse, Response
from pydantic import BaseModel

# ===================== TEMEL YAPILANDIRMA =====================
API_KEY = os.getenv("API_KEY", "plotter-gizli-anahtar-2026")
PX_PER_MM = float(os.getenv("PX_PER_MM", "6.0"))  # Dikey A5: 888x1260 px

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
MAX_QUEUE_LINES = int(os.getenv("MAX_QUEUE_LINES", "30000"))
MAX_STROKES_GUARD = 4000
MAX_LINES_GUARD = 12000

app = FastAPI(title="Bulut El Yazisi Plotter API", version="4.0.0")


class CornersPayload(BaseModel):
    corners: List[List[float]]


class MarlinReportPayload(BaseModel):
    msg: str


class ProbeZPayload(BaseModel):
    action: str  # "read" | "set" | "save"
    z_offset_mm: Optional[float] = None


class SettingsPayload(BaseModel):
    px_per_mm: Optional[float] = None
    orientation: Optional[str] = None       # "portrait" | "landscape"
    run_mode: Optional[str] = None          # "manual" | "auto_new"
    text_dir: Optional[str] = None          # "lr" | "tb_rl" | "tb_lr" | "rl"
    sauvola_win_mm: Optional[float] = None
    sauvola_k: Optional[float] = None
    min_contrast: Optional[int] = None
    border_margin_mm: Optional[float] = None
    min_area_mm2: Optional[float] = None
    min_dot_mm2: Optional[float] = None
    max_stroke_r_mm: Optional[float] = None
    stitch_mm: Optional[float] = None
    simplify_mm: Optional[float] = None
    min_stroke_mm: Optional[float] = None
    match_tol_mm: Optional[float] = None
    confirm_frames: Optional[int] = None
    skin_filter: Optional[bool] = None
    show_boxes: Optional[bool] = None
    show_travel: Optional[bool] = None
    z_down_mm: Optional[float] = None
    z_up_mm: Optional[float] = None
    bed_origin_x: Optional[float] = None
    bed_origin_y: Optional[float] = None
    move_now: Optional[str] = None          # "up" | "down" | None


@dataclass
class InkComp:
    cid: int
    x: int
    y: int
    w: int
    h: int
    area_px: int
    max_r_px: float
    mean_contrast: float
    sub_mask: np.ndarray  # uint8 0/255 (y:y+h, x:x+w)
    u0: float = 0.0
    v0: float = 0.0
    u1: float = 0.0
    v1: float = 0.0
    uc: float = 0.0
    vc: float = 0.0
    uw: float = 0.0
    vh: float = 0.0
    is_dot: bool = False
    is_rule: bool = False


@dataclass
class Glyph:
    mains: List[InkComp] = field(default_factory=list)
    marks: List[InkComp] = field(default_factory=list)
    u0: float = 0.0
    v0: float = 0.0
    u1: float = 0.0
    v1: float = 0.0
    uc: float = 0.0
    vc: float = 0.0
    is_rule: bool = False

    def recalc(self) -> None:
        all_c = self.mains + self.marks
        if not all_c:
            return
        self.u0 = min(c.u0 for c in all_c)
        self.v0 = min(c.v0 for c in all_c)
        self.u1 = max(c.u1 for c in all_c)
        self.v1 = max(c.v1 for c in all_c)
        self.uc = 0.5 * (self.u0 + self.u1)
        self.vc = 0.5 * (self.v0 + self.v1)

    def px_bbox(self) -> Tuple[int, int, int, int]:
        all_c = self.mains + self.marks
        x0 = min(c.x for c in all_c)
        y0 = min(c.y for c in all_c)
        x1 = max(c.x + c.w for c in all_c)
        y1 = max(c.y + c.h for c in all_c)
        return x0, y0, x1, y1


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


def compute_skin_ratio(bgr: np.ndarray, margin: int) -> float:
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
    skin = cv2.morphologyEx(skin, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    return float(cv2.countNonZero(skin)) / float(crop.shape[0] * crop.shape[1])


# ===================== 1. SAUVOLA İKİLİLEŞTİRME & PARÇA ÇIKARMA =====================
def sauvola_binarize(
    gray: np.ndarray, win_px: int, k: float, min_contrast: float, r: float = 128.0
) -> Tuple[np.ndarray, np.ndarray]:
    # Kenar koruyucu yumusatma (kagit greni + JPEG blok gurusunu temizler, ince kalem cizgisini korur)
    smooth = cv2.bilateralFilter(gray, 5, 18, 18)
    w = max(15, int(win_px) | 1)
    f = smooth.astype(np.float32)
    mean = cv2.boxFilter(f, cv2.CV_32F, (w, w), borderType=cv2.BORDER_REFLECT_101)
    mean_sq = cv2.boxFilter(f * f, cv2.CV_32F, (w, w), borderType=cv2.BORDER_REFLECT_101)
    var = np.maximum(mean_sq - mean * mean, 0.0)
    std = np.sqrt(var)

    thresh = mean * (1.0 + float(k) * ((std / r) - 1.0))
    contrast = mean - f
    ink = (f < thresh) & (contrast >= float(min_contrast))
    return (ink.astype(np.uint8)) * 255, contrast


def extract_ink_components(
    gray: np.ndarray,
    px_per_mm: float,
    win_mm: float,
    sauvola_k: float,
    min_contrast: int,
    border_margin_mm: float,
    min_dot_mm2: float,
    max_stroke_r_mm: float,
) -> Tuple[np.ndarray, np.ndarray, List[InkComp], bool]:
    """
    Donus: (temiz_murekkep_maskesi, engellenen_nesne_maskesi, parcalar, nesne_var_mi)
    """
    h, w = gray.shape
    m = min(int(round(border_margin_mm * px_per_mm)), h // 4, w // 4)
    win_px = int(round(win_mm * px_per_mm)) | 1

    raw_ink, contrast = sauvola_binarize(gray, win_px, sauvola_k, float(min_contrast))
    if m > 0:
        raw_ink[:m, :] = 0
        raw_ink[h - m:, :] = 0
        raw_ink[:, :m] = 0
        raw_ink[:, w - m:] = 0

    clean_mask = np.zeros((h, w), dtype=np.uint8)
    obj_mask = np.zeros((h, w), dtype=np.uint8)
    if cv2.countNonZero(raw_ink) == 0:
        return clean_mask, obj_mask, [], False

    dist = cv2.distanceTransform(raw_ink, cv2.DIST_L2, 5)
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(raw_ink, connectivity=8)

    px2_per_mm2 = px_per_mm * px_per_mm
    min_dot_px = max(3, int(round(min_dot_mm2 * px2_per_mm2)))
    max_r_px = float(max_stroke_r_mm * px_per_mm)
    obj_min_area_px = max(120, int(round(18.0 * px2_per_mm2)))
    page_area = float(h * w)
    contrast_floor = float(min_contrast) * 1.10

    comps: List[InkComp] = []
    has_obj = False

    for cid in range(1, num_labels):
        area = int(stats[cid, cv2.CC_STAT_AREA])
        if area < min_dot_px:
            continue
        x = int(stats[cid, cv2.CC_STAT_LEFT])
        y = int(stats[cid, cv2.CC_STAT_TOP])
        bw = int(stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[cid, cv2.CC_STAT_HEIGHT])

        sub_lbl = labels[y:y + bh, x:x + bw]
        sub_bool = (sub_lbl == cid)
        sub_mask = sub_bool.astype(np.uint8) * 255
        max_r = float(np.max(dist[y:y + bh, x:x + bw][sub_bool]))

        # Yabanci nesne (kalem govdesi / el / koyu buyuk golge): MORPH_CLOSE olmadigi icin harflerle yapismaz
        if (max_r > max_r_px and area >= obj_min_area_px) or (float(area) / page_area > 0.16):
            obj_mask[y:y + bh, x:x + bw] |= sub_mask
            has_obj = True
            continue

        mean_c = float(np.mean(contrast[y:y + bh, x:x + bw][sub_bool]))
        if mean_c < contrast_floor:
            continue

        clean_mask[y:y + bh, x:x + bw] |= sub_mask
        comps.append(InkComp(
            cid=cid,
            x=x,
            y=y,
            w=bw,
            h=bh,
            area_px=area,
            max_r_px=max_r,
            mean_contrast=mean_c,
            sub_mask=sub_mask,
        ))

    return clean_mask, obj_mask, comps, has_obj


def filter_new_components(
    comps: List[InkComp],
    drawn_mask: np.ndarray,
    px_per_mm: float,
    match_tol_mm: float,
    min_dot_mm2: float,
    min_area_mm2: float,
) -> List[InkComp]:
    if not comps:
        return []
    if drawn_mask is None or cv2.countNonZero(drawn_mask) == 0:
        return comps

    tol_px = max(3, int(round(match_tol_mm * px_per_mm)) | 1)
    k_tol = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (tol_px * 2 + 1, tol_px * 2 + 1))
    drawn_dil = cv2.dilate(drawn_mask, k_tol)

    px2_per_mm2 = px_per_mm * px_per_mm
    min_new_px = max(min_dot_mm2, min_area_mm2 * 0.7) * px2_per_mm2

    new_comps: List[InkComp] = []
    next_cid = 100000
    for c in comps:
        d_sub = drawn_dil[c.y:c.y + c.h, c.x:c.x + c.w]
        overlap_px = int(cv2.countNonZero(cv2.bitwise_and(c.sub_mask, d_sub)))
        ov_ratio = float(overlap_px) / float(max(1, c.area_px))
        if ov_ratio >= 0.60:
            continue
        if ov_ratio < 0.30:
            new_comps.append(c)
            continue

        # Eski yaziya ucundan dokunan yeni bir harf varsa sadece yeni bolgesini al
        rem = cv2.bitwise_and(c.sub_mask, cv2.bitwise_not(d_sub))
        if cv2.countNonZero(rem) < min_new_px:
            continue
        nl, lb, st, _ = cv2.connectedComponentsWithStats(rem, connectivity=8)
        for sid in range(1, nl):
            sa = int(st[sid, cv2.CC_STAT_AREA])
            if sa < min_new_px:
                continue
            sx = int(st[sid, cv2.CC_STAT_LEFT])
            sy = int(st[sid, cv2.CC_STAT_TOP])
            sw = int(st[sid, cv2.CC_STAT_WIDTH])
            sh = int(st[sid, cv2.CC_STAT_HEIGHT])
            sm = (lb[sy:sy + sh, sx:sx + sw] == sid).astype(np.uint8) * 255
            new_comps.append(InkComp(
                cid=next_cid,
                x=c.x + sx,
                y=c.y + sy,
                w=sw,
                h=sh,
                area_px=sa,
                max_r_px=c.max_r_px,
                mean_contrast=c.mean_contrast,
                sub_mask=sm,
            ))
            next_cid += 1

    return new_comps


# ===================== 2. HARF BÖLÜMLEME VE OKUMA SIRASI =====================
def map_point_to_reading(x: float, y: float, text_dir: str) -> Tuple[float, float]:
    if text_dir == "tb_rl":   # 90° sağa dönük (metin yukarıdan aşağı, üstler sağda)
        return y, -x
    if text_dir == "tb_lr":   # 90° sola dönük (metin aşağıdan yukarı, üstler solda)
        return -y, x
    if text_dir == "rl":      # 180° ters
        return -x, -y
    return x, y               # "lr": normal soldan sağa, üstten alta


def fill_reading_bbox(c: InkComp, text_dir: str) -> None:
    pts = [
        map_point_to_reading(c.x, c.y, text_dir),
        map_point_to_reading(c.x + c.w, c.y, text_dir),
        map_point_to_reading(c.x, c.y + c.h, text_dir),
        map_point_to_reading(c.x + c.w, c.y + c.h, text_dir),
    ]
    us = [p[0] for p in pts]
    vs = [p[1] for p in pts]
    c.u0, c.u1 = min(us), max(us)
    c.v0, c.v1 = min(vs), max(vs)
    c.uc = 0.5 * (c.u0 + c.u1)
    c.vc = 0.5 * (c.v0 + c.v1)
    c.uw = c.u1 - c.u0
    c.vh = c.v1 - c.v0


def segment_and_order_glyphs(
    comps: List[InkComp],
    px_per_mm: float,
    text_dir: str,
    min_area_mm2: float,
    min_dot_mm2: float,
) -> List[Glyph]:
    if not comps:
        return []

    px2_per_mm2 = px_per_mm * px_per_mm
    min_main_area = min_area_mm2 * px2_per_mm2
    min_dot_area = min_dot_mm2 * px2_per_mm2

    for c in comps:
        fill_reading_bbox(c, text_dir)

    # Referans harf yuksekligi (kucuk noktalar ve dev cizgiler haric)
    tall_hs = [c.vh for c in comps if max(c.uw, c.vh) >= 2.2 * px_per_mm and c.uw <= 3.5 * c.vh]
    if tall_hs:
        h_ref = float(np.percentile(tall_hs, 70))
    else:
        h_ref = float(np.median([c.vh for c in comps]))
    h_ref = clamp_f(h_ref, 3.5 * px_per_mm, 28.0 * px_per_mm)

    mains: List[InkComp] = []
    marks: List[InkComp] = []
    rules: List[InkComp] = []

    for c in comps:
        if c.uw >= 3.2 * h_ref and c.vh <= 0.55 * h_ref:
            c.is_rule = True
            rules.append(c)
        elif max(c.uw, c.vh) <= 0.42 * h_ref and c.area_px >= min_dot_area:
            aspect = float(max(c.w, c.h)) / float(max(1, min(c.w, c.h)))
            c.is_dot = (max(c.w, c.h) <= 1.3 * px_per_mm and aspect <= 2.4)
            marks.append(c)
        elif c.area_px >= min_main_area:
            mains.append(c)
        elif c.area_px >= min_dot_area:
            # Ince kucuk bir cizgiyse veya nokta ise aday olarak tut
            aspect = float(max(c.w, c.h)) / float(max(1, min(c.w, c.h)))
            c.is_dot = (max(c.w, c.h) <= 1.2 * px_per_mm and aspect <= 2.2)
            marks.append(c)

    # 1. Ana parcalari satirlara ayir (v eksenine gore)
    mains.sort(key=lambda c: c.vc)
    lines: List[List[InkComp]] = []
    line_stats: List[Tuple[float, float, float]] = []  # (med_vc, v0, v1)

    for c in mains:
        best_li = -1
        best_dist = float("inf")
        for li, (mvc, lv0, lv1) in enumerate(line_stats):
            ov = min(c.v1, lv1) - max(c.v0, lv0)
            ov_ratio = ov / max(1.0, min(c.vh, lv1 - lv0))
            dist = abs(c.vc - mvc)
            if (dist <= 0.55 * h_ref or ov_ratio >= 0.35) and dist < best_dist:
                best_dist = dist
                best_li = li
        if best_li == -1:
            lines.append([c])
            line_stats.append((c.vc, c.v0, c.v1))
        else:
            lines[best_li].append(c)
            grp = lines[best_li]
            line_stats[best_li] = (
                float(np.median([g.vc for g in grp])),
                min(g.v0 for g in grp),
                max(g.v1 for g in grp),
            )

    # 2. Her satir icinde sol->sag sirala ve ayni harfe ait ust uste binen parcalari birlestir
    all_glyphs: List[Glyph] = []
    line_glyph_lists: List[List[Glyph]] = []
    line_v_centers: List[float] = []

    for li, grp in enumerate(lines):
        grp.sort(key=lambda c: (c.u0, c.uc))
        glyphs: List[Glyph] = []
        for c in grp:
            merged = False
            for g in reversed(glyphs[-3:]):
                # Iki parca yatayda guclu ortusuyorsa (orn. t ust cizgisi, =, kirik H/K) tek harf say
                ov_u = min(c.u1, g.u1) - max(c.u0, g.u0)
                min_w = max(1.0, min(c.uw, g.u1 - g.u0))
                if ov_u >= 0.42 * min_w and c.uw <= 2.2 * h_ref and (g.u1 - g.u0) <= 2.2 * h_ref:
                    v_gap = max(0.0, max(c.v0 - g.v1, g.v0 - c.v1))
                    if v_gap <= 0.55 * h_ref:
                        g.mains.append(c)
                        g.recalc()
                        merged = True
                        break
            if not merged:
                ng = Glyph(mains=[c])
                ng.recalc()
                glyphs.append(ng)
        glyphs.sort(key=lambda g: (g.u0, g.uc))
        line_glyph_lists.append(glyphs)
        line_v_centers.append(line_stats[li][0])
        all_glyphs.extend(glyphs)

    # 3. Noktalari / Turkce isaretleri (i, I, o, u, s, c, g) ait oldugu harfe bagla
    lone_marks: List[InkComp] = []
    for mk in marks:
        best_g: Optional[Glyph] = None
        best_score = float("inf")
        for g in all_glyphs:
            u_pad = 0.35 * h_ref
            if (g.u0 - u_pad) <= mk.uc <= (g.u1 + u_pad):
                v_gap = max(0.0, max(mk.v0 - g.v1, g.v0 - mk.v1))
                if v_gap <= 0.95 * h_ref:
                    sc = abs(mk.uc - g.uc) + 0.6 * v_gap
                    if sc < best_score:
                        best_score = sc
                        best_g = g
        if best_g is not None:
            best_g.marks.append(mk)
            best_g.recalc()
        else:
            # Hicbir harfe baglanmayan kucuk parca: yalnizca satir hizasindaki noktalama isareti ise tut
            near_line = any(abs(mk.vc - mvc) <= 0.50 * h_ref for mvc in line_v_centers)
            if near_line and (mk.area_px >= min_main_area or mk.is_dot):
                lone_marks.append(mk)

    # Eger sayfada hic ana harf yok ama sadece noktalar/kisa cizimler varsa (orn. test noktasi)
    if not all_glyphs and marks and not rules:
        lone_marks = [mk for mk in marks if mk.area_px >= min_dot_area]

    # 4. Bagimsiz noktalama ve uzun ayirici cizgileri siradaki yerlerine ekle
    final_items: List[Tuple[float, float, Glyph]] = []
    for g in all_glyphs:
        final_items.append((g.vc, g.u0, g))

    for lm in lone_marks:
        ng = Glyph(mains=[lm])
        ng.recalc()
        final_items.append((ng.vc, ng.u0, ng))

    for rl in rules:
        ng = Glyph(mains=[rl], is_rule=True)
        ng.recalc()
        final_items.append((ng.vc, ng.u0, ng))

    # Satirlari ve satirdaki harfleri ust->alt, sol->sag sirala
    # Once satir bazli gruplama icin vc'ye gore sirala, yakin vc'leri ayni satir sepetinde u0 sirala
    final_items.sort(key=lambda it: it[0])
    ordered_glyphs: List[Glyph] = []
    cur_band: List[Tuple[float, float, Glyph]] = []
    band_vc = 0.0

    for item in final_items:
        vc, u0, g = item
        if g.is_rule:
            if cur_band:
                cur_band.sort(key=lambda x: (x[1], x[2].uc))
                ordered_glyphs.extend(x[2] for x in cur_band)
                cur_band = []
            ordered_glyphs.append(g)
            continue
        if not cur_band or abs(vc - band_vc) <= 0.55 * h_ref:
            cur_band.append(item)
            band_vc = float(np.median([x[0] for x in cur_band]))
        else:
            cur_band.sort(key=lambda x: (x[1], x[2].uc))
            ordered_glyphs.extend(x[2] for x in cur_band)
            cur_band = [item]
            band_vc = vc

    if cur_band:
        cur_band.sort(key=lambda x: (x[1], x[2].uc))
        ordered_glyphs.extend(x[2] for x in cur_band)

    return ordered_glyphs


# ===================== 3. HARF İÇİ MERKEZ ÇİZGİ & VEKTÖRLEŞTİRME =====================
def skeletonize_binary(mask: np.ndarray) -> np.ndarray:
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
        consumed_juncs: Set[Tuple[int, int]] = set()
        to_remove: List[Tuple[int, int]] = []
        for er, ec in endpoints:
            r, c = int(er), int(ec)
            path = [(r, c)]
            prev = (-1, -1)
            hit_junc: Optional[Tuple[int, int]] = None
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
                    hit_junc = (nr, nc)
                    break
                path.append((nr, nc))
                prev = (r, c)
                r, c = nr, nc
            if hit_junc is not None and hit_junc not in consumed_juncs:
                consumed_juncs.add(hit_junc)
                to_remove.extend(path)
        if not to_remove:
            break
        for rr, cc in to_remove:
            bw[rr, cc] = 0
    return (bw * 255).astype(np.uint8)


def trace_skeleton_to_polylines(skel: np.ndarray) -> List[np.ndarray]:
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
                if len(adj[cur]) >= 3 and best_score < -0.15:
                    break
                nxt = best_nb
            visited_edges.add(edge_key(cur, nxt))
            path.append(nxt)
            cur = nxt
        return [(c, r) for (r, c) in path]

    polylines: List[np.ndarray] = []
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


def stitch_polylines_local(polylines: List[np.ndarray], max_gap_px: float) -> List[np.ndarray]:
    if max_gap_px <= 0.1 or len(polylines) <= 1:
        return polylines
    max_d2 = max_gap_px * max_gap_px
    work = [pl.copy() for pl in polylines]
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
                for pa, pb, a_end, b_end, mode in (
                    (a1, b0, True, False, 0),
                    (a1, b1, True, True, 1),
                    (a0, b0, False, False, 2),
                    (a0, b1, False, True, 3),
                ):
                    dx = float(pb[0] - pa[0])
                    dy = float(pb[1] - pa[1])
                    d2 = dx * dx + dy * dy
                    if d2 > best_d2:
                        continue
                    d = math.sqrt(d2)
                    if d > 1.0:
                        gx, gy = dx / d, dy / d
                        ta = _end_tangent(a, a_end)
                        tb = _end_tangent(b, b_end)
                        if float(ta[0] * gx + ta[1] * gy) < 0.50 or float(tb[0] * (-gx) + tb[1] * (-gy)) < 0.50:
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
    return work


def smooth_clamp_and_simplify(pl: np.ndarray, eps_px: float, max_shift_px: float = 0.45) -> np.ndarray:
    orig = pl.astype(np.float32)
    pts = orig.copy()
    closed = (
        len(pts) >= 8
        and float(np.hypot(pts[0, 0] - pts[-1, 0], pts[0, 1] - pts[-1, 1])) <= 2.5
    )
    # 1 gecis yumusatma + maksimum +-0.45px kayma siniri (merdiven titremesi gider, keskin kose bozulmaz)
    if len(pts) >= 3:
        nxt = pts.copy()
        if closed and len(pts) >= 4:
            nxt[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
            nxt[0] = 0.25 * pts[-2] + 0.5 * pts[0] + 0.25 * pts[1]
            nxt[-1] = nxt[0]
        else:
            nxt[1:-1] = 0.25 * pts[:-2] + 0.5 * pts[1:-1] + 0.25 * pts[2:]
        delta = np.clip(nxt - orig, -max_shift_px, max_shift_px)
        pts = orig + delta

    approx = cv2.approxPolyDP(pts.reshape(-1, 1, 2), max(0.08, eps_px), closed).reshape(-1, 2)
    if len(approx) < 2:
        return pts
    if closed and len(approx) >= 3:
        approx = np.vstack([approx, approx[0:1]])
    return approx


def vectorize_component(
    c: InkComp,
    px_per_mm: float,
    stitch_mm: float,
    simplify_mm: float,
    min_stroke_mm: float,
) -> List[np.ndarray]:
    if c.is_dot:
        # Noktayi karman corman inceltmeden dogrudan merkez koordinatina birak
        ys, xs = np.nonzero(c.sub_mask)
        if xs.size == 0:
            return []
        cx = float(c.x) + float(np.mean(xs))
        cy = float(c.y) + float(np.mean(ys))
        return [np.array([[cx, cy], [cx, cy]], dtype=np.float32)]

    pad = 2
    roi = np.pad(c.sub_mask, pad, mode="constant", constant_values=0)
    ox = float(c.x - pad)
    oy = float(c.y - pad)

    skel = skeletonize_binary(roi)
    # Gercek cizgi kalinligina orantili kisa kenar sacaklarini buda (gercek T/k kollarini korur)
    max_spur = min(int(round(1.5 * px_per_mm)), max(2, int(round(1.6 * c.max_r_px))))
    skel = prune_skeleton_spurs(skel, max_spur)

    raw_polys = trace_skeleton_to_polylines(skel)
    if not raw_polys:
        return []

    stitched = stitch_polylines_local(raw_polys, stitch_mm * px_per_mm)
    min_len_px = min_stroke_mm * px_per_mm
    eps_px = simplify_mm * px_per_mm

    out: List[np.ndarray] = []
    for pl in stitched:
        if polyline_length_px(pl) < min_len_px:
            continue
        sp = smooth_clamp_and_simplify(pl, eps_px, max_shift_px=0.45)
        if len(sp) >= 2:
            sp = sp + np.array([ox, oy], dtype=np.float32)
            out.append(sp)
    return out


def order_strokes_inside_glyph(
    strokes: List[np.ndarray], start_xy: Tuple[float, float]
) -> List[np.ndarray]:
    if len(strokes) <= 1:
        return strokes
    rem = list(strokes)
    ordered: List[np.ndarray] = []
    cx, cy = start_xy
    while rem:
        best_i = 0
        best_rev = False
        best_d2 = float("inf")
        for i, pl in enumerate(rem):
            d0 = float((pl[0, 0] - cx) ** 2 + (pl[0, 1] - cy) ** 2)
            if d0 < best_d2:
                best_d2, best_i, best_rev = d0, i, False
            d1 = float((pl[-1, 0] - cx) ** 2 + (pl[-1, 1] - cy) ** 2)
            if d1 < best_d2:
                best_d2, best_i, best_rev = d1, i, True
        chosen = rem.pop(best_i)
        if best_rev:
            chosen = chosen[::-1]
        ordered.append(chosen)
        cx, cy = float(chosen[-1, 0]), float(chosen[-1, 1])
    return ordered


def vectorize_ordered_glyphs(
    glyphs: List[Glyph],
    px_per_mm: float,
    text_dir: str,
    stitch_mm: float,
    simplify_mm: float,
    min_stroke_mm: float,
    start_pen_px: Tuple[float, float],
) -> List[Tuple[Glyph, List[np.ndarray]]]:
    """
    Her harfi kendi icinde tam olarak bitirip siradaki harfe gecer.
    Her harfin once ana govdesi, hemen ardindan varsa noktasi/isareti cizilir.
    """
    results: List[Tuple[Glyph, List[np.ndarray]]] = []
    cur_pen = start_pen_px

    for g in glyphs:
        main_strokes: List[np.ndarray] = []
        for mc in g.mains:
            main_strokes.extend(vectorize_component(mc, px_per_mm, stitch_mm, simplify_mm, min_stroke_mm))
        mark_strokes: List[np.ndarray] = []
        for mk in g.marks:
            mark_strokes.extend(vectorize_component(mk, px_per_mm, stitch_mm, simplify_mm, min_stroke_mm))

        if not main_strokes and not mark_strokes:
            continue

        # Harfin ilk vurusunu okuma yonunde ust-sol uctan veya kalemin yakin ucundan baslat
        ordered_main = order_strokes_inside_glyph(main_strokes, cur_pen) if main_strokes else []
        if ordered_main:
            cur_pen = (float(ordered_main[-1][-1, 0]), float(ordered_main[-1][-1, 1]))
        ordered_marks = order_strokes_inside_glyph(mark_strokes, cur_pen) if mark_strokes else []
        if ordered_marks:
            cur_pen = (float(ordered_marks[-1][-1, 0]), float(ordered_marks[-1][-1, 1]))

        results.append((g, ordered_main + ordered_marks))
    return results


def encode_jpg(img: np.ndarray, quality: int = 88) -> bytes:
    ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), quality])
    return buf.tobytes() if ok else b""


# ===================== DURUM YÖNETİCİSİ =====================
class PlotterState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.queue: deque[str] = deque()
        self.queue_epoch: int = 1

        self.px_per_mm: float = round(clamp_f(PX_PER_MM, 4.0, 8.0), 1)
        self.orientation: str = os.getenv("A5_ORIENTATION", "portrait")
        self.a5_w: float = 148.0 if self.orientation == "portrait" else 210.0
        self.a5_h: float = 210.0 if self.orientation == "portrait" else 148.0
        self.warp_w: int = int(round(self.a5_w * self.px_per_mm))
        self.warp_h: int = int(round(self.a5_h * self.px_per_mm))
        self.bed_origin_x: float = round((BED_SIZE_MM - self.a5_w) * 0.5, 1)
        self.bed_origin_y: float = round((BED_SIZE_MM - self.a5_h) * 0.5, 1)

        # Guvenli varsayilan: "manual" (sen onaylamadan yazici tek adim atmaz)
        self.run_mode: str = os.getenv("RUN_MODE", "manual")  # "manual" | "auto_new"
        self.text_dir: str = os.getenv("TEXT_DIR", "lr")      # "lr" | "tb_rl" | "tb_lr" | "rl"

        # Sauvola & Harf Sekillendirme Ayarlari (tamami fiziksel mm birimindedir!)
        self.sauvola_win_mm: float = float(os.getenv("SAUVOLA_WIN_MM", "8.0"))
        self.sauvola_k: float = float(os.getenv("SAUVOLA_K", "0.14"))
        self.min_contrast: int = int(os.getenv("MIN_CONTRAST", "18"))
        self.border_margin_mm: float = float(os.getenv("BORDER_MARGIN_MM", "4.0"))
        self.min_area_mm2: float = float(os.getenv("MIN_AREA_MM2", "0.35"))
        self.min_dot_mm2: float = float(os.getenv("MIN_DOT_MM2", "0.15"))
        self.max_stroke_r_mm: float = float(os.getenv("MAX_STROKE_R_MM", "3.5"))
        self.stitch_mm: float = float(os.getenv("STITCH_MM", "0.6"))
        self.simplify_mm: float = float(os.getenv("SIMPLIFY_MM", "0.12"))
        self.min_stroke_mm: float = float(os.getenv("MIN_STROKE_MM", "0.8"))
        self.match_tol_mm: float = float(os.getenv("MATCH_TOL_MM", "2.5"))
        self.confirm_frames: int = int(os.getenv("CONFIRM_FRAMES", "3"))
        self.skin_filter: bool = True
        self.show_boxes: bool = True
        self.show_travel: bool = True

        # Z yüksekliği ve Marlin probe offset
        self.z_down_mm: float = round(clamp_f(float(os.getenv("Z_DOWN_MM", "0.2")), Z_MIN_HARD, Z_MAX_HARD - 1.0), 2)
        self.z_up_mm: float = round(clamp_f(float(os.getenv("Z_UP_MM", "5.0")), self.z_down_mm + 0.5, Z_MAX_HARD), 2)
        self.probe_z_offset: Optional[float] = None
        self.last_marlin_msg: str = ""

        # Takip & referans maskeleri (piksel farki degil, dogrulanmis murekkep maskesi)
        self.started_at: float = time.time()
        self.last_frame_at: float = 0.0
        self.last_poll_at: float = 0.0
        self.last_status: str = "HAZIR_MANUEL"
        self.paper_mode: str = "YOK"

        self.manual_corners_norm: Optional[np.ndarray] = None
        self.locked_corners: Optional[np.ndarray] = None
        self.last_raw_img: Optional[np.ndarray] = None
        self.prev_gray: Optional[np.ndarray] = None
        self.drawn_ink_mask: np.ndarray = np.zeros((self.warp_h, self.warp_w), dtype=np.uint8)
        self.pending_cand_mask: Optional[np.ndarray] = None
        self.pending_count: int = 0
        self.has_baseline: bool = False
        self.last_pen_px: Tuple[float, float] = (0.0, float(self.warp_h))

        self.frames_received: int = 0
        self.frames_skipped: int = 0
        self.total_glyphs: int = 0
        self.total_strokes: int = 0
        self.total_lines_queued: int = 0
        self.total_lines_pulled: int = 0
        self.last_preview_glyphs: int = 0
        self.last_preview_strokes: int = 0
        self.last_preview_lines: int = 0
        self.last_gcode_preview: str = ""

        self.debug_raw_jpg: bytes = b""
        self.debug_warped_jpg: bytes = b""
        self.debug_ink_bin_jpg: bytes = b""
        self.debug_path_jpg: bytes = b""
        self.debug_clean_jpg: bytes = b""

    def _apply_orientation_unlocked(self, orient: str) -> None:
        self.orientation = "landscape" if orient == "landscape" else "portrait"
        self.a5_w = 148.0 if self.orientation == "portrait" else 210.0
        self.a5_h = 210.0 if self.orientation == "portrait" else 148.0
        self.warp_w = int(round(self.a5_w * self.px_per_mm))
        self.warp_h = int(round(self.a5_h * self.px_per_mm))
        self.bed_origin_x = round((BED_SIZE_MM - self.a5_w) * 0.5, 1)
        self.bed_origin_y = round((BED_SIZE_MM - self.a5_h) * 0.5, 1)
        self._clear_drawn_unlocked()
        self.locked_corners = None

    def _clear_drawn_unlocked(self) -> None:
        self.drawn_ink_mask = np.zeros((self.warp_h, self.warp_w), dtype=np.uint8)
        self.pending_cand_mask = None
        self.pending_count = 0
        self.prev_gray = None
        self.has_baseline = False
        self.last_pen_px = (0.0, float(self.warp_h))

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

    def build_gcode(self, glyph_strokes: List[Tuple[Glyph, List[np.ndarray]]]) -> List[str]:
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

        for _g, strokes in glyph_strokes:
            for pl in strokes:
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
                    if not pts_mm or ((xm - pts_mm[-1][0]) ** 2 + (ym - pts_mm[-1][1]) ** 2) >= (0.08 ** 2):
                        pts_mm.append((xm, ym))
                if len(pts_mm) < 2:
                    continue

                sx, sy = pts_mm[0]
                if pen_down and math.hypot(sx - last_x, sy - last_y) <= 0.30:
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

    def _draw_dashed_line(
        self, img: np.ndarray, p1: Tuple[int, int], p2: Tuple[int, int], color: Tuple[int, int, int]
    ) -> None:
        dist = math.hypot(p2[0] - p1[0], p2[1] - p1[1])
        if dist < 6.0:
            return
        step = 10.0
        n = int(dist / step)
        for i in range(0, n, 2):
            t0 = i / max(1, n)
            t1 = min(1.0, (i + 1) / max(1, n))
            a = (int(p1[0] + (p2[0] - p1[0]) * t0), int(p1[1] + (p2[1] - p1[1]) * t0))
            b = (int(p1[0] + (p2[0] - p1[0]) * t1), int(p1[1] + (p2[1] - p1[1]) * t1))
            cv2.line(img, a, b, color, 1, cv2.LINE_AA)

    def _build_previews(
        self,
        gray: np.ndarray,
        clean_mask: np.ndarray,
        obj_mask: np.ndarray,
        glyph_strokes: List[Tuple[Glyph, List[np.ndarray]]],
        pending_mask: Optional[np.ndarray] = None,
        banner: str = "",
    ) -> Tuple[bytes, bytes, bytes]:
        m = min(int(round(self.border_margin_mm * self.px_per_mm)), self.warp_h // 4, self.warp_w // 4)
        rs = self.px_per_mm / 4.0
        lw = max(2, int(round(1.4 * rs)))
        rad = max(2, int(round(2.0 * rs)))

        # Panel 2: Temiz Sauvola Ikili Maskesi (siyah murekkep / beyaz kagit, kirmizi = el/nesne)
        bin_vis = np.full((self.warp_h, self.warp_w, 3), 250, dtype=np.uint8)
        bin_vis[clean_mask > 0] = (20, 20, 25)
        if obj_mask is not None and np.any(obj_mask):
            bin_vis[obj_mask > 0] = (40, 40, 220)
        cv2.rectangle(bin_vis, (m, m), (self.warp_w - 1 - m, self.warp_h - 1 - m), (0, 180, 230), 1)

        # Panel 3a: Detayli (Numarali harf kutulari + yesil merkez cizgi + kesikli gecis)
        vis = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
        vis = (vis.astype(np.float32) * 0.72 + 70.0).astype(np.uint8)
        if self.drawn_ink_mask.shape == gray.shape and np.any(self.drawn_ink_mask):
            vis[self.drawn_ink_mask > 0] = (
                vis[self.drawn_ink_mask > 0].astype(np.float32) * 0.65 + np.array([75, 45, 5])
            ).astype(np.uint8)
        if pending_mask is not None and pending_mask.shape == gray.shape and np.any(pending_mask):
            vis[pending_mask > 0] = (0, 150, 255)
        if obj_mask is not None and np.any(obj_mask):
            vis[obj_mask > 0] = (30, 30, 230)
        cv2.rectangle(vis, (m, m), (self.warp_w - 1 - m, self.warp_h - 1 - m), (0, 200, 255), 1)

        # Panel 3b: Sadece G-code (beyaz sayfa ustunde saf cizim yolu)
        clean = np.full((self.warp_h, self.warp_w, 3), 250, dtype=np.uint8)
        cv2.rectangle(clean, (m, m), (self.warp_w - 1 - m, self.warp_h - 1 - m), (210, 210, 210), 1)

        prev_end: Optional[Tuple[int, int]] = None
        for idx, (g, strokes) in enumerate(glyph_strokes, start=1):
            if self.show_boxes:
                x0, y0, x1, y1 = g.px_bbox()
                cv2.rectangle(vis, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (160, 140, 255), 1)
                cv2.rectangle(clean, (x0 - 2, y0 - 2), (x1 + 2, y1 + 2), (215, 225, 240), 1)
                ty = max(14, y0 - 4)
                tx = max(2, x0)
                cv2.putText(vis, str(idx), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * rs, (255, 80, 30), 1, cv2.LINE_AA)
                cv2.putText(clean, str(idx), (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.36 * rs, (160, 90, 40), 1, cv2.LINE_AA)

            for pl in strokes:
                s_pt = (int(round(pl[0, 0])), int(round(pl[0, 1])))
                e_pt = (int(round(pl[-1, 0])), int(round(pl[-1, 1])))
                if self.show_travel and prev_end is not None:
                    self._draw_dashed_line(vis, prev_end, s_pt, (0, 140, 255))
                    self._draw_dashed_line(clean, prev_end, s_pt, (200, 180, 150))
                if is_dot_polyline(pl):
                    cv2.circle(vis, s_pt, rad + 1, (0, 210, 40), -1)
                    cv2.circle(clean, s_pt, rad + 1, (15, 95, 45), -1)
                else:
                    pts_i = np.round(pl).astype(np.int32).reshape(-1, 1, 2)
                    cv2.polylines(vis, [pts_i], False, (0, 215, 50), lw, cv2.LINE_AA)
                    cv2.circle(vis, s_pt, rad, (0, 0, 235), -1)
                    cv2.polylines(clean, [pts_i], False, (15, 95, 45), lw, cv2.LINE_AA)
                    cv2.circle(clean, s_pt, rad, (0, 0, 210), -1)
                prev_end = e_pt

        if banner:
            bar_h = int(round(28 * rs))
            cv2.rectangle(vis, (0, 0), (self.warp_w, bar_h), (18, 18, 24), -1)
            cv2.putText(
                vis,
                banner[:64],
                (int(round(10 * rs)), int(round(20 * rs))),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.52 * rs,
                (90, 225, 255),
                max(1, int(round(1.4 * rs))),
                cv2.LINE_AA,
            )

        return encode_jpg(bin_vis, 88), encode_jpg(vis, 90), encode_jpg(clean, 90)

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
        self, img: np.ndarray, enqueue: bool, ignore_drawn: bool, save_as_last: bool, is_live_auto: bool
    ) -> Dict[str, Any]:
        if save_as_last:
            self.last_raw_img = img.copy()
            self.frames_received += 1
            self.last_frame_at = time.time()
            self.debug_raw_jpg = encode_jpg(img, 84)

        corners = self._get_corners_unlocked(img)
        warped = warp_paper(img, corners, self.warp_w, self.warp_h)
        self.debug_warped_jpg = encode_jpg(warped, 86)
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)

        if self.drawn_ink_mask.shape != gray.shape:
            self._clear_drawn_unlocked()

        m = min(int(round(self.border_margin_mm * self.px_per_mm)), self.warp_h // 4, self.warp_w // 4)

        # 1. Sauvola yerel adaptif esikleme + parca bazli yabanci nesne ayirma
        clean_mask, obj_mask, comps, has_obj = extract_ink_components(
            gray=gray,
            px_per_mm=self.px_per_mm,
            win_mm=self.sauvola_win_mm,
            sauvola_k=self.sauvola_k,
            min_contrast=self.min_contrast,
            border_margin_mm=self.border_margin_mm,
            min_dot_mm2=self.min_dot_mm2,
            max_stroke_r_mm=self.max_stroke_r_mm,
        )

        # Canli otomatik modda guvenlik kapilari
        if is_live_auto:
            if self.skin_filter:
                sr = compute_skin_ratio(warped, m)
                if sr > 0.015:
                    self.prev_gray = gray
                    self.pending_cand_mask = None
                    self.pending_count = 0
                    self.frames_skipped += 1
                    self.last_status = "BEKLE_EL"
                    self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                        gray, clean_mask, obj_mask, [], banner=f"EL ALGILANDI ({sr*100:.1f}%) - BEKLENIYOR"
                    )
                    return {"status": self.last_status, "skin_ratio": round(sr, 4), "queue_len": len(self.queue)}

            if has_obj:
                self.prev_gray = gray
                self.pending_cand_mask = None
                self.pending_count = 0
                self.frames_skipped += 1
                self.last_status = "BEKLE_NESNE"
                self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                    gray, clean_mask, obj_mask, [], banner="KALEM/NESNE ALGILANDI - BEKLENIYOR"
                )
                return {"status": self.last_status, "queue_len": len(self.queue)}

            if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
                g_in = gray[m:self.warp_h - m, m:self.warp_w - m]
                p_in = self.prev_gray[m:self.warp_h - m, m:self.warp_w - m]
                motion_ratio = float(np.count_nonzero(cv2.absdiff(g_in, p_in) > 18)) / float(max(1, g_in.size))
                self.prev_gray = gray
                if motion_ratio > 0.02:
                    self.pending_cand_mask = None
                    self.pending_count = 0
                    self.frames_skipped += 1
                    self.last_status = "BEKLE_HAREKET"
                    self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                        gray, clean_mask, obj_mask, [], banner=f"HAREKET ({motion_ratio*100:.1f}%) - BEKLENIYOR"
                    )
                    return {"status": self.last_status, "motion_ratio": round(motion_ratio, 4), "queue_len": len(self.queue)}
            else:
                self.prev_gray = gray

            # Ilk temiz referans kaydi (mevcut yazi varsa "zaten kagitta" olarak isaretle)
            if not self.has_baseline:
                self.drawn_ink_mask = clean_mask.copy()
                self.has_baseline = True
                self.pending_cand_mask = None
                self.pending_count = 0
                self.last_preview_glyphs = 0
                self.last_preview_strokes = 0
                self.last_preview_lines = 0
                self.last_status = "REFERANS_KAYDEDILDI"
                self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                    gray, clean_mask, obj_mask, [], banner="REFERANS KAYDEDILDI - YENI YAZI BEKLENIYOR"
                )
                return {"status": self.last_status, "queue_len": len(self.queue)}
        else:
            self.prev_gray = gray

        # 2. Otomatik yeni yazi modunda zaten islenmis parcalari ele
        active_comps = comps if ignore_drawn else filter_new_components(
            comps=comps,
            drawn_mask=self.drawn_ink_mask,
            px_per_mm=self.px_per_mm,
            match_tol_mm=self.match_tol_mm,
            min_dot_mm2=self.min_dot_mm2,
            min_area_mm2=self.min_area_mm2,
        )

        # Parazit / konfeti patlamasi korumasi
        if len(active_comps) > 350:
            self.pending_cand_mask = None
            self.pending_count = 0
            self.frames_skipped += 1
            self.last_status = "ATLANDI_PARAZIT"
            self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                gray, clean_mask, obj_mask, [], banner=f"COK FAZLA PARCA ({len(active_comps)}) - ESIK ARTIRIN"
            )
            return {"status": self.last_status, "components": len(active_comps), "queue_len": len(self.queue)}

        # 3. Harfleri grupla ve okuma sirasina diz
        glyphs = segment_and_order_glyphs(
            comps=active_comps,
            px_per_mm=self.px_per_mm,
            text_dir=self.text_dir,
            min_area_mm2=self.min_area_mm2,
            min_dot_mm2=self.min_dot_mm2,
        )

        if not glyphs:
            self.pending_cand_mask = None
            self.pending_count = 0
            self.last_preview_glyphs = 0
            self.last_preview_strokes = 0
            self.last_preview_lines = 0
            self.last_status = "YENI_YAZI_YOK" if not ignore_drawn else "YAZI_BULUNAMADI"
            msg = "YENI YAZI YOK" if not ignore_drawn else "YAZI BULUNAMADI"
            self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                gray, clean_mask, obj_mask, [], banner=msg
            )
            return {"status": self.last_status, "queue_len": len(self.queue)}

        # Aday maske (otomatik mod 3 kararli kare onayi icin)
        if is_live_auto and enqueue and self.confirm_frames > 1:
            cand_mask = np.zeros((self.warp_h, self.warp_w), dtype=np.uint8)
            for g in glyphs:
                for c in (g.mains + g.marks):
                    cand_mask[c.y:c.y + c.h, c.x:c.x + c.w] |= c.sub_mask
            if self.pending_cand_mask is not None and self.pending_cand_mask.shape == cand_mask.shape:
                dk = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (max(3, int(round(1.5 * self.px_per_mm)) | 1),) * 2)
                a_d = cv2.dilate(cand_mask, dk)
                b_d = cv2.dilate(self.pending_cand_mask, dk)
                inter = cv2.countNonZero(cv2.bitwise_and(a_d, b_d))
                union = max(1, cv2.countNonZero(cv2.bitwise_or(a_d, b_d)))
                if (float(inter) / float(union)) >= 0.65:
                    self.pending_count += 1
                else:
                    self.pending_count = 1
            else:
                self.pending_count = 1
            self.pending_cand_mask = cand_mask

            if self.pending_count < self.confirm_frames:
                self.last_status = "ONAY_BEKLENIYOR"
                self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                    gray,
                    clean_mask,
                    obj_mask,
                    [],
                    pending_mask=cand_mask,
                    banner=f"ONAY BEKLENIYOR ({self.pending_count}/{self.confirm_frames}) - {len(glyphs)} harf",
                )
                return {
                    "status": self.last_status,
                    "glyphs": len(glyphs),
                    "pending": self.pending_count,
                    "required": self.confirm_frames,
                    "queue_len": len(self.queue),
                }

        # 4. Harf harf merkez cizgi vektorlestirme ve G-code uretimi
        glyph_strokes = vectorize_ordered_glyphs(
            glyphs=glyphs,
            px_per_mm=self.px_per_mm,
            text_dir=self.text_dir,
            stitch_mm=self.stitch_mm,
            simplify_mm=self.simplify_mm,
            min_stroke_mm=self.min_stroke_mm,
            start_pen_px=self.last_pen_px,
        )
        stroke_count = sum(len(st) for _g, st in glyph_strokes)
        if not glyph_strokes or stroke_count == 0:
            self.pending_cand_mask = None
            self.pending_count = 0
            self.last_preview_glyphs = 0
            self.last_preview_strokes = 0
            self.last_preview_lines = 0
            self.last_status = "CIZGI_CIKMIYOR"
            self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                gray, clean_mask, obj_mask, [], banner="GECERLI CIZGI CIKMADI"
            )
            return {"status": self.last_status, "queue_len": len(self.queue)}

        gcode_lines = self.build_gcode(glyph_strokes)
        if stroke_count > MAX_STROKES_GUARD or len(gcode_lines) > MAX_LINES_GUARD:
            self.pending_cand_mask = None
            self.pending_count = 0
            self.last_status = "ATLANDI_ANORMAL"
            self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                gray, clean_mask, obj_mask, [], banner=f"LIMIT ASILDI ({stroke_count} cizgi / {len(gcode_lines)} satir)"
            )
            return {"status": self.last_status, "strokes": stroke_count, "lines": len(gcode_lines)}

        self.last_preview_glyphs = len(glyph_strokes)
        self.last_preview_strokes = stroke_count
        self.last_preview_lines = len(gcode_lines)
        self.last_gcode_preview = "\n".join(gcode_lines[:35]) + (
            f"\n... (+{len(gcode_lines) - 35} satir)" if len(gcode_lines) > 35 else ""
        )

        added = 0
        if enqueue and gcode_lines:
            added = self._enqueue_lines_unlocked(gcode_lines)
            last_st = glyph_strokes[-1][1][-1]
            self.last_pen_px = (float(last_st[-1, 0]), float(last_st[-1, 1]))
            self.total_glyphs += len(glyph_strokes)
            self.total_strokes += stroke_count
            self.pending_cand_mask = None
            self.pending_count = 0
            self.drawn_ink_mask = cv2.bitwise_or(self.drawn_ink_mask, clean_mask)
            self.has_baseline = True
            self.last_status = "KUYRUGA_EKLENDI"
        else:
            self.last_status = "ONIZLEME_HAZIR"

        banner = (
            f"OK: {len(glyph_strokes)} harf / {stroke_count} cizgi"
            if enqueue
            else f"ONIZLEME: {len(glyph_strokes)} harf / {stroke_count} cizgi (kuyruga atilmadi)"
        )
        self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
            gray, clean_mask, obj_mask, glyph_strokes, banner=banner
        )
        return {
            "status": self.last_status,
            "glyphs": len(glyph_strokes),
            "strokes": stroke_count,
            "preview_lines": len(gcode_lines),
            "queued_lines": added,
            "queue_len": len(self.queue),
            "paper_mode": self.paper_mode,
        }

    def process_frame(self, img: np.ndarray, force: bool = False) -> Dict[str, Any]:
        with self.lock:
            if force:
                # Test dosyasi yuklemesinde yaziciyi koru: sadece tam onizleme olustur
                return self._run_pipeline_unlocked(
                    img, enqueue=False, ignore_drawn=True, save_as_last=True, is_live_auto=False
                )
            is_auto = (self.run_mode == "auto_new")
            return self._run_pipeline_unlocked(
                img, enqueue=is_auto, ignore_drawn=(not is_auto), save_as_last=True, is_live_auto=is_auto
            )

    def reprocess_last(self, enqueue: bool, ignore_drawn: bool = True) -> Dict[str, Any]:
        with self.lock:
            if self.last_raw_img is None:
                return {"status": "SON_KARE_YOK"}
            return self._run_pipeline_unlocked(
                self.last_raw_img,
                enqueue=enqueue,
                ignore_drawn=ignore_drawn,
                save_as_last=False,
                is_live_auto=False,
            )

    def mark_current_drawn(self) -> Dict[str, Any]:
        with self.lock:
            if self.last_raw_img is None:
                return {"ok": False, "status": "SON_KARE_YOK"}
            corners = self._get_corners_unlocked(self.last_raw_img)
            warped = warp_paper(self.last_raw_img, corners, self.warp_w, self.warp_h)
            gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY)
            clean_mask, obj_mask, _comps, _has_obj = extract_ink_components(
                gray=gray,
                px_per_mm=self.px_per_mm,
                win_mm=self.sauvola_win_mm,
                sauvola_k=self.sauvola_k,
                min_contrast=self.min_contrast,
                border_margin_mm=self.border_margin_mm,
                min_dot_mm2=self.min_dot_mm2,
                max_stroke_r_mm=self.max_stroke_r_mm,
            )
            self.drawn_ink_mask = clean_mask.copy()
            self.has_baseline = True
            self.pending_cand_mask = None
            self.pending_count = 0
            self.last_status = "MEVCUT_YAZI_REFERANS_ALINDI"
            self.debug_ink_bin_jpg, self.debug_path_jpg, self.debug_clean_jpg = self._build_previews(
                gray, clean_mask, obj_mask, [], banner="MEVCUT YAZI ISLENDI SAYILDI"
            )
            return {"ok": True, "status": self.last_status}

    def emergency_stop(self) -> None:
        with self.lock:
            self.queue.clear()
            self.queue_epoch += 1
            self.run_mode = "manual"
            self.pending_cand_mask = None
            self.pending_count = 0
            self.last_status = "ACIL_DURDURULDU_MANUEL"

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
            re_render = False
            if p.px_per_mm is not None:
                new_ppm = round(clamp_f(p.px_per_mm, 4.0, 8.0), 1)
                if abs(new_ppm - self.px_per_mm) >= 0.1:
                    self.px_per_mm = new_ppm
                    self.warp_w = int(round(self.a5_w * self.px_per_mm))
                    self.warp_h = int(round(self.a5_h * self.px_per_mm))
                    self._clear_drawn_unlocked()
                    re_render = True
            orient_changed = False
            if p.orientation in ("portrait", "landscape") and p.orientation != self.orientation:
                self._apply_orientation_unlocked(p.orientation)
                orient_changed = True
                re_render = True
            if p.run_mode in ("manual", "auto_new") and p.run_mode != self.run_mode:
                self.run_mode = p.run_mode
                self.pending_cand_mask = None
                self.pending_count = 0
                if p.run_mode == "auto_new":
                    self.has_baseline = False
                    self.last_status = "OTOMATIK_REFERANS_BEKLENIYOR"
                else:
                    self.last_status = "HAZIR_MANUEL"
            if p.text_dir in ("lr", "tb_rl", "tb_lr", "rl"):
                self.text_dir = p.text_dir
                re_render = True
            if p.sauvola_win_mm is not None:
                self.sauvola_win_mm = round(clamp_f(p.sauvola_win_mm, 3.0, 18.0), 1)
                re_render = True
            if p.sauvola_k is not None:
                self.sauvola_k = round(clamp_f(p.sauvola_k, 0.04, 0.35), 2)
                re_render = True
            if p.min_contrast is not None:
                self.min_contrast = clamp_i(p.min_contrast, 6, 65)
                re_render = True
            if p.border_margin_mm is not None:
                self.border_margin_mm = round(clamp_f(p.border_margin_mm, 1.0, 15.0), 1)
                re_render = True
            if p.min_area_mm2 is not None:
                self.min_area_mm2 = round(clamp_f(p.min_area_mm2, 0.05, 5.0), 2)
                re_render = True
            if p.min_dot_mm2 is not None:
                self.min_dot_mm2 = round(clamp_f(p.min_dot_mm2, 0.04, 2.0), 2)
                re_render = True
            if p.max_stroke_r_mm is not None:
                self.max_stroke_r_mm = round(clamp_f(p.max_stroke_r_mm, 1.0, 10.0), 1)
                re_render = True
            if p.stitch_mm is not None:
                self.stitch_mm = round(clamp_f(p.stitch_mm, 0.0, 3.0), 2)
                re_render = True
            if p.simplify_mm is not None:
                self.simplify_mm = round(clamp_f(p.simplify_mm, 0.04, 0.8), 2)
                re_render = True
            if p.min_stroke_mm is not None:
                self.min_stroke_mm = round(clamp_f(p.min_stroke_mm, 0.2, 5.0), 2)
                re_render = True
            if p.match_tol_mm is not None:
                self.match_tol_mm = round(clamp_f(p.match_tol_mm, 0.5, 6.0), 1)
            if p.confirm_frames is not None:
                self.confirm_frames = clamp_i(p.confirm_frames, 1, 6)
            if p.skin_filter is not None:
                self.skin_filter = bool(p.skin_filter)
            if p.show_boxes is not None:
                self.show_boxes = bool(p.show_boxes)
                re_render = True
            if p.show_travel is not None:
                self.show_travel = bool(p.show_travel)
                re_render = True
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

            if re_render and self.last_raw_img is not None:
                self._run_pipeline_unlocked(
                    self.last_raw_img,
                    enqueue=False,
                    ignore_drawn=(self.run_mode == "manual"),
                    save_as_last=False,
                    is_live_auto=False,
                )

            return self._settings_dict_unlocked()

    def _settings_dict_unlocked(self) -> Dict[str, Any]:
        return {
            "px_per_mm": self.px_per_mm,
            "orientation": self.orientation,
            "run_mode": self.run_mode,
            "text_dir": self.text_dir,
            "sauvola_win_mm": self.sauvola_win_mm,
            "sauvola_k": self.sauvola_k,
            "min_contrast": self.min_contrast,
            "border_margin_mm": self.border_margin_mm,
            "min_area_mm2": self.min_area_mm2,
            "min_dot_mm2": self.min_dot_mm2,
            "max_stroke_r_mm": self.max_stroke_r_mm,
            "stitch_mm": self.stitch_mm,
            "simplify_mm": self.simplify_mm,
            "min_stroke_mm": self.min_stroke_mm,
            "match_tol_mm": self.match_tol_mm,
            "confirm_frames": self.confirm_frames,
            "skin_filter": self.skin_filter,
            "show_boxes": self.show_boxes,
            "show_travel": self.show_travel,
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
                self._clear_drawn_unlocked()
                self.last_status = "REFERANS_TEMIZLENDI"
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
            self._clear_drawn_unlocked()
            self.paper_mode = "MANUEL_KOSE"
            self.last_status = "MANUEL_KOSE_KAYDEDILDI"
            if self.last_raw_img is not None:
                self._run_pipeline_unlocked(
                    self.last_raw_img, enqueue=False, ignore_drawn=True, save_as_last=False, is_live_auto=False
                )

    def status(self) -> Dict[str, Any]:
        with self.lock:
            now = time.time()
            return {
                "status": self.last_status,
                "run_mode": self.run_mode,
                "paper_mode": self.paper_mode,
                "has_baseline": self.has_baseline,
                "queue_len": len(self.queue),
                "queue_epoch": self.queue_epoch,
                "pending_count": self.pending_count,
                "frames_received": self.frames_received,
                "frames_skipped": self.frames_skipped,
                "total_glyphs": self.total_glyphs,
                "total_strokes": self.total_strokes,
                "total_lines_queued": self.total_lines_queued,
                "total_lines_pulled": self.total_lines_pulled,
                "last_preview_glyphs": self.last_preview_glyphs,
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
def reprocess(
    enqueue: int = Query(default=0),
    ignore_drawn: int = Query(default=1),
    x_api_key: Optional[str] = Header(default=None),
) -> Dict[str, Any]:
    verify_key(x_api_key)
    return state.reprocess_last(enqueue=(enqueue == 1), ignore_drawn=(ignore_drawn == 1))


@app.post("/api/mark_drawn")
def mark_drawn(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    return state.mark_current_drawn()


@app.post("/api/stop")
def emergency_stop(x_api_key: Optional[str] = Header(default=None)) -> Dict[str, Any]:
    verify_key(x_api_key)
    state.emergency_stop()
    return {"ok": True, "status": "ACIL_DURDURULDU_MANUEL"}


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
            "ink_bin": state.debug_ink_bin_jpg,
            "path": state.debug_path_jpg,
            "clean": state.debug_clean_jpg,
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
<title>Plotter v4 - Harf Sirali Sauvola Paneli</title>
<style>
  body{font-family:system-ui,-apple-system,sans-serif;background:#101012;color:#ececec;margin:0;padding:14px;font-size:13px}
  .bar{display:flex;flex-wrap:wrap;gap:7px;align-items:center;margin-bottom:12px}
  input,select,button{background:#1f1f24;color:#eee;border:1px solid #3c3c46;border-radius:6px;padding:6px 10px;font-size:13px}
  input[type=number]{width:68px}
  input[type=range]{padding:0;accent-color:#26d07c;width:130px}
  button{cursor:pointer}button:hover{background:#2d2d35}button:disabled{opacity:.45;cursor:not-allowed}
  .primary{background:#1d5e41;border-color:#2c8a60}.primary:hover{background:#247551}
  .danger{background:#7d1f1f;border-color:#b53636;font-weight:700}.danger:hover{background:#962727}
  .grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(290px,1fr));gap:10px}
  .card{background:#18181c;border:1px solid #2e2e36;border-radius:8px;padding:10px}
  .card h3{margin:0 0 8px;font-size:13px;color:#b8b8c2;display:flex;justify-content:space-between;align-items:center;gap:6px}
  canvas,img{width:100%;height:auto;border-radius:4px;background:#000;display:block}
  .ctrl-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:10px;margin-top:10px}
  .row{display:flex;align-items:center;justify-content:space-between;gap:8px;margin:6px 0}
  .row label{color:#c9c9d4;white-space:nowrap}
  .val{min-width:42px;text-align:right;font-variant-numeric:tabular-nums;color:#26d07c}
  pre{background:#141418;border:1px solid #2e2e36;border-radius:6px;padding:9px;overflow:auto;font-size:12px;margin:8px 0 0;max-height:220px}
  .badge{color:#26d07c;font-weight:600}
</style>
</head>
<body>
<div class="bar">
  <input id="apiKey" type="password" placeholder="API_KEY girin" style="min-width:170px">
  <button onclick="saveKey()">Baglan</button>
  <button class="danger" onclick="post('/api/stop')">ACIL DURDUR &amp; KUYRUGU SIL</button>
  <button class="primary" onclick="sendPreviewToQueue()">Onizlenen Yaziyi Cizdir</button>
  <button onclick="post('/api/mark_drawn')">Mevcut Yaziyi Islendi Say</button>
  <button onclick="post('/api/reset?mode=baseline')">Referansi Sifirla</button>
  <button onclick="post('/api/test_square')">Test Karesi</button>
  <button id="btnHome" onclick="sendHome()">Home</button>
  <button onclick="post('/api/action/up')">Yukari</button>
  <button onclick="post('/api/action/down')">Asagi</button>
  <button onclick="post('/api/action/corners')">4 Kose</button>
  <input id="fileIn" type="file" accept="image/*" onchange="uploadTest(event)">
</div>

<div class="grid">
  <div class="card">
    <h3>1. Ham Kare (4 kose: Sol-Ust, Sag-Ust, Sag-Alt, Sol-Alt)</h3>
    <canvas id="rawCanvas" width="640" height="480"></canvas>
    <div style="margin-top:5px;color:#aaa" id="cornerInfo">Secili kose: 0/4</div>
  </div>
  <div class="card">
    <h3><span id="midTitle">2. Sauvola Murekkep</span>
      <select id="midView" onchange="refreshImgs()">
        <option value="ink_bin">Sauvola Ikili</option>
        <option value="warped">Duzeltilmis A5</option>
      </select>
    </h3>
    <img id="midImg" alt="">
  </div>
  <div class="card">
    <h3>3. Harf Sirasi &amp; G-code Yolu
      <span>
        <span class="badge" id="strokeBadge" style="margin-right:6px"></span>
        <select id="inkView" onchange="refreshImgs()">
          <option value="path">Detayli (Numarali)</option>
          <option value="clean">Sadece G-code</option>
        </select>
      </span>
    </h3>
    <img id="inkImg" alt="">
  </div>
</div>

<div class="ctrl-grid">
  <div class="card">
    <h3>Calisma Modu, Yazi Yonu &amp; Sauvola Ayarlari</h3>
    <div class="row"><label>Calisma Modu</label>
      <select id="runMode" onchange="pushSettings()">
        <option value="manual">Manuel Onay (Guvenli - Onerilen)</option>
        <option value="auto_new">Otomatik (Sadece Yeni Harfler)</option>
      </select>
    </div>
    <div class="row"><label>Yazi Yonu (Siralama)</label>
      <select id="textDir" onchange="pushSettings()">
        <option value="lr">Yatay (Soldan-Saga)</option>
        <option value="tb_rl">90° Sag (Ustten-Alta, ustler sagda)</option>
        <option value="tb_lr">90° Sol (Alttan-Uste, ustler solda)</option>
        <option value="rl">180° Ters</option>
      </select>
    </div>
    <div class="row"><label>Kagit Yonu</label>
      <select id="orientation" onchange="pushSettings()">
        <option value="portrait">Dikey A5 (148x210)</option>
        <option value="landscape">Yatay A5 (210x148)</option>
      </select>
    </div>
    <div class="row"><label>Cozunurluk (px/mm)</label>
      <select id="pxPerMm" onchange="pushSettings()">
        <option value="4">4.0 (592x840)</option>
        <option value="6">6.0 (888x1260 - Dengeli)</option>
        <option value="8">8.0 (1184x1680 - Yuksek)</option>
      </select>
    </div>
    <div class="row"><label>Sauvola k (hassasiyet)</label><input id="sauvolaK" type="range" min="0.04" max="0.35" step="0.01" oninput="updLbl('sauvolaK')"><span class="val" id="sauvolaKVal">0.14</span></div>
    <div class="row"><label>Min Kontrast (gurultu eng.)</label><input id="minContrast" type="range" min="6" max="65" oninput="updLbl('minContrast')"><span class="val" id="minContrastVal">18</span></div>
    <div class="row"><label>Pencere Boyutu (mm)</label><input id="sauvolaWinMm" type="range" min="3.0" max="18.0" step="0.5" oninput="updLbl('sauvolaWinMm')"><span class="val" id="sauvolaWinMmVal">8.0</span></div>
    <div class="row"><label>Kenar Boslugu (mm)</label><input id="borderMarginMm" type="range" min="1.0" max="15.0" step="0.5" oninput="updLbl('borderMarginMm')"><span class="val" id="borderMarginMmVal">4.0</span></div>
    <div class="row"><label>Min Harf Alani (mm2)</label><input id="minAreaMm2" type="range" min="0.05" max="4.0" step="0.05" oninput="updLbl('minAreaMm2')"><span class="val" id="minAreaMm2Val">0.35</span></div>
    <div class="row"><label>Min Nokta Alani (mm2)</label><input id="minDotMm2" type="range" min="0.04" max="1.5" step="0.02" oninput="updLbl('minDotMm2')"><span class="val" id="minDotMm2Val">0.15</span></div>
    <div class="row"><label>Max Cizgi Yaricap (mm)</label><input id="maxStrokeRMm" type="range" min="1.0" max="10.0" step="0.5" oninput="updLbl('maxStrokeRMm')"><span class="val" id="maxStrokeRMmVal">3.5</span></div>
    <div class="row"><label>Ayni Parca Birlestir (mm)</label><input id="stitchMm" type="range" min="0" max="3.0" step="0.1" oninput="updLbl('stitchMm')"><span class="val" id="stitchMmVal">0.6</span></div>
    <div class="row"><label>Sadelestirme (mm)</label><input id="simplifyMm" type="range" min="0.04" max="0.80" step="0.02" oninput="updLbl('simplifyMm')"><span class="val" id="simplifyMmVal">0.12</span></div>
    <div class="row"><label>Min Cizgi Uzunlugu (mm)</label><input id="minStrokeMm" type="range" min="0.2" max="5.0" step="0.1" oninput="updLbl('minStrokeMm')"><span class="val" id="minStrokeMmVal">0.8</span></div>
    <div class="row"><label>Eski Yazi Toleransi (mm)</label><input id="matchTolMm" type="range" min="0.5" max="6.0" step="0.5" oninput="updLbl('matchTolMm')"><span class="val" id="matchTolMmVal">2.5</span></div>
    <div class="row"><label>Oto Onay Karesi</label><input id="confirmFrames" type="range" min="1" max="6" step="1" oninput="updLbl('confirmFrames')"><span class="val" id="confirmFramesVal">3</span></div>
    <div class="row" style="flex-wrap:wrap">
      <label><input id="skinFilter" type="checkbox" onchange="pushSettings()"> El Filtresi</label>
      <label><input id="showBoxes" type="checkbox" onchange="pushSettings()"> Harf Kutulari</label>
      <label><input id="showTravel" type="checkbox" onchange="pushSettings()"> Gecis Cizgisi</label>
    </div>
    <div class="bar" style="margin:8px 0 0">
      <button onclick="previewLast()">Ayarlari Uygula &amp; Onizle</button>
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
      <button onclick="probeAction('read')">Oku (M851)</button>
      <button onclick="probeAction('set')">Uygula (M851)</button>
      <button class="primary" onclick="probeAction('save')">Kaydet (M500)</button>
    </div>
    <div style="color:#aaa;font-size:12px">Son Marlin: <span id="marlinMsg">-</span></div>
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
    run_mode: document.getElementById('runMode').value,
    text_dir: document.getElementById('textDir').value,
    sauvola_win_mm: parseFloat(document.getElementById('sauvolaWinMm').value),
    sauvola_k: parseFloat(document.getElementById('sauvolaK').value),
    min_contrast: parseInt(document.getElementById('minContrast').value, 10),
    border_margin_mm: parseFloat(document.getElementById('borderMarginMm').value),
    min_area_mm2: parseFloat(document.getElementById('minAreaMm2').value),
    min_dot_mm2: parseFloat(document.getElementById('minDotMm2').value),
    max_stroke_r_mm: parseFloat(document.getElementById('maxStrokeRMm').value),
    stitch_mm: parseFloat(document.getElementById('stitchMm').value),
    simplify_mm: parseFloat(document.getElementById('simplifyMm').value),
    min_stroke_mm: parseFloat(document.getElementById('minStrokeMm').value),
    match_tol_mm: parseFloat(document.getElementById('matchTolMm').value),
    confirm_frames: parseInt(document.getElementById('confirmFrames').value, 10),
    skin_filter: document.getElementById('skinFilter').checked,
    show_boxes: document.getElementById('showBoxes').checked,
    show_travel: document.getElementById('showTravel').checked,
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
  document.getElementById('runMode').value = s.run_mode;
  document.getElementById('textDir').value = s.text_dir;
  const map = {
    sauvolaK:'sauvola_k', minContrast:'min_contrast', sauvolaWinMm:'sauvola_win_mm',
    borderMarginMm:'border_margin_mm', minAreaMm2:'min_area_mm2', minDotMm2:'min_dot_mm2',
    maxStrokeRMm:'max_stroke_r_mm', stitchMm:'stitch_mm', simplifyMm:'simplify_mm',
    minStrokeMm:'min_stroke_mm', matchTolMm:'match_tol_mm', confirmFrames:'confirm_frames'
  };
  Object.keys(map).forEach(k=>{
    document.getElementById(k).value = s[map[k]];
    updLbl(k);
  });
  document.getElementById('skinFilter').checked = !!s.skin_filter;
  document.getElementById('showBoxes').checked = !!s.show_boxes;
  document.getElementById('showTravel').checked = !!s.show_travel;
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
    applySettingsToUi(await r.json());
  }
  await refreshAll();
}

async function previewLast(){
  await pushSettings();
  await post('/api/reprocess?enqueue=0&ignore_drawn=1');
}

async function sendPreviewToQueue(){
  await pushSettings();
  await post('/api/reprocess?enqueue=1&ignore_drawn=' + (document.getElementById('runMode').value === 'manual' ? '1' : '0'));
}

async function stepZ(id, delta){
  const el = document.getElementById(id);
  el.value = Math.max(0, Math.min(40, (parseFloat(el.value) || 0) + delta)).toFixed(2);
  await pushSettings(id === 'zDown' ? 'down' : 'up');
}

async function stepProbe(delta){
  const el = document.getElementById('probeVal');
  if(!el.value && document.getElementById('probeReadout').textContent !== 'bilinmiyor'){
    el.value = document.getElementById('probeReadout').textContent.replace(' mm','');
  }
  const cur = parseFloat(el.value);
  if(isNaN(cur)){ alert('Once Oku (M851) yapin.'); return; }
  el.value = Math.max(-6, Math.min(0.5, cur + delta)).toFixed(2);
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
  const mv = document.getElementById('midView').value;
  document.getElementById('midTitle').textContent = mv === 'ink_bin' ? '2. Sauvola Murekkep' : '2. Duzeltilmis A5';
  const uRaw = await loadImg('raw');
  if(uRaw){ const im = new Image(); im.onload=()=>{ rawImgObj=im; drawRaw(); URL.revokeObjectURL(uRaw); }; im.src=uRaw; }
  const uMid = await loadImg(mv);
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
  document.getElementById('strokeBadge').textContent = data.last_preview_glyphs + ' harf / ' + data.last_preview_strokes + ' cizgi / ' + data.last_preview_lines + ' satir';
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