"""Modüler klasik görüntü işleme pipeline'ı.

Bir pipeline bir sözlük (dict) ile tanımlanır:
{
  "intensity": {"method": "none" | "stretch" | "gamma" | "log" | "he" | "clahe" | "match", ...},
  "filter":    {"method": "none" | "gaussian" | "median" | "box" | "unsharp" | "laplacian", ...},
  "segment":   {"method": "fixed" | "otsu" | "adaptive" | "kmeans", ...},
  "morph":     {"ops": [["open", 5], ["close", 5], ...], "fill_holes": bool},
  "split":     {"method": "none" | "watershed", ...},
  "min_area":  int
}
Aşamalar her zaman bu sırayla uygulanır:
yoğunluk dönüşümü -> uzamsal filtre -> segmentasyon -> morfoloji -> nesne ayırma -> alan filtresi -> CCL sayımı
"""
import os
import copy
import time
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

import cv2
import numpy as np
from scipy import ndimage as ndi
from skimage import exposure, measure, morphology, segmentation
from skimage.feature import peak_local_max

from .config import data_root

cv2.setNumThreads(1)  # süre ölçümlerinin karşılaştırılabilir olması için

# --------------------------------------------------------------------------- #
# Okuma
# --------------------------------------------------------------------------- #

def read_image(rel_path: str) -> np.ndarray:
    """Gri seviyeli görüntüyü değiştirmeden (uint8/uint16) okur."""
    im = cv2.imread(str(data_root() / rel_path), cv2.IMREAD_UNCHANGED)
    if im is None:
        raise FileNotFoundError(rel_path)
    if im.ndim == 3:
        im = cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)
    return im


def to_uint8(im: np.ndarray) -> np.ndarray:
    if im.dtype == np.uint8:
        return im
    im = im.astype(np.float64)
    return np.clip(255 * (im - im.min()) / max(im.max() - im.min(), 1e-9), 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- #
# 1) Yoğunluk dönüşümleri (Lect02)
# --------------------------------------------------------------------------- #
_MATCH_REF_CACHE = {}


def intensity_transform(im: np.ndarray, cfg: dict) -> np.ndarray:
    m = cfg.get("method", "none")
    f = im.astype(np.float64)
    if m == "none":
        return im
    if m == "stretch":            # doğrusal kontrast germe (yüzdelik tabanlı)
        lo, hi = np.percentile(f, [cfg.get("p_low", 1), cfg.get("p_high", 99.8)])
        out = (f - lo) / max(hi - lo, 1e-9)
        return (255 * np.clip(out, 0, 1)).astype(np.uint8)
    if m == "gamma":              # s = c * r^gamma
        g = cfg.get("gamma", 0.5)
        return (255 * (f / 255.0) ** g).astype(np.uint8)
    if m == "log":                # s = c * log(1 + r)
        c = 255 / np.log1p(255)
        return np.clip(c * np.log1p(f), 0, 255).astype(np.uint8)
    if m == "he":                 # global histogram eşitleme
        return cv2.equalizeHist(im)
    if m == "clahe":              # yerel (kontrast sınırlı) histogram eşitleme
        cl = cv2.createCLAHE(clipLimit=cfg.get("clip", 2.0),
                             tileGridSize=(cfg.get("tile", 8),) * 2)
        return cl.apply(im)
    if m == "match":              # histogram eşleme, referans geliştirme kümesinden
        ref_path = cfg["ref"]
        if ref_path not in _MATCH_REF_CACHE:
            _MATCH_REF_CACHE[ref_path] = to_uint8(read_image(ref_path))
        out = exposure.match_histograms(im, _MATCH_REF_CACHE[ref_path])
        return np.clip(out, 0, 255).astype(np.uint8)
    raise ValueError(m)


# --------------------------------------------------------------------------- #
# 2) Uzamsal filtreler (Lect04)
# --------------------------------------------------------------------------- #

def spatial_filter(im: np.ndarray, cfg: dict) -> np.ndarray:
    m = cfg.get("method", "none")
    k = int(cfg.get("ksize", 3))
    if m == "none":
        return im
    if m == "gaussian":
        return cv2.GaussianBlur(im, (k, k), cfg.get("sigma", 0))
    if m == "median":             # sıra istatistiği (doğrusal olmayan) filtre
        return cv2.medianBlur(im, k)
    if m == "box":                # ortalama filtresi
        return cv2.blur(im, (k, k))
    if m == "unsharp":            # g = f + k*(f - f_blur); k>1 => highboost
        blur = cv2.GaussianBlur(im, (k, k), 0).astype(np.float64)
        f = im.astype(np.float64)
        out = f + cfg.get("amount", 1.0) * (f - blur)
        return np.clip(out, 0, 255).astype(np.uint8)
    if m == "laplacian":          # g = f - c * lap(f)   (merkez katsayısı negatif çekirdek)
        kernel = np.array([[0, 1, 0], [1, -4, 1], [0, 1, 0]], np.float64)
        f = im.astype(np.float64)
        if cfg.get("pre_gauss", 0):
            f = cv2.GaussianBlur(f, (cfg["pre_gauss"],) * 2, 0)
        lap = cv2.filter2D(f, -1, kernel)
        out = im.astype(np.float64) - cfg.get("c", 1.0) * lap
        return np.clip(out, 0, 255).astype(np.uint8)
    raise ValueError(m)


# --------------------------------------------------------------------------- #
# 3) Segmentasyon
# --------------------------------------------------------------------------- #

def segment(im: np.ndarray, cfg: dict) -> np.ndarray:
    m = cfg.get("method", "otsu")
    if m == "fixed":
        return im > cfg.get("T", 30)
    if m == "otsu":
        t, _ = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return im > t
    if m == "triangle":
        t, _ = cv2.threshold(im, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_TRIANGLE)
        return im > t
    if m == "adaptive":
        method = cv2.ADAPTIVE_THRESH_GAUSSIAN_C if cfg.get("kind", "gaussian") == "gaussian" \
            else cv2.ADAPTIVE_THRESH_MEAN_C
        b = cv2.adaptiveThreshold(im, 255, method, cv2.THRESH_BINARY,
                                  int(cfg.get("block", 101)), -float(cfg.get("C", 5)))
        return b > 0
    if m == "kmeans":             # yoğunluk uzayında K-means, en parlak küme(ler) = hücre
        k = int(cfg.get("k", 3))
        data = im.reshape(-1, 1).astype(np.float32)
        crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 50, 0.5)
        # deterministik başlangıç: yüzdelik değerlerden merkezler
        centers0 = np.percentile(data, np.linspace(5, 99.5, k)).astype(np.float32).reshape(-1, 1)
        labels = np.argmin(np.abs(data - centers0.T), axis=1).astype(np.int32).reshape(-1, 1)
        _, labels, centers = cv2.kmeans(data, k, labels, crit, 1, cv2.KMEANS_USE_INITIAL_LABELS)
        order = np.argsort(centers.ravel())
        fg = np.isin(labels.ravel(), order[cfg.get("bg_clusters", 1):])
        return fg.reshape(im.shape)
    raise ValueError(m)


# --------------------------------------------------------------------------- #
# 4) Morfoloji
# --------------------------------------------------------------------------- #

def _se(size):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (int(size), int(size)))


def morph(bw: np.ndarray, cfg: dict) -> np.ndarray:
    out = bw.astype(np.uint8)
    for op, size in cfg.get("ops", []):
        se = _se(size)
        if op == "erode":
            out = cv2.erode(out, se)
        elif op == "dilate":
            out = cv2.dilate(out, se)
        elif op == "open":
            out = cv2.morphologyEx(out, cv2.MORPH_OPEN, se)
        elif op == "close":
            out = cv2.morphologyEx(out, cv2.MORPH_CLOSE, se)
        else:
            raise ValueError(op)
    out = out.astype(bool)
    if cfg.get("fill_holes", False):
        out = ndi.binary_fill_holes(out)
    return out


# --------------------------------------------------------------------------- #
# 5) Temas eden hücrelerin ayrılması: distance transform + watershed
# --------------------------------------------------------------------------- #

def split_objects(bw: np.ndarray, cfg: dict) -> np.ndarray:
    m = cfg.get("method", "none")
    if m == "none":
        return measure.label(bw, connectivity=2)
    if m == "watershed":
        dist = cv2.distanceTransform(bw.astype(np.uint8), cv2.DIST_L2, 5)
        if cfg.get("smooth", 0):
            dist = cv2.GaussianBlur(dist, (0, 0), cfg["smooth"])
        if cfg.get("marker", "hmax") == "hmax":
            peaks = morphology.h_maxima(dist, cfg.get("h", 2.0))
            markers = measure.label(peaks)
        else:
            coords = peak_local_max(dist, min_distance=int(cfg.get("min_distance", 15)),
                                    labels=measure.label(bw), exclude_border=False)
            markers = np.zeros(bw.shape, np.int32)
            markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
        return segmentation.watershed(-dist, markers, mask=bw)
    raise ValueError(m)


# --------------------------------------------------------------------------- #
# Tüm zincir
# --------------------------------------------------------------------------- #

def run_pipeline(im: np.ndarray, cfg: dict, return_stages=False):
    stages = {}
    x = to_uint8(im)
    stages["0_original"] = x
    x = intensity_transform(x, cfg.get("intensity", {}))
    stages["1_intensity"] = x
    x = spatial_filter(x, cfg.get("filter", {}))
    stages["2_filter"] = x
    bw = segment(x, cfg.get("segment", {"method": "otsu"}))
    stages["3_segment"] = bw
    bw = morph(bw, cfg.get("morph", {}))
    stages["4_morph"] = bw
    lab = split_objects(bw, cfg.get("split", {}))
    a = int(cfg.get("min_area", 0))
    if a > 0:                       # alanı a pikselden küçük nesneleri sil
        areas = np.bincount(lab.ravel())
        small = np.where(areas < a)[0]
        lab[np.isin(lab, small[small > 0])] = 0
    if cfg.get("clear_border", False):   # görüntü kenarına değen (kesik) nesneleri at
        lab = segmentation.clear_border(lab)
    lab, _, _ = segmentation.relabel_sequential(lab)
    stages["5_labels"] = lab
    count = int(lab.max())
    return (count, lab, stages) if return_stages else (count, lab)


def count_timed(im, cfg):
    t0 = time.perf_counter()
    c, _ = run_pipeline(im, cfg)
    return c, time.perf_counter() - t0


def merge(base: dict, **changes) -> dict:
    """base konfigürasyonunun kopyasında belirtilen aşamaları değiştirir."""
    out = copy.deepcopy(base)
    for k, v in changes.items():
        out[k] = copy.deepcopy(v)
    return out
