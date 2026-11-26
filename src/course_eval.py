"""Ders notlarıyla ilişkilendirilmiş ek deneyler (Lect02, Lect03, Lect04).

Kilitli nihai pipeline DEĞİŞTİRİLMEZ. Burada iki şey yapılır:

  K1. Ders konusu bazında kontrollü karşılaştırma (ablasyon), ÇOK görüntüde:
      kilitli pipeline'da yalnızca BİR aşama değiştirilir ve 169 görülmemiş
      karenin tamamında MAE (blok bootstrap %95 GA), F1 ve kilitli pipeline'a
      göre eşleştirilmiş Wilcoxon testi (10'luk blok ortalamaları) raporlanır.
        - Lect02: yoğunluk dönüşüm fonksiyonları s = T(r): yok, kontrast germe,
          sigmoid kontrast germe, log, gamma (0.5 / 2), histogram eşitleme,
          histogram eşleme, yerel histogram işleme (CLAHE); eşikleme fonksiyonu
          (sabit T) ve Otsu.
        - Lect04: yumuşatma (kutu/ortalama, Gaussian farklı boyutlar), sıra
          istatistiği (median) ve keskinleştirme (Laplace 4/8-komşu, unsharp
          masking, highboost k=3, Sobel gradyanı).
        - Lect03: bağlı bileşen etiketlemede 4- ve 8-komşuluk; distance
          transform'da Öklid, şehir-blok (D4) ve satranç tahtası (D8) uzaklığı.
  K2. Lect03 geometrik dönüşümleriyle sağlamlık: döndürme, ölçekleme
      (en yakın komşu / çift doğrusal / çift kübik ara değerleme), öteleme ve
      yatay kayma (shear). Referans: TRA etiket görüntüsü aynı dönüşümle
      (en yakın komşu ara değerleme ile) dönüştürülüp yeniden sayılır.

Çalıştırma: python run_all.py course       Çıktılar: results/course/*.csv
"""
import copy
import json
import os
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from skimage import measure, segmentation
from skimage.feature import peak_local_max

from .config import PROJECT_ROOT, RESULTS_DIR, SEED, data_root
from .pipeline import read_image, to_uint8, intensity_transform, spatial_filter, segment, morph
from .robust_eval import (all_frames, detection_tp, n_cells, block_bootstrap, _blocks,
                          N_WORKERS)

OUT = RESULTS_DIR / "course"
OUT.mkdir(parents=True, exist_ok=True)


def _locked():
    cfg = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())
    return cfg["pipeline"], cfg["baseline"]


# --------------------------------------------------------------------------- #
# Derste olup pipeline.py'de olmayan birkaç işlem (kilitli kod değişmesin diye burada)
# --------------------------------------------------------------------------- #

def intensity_ext(im, cfg):
    m = cfg.get("method")
    f = im.astype(np.float64)
    if m == "sigmoid":            # Lect02 s.6: s = 255 / (1 + exp(-a (r/255 - 0.5)))
        return np.round(255 / (1 + np.exp(-cfg["a"] * (f / 255 - cfg.get("c", 0.5))))).astype(np.uint8)
    if m == "stretch_minmax":     # Lect02 s.16: (r - min) / (max - min) * 255
        return np.round(255 * (f - f.min()) / max(f.max() - f.min(), 1)).astype(np.uint8)
    return intensity_transform(im, cfg)


def filter_ext(im, cfg):
    m = cfg.get("method")
    f = im.astype(np.float64)
    if m == "laplacian8":         # Lect04 s.21-22: [1 1 1; 1 -8 1; 1 1 1], g = f - c*lap
        k = np.array([[1, 1, 1], [1, -8, 1], [1, 1, 1]], np.float64)
        base = cv2.GaussianBlur(f, (cfg["pre_gauss"],) * 2, 0) if cfg.get("pre_gauss") else f
        return np.clip(f - cfg.get("c", 1.0) * cv2.filter2D(base, -1, k), 0, 255).astype(np.uint8)
    if m == "sobel_sharpen":      # Lect04 s.32-35: g = f + c * |grad f| (Sobel)
        base = cv2.GaussianBlur(f, (cfg["pre_gauss"],) * 2, 0) if cfg.get("pre_gauss") else f
        gx = cv2.Sobel(base, cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel(base, cv2.CV_64F, 0, 1, ksize=3)
        return np.clip(f + cfg.get("c", 0.5) * np.sqrt(gx ** 2 + gy ** 2), 0, 255).astype(np.uint8)
    if m == "then":               # iki filtreyi sırayla uygula (ör. keskinleştir -> Gaussian)
        x = im
        for c in cfg["steps"]:
            x = filter_ext(x, c)
        return x
    return spatial_filter(im, cfg)


DIST = {"euclid": cv2.DIST_L2, "cityblock": cv2.DIST_L1, "chessboard": cv2.DIST_C}


def split_ext(bw, cfg, conn):
    m = cfg.get("method", "none")
    if m == "none":
        return measure.label(bw, connectivity=conn)
    dist = cv2.distanceTransform(bw.astype(np.uint8), DIST[cfg.get("dist", "euclid")],
                                 5 if cfg.get("dist", "euclid") == "euclid" else 3).astype(np.float32)
    coords = peak_local_max(dist, min_distance=int(cfg.get("min_distance", 15)),
                            labels=measure.label(bw, connectivity=conn), exclude_border=False)
    markers = np.zeros(bw.shape, np.int32)
    markers[tuple(coords.T)] = np.arange(1, len(coords) + 1)
    # kilitli kodla aynı: watershed taşması 4-komşuluk (connectivity=1); ws_conn=2 -> 8-komşuluk
    return segmentation.watershed(-dist, markers, mask=bw, connectivity=int(cfg.get("ws_conn", 1)))


def run_ext(im, cfg):
    """pipeline.run_pipeline ile aynı sıra; yalnızca yukarıdaki ek seçenekleri tanır."""
    x = to_uint8(im)
    x = intensity_ext(x, cfg.get("intensity", {}))
    x = filter_ext(x, cfg.get("filter", {}))
    bw = segment(x, cfg.get("segment", {"method": "otsu"}))
    bw = morph(bw, cfg.get("morph", {}))
    conn = int(cfg.get("connectivity", 2))     # 1 = 4-komşuluk, 2 = 8-komşuluk
    lab = split_ext(bw, cfg.get("split", {}), conn)
    a = int(cfg.get("min_area", 0))
    if a > 0:
        areas = np.bincount(lab.ravel())
        small = np.where(areas < a)[0]
        lab[np.isin(lab, small[small > 0])] = 0
    lab, _, _ = segmentation.relabel_sequential(lab)
    return int(lab.max()), lab


# --------------------------------------------------------------------------- #
# K1: ders konusu bazında ablasyon
# --------------------------------------------------------------------------- #

def variants(final):
    def ch(**kw):
        c = copy.deepcopy(final)
        for k, v in kw.items():
            c[k] = v
        return c
    V = [("Kilitli", "Kilitli nihai pipeline (HE → Gaussian 15 → Otsu → kapama 9 → watershed → alan ≥ 300)",
          "—", final)]
    lect02 = [
        ("Yoğunluk dönüşümü yok (s = r)", {"method": "none"}),
        ("Kontrast germe, min–maks (s.16)", {"method": "stretch_minmax"}),
        ("Kontrast germe, %1–%99,8 yüzdelik", {"method": "stretch", "p_low": 1, "p_high": 99.8}),
        ("Sigmoid kontrast germe (s.6)", {"method": "sigmoid", "a": 12}),
        ("Log dönüşümü s = c·log(1+r) (s.11)", {"method": "log"}),
        ("Gamma γ = 0,5 (s.13)", {"method": "gamma", "gamma": 0.5}),
        ("Gamma γ = 2", {"method": "gamma", "gamma": 2.0}),
        ("Histogram eşleme (s.40, ref. geliştirme karesi)", {"method": "match", "ref": "01/t008.tif"}),
        ("Yerel histogram işleme / CLAHE (s.49)", {"method": "clahe", "clip": 2.0, "tile": 8}),
    ]
    for name, c in lect02:
        V.append(("Lect02", name, "yoğunluk", ch(intensity=c)))
    for name, c in [("Sabit eşik T = 100 (eşikleme fonksiyonu, s.7)", {"method": "fixed", "T": 100}),
                    ("Sabit eşik T = 150", {"method": "fixed", "T": 150}),
                    ("Sabit eşik T = 200", {"method": "fixed", "T": 200})]:
        V.append(("Lect02", name, "eşikleme", ch(segment=c)))
    lect04 = [
        ("Filtre yok", {"method": "none"}),
        ("Ortalama (kutu) filtresi 15×15 (s.10)", {"method": "box", "ksize": 15}),
        ("Gaussian 5×5", {"method": "gaussian", "ksize": 5}),
        ("Gaussian 9×9", {"method": "gaussian", "ksize": 9}),
        ("Gaussian 25×25", {"method": "gaussian", "ksize": 25}),
        ("Median 9×9 (sıra istatistiği, s.14)", {"method": "median", "ksize": 9}),
        ("Median 15×15", {"method": "median", "ksize": 15}),
        ("Laplace 4-komşu, c = 0,5 (s.18-20) → Gaussian 15",
         {"method": "then", "steps": [{"method": "laplacian", "c": 0.5, "pre_gauss": 5},
                                      {"method": "gaussian", "ksize": 15}]}),
        ("Laplace 8-komşu, c = 0,5 (s.21-22) → Gaussian 15",
         {"method": "then", "steps": [{"method": "laplacian8", "c": 0.5, "pre_gauss": 5},
                                      {"method": "gaussian", "ksize": 15}]}),
        ("Unsharp masking k = 1 (s.24-25) → Gaussian 15",
         {"method": "then", "steps": [{"method": "unsharp", "ksize": 9, "amount": 1.0},
                                      {"method": "gaussian", "ksize": 15}]}),
        ("Highboost k = 3 (s.28) → Gaussian 15",
         {"method": "then", "steps": [{"method": "unsharp", "ksize": 9, "amount": 3.0},
                                      {"method": "gaussian", "ksize": 15}]}),
        ("Sobel gradyanıyla keskinleştirme (s.32-35) → Gaussian 15",
         {"method": "then", "steps": [{"method": "sobel_sharpen", "c": 0.5, "pre_gauss": 5},
                                      {"method": "gaussian", "ksize": 15}]}),
    ]
    for name, c in lect04:
        V.append(("Lect04", name, "filtre", ch(filter=c)))
    sp = final["split"]
    V += [
        ("Lect03", "Watershed yok, CCL 8-komşuluk (s.3-11)", "komşuluk", ch(split={"method": "none"}, connectivity=2)),
        ("Lect03", "Watershed yok, CCL 4-komşuluk", "komşuluk", ch(split={"method": "none"}, connectivity=1)),
        ("Lect03", "Watershed taşması 8-komşuluk (kilitli: 4-komşuluk)", "komşuluk", ch(split={**sp, "ws_conn": 2})),
        ("Lect03", "Uzaklık: şehir-blok D4 (s.17)", "uzaklık", ch(split={**sp, "dist": "cityblock"})),
        ("Lect03", "Uzaklık: satranç tahtası D8 (s.17)", "uzaklık", ch(split={**sp, "dist": "chessboard"})),
    ]
    return V


def _ablate_frame(args):
    seq, frame, cfgs = args
    im = read_image(f"{seq}/t{frame:03d}.tif")
    from .robust_eval import tra_markers
    mk = tra_markers(seq, frame)
    out = []
    for i, cfg in enumerate(cfgs):
        c, lab = run_ext(im, cfg)
        out.append((i, c, detection_tp(lab, mk)))
    return seq, frame, n_cells(mk), out


def run_ablation():
    final, base = _locked()
    V = variants(final)
    fr = all_frames()
    fr = fr[fr.group.isin(["unseen", "test"])]
    cfgs = [v[3] for v in V] + [dict(base, connectivity=1)]   # + baseline 4-komşuluk
    jobs = [(r.sequence, r.frame, cfgs) for r in fr.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = list(ex.map(_ablate_frame, jobs, chunksize=2))
    rows = []
    for seq, frame, ref, out in res:
        for i, c, tp in out:
            rows.append(dict(sequence=seq, frame=frame, ref_count=ref, v=i, pred=c, tp=tp))
    pf = pd.DataFrame(rows)
    pf.to_csv(OUT / "ablation_per_frame.csv", index=False)
    # baseline 8-komşuluk (kilitli baseline) karşılaştırması için robust sonuçlarından
    names = V + [("Lect03", "Baseline, CCL 4-komşuluk (kilitli baseline 8-komşuluk)", "komşuluk", None)]
    locked = pf[pf.v == 0].set_index(["sequence", "frame"])
    rows = []
    for i, (lect, name, stage, _) in enumerate(names):
        d = pf[pf.v == i].copy()
        d["abs_err"] = (d.pred - d.ref_count).abs()
        d["ref_abs"] = locked.loc[list(zip(d.sequence, d.frame)), "pred"].values
        d["ref_abs"] = (d.ref_abs - d.ref_count).abs()
        lo, hi = block_bootstrap(d, lambda x: x.abs_err.mean(), n_boot=2000)
        r = dict(Ders=lect, Asama=stage, Degisiklik=name, N=len(d), MAE=d.abs_err.mean(),
                 MAE_GA_alt=lo, MAE_GA_ust=hi, Bias=(d.pred - d.ref_count).mean(),
                 F1=2 * d.tp.sum() / (d.pred.sum() + d.ref_count.sum()))
        if i > 0:
            g = d.assign(_b=_blocks(d)).groupby("_b")[["abs_err", "ref_abs"]].mean()
            diff = g.abs_err - g.ref_abs
            r["Fark_kilitliye_gore"] = d.abs_err.mean() - d.ref_abs.mean()
            r["Wilcoxon_blok_p"] = (stats.wilcoxon(g.abs_err, g.ref_abs).pvalue
                                    if np.any(diff != 0) else 1.0)
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "ablation_summary.csv", index=False)
    return s


# --------------------------------------------------------------------------- #
# K2: Lect03 geometrik dönüşümleriyle sağlamlık
# --------------------------------------------------------------------------- #
INTERP = {"en yakın komşu": cv2.INTER_NEAREST, "çift doğrusal": cv2.INTER_LINEAR,
          "çift kübik": cv2.INTER_CUBIC}

GEOM = ([("Orijinal", "none", 0, "çift doğrusal")]
        + [("Döndürme", "rotate", a, "çift doğrusal") for a in (10, 30, 45, 90)]
        + [("Döndürme", "rotate", 30, it) for it in ("en yakın komşu", "çift kübik")]
        + [("Ölçekleme", "scale", s, it) for s in (0.5, 0.75, 1.25, 1.5)
           for it in ("en yakın komşu", "çift doğrusal", "çift kübik")]
        + [("Öteleme (5,3; −10,1 px; s.47)", "translate", 1, "çift doğrusal"),
           ("Yatay kayma (shear 0,2; s.44)", "shear", 0.2, "çift doğrusal")])


def _matrix(kind, v, shape):
    h, w = shape
    if kind == "rotate":
        return cv2.getRotationMatrix2D((w / 2, h / 2), v, 1.0), (w, h)
    if kind == "scale":
        return np.array([[v, 0, 0], [0, v, 0]], np.float64), (int(round(w * v)), int(round(h * v)))
    if kind == "translate":
        return np.array([[1, 0, 5.3], [0, 1, -10.1]], np.float64), (w, h)
    if kind == "shear":
        return np.array([[1, v, -v * h / 2], [0, 1, 0]], np.float64), (w, h)
    return np.array([[1, 0, 0], [0, 1, 0]], np.float64), (w, h)


def _geom_frame(args):
    seq, frame, final, base = args
    im = to_uint8(read_image(f"{seq}/t{frame:03d}.tif"))
    tra = cv2.imread(str(data_root() / f"{seq}_GT" / "TRA" / f"man_track{frame:03d}.tif"),
                     cv2.IMREAD_UNCHANGED)
    out = []
    for grp, kind, v, it in GEOM:
        M, size = _matrix(kind, v, im.shape)
        x = cv2.warpAffine(im, M, size, flags=INTERP[it], borderValue=0)
        t = cv2.warpAffine(tra.astype(np.float32), M, size, flags=cv2.INTER_NEAREST,
                           borderValue=0).astype(np.int64)      # referans: en yakın komşu
        pix = np.nonzero(t)
        mk = (pix, t[pix])
        r = dict(sequence=seq, frame=frame, Donusum=grp, tur=kind, seviye=v, aradeger=it,
                 ref_count=n_cells(mk))
        for name, cfg in (("baseline", base), ("final", final)):
            c, lab = run_ext(x, cfg)
            r[f"{name}_pred"], r[f"{name}_tp"] = c, detection_tp(lab, mk)
        out.append(r)
    return out


def run_geometric():
    final, base = _locked()
    fr = all_frames()
    fr = fr[fr.group.isin(["unseen", "test"]) & (fr.frame % 2 == 0)]
    jobs = [(r.sequence, r.frame, final, base) for r in fr.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = [x for c in ex.map(_geom_frame, jobs, chunksize=2) for x in c]
    df = pd.DataFrame(res)
    df.to_csv(OUT / "geometric_per_frame.csv", index=False)
    rows = []
    for (g, k, v, it), d in df.groupby(["Donusum", "tur", "seviye", "aradeger"], sort=False):
        r = dict(Donusum=g, tur=k, seviye=v, Aradeger=it, N=len(d), Ref_ort=d.ref_count.mean())
        for m, nm in (("baseline", "Baseline"), ("final", "Nihai")):
            e = d[f"{m}_pred"] - d.ref_count
            r[f"MAE_{nm}"], r[f"Bias_{nm}"] = e.abs().mean(), e.mean()
            r[f"F1_{nm}"] = 2 * d[f"{m}_tp"].sum() / (d[f"{m}_pred"].sum() + d.ref_count.sum())
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "geometric_summary.csv", index=False)
    return s


def main():
    pd.set_option("display.width", 250)
    print("[K1] Ders konusu bazında ablasyon (169 kare)...")
    print(run_ablation().round(3).to_string())
    print("[K2] Geometrik dönüşümler (Lect03)...")
    print(run_geometric().round(3).to_string())


if __name__ == "__main__":
    main()
