"""Ek değerlendirme: tek bir test kümesine güvenmeyen, kapsamlı ve sağlam deney.

Bu modül KİLİTLİ nihai pipeline'ı ve baseline'ı DEĞİŞTİRMEZ. Ödevin 15 karelik
kilitli testi olduğu gibi kalır; burada yalnızca aşağıdaki ek sorular sorulur:

  D1. Çok görüntüde test   : Veri setindeki 184 karenin hepsi (2 sekans x 92).
                             Özellikle geliştirme/doğrulamada HİÇ kullanılmamış
                             169 kare ("görülmemiş" küme) ayrıca raporlanır.
  D2. Hücre düzeyinde doğruluk: TRA işaretçileriyle bire bir eşleme ->
                             Precision / Recall / F1; SEG maskesi olan 50 karede
                             CTC SEG (Jaccard) ölçütü.
  D3. Güven aralıkları ve anlamlılık: blok bootstrap %95 GA, eşleştirilmiş
                             t-testi ve Wilcoxon (kare düzeyinde ve bağımsız
                             10'luk blok ortalamalarında).
  D4. Çapraz doğrulama     : Parametre seçimi her katmanda YALNIZCA eğitim
                             karelerinde yapılır, test katmanında ölçülür.
                             (a) Sekans-dışarıda-bırak (01->02, 02->01),
                             (b) Bloklu 5-katlı CV (5 karelik tampon bölgeli).
  D5. Sağlamlık            : Gürültü, parlaklık, kontrast ve bulanıklık
                             bozulmaları altında hata nasıl değişiyor?

Çalıştırma:  python run_all.py robust      (tüm adımlar, ~15-20 dk, 4 çekirdek)
Çıktılar  :  results/robust/*.csv, figures_public/robust_*.png
"""
import itertools
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
import pandas as pd
from scipy import stats
from skimage import measure

from .config import PROJECT_ROOT, RESULTS_DIR, FIG_PUBLIC_DIR, SEED, data_root
from .data_selection import load_selection
from .pipeline import (read_image, to_uint8, intensity_transform, spatial_filter,
                       segment, morph, split_objects, run_pipeline)

OUT = RESULTS_DIR / "robust"
OUT.mkdir(parents=True, exist_ok=True)
N_WORKERS = int(os.environ.get("N_WORKERS", os.cpu_count() or 2))
N_BOOT = 5000
BOOT_BLOCK = 10      # ardışık kareler bağımlı -> 10 karelik bloklarla yeniden örnekleme
BUFFER = 5           # CV'de test katmanı çevresinde eğitimden atılan kare sayısı


def _locked():
    cfg = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())
    return cfg["pipeline"], cfg["baseline"]


def all_frames() -> pd.DataFrame:
    """184 karenin listesi ve hangi grupta (dev/val/test/görülmemiş) olduğu."""
    sel = load_selection()
    used = {(r.sequence, int(r.frame)): r.group for r in sel.itertuples()}
    rows = []
    for seq in ("01", "02"):
        n = len(list((data_root() / seq).glob("t*.tif")))
        for f in range(n):
            g = used.get((seq, f), "unseen")
            rows.append(dict(sequence=seq, frame=f, filename=f"{seq}/t{f:03d}.tif", group=g))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Referanslar: TRA işaretçileri (sayım + konum) ve SEG maskeleri
# --------------------------------------------------------------------------- #

def tra_markers(seq, frame):
    """TRA işaretçileri: her hücre için bir etiketli bölge (hücre çekirdeğinin içinde).
    Dönüş: (işaretçi pikselleri koordinatları, bu piksellerdeki hücre kimlikleri)."""
    lab = cv2.imread(str(data_root() / f"{seq}_GT" / "TRA" / f"man_track{frame:03d}.tif"),
                     cv2.IMREAD_UNCHANGED)
    pix = np.nonzero(lab)
    return pix, lab[pix].astype(np.int64)


def n_cells(mk):
    return int(len(np.unique(mk[1])))


def seg_mask(seq, frame):
    p = data_root() / f"{seq}_GT" / "SEG" / f"man_seg{frame:03d}.tif"
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.exists() else None


def detection_tp_vals(lv, tv):
    """Hücre düzeyinde bire bir eşleme.
    lv: tahmin etiketleri, tv: GT hücre kimlikleri (aynı, işaretçi pikselleri üzerinde).
    Her GT hücresi, işaretçisiyle EN ÇOK örtüşen tahmin nesnesine atanır.
    TP = en az bir GT hücresine atanmış farklı tahmin nesnesi sayısı
         (iki hücre tek nesnede birleşmişse yalnız biri TP, diğeri FN olur).
    FP = tahmin sayısı - TP (hiçbir hücreye karşılık gelmeyen nesneler),
    FN = GT sayısı - TP (kaçırılan ya da birleşmiş hücreler)."""
    m = lv > 0
    if not m.any():
        return 0
    t, l = tv[m], lv[m].astype(np.int64)
    pair, cnt = np.unique(t * (int(l.max()) + 1) + l, return_counts=True)
    pt, pl = pair // (int(l.max()) + 1), pair % (int(l.max()) + 1)
    order = np.lexsort((-cnt, pt))          # her GT için en büyük örtüşme önce
    first = np.r_[True, pt[order][1:] != pt[order][:-1]]
    return int(len(np.unique(pl[order][first])))


def detection_tp(lab, mk):
    return detection_tp_vals(lab[mk[0]], mk[1])


def seg_measure(lab, gt):
    """Cell Tracking Challenge SEG ölçütü: her GT hücresi için, piksellerinin
    yarısından fazlasını kaplayan tahmin nesnesiyle Jaccard; yoksa 0. Ortalama."""
    ids = np.unique(gt)
    ids = ids[ids > 0]
    js = []
    for i in ids:
        g = gt == i
        cand, cnt = np.unique(lab[g], return_counts=True)
        best = 0.0
        for c, n in zip(cand, cnt):
            if c == 0 or n <= 0.5 * g.sum():
                continue
            p = lab == c
            best = n / np.logical_or(g, p).sum()
        js.append(best)
    return float(np.sum(js)), len(js)   # (Jaccard toplamı, GT hücre sayısı)


# --------------------------------------------------------------------------- #
# D1-D2: kilitli yöntemler 184 karede
# --------------------------------------------------------------------------- #

def _eval_frame(args):
    seq, frame, final_cfg, base_cfg = args
    im = read_image(f"{seq}/t{frame:03d}.tif")
    mk = tra_markers(seq, frame)
    gt = seg_mask(seq, frame)
    out = dict(sequence=seq, frame=frame, ref_count=n_cells(mk))
    for name, cfg in (("baseline", base_cfg), ("final", final_cfg)):
        t0 = time.perf_counter()
        c, lab = run_pipeline(im, cfg)
        out[f"{name}_time_s"] = time.perf_counter() - t0
        out[f"{name}_pred"] = c
        out[f"{name}_tp"] = detection_tp(lab, mk)
        js, nj = seg_measure(lab, gt) if gt is not None else (np.nan, 0)
        out[f"{name}_seg_sum"], out[f"{name}_seg_n"] = js, nj
    return out


def run_full_eval():
    final_cfg, base_cfg = _locked()
    fr = all_frames()
    jobs = [(r.sequence, r.frame, final_cfg, base_cfg) for r in fr.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = list(ex.map(_eval_frame, jobs, chunksize=4))
    df = fr.merge(pd.DataFrame(res), on=["sequence", "frame"])
    for m in ("baseline", "final"):
        df[f"{m}_err"] = df[f"{m}_pred"] - df.ref_count
        df[f"{m}_abs_err"] = df[f"{m}_err"].abs()
        df[f"{m}_pct_err"] = 100 * df[f"{m}_abs_err"] / df.ref_count
        df[f"{m}_fp"] = df[f"{m}_pred"] - df[f"{m}_tp"]
        df[f"{m}_fn"] = df.ref_count - df[f"{m}_tp"]
    df.to_csv(OUT / "full_eval_per_frame.csv", index=False)
    return df


# --------------------------------------------------------------------------- #
# İstatistik yardımcıları
# --------------------------------------------------------------------------- #

def _blocks(df):
    """Her sekansı 10 ardışık karelik bloklara ayırır (bootstrap ve bağımsız test için)."""
    return (df.sequence + "_" + (df.frame // BOOT_BLOCK).astype(str)).values


def block_bootstrap(df, stat_fn, n_boot=N_BOOT, seed=SEED):
    """Blok bootstrap: blokları yerine koyarak çekip istatistiği yeniden hesaplar."""
    rng = np.random.default_rng(seed)
    b = _blocks(df)
    ub = np.unique(b)
    idx_by_block = {k: np.where(b == k)[0] for k in ub}
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(ub, size=len(ub), replace=True)
        idx = np.concatenate([idx_by_block[k] for k in pick])
        vals.append(stat_fn(df.iloc[idx]))
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(lo), float(hi)


def summarize(df, label):
    rows = []
    for m, name in (("baseline", "Baseline"), ("final", "Nihai pipeline")):
        e, ae = df[f"{m}_err"], df[f"{m}_abs_err"]
        tp, pred, ref = df[f"{m}_tp"].sum(), df[f"{m}_pred"].sum(), df.ref_count.sum()
        P, R = tp / max(pred, 1), tp / max(ref, 1)
        lo, hi = block_bootstrap(df, lambda d: d[f"{m}_abs_err"].mean())
        f1fn = lambda d: 2 * d[f"{m}_tp"].sum() / (d[f"{m}_pred"].sum() + d.ref_count.sum())
        flo, fhi = block_bootstrap(df, f1fn, n_boot=2000)
        rows.append(dict(Kume=label, Yontem=name, N=len(df),
                         MAE=ae.mean(), MAE_GA_alt=lo, MAE_GA_ust=hi,
                         Std_mutlak_hata=ae.std(ddof=1), Medyan_mutlak_hata=ae.median(),
                         Max_mutlak_hata=ae.max(), RMSE=np.sqrt((e ** 2).mean()),
                         Bias=e.mean(), Yuzde_hata=df[f"{m}_pct_err"].mean(),
                         ExactAcc=(e == 0).mean(), Hata_le_2=(ae <= 2).mean(),
                         Precision=P, Recall=R, F1=2 * P * R / max(P + R, 1e-9),
                         F1_GA_alt=flo, F1_GA_ust=fhi,
                         SEG=df[f"{m}_seg_sum"].sum() / max(df[f"{m}_seg_n"].sum(), 1),
                         SEG_kare=int(df[f"{m}_seg_sum"].notna().sum()),
                         SEG_hucre=int(df[f"{m}_seg_n"].sum()),
                         Ort_sure_s=df[f"{m}_time_s"].mean()))
    return rows


def paired_tests(df, label):
    """Baseline ve nihai yöntemin mutlak hatalarını aynı karelerde karşılaştırır."""
    a, b = df.baseline_abs_err.values, df.final_abs_err.values
    d = a - b
    out = dict(Kume=label, N_kare=len(df), MAE_baseline=a.mean(), MAE_nihai=b.mean(),
               Fark_ort=d.mean())
    out["Fark_GA_alt"], out["Fark_GA_ust"] = block_bootstrap(
        df, lambda x: (x.baseline_abs_err - x.final_abs_err).mean())
    out["t_kare_p"] = stats.ttest_rel(a, b).pvalue
    out["wilcoxon_kare_p"] = stats.wilcoxon(a, b).pvalue if np.any(d != 0) else 1.0
    out["nihai_daha_iyi_kare"] = int((d > 0).sum())
    out["esit_kare"] = int((d == 0).sum())
    out["baseline_daha_iyi_kare"] = int((d < 0).sum())
    # Ardışık kareler birbirine benzer (bağımsız değil). Daha dürüst test:
    # 10 karelik blokların ortalamalarını bağımsız gözlem kabul et.
    g = df.assign(_b=_blocks(df)).groupby("_b")[["baseline_abs_err", "final_abs_err"]].mean()
    out["N_blok"] = len(g)
    out["t_blok_p"] = stats.ttest_rel(g.baseline_abs_err, g.final_abs_err).pvalue
    out["wilcoxon_blok_p"] = stats.wilcoxon(g.baseline_abs_err, g.final_abs_err).pvalue
    out["Cohen_dz_blok"] = ((g.baseline_abs_err - g.final_abs_err).mean()
                            / (g.baseline_abs_err - g.final_abs_err).std(ddof=1))
    return out


def run_summaries(df):
    subsets = [
        ("Kilitli test (15 kare)", df[df.group == "test"]),
        ("Görülmemiş tüm kareler (169)", df[df.group.isin(["unseen", "test"])]),
        ("Görülmemiş - Seq 01 (77)", df[(df.group == "unseen") & (df.sequence == "01")]),
        ("Görülmemiş - Seq 02 (92)", df[df.group.isin(["unseen", "test"]) & (df.sequence == "02")]),
        ("Geliştirme+doğrulama (15)", df[df.group.isin(["development", "validation"])]),
        ("Tüm veri (184)", df),
    ]
    rows, tests = [], []
    for name, d in subsets:
        rows += summarize(d, name)
        if len(d) > 15:
            tests.append(paired_tests(d, name))
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "full_eval_summary.csv", index=False)
    t = pd.DataFrame(tests)
    t.to_csv(OUT / "paired_tests.csv", index=False)
    return s, t


# --------------------------------------------------------------------------- #
# D4: Çapraz doğrulama (parametre seçimi yalnızca eğitim katmanında)
# --------------------------------------------------------------------------- #
GRID_INT = [{"method": "none"}, {"method": "he"}, {"method": "clahe", "clip": 2.0, "tile": 8}]
GRID_FILT = [{"method": "gaussian", "ksize": k} for k in (5, 9, 15)]
GRID_SEG = [{"method": "otsu"}, {"method": "triangle"}]
GRID_MORPH = [{"ops": [], "fill_holes": False},
              {"ops": [["open", 5]], "fill_holes": False},
              {"ops": [["close", 9]], "fill_holes": False}]
GRID_SPLIT = [{"method": "none"}] + [{"method": "watershed", "marker": "peaks", "min_distance": d}
                                     for d in (10, 20, 30)]
GRID_AREA = [0, 50, 100, 200, 300, 500]
BASE_AREA = [0, 10, 20, 50, 100, 200]   # baseline için ödevdeki ızgara


def grid_configs():
    cfgs = []
    for i, f, s, m, sp, a in itertools.product(GRID_INT, GRID_FILT, GRID_SEG, GRID_MORPH,
                                               GRID_SPLIT, GRID_AREA):
        cfgs.append(dict(intensity=i, filter=f, segment=s, morph=m, split=sp, min_area=a))
    return cfgs


def _short(c):
    i = c["intensity"]["method"]
    f = f"g{c['filter']['ksize']}"
    s = c["segment"]["method"]
    m = "+".join(f"{o}{k}" for o, k in c["morph"]["ops"]) or "morf-yok"
    sp = "ws" + str(c["split"]["min_distance"]) if c["split"]["method"] == "watershed" else "ws-yok"
    return f"{i}/{f}/{s}/{m}/{sp}/a{c['min_area']}"


def _area_sweep(lab, mk, area_grid):
    """Bir etiket görüntüsü için farklı min alan eşiklerinde sayım ve TP."""
    areas = np.bincount(lab.ravel())
    lv0 = lab[mk[0]]
    counts, tps = [], []
    for a in area_grid:
        keep = areas >= max(a, 1)
        keep[0] = False
        counts.append(int(keep.sum()))
        tps.append(detection_tp_vals(np.where(keep[lv0], lv0, 0), mk[1]))
    return counts, tps


def _grid_frame(args):
    seq, frame = args
    im = to_uint8(read_image(f"{seq}/t{frame:03d}.tif"))
    mk = tra_markers(seq, frame)
    counts, tps = [], []
    for i in GRID_INT:
        x1 = intensity_transform(im, i)
        for f in GRID_FILT:
            x2 = spatial_filter(x1, f)
            for s in GRID_SEG:
                bw0 = segment(x2, s)
                for m in GRID_MORPH:
                    bw = morph(bw0, m)
                    for sp in GRID_SPLIT:
                        lab = split_objects(bw, sp)
                        c, t = _area_sweep(lab, mk, GRID_AREA)
                        counts += c
                        tps += t
    # baseline (gri -> Otsu -> CCL) farklı min alan eşikleriyle
    bb = segment(im, {"method": "otsu"})
    lab = measure.label(bb, connectivity=2)
    bc, bt = _area_sweep(lab, mk, BASE_AREA)
    return np.array(counts), np.array(tps), np.array(bc), np.array(bt), n_cells(mk)


def run_grid():
    cache = OUT / "grid_cache.npz"
    fr = all_frames()
    if cache.exists():
        z = np.load(cache)
        return fr, z["C"], z["T"], z["BC"], z["BT"], z["ref"]
    jobs = list(zip(fr.sequence, fr.frame))
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = list(ex.map(_grid_frame, jobs, chunksize=2))
    C = np.stack([r[0] for r in res]); T = np.stack([r[1] for r in res])
    BC = np.stack([r[2] for r in res]); BT = np.stack([r[3] for r in res])
    ref = np.array([r[4] for r in res])
    np.savez_compressed(cache, C=C, T=T, BC=BC, BT=BT, ref=ref)
    return fr, C, T, BC, BT, ref


def cv_folds(fr):
    """(a) Sekans-dışarıda-bırak ve (b) bloklu 5-katlı CV (tamponlu)."""
    folds = []
    seq = fr.sequence.values
    for s_test in ("01", "02"):
        te = np.where(seq == s_test)[0]
        tr = np.where(seq != s_test)[0]
        folds.append(("LOSO", f"Eğitim {'02' if s_test == '01' else '01'} -> Test {s_test}", tr, te))
    k = 5
    for j in range(k):
        te_mask = np.zeros(len(fr), bool)
        buf_mask = np.zeros(len(fr), bool)
        for s in ("01", "02"):
            idx = np.where(seq == s)[0]
            chunks = np.array_split(idx, k)
            c = chunks[j]
            te_mask[c] = True
            f0, f1 = fr.frame.values[c].min(), fr.frame.values[c].max()
            near = (seq == s) & (fr.frame.values >= f0 - BUFFER) & (fr.frame.values <= f1 + BUFFER)
            buf_mask |= near
        tr = np.where(~buf_mask)[0]
        te = np.where(te_mask)[0]
        folds.append(("Bloklu 5-kat", f"Kat {j + 1}", tr, te))
    return folds


def run_cv():
    fr, C, T, BC, BT, ref = run_grid()
    cfgs = grid_configs()
    final_cfg, base_cfg = _locked()
    locked_idx = next(i for i, c in enumerate(cfgs) if c == final_cfg)
    base_idx = BASE_AREA.index(base_cfg["min_area"])
    err = np.abs(C - ref[:, None])
    berr = np.abs(BC - ref[:, None])
    rows = []
    for scheme, name, tr, te in cv_folds(fr):
        # Seçim kuralı (ödevdekiyle aynı): en düşük eğitim MAE; eşitlikte RMSE
        mae_tr = err[tr].mean(0)
        rmse_tr = np.sqrt(((C[tr] - ref[tr, None]) ** 2).mean(0))
        best = np.lexsort((rmse_tr, mae_tr))[0]
        bbest = int(np.argmin(berr[tr].mean(0)))

        def f1(idx, Cm, Tm, j):
            return 2 * Tm[idx, j].sum() / (Cm[idx, j].sum() + ref[idx].sum())
        rows.append(dict(
            Sema=scheme, Kat=name, N_egitim=len(tr), N_test=len(te),
            Secilen_config=_short(cfgs[best]),
            Egitim_MAE=mae_tr[best],
            Test_MAE_cv_secilen=err[te, best].mean(),
            Test_std_cv_secilen=err[te, best].std(ddof=1),
            Test_F1_cv_secilen=f1(te, C, T, best),
            Test_MAE_kilitli=err[te, locked_idx].mean(),
            Test_F1_kilitli=f1(te, C, T, locked_idx),
            Baseline_min_alan=BASE_AREA[bbest],
            Test_MAE_baseline_cv=berr[te, bbest].mean(),
            Test_F1_baseline_cv=f1(te, BC, BT, bbest),
            Test_MAE_baseline_kilitli=berr[te, base_idx].mean(),
            Kilitli_configin_egitim_sirasi=int((mae_tr < mae_tr[locked_idx]).sum()) + 1,
        ))
    cv = pd.DataFrame(rows)
    cv.to_csv(OUT / "cross_validation.csv", index=False)
    summ = (cv.groupby("Sema")[["Test_MAE_cv_secilen", "Test_F1_cv_secilen", "Test_MAE_kilitli",
                                "Test_MAE_baseline_cv", "Test_F1_baseline_cv"]]
            .agg(["mean", "std"]))
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ.reset_index().to_csv(OUT / "cross_validation_summary.csv", index=False)
    # Parametre hassasiyeti: tüm verideki MAE'ye göre en iyi 15 konfigürasyon
    allm = err.mean(0)
    top = np.argsort(allm)[:15]
    pd.DataFrame(dict(Sira=np.arange(1, 16), Config=[_short(cfgs[i]) for i in top],
                      MAE_tum_veri=allm[top])).to_csv(OUT / "grid_top15_info.csv", index=False)
    pd.DataFrame(dict(Config=[_short(c) for c in cfgs], MAE_tum_veri=allm)).to_csv(
        OUT / "grid_all_configs_mae.csv", index=False)
    return cv


# --------------------------------------------------------------------------- #
# D5: Sağlamlık (gürültü, parlaklık, kontrast, bulanıklık)
# --------------------------------------------------------------------------- #
PERTURB = ([("Orijinal", "none", 0)]
           + [("Gauss gürültü", "noise", s) for s in (2, 5, 10, 20)]
           + [("Parlaklık (+)", "offset", b) for b in (5, 10, 20, 40)]
           + [("Kontrast (x)", "gain", g) for g in (0.5, 0.75, 1.5, 2.0)]
           + [("Bulanıklık (σ)", "blur", s) for s in (1, 2, 4)])


def perturb(im, kind, v, rng):
    f = im.astype(np.float64)
    if kind == "none":
        return im
    if kind == "noise":
        f = f + rng.normal(0, v, f.shape)
    elif kind == "offset":
        f = f + v
    elif kind == "gain":
        f = f * v
    elif kind == "blur":
        f = cv2.GaussianBlur(f, (0, 0), v)
    return np.clip(np.round(f), 0, 255).astype(np.uint8)


def _robust_frame(args):
    seq, frame, final_cfg, base_cfg = args
    im = to_uint8(read_image(f"{seq}/t{frame:03d}.tif"))
    mk = tra_markers(seq, frame)
    out = []
    for gi, (grp, kind, v) in enumerate(PERTURB):
        rng = np.random.default_rng(SEED + 1000 * gi + 7 * frame + int(seq))
        x = perturb(im, kind, v, rng)
        r = dict(sequence=seq, frame=frame, Bozulma=grp, tur=kind, seviye=v, ref_count=n_cells(mk))
        for name, cfg in (("baseline", base_cfg), ("final", final_cfg)):
            c, lab = run_pipeline(x, cfg)
            r[f"{name}_pred"] = c
            r[f"{name}_tp"] = detection_tp(lab, mk)
        out.append(r)
    return out


def run_robustness():
    final_cfg, base_cfg = _locked()
    fr = all_frames()
    fr = fr[fr.group.isin(["unseen", "test"])]   # yalnızca görülmemiş kareler
    fr = fr[fr.frame % 2 == 0]                   # hız için her 2. kare (~85 kare)
    jobs = [(r.sequence, r.frame, final_cfg, base_cfg) for r in fr.itertuples()]
    with ProcessPoolExecutor(N_WORKERS) as ex:
        res = [x for chunk in ex.map(_robust_frame, jobs, chunksize=2) for x in chunk]
    df = pd.DataFrame(res)
    df.to_csv(OUT / "robustness_per_frame.csv", index=False)
    rows = []
    for (grp, kind, v), d in df.groupby(["Bozulma", "tur", "seviye"], sort=False):
        r = dict(Bozulma=grp, tur=kind, seviye=v, N=len(d))
        for m, nm in (("baseline", "Baseline"), ("final", "Nihai")):
            ae = (d[f"{m}_pred"] - d.ref_count).abs()
            r[f"MAE_{nm}"] = ae.mean()
            r[f"Std_{nm}"] = ae.std(ddof=1)
            r[f"Bias_{nm}"] = (d[f"{m}_pred"] - d.ref_count).mean()
            r[f"F1_{nm}"] = 2 * d[f"{m}_tp"].sum() / (d[f"{m}_pred"].sum() + d.ref_count.sum())
        rows.append(r)
    s = pd.DataFrame(rows)
    s.to_csv(OUT / "robustness_summary.csv", index=False)
    return s


def main():
    t0 = time.time()
    print("[D1-D2] 184 karede kilitli yöntemler..."); df = run_full_eval()
    print("[D3] Özet, güven aralıkları, testler..."); run_summaries(df)
    print("[D4] Izgara + çapraz doğrulama..."); run_cv()
    print("[D5] Sağlamlık..."); run_robustness()
    print(f"Bitti ({time.time() - t0:.0f} s). Çıktılar: {OUT}")


if __name__ == "__main__":
    main()
