"""Ek değerlendirmenin şekilleri ve "15 karelik test şans eseri mi?" yeniden örnekleme analizi.

Çalıştırma: python run_all.py robust_figs   (önce: python run_all.py robust)
"""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, FIG_PUBLIC_DIR, FIG_DIR, SEED, TEST_BLOCK_LEN, MIN_GAP, N_TEST_BLOCKS
from .pipeline import read_image, run_pipeline
from .robust_eval import OUT, tra_markers

C_REF, C_BASE, C_FIN, C_CV = "#191919", "#f47230", "#257de0", "#00b894"
GRID = "#e6e6e6"
plt.rcParams.update({"font.size": 9, "axes.edgecolor": "#999999", "axes.labelcolor": "#191919",
                     "xtick.color": "#666666", "ytick.color": "#666666", "axes.grid": True,
                     "grid.color": GRID, "grid.linewidth": 0.6, "axes.spines.top": False,
                     "axes.spines.right": False, "legend.frameon": False, "figure.dpi": 150})


def _load():
    return pd.read_csv(OUT / "full_eval_per_frame.csv", dtype={"sequence": str})


# --------------------------------------------------------------------------- #
# Yeniden örnekleme: ödevdeki kurallarla 2000 farklı 15 karelik test kümesi
# --------------------------------------------------------------------------- #

def resample_test_sets(n=2000):
    df = _load()
    s2 = df[df.sequence == "02"].set_index("frame")
    rng = np.random.default_rng(SEED)
    nf = len(s2)
    rows = []
    while len(rows) < n:
        starts = np.sort(rng.choice(nf - TEST_BLOCK_LEN + 1, N_TEST_BLOCKS, replace=False))
        if not np.all(np.diff(starts) >= TEST_BLOCK_LEN + MIN_GAP):
            continue
        fr = np.concatenate([np.arange(s, s + TEST_BLOCK_LEN) for s in starts])
        d = s2.loc[fr]
        rows.append(dict(MAE_baseline=d.baseline_abs_err.mean(), MAE_nihai=d.final_abs_err.mean()))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "resampled_test_sets.csv", index=False)
    q = r.quantile([0.025, 0.5, 0.975]).T
    q.columns = ["p2.5", "medyan", "p97.5"]
    q["ortalama"] = r.mean()
    q["std"] = r.std()
    q["kilitli_test"] = [9.733, 1.4]
    q["kilitli_test_yuzdelik"] = [100 * (r.MAE_baseline <= 9.733).mean(),
                                  100 * (r.MAE_nihai <= 1.4).mean()]
    q["nihai_daha_iyi_oran"] = [np.nan, 100 * (r.MAE_nihai < r.MAE_baseline).mean()]
    q.reset_index(names="Yontem").to_csv(OUT / "resampled_test_sets_summary.csv", index=False)
    return r


# --------------------------------------------------------------------------- #
# Şekiller
# --------------------------------------------------------------------------- #

def fig_counts_time(df):
    fig, axes = plt.subplots(2, 1, figsize=(7.2, 4.6), sharey=True)
    for ax, seq in zip(axes, ("01", "02")):
        d = df[df.sequence == seq]
        for g, col, lab in (("development", "#cce3fd", "geliştirme"), ("validation", "#ffe0b3", "doğrulama"),
                            ("test", "#c8f0e4", "kilitli test")):
            for f in d.frame[d.group == g]:
                ax.axvspan(f - 0.5, f + 0.5, color=col, lw=0, zorder=0)
            ax.plot([], [], color=col, lw=6, label=lab)
        ax.plot(d.frame, d.ref_count, color=C_REF, lw=2, label="Gerçek (TRA)")
        ax.plot(d.frame, d.baseline_pred, color=C_BASE, lw=1.5, label="Baseline")
        ax.plot(d.frame, d.final_pred, color=C_FIN, lw=1.5, label="Nihai pipeline")
        ax.set_title(f"Sekans {seq}: 92 karenin hepsi", loc="left", fontsize=9)
        ax.set_ylabel("Hücre sayısı")
    axes[1].set_xlabel("Kare numarası")
    axes[0].legend(ncol=6, fontsize=7, loc="upper left", bbox_to_anchor=(0, 1.32))
    fig.tight_layout()
    fig.savefig(FIG_PUBLIC_DIR / "robust_fig1_counts_all_frames.png", bbox_inches="tight")
    plt.close(fig)


def fig_error_dist(df):
    d = df[df.group.isin(["unseen", "test"])]
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8))
    ax = axes[0]
    bins = np.arange(-20.5, 12.5, 1)
    ax.hist(d.baseline_err, bins=bins, color=C_BASE, alpha=0.75, label="Baseline", edgecolor="white", lw=0.5)
    ax.hist(d.final_err, bins=bins, color=C_FIN, alpha=0.85, label="Nihai pipeline", edgecolor="white", lw=0.5)
    ax.axvline(0, color=C_REF, lw=1)
    ax.set_xlabel("İşaretli hata (tahmin − gerçek)")
    ax.set_ylabel("Kare sayısı")
    ax.set_title("Hata dağılımı (169 görülmemiş kare)", loc="left", fontsize=9)
    ax.legend(fontsize=7)
    ax = axes[1]
    mean = (d.final_pred + d.ref_count) / 2
    diff = d.final_err
    jitter = np.random.default_rng(0).uniform(-0.15, 0.15, len(d))
    ax.scatter(mean + jitter, diff + jitter, s=12, color=C_FIN, edgecolor="white", lw=0.4)
    m, sd = diff.mean(), diff.std(ddof=1)
    for y, ls in ((m, "-"), (m + 1.96 * sd, "--"), (m - 1.96 * sd, "--")):
        ax.axhline(y, color="#666666", lw=1, ls=ls)
    ax.text(ax.get_xlim()[1], m + 1.96 * sd, f" +1.96σ = {m + 1.96 * sd:.1f}", va="bottom", ha="right", fontsize=7)
    ax.text(ax.get_xlim()[1], m - 1.96 * sd, f" −1.96σ = {m - 1.96 * sd:.1f}", va="top", ha="right", fontsize=7)
    ax.text(ax.get_xlim()[1], m, f" ort. = {m:+.2f}", va="bottom", ha="right", fontsize=7)
    ax.set_xlabel("(tahmin + gerçek) / 2")
    ax.set_ylabel("tahmin − gerçek")
    ax.set_title("Bland–Altman: nihai pipeline", loc="left", fontsize=9)
    fig.tight_layout()
    fig.savefig(FIG_PUBLIC_DIR / "robust_fig2_error_distribution.png", bbox_inches="tight")
    plt.close(fig)


def fig_resampling(r):
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    bins = np.arange(0, 16, 0.2)
    ax.hist(r.MAE_baseline, bins=bins, color=C_BASE, alpha=0.75, label="Baseline", edgecolor="white", lw=0.3)
    ax.hist(r.MAE_nihai, bins=bins, color=C_FIN, alpha=0.85, label="Nihai pipeline", edgecolor="white", lw=0.3)
    for v, c, t in ((1.4, C_FIN, "bizim test: 1,4"), (9.733, C_BASE, "bizim test: 9,7")):
        ax.axvline(v, color=c, lw=1.5, ls="--")
        ax.text(v, ax.get_ylim()[1] * 0.95, " " + t, color=C_REF, fontsize=7, va="top")
    ax.set_xlabel("15 karelik test kümesinin MAE değeri")
    ax.set_ylabel("Küme sayısı")
    ax.set_title("Ödev kurallarıyla seçilebilecek 2000 farklı test kümesinde MAE (Seq 02)", loc="left", fontsize=9)
    ax.legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(FIG_PUBLIC_DIR / "robust_fig3_resampled_test_sets.png", bbox_inches="tight")
    plt.close(fig)


def fig_cv():
    cv = pd.read_csv(OUT / "cross_validation.csv")
    fig, ax = plt.subplots(figsize=(7.2, 2.7))
    x = np.arange(len(cv))
    w = 0.26
    ax.bar(x - w, cv.Test_MAE_baseline_cv, w - 0.03, color=C_BASE, label="Baseline (min alan katmanda seçildi)")
    ax.bar(x, cv.Test_MAE_cv_secilen, w - 0.03, color=C_CV, label="Katmanda seçilen pipeline")
    ax.bar(x + w, cv.Test_MAE_kilitli, w - 0.03, color=C_FIN, label="Kilitli nihai pipeline")
    for i, v in enumerate(cv.Test_MAE_cv_secilen):
        ax.text(i, v + 0.15, f"{v:.2f}", ha="center", fontsize=6.5, color=C_REF)
    ax.set_xticks(x, [k.replace("Eğitim ", "").replace(" -> Test ", "→") if s == "LOSO" else k
                      for s, k in zip(cv.Sema, cv.Kat)], fontsize=7.5)
    ax.axvline(1.5, color="#999999", lw=0.8)
    ax.text(0.5, ax.get_ylim()[1], "Sekans-dışarıda-bırak", ha="center", va="bottom", fontsize=7.5)
    ax.text(4, ax.get_ylim()[1], "Bloklu 5-katlı CV", ha="center", va="bottom", fontsize=7.5)
    ax.set_ylabel("Test katmanı MAE")
    ax.legend(fontsize=7, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.15))
    fig.tight_layout()
    fig.savefig(FIG_PUBLIC_DIR / "robust_fig4_cross_validation.png", bbox_inches="tight")
    plt.close(fig)


def fig_robustness():
    s = pd.read_csv(OUT / "robustness_summary.csv")
    base = s[s.tur == "none"].iloc[0]
    kinds = [("noise", "Gauss gürültü σ (gri seviye)", 0), ("offset", "Parlaklık artışı (+gri seviye)", 0),
             ("gain", "Kontrast çarpanı", 1), ("blur", "Bulanıklık σ (piksel)", 0)]
    fig, axes = plt.subplots(2, 4, figsize=(7.4, 3.8), sharey="row")
    for j, (k, lab, x0) in enumerate(kinds):
        d = s[s.tur == k].sort_values("seviye")
        xs = np.r_[x0, d.seviye.values]
        for row, met in enumerate(("MAE", "F1")):
            ax = axes[row, j]
            for m, c, nm in (("Baseline", C_BASE, "Baseline"), ("Nihai", C_FIN, "Nihai pipeline")):
                ys = np.r_[base[f"{met}_{m}"], d[f"{met}_{m}"].values]
                order = np.argsort(xs)
                ax.plot(xs[order], ys[order], color=c, lw=2, marker="o", ms=4, label=nm)
            if row == 1:
                ax.set_xlabel(lab, fontsize=7.5)
                ax.set_ylim(0, 1)
            if j == 0:
                ax.set_ylabel("MAE (hücre)" if met == "MAE" else "F1 (hücre düzeyi)")
    axes[0, 0].legend(fontsize=7, loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG_PUBLIC_DIR / "robust_fig5_robustness.png", bbox_inches="tight")
    plt.close(fig)


def fig_detection_example(df):
    """Hücre düzeyinde eşleme örneği (veri görüntüsü içerir -> figures/, GitHub'a yüklenmez)."""
    cfg = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())
    d = df[df.group.isin(["unseen", "test"]) & (df.sequence == "02")]
    row = d.sort_values("final_abs_err").iloc[len(d) // 2]       # medyan hatalı tipik kare
    seq, f = row.sequence, int(row.frame)
    im = read_image(f"{seq}/t{f:03d}.tif")
    mk = tra_markers(seq, f)
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
    for ax, key, title in ((axes[0], "baseline", "Baseline"), (axes[1], "pipeline", "Nihai pipeline")):
        c, lab = run_pipeline(im, cfg[key])
        disp = cv2.equalizeHist(im)
        ax.imshow(disp, cmap="gray")
        from skimage.segmentation import find_boundaries
        b = find_boundaries(lab)
        ov = np.zeros((*b.shape, 4)); ov[b] = (1, 0.85, 0, 1)
        ax.imshow(ov)
        lv, tv = lab[mk[0]], mk[1]
        seen, tp = set(), 0
        for cid in np.unique(tv):
            sel = tv == cid
            r_, c_ = mk[0][0][sel].mean(), mk[0][1][sel].mean()
            u, n = np.unique(lv[sel][lv[sel] > 0], return_counts=True)
            h = u[np.argmax(n)] if len(u) else 0
            ok = h > 0 and h not in seen
            seen.add(h); tp += ok
            ax.plot(c_, r_, marker="o" if ok else "x", color="#00e676" if ok else "#ff1744",
                    ms=5 if ok else 7, mew=2, ls="")
        matched = seen - {0}
        from skimage.measure import regionprops
        fp = [p.centroid for p in regionprops(lab) if p.label not in matched]
        for r_, c_ in fp:
            ax.plot(c_, r_, marker="s", mfc="none", mec="#ff9100", ms=8, mew=1.5, ls="")
        ax.set_title(f"{title}: tahmin {c}, gerçek {len(np.unique(mk[1]))} | TP {tp}, FP {len(fp)}, FN {len(np.unique(mk[1])) - tp}",
                     fontsize=7.5)
        ax.axis("off")
    fig.suptitle(f"Hücre düzeyinde eşleme (Seq {seq}, kare {f}): ● doğru bulunan, ✕ kaçırılan, □ fazla nesne",
                 fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "robust_fig6_detection_example.png", bbox_inches="tight")
    plt.close(fig)


def main():
    df = _load()
    r = resample_test_sets()
    fig_counts_time(df)
    fig_error_dist(df)
    fig_resampling(r)
    fig_cv()
    fig_robustness()
    fig_detection_example(df)
    print("Şekiller yazıldı:", FIG_PUBLIC_DIR, FIG_DIR)


if __name__ == "__main__":
    main()
