"""Rapor şekilleri.

figures/          : veri setine ait görüntüleri içeren şekiller (GitHub'a YÜKLENMEZ)
figures_public/   : yalnızca grafik/diyagram (veri setini yeniden dağıtmaz)
"""
import json
import numpy as np
import pandas as pd
import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

from .config import PROJECT_ROOT, FIG_DIR, FIG_PUBLIC_DIR, RESULTS_DIR, data_root
from .data_selection import load_selection
from .pipeline import (read_image, to_uint8, intensity_transform, spatial_filter,
                       segment, morph, run_pipeline, merge)

CROP = (slice(150, 750), slice(150, 750))  # karşılaştırmalarda yakın görünüm


def _disp(im, gamma=0.5):
    """Yalnızca GÖRSELLEŞTİRME için: koyu görüntüyü görünür kılar."""
    return (255 * (to_uint8(im) / 255.0) ** gamma).astype(np.uint8)


def _overlay(im, lab, gt_points=None, gamma=0.5):
    v = cv2.cvtColor(_disp(im, gamma), cv2.COLOR_GRAY2RGB)
    for l in range(1, int(lab.max()) + 1):
        cs, _ = cv2.findContours((lab == l).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(v, cs, -1, (0, 255, 0), 2)
    if gt_points is not None:
        for y, x in gt_points:
            cv2.circle(v, (int(x), int(y)), 6, (255, 0, 0), -1)
    return v


def gt_centroids(seq, frame):
    lab = cv2.imread(str(data_root() / f"{seq}_GT" / "TRA" / f"man_track{frame:03d}.tif"),
                     cv2.IMREAD_UNCHANGED)
    return [np.argwhere(lab == i).mean(0) for i in np.unique(lab) if i > 0]


def _dev_example():
    sel = load_selection()
    dev = sel[sel.group == "development"].sort_values("frame")
    return dev.iloc[len(dev) // 2]


# --------------------------------------------------------------------------- #
def fig_dataset_overview():
    """Bölüm 2: boyut/tip/yoğunluk istatistikleri + histogramlar (iki sekans)."""
    rows = []
    for seq in ("01", "02"):
        files = sorted((data_root() / seq).glob("t*.tif"))
        for f in files[::10]:
            im = read_image(f"{seq}/{f.name}")
            rows.append(dict(sequence=seq, file=f.name, shape=str(im.shape), dtype=str(im.dtype),
                             min=int(im.min()), max=int(im.max()), mean=round(float(im.mean()), 2),
                             p50=float(np.percentile(im, 50)), p99=float(np.percentile(im, 99)),
                             frac_gt_20=round(float((im > 20).mean()), 4)))
    stats = pd.DataFrame(rows)
    stats.to_csv(PROJECT_ROOT / "dataset_stats.csv", index=False)

    fig, axes = plt.subplots(1, 2, figsize=(11, 3.5))
    for ax, seq in zip(axes, ("01", "02")):
        for f in sorted((data_root() / seq).glob("t*.tif"))[::30]:
            im = read_image(f"{seq}/{f.name}")
            h = np.bincount(im.ravel(), minlength=256)
            ax.semilogy(h, label=f.name)
        ax.set_title(f"Sequence {seq}: gri seviye histogramı (log ölçek)")
        ax.set_xlabel("Yoğunluk")
        ax.legend(fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_PUBLIC_DIR / "fig_dataset_histograms.png", dpi=150)
    plt.close(fig)
    return stats


def fig1_flowchart(final):
    p = final["pipeline"]
    steps = [
        "Gri seviye görüntü\n(uint8, 1024×1024)",
        f"Yoğunluk dönüşümü\n{p['intensity']['method'].upper()}",
        f"Uzamsal filtre\n{p['filter']['method']} k={p['filter'].get('ksize', '-')}",
        f"Segmentasyon\n{p['segment']['method']}",
        "Morfoloji\n" + " → ".join(f"{o} {k}×{k}" for o, k in p["morph"]["ops"])
        + (" + delik doldurma" if p["morph"].get("fill_holes") else ""),
        "Nesne ayırma\n" + (f"distance transform + watershed\n({', '.join(f'{k}={v}' for k, v in p['split'].items() if k != 'method')})"
                            if p["split"]["method"] != "none" else "yok"),
        f"Alan filtresi\n(alan < {p['min_area']} px sil)",
        "Bağlı bileşen\netiketleme → SAYIM",
    ]
    fig, ax = plt.subplots(figsize=(4.2, 11))
    ax.set_xlim(0, 1)
    ax.set_ylim(0, len(steps))
    ax.axis("off")
    for i, s in enumerate(steps):
        y = len(steps) - i - 0.85
        ax.add_patch(FancyBboxPatch((0.08, y), 0.84, 0.68, boxstyle="round,pad=0.02",
                                    fc="#e8f0fb" if 0 < i < len(steps) - 1 else "#fde9d9", ec="#333"))
        ax.text(0.5, y + 0.34, s, ha="center", va="center", fontsize=9)
        if i < len(steps) - 1:
            ax.annotate("", xy=(0.5, y - 0.12), xytext=(0.5, y), arrowprops=dict(arrowstyle="->", lw=1.5))
    ax.set_title(f"Şekil 1. Nihai pipeline ({final['name']})", fontsize=10)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_PUBLIC_DIR / "fig1_flowchart.png", dpi=150)
    plt.close(fig)


def fig2_intensity(dev_row):
    """Orijinal + yoğunluk dönüşümleri ve histogramları (aynı görüntü)."""
    from .experiments import experiment_groups
    sel = load_selection()
    dev = sel[sel.group == "development"]
    opts = experiment_groups(dev)[0][2]
    im = to_uint8(read_image(dev_row.filename))
    fig, axes = plt.subplots(2, len(opts), figsize=(3 * len(opts), 6))
    for j, o in enumerate(opts):
        out = intensity_transform(im, o)
        name = o["method"] + ("" if o["method"] in ("none", "he", "log") else
                              "(" + ",".join(f"{k}={v}" for k, v in o.items() if k not in ("method", "ref")) + ")")
        axes[0, j].imshow(out[CROP], cmap="gray", vmin=0, vmax=255)
        axes[0, j].set_title(name, fontsize=8)
        axes[0, j].axis("off")
        axes[1, j].bar(np.arange(256), np.bincount(out.ravel(), minlength=256), width=1, color="k")
        axes[1, j].set_yscale("log")
        axes[1, j].set_xlim(0, 255)
        axes[1, j].tick_params(labelsize=6)
    fig.suptitle(f"Şekil 2. Yoğunluk dönüşümleri ve histogramları ({dev_row.filename}, kırpılmış; ham görüntü gösterimi γ uygulanmadan)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig2_intensity_transforms.png", dpi=130)
    plt.close(fig)


def fig_filters(dev_row, base_cfg):
    from .experiments import experiment_groups
    sel = load_selection()
    opts = experiment_groups(sel[sel.group == "development"])[1][2]
    x = intensity_transform(to_uint8(read_image(dev_row.filename)), base_cfg["intensity"])
    cols = len(opts)
    fig, axes = plt.subplots(2, cols, figsize=(2.6 * cols, 5.4))
    for j, o in enumerate(opts):
        f = spatial_filter(x, o)
        bw = segment(f, base_cfg["segment"])
        name = o["method"] + "".join(f",{k}={v}" for k, v in o.items() if k != "method")
        axes[0, j].imshow(f[300:500, 300:500], cmap="gray")
        axes[0, j].set_title(name, fontsize=7)
        axes[1, j].imshow(bw[300:500, 300:500], cmap="gray")
        for a in axes[:, j]:
            a.axis("off")
    fig.suptitle("Filtre karşılaştırması: üst = filtre çıktısı, alt = aynı segmentasyon (yakın görünüm)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig_filters.png", dpi=130)
    plt.close(fig)


def fig3_seg_morph(dev_row, best_cfg):
    from .experiments import experiment_groups
    sel = load_selection()
    groups = experiment_groups(sel[sel.group == "development"])
    seg_opts, morph_opts = groups[2][2], groups[3][2]
    im = read_image(dev_row.filename)
    gts = gt_centroids(dev_row.sequence, int(dev_row.frame))
    panels = []
    for o in seg_opts:
        cfg = merge(best_cfg, segment=o)
        c, lab = run_pipeline(im, cfg)
        panels.append(("Seg: " + o["method"] + "".join(f",{k}={v}" for k, v in o.items() if k not in ("method", "kind")), c, lab))
    for o in [morph_opts[i] for i in (0, 1, 2, 4, 5, 8, 9)]:
        cfg = merge(best_cfg, morph=o, split={"method": "none"})
        c, lab = run_pipeline(im, cfg)
        name = "→".join(f"{a}{k}" for a, k in o["ops"]) or "morf. yok"
        panels.append(("Morf: " + name + ("+fill" if o["fill_holes"] else ""), c, lab))
    n = len(panels)
    cols = 5
    rows = int(np.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.6 * rows))
    for ax, (name, c, lab) in zip(axes.ravel(), panels):
        ax.imshow(_overlay(im, lab, gts)[CROP])
        ax.set_title(f"{name}\nsayım={c} (gerçek={len(gts)})", fontsize=8)
    for ax in axes.ravel():
        ax.axis("off")
    fig.suptitle(f"Şekil 3. Segmentasyon ve morfoloji karşılaştırması ({dev_row.filename}); yeşil=tespit, kırmızı nokta=GT")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig3_segmentation_morphology.png", dpi=120)
    plt.close(fig)


def fig4_stages(dev_row, final):
    im = read_image(dev_row.filename)
    c, lab, st = run_pipeline(im, final["pipeline"], return_stages=True)
    gts = gt_centroids(dev_row.sequence, int(dev_row.frame))
    titles = [("0_original", "1) Orijinal (gösterim için γ=0.5)"), ("1_intensity", "2) Yoğunluk dönüşümü"),
              ("2_filter", "3) Uzamsal filtre"), ("3_segment", "4) Eşikleme"),
              ("4_morph", "5) Morfoloji"), ("5_labels", f"6) Ayırma+etiketleme (sayım={c}, GT={len(gts)})")]
    fig, axes = plt.subplots(2, 3, figsize=(13, 9))
    for ax, (k, t) in zip(axes.ravel(), titles):
        if k == "0_original":
            ax.imshow(_disp(st[k]), cmap="gray")
        elif k == "5_labels":
            ax.imshow(_overlay(im, st[k], gts))
        else:
            ax.imshow(st[k], cmap="gray")
        ax.set_title(t, fontsize=10)
        ax.axis("off")
    fig.suptitle(f"Şekil 4. Nihai pipeline'ın aşama aşama çıktıları ({dev_row.filename})")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig4_pipeline_stages.png", dpi=110)
    plt.close(fig)


def fig_parameter_effects():
    """Her deney grubunun geliştirme MAE değerleri (parametre etkisi grafiği)."""
    exp = pd.read_csv(PROJECT_ROOT / "experiments.csv")
    groups = [g for g in exp.Grup.unique() if g != "Baseline"]
    base_mae = exp.loc[exp.ExpID == "E00", "MAE"].item()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8.5))
    for ax, g in zip(axes.ravel(), groups):
        d = exp[exp.Grup == g]
        colors = ["#2ca02c" if s else "#7f7f7f" for s in d.Secildi.fillna("")]
        ax.barh(d.Degisen.str.split("=", n=1).str[1].str.slice(0, 38), d.MAE.clip(upper=15), color=colors)
        for y, v in enumerate(d.MAE):
            ax.text(min(v, 15) + 0.1, y, f"{v:.2f}", va="center", fontsize=7)
        ax.axvline(base_mae, color="r", ls="--", lw=1, label=f"baseline MAE={base_mae:.2f}")
        ax.set_title(f"{g} ({d.ExpID.iloc[0]}–{d.ExpID.iloc[-1]})", fontsize=10)
        ax.set_xlabel("Geliştirme MAE (15'te kırpıldı)")
        ax.tick_params(axis="y", labelsize=7)
        ax.invert_yaxis()
        ax.legend(fontsize=7)
    fig.suptitle("Parametre/yöntem değişikliklerinin geliştirme kümesi MAE'sine etkisi (yeşil = grup kazananı)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_PUBLIC_DIR / "fig_parameter_effects.png", dpi=130)
    plt.close(fig)


def fig_validation():
    v = pd.read_csv(PROJECT_ROOT / "validation_results.csv")
    pf = pd.read_csv(RESULTS_DIR / "validation_per_frame.csv")
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    x = np.arange(len(v))
    axes[0].bar(x - 0.2, v.Val_MAE, 0.4, label="MAE")
    axes[0].bar(x + 0.2, v.Val_RMSE, 0.4, label="RMSE")
    axes[0].set_xticks(x, v.Pipeline, rotation=15)
    axes[0].set_title("Doğrulama MAE / RMSE")
    axes[0].legend()
    for name, g in pf.groupby("Pipeline"):
        axes[1].plot(g.frame, g.pred, "o-", label=name, alpha=0.8)
    ref = pf.drop_duplicates("frame")
    axes[1].plot(ref.frame, ref.ref, "k*-", ms=12, lw=2, label="Gerçek")
    axes[1].set_xlabel("Kare (Seq 01)")
    axes[1].set_ylabel("Hücre sayısı")
    axes[1].set_title("Doğrulama kareleri: tahmin vs gerçek")
    axes[1].legend(fontsize=7)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_PUBLIC_DIR / "fig_validation.png", dpi=130)
    plt.close(fig)


def fig6_examples(final):
    """Test sonrası: en başarılı, en hatalı ve zorlayıcı test kareleri."""
    res = pd.read_csv(PROJECT_ROOT / "test_results.csv", dtype={"sequence": str})
    best = res.sort_values(["final_abs_err", "baseline_abs_err"]).iloc[0]
    worst = res.sort_values("final_abs_err", ascending=False).iloc[0]
    hard = res.sort_values("baseline_abs_err", ascending=False).iloc[0]
    picks = [("Başarılı", best), ("En hatalı (nihai)", worst), ("Zorlayıcı (baseline'ın en kötüsü)", hard)]
    fig, axes = plt.subplots(len(picks), 2, figsize=(11, 5.6 * len(picks)))
    for i, (lab_name, r) in enumerate(picks):
        im = read_image(r.filename)
        gts = gt_centroids(r.sequence, int(r.frame))
        for j, (key, cfg) in enumerate((("baseline", final["baseline"]), ("final", final["pipeline"]))):
            c, lab = run_pipeline(im, cfg)
            axes[i, j].imshow(_overlay(im, lab, gts))
            axes[i, j].set_title(f"{lab_name}: {r.filename} – {'Baseline' if key == 'baseline' else 'Nihai'}\n"
                                 f"tahmin={c}, gerçek={int(r.ref_count)}", fontsize=9)
            axes[i, j].axis("off")
    fig.suptitle("Şekil 6. Başarılı, hatalı ve zorlayıcı test örnekleri (yeşil=tespit, kırmızı=GT işaretçisi)")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_DIR / "fig6_examples.png", dpi=100)
    plt.close(fig)


def make_pre_test_figures():
    final = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())
    row = _dev_example()
    fig_dataset_overview()
    fig1_flowchart(final)
    fig2_intensity(row)
    fig_filters(row, final["pipeline"])
    fig3_seg_morph(row, final["pipeline"])
    fig4_stages(row, final)
    fig_parameter_effects()
    fig_validation()


if __name__ == "__main__":
    make_pre_test_figures()
