"""Ders notlarıyla ilişkili deneylerin şekilleri. Çalıştırma: python run_all.py course_figs"""
import json

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, FIG_PUBLIC_DIR, FIG_DIR
from .pipeline import read_image, to_uint8
from .course_eval import OUT, run_ext, _matrix, INTERP
from .robust_figures import C_REF, C_BASE, C_FIN  # aynı görünüm ayarları

LECT_COL = {"Lect02": "#257de0", "Lect04": "#00b894", "Lect03": "#6a4ce2"}


def fig_ablation():
    s = pd.read_csv(OUT / "ablation_summary.csv")
    s = s[s.Ders != "Kilitli"].iloc[::-1].reset_index(drop=True)
    locked = pd.read_csv(OUT / "ablation_summary.csv").iloc[0]
    fig, ax = plt.subplots(figsize=(7.4, 7.6))
    y = np.arange(len(s))
    for i, r in s.iterrows():
        col = LECT_COL[r.Ders]
        ax.errorbar(min(r.MAE, 40), i, xerr=[[min(r.MAE, 40) - min(r.MAE_GA_alt, 40)],
                                             [min(r.MAE_GA_ust, 40) - min(r.MAE, 40)]],
                    fmt="o", color=col, ms=5, elinewidth=1.5, capsize=0)
        if r.MAE > 40:
            ax.text(40.3, i, f"{r.MAE:.0f} →", va="center", fontsize=6.5, color=C_REF)
    ax.axvspan(locked.MAE_GA_alt, locked.MAE_GA_ust, color="#e8eef7", zorder=0)
    ax.axvline(locked.MAE, color=C_REF, lw=1, ls="--")
    ax.text(locked.MAE, len(s) - 0.2, f" kilitli: {locked.MAE:.2f}".replace(".", ","), fontsize=7, va="bottom")
    ax.set_yticks(y, [f"[{r.Ders}] {r.Degisiklik}" for r in s.itertuples()], fontsize=6.6)
    ax.set_xlim(0, 44)
    ax.set_xlabel("MAE (169 görülmemiş kare), çizgi: %95 güven aralığı")
    for k, c in LECT_COL.items():
        ax.plot([], [], "o", color=c, label=k)
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_PUBLIC_DIR / "course_fig1_ablation.png", bbox_inches="tight")
    plt.close(fig)


def fig_geometric():
    s = pd.read_csv(OUT / "geometric_summary.csv")
    lab = []
    for r in s.itertuples():
        if r.tur == "none":
            lab.append("Orijinal")
        elif r.tur == "rotate":
            lab.append(f"Döndürme {r.seviye:.0f}° ({r.Aradeger})")
        elif r.tur == "scale":
            lab.append(f"Ölçek ×{r.seviye:g} ({r.Aradeger})".replace(".", ","))
        else:
            lab.append(r.Donusum.split(" (")[0] + f" ({r.Aradeger})")
    fig, ax = plt.subplots(figsize=(7.4, 5.4))
    y = np.arange(len(s))[::-1]
    h = 0.38
    ax.barh(y + h / 2, np.minimum(s.MAE_Baseline, 45), h - 0.04, color=C_BASE, label="Baseline")
    ax.barh(y - h / 2, np.minimum(s.MAE_Nihai, 45), h - 0.04, color=C_FIN, label="Nihai pipeline")
    for yi, v in zip(y, s.MAE_Nihai):
        if v > 45:
            ax.text(45.3, yi - h / 2, f"{v:.0f}", va="center", fontsize=6.5)
    ax.set_yticks(y, lab, fontsize=7)
    ax.set_xlim(0, 49)
    ax.set_xlabel("MAE (81 görülmemiş kare)")
    ax.legend(fontsize=7, loc="lower right")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(FIG_PUBLIC_DIR / "course_fig2_geometric.png", bbox_inches="tight")
    plt.close(fig)


def fig_interp_mechanism():
    """Neden çift doğrusal ara değerleme bozuyor? Histogramlar ve sonuç (veri görüntüsü -> figures/)."""
    cfg = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())["pipeline"]
    im = to_uint8(read_image("02/t030.tif"))
    M, size = _matrix("translate", 1, im.shape)
    cases = [("Orijinal", im),
             ("Öteleme, en yakın komşu", cv2.warpAffine(im, M, size, flags=cv2.INTER_NEAREST)),
             ("Öteleme, çift doğrusal", cv2.warpAffine(im, M, size, flags=cv2.INTER_LINEAR))]
    fig, axes = plt.subplots(3, 3, figsize=(7.4, 6.6))
    for j, (name, x) in enumerate(cases):
        he = cv2.equalizeHist(x)
        c, lab = run_ext(x, cfg)
        ax = axes[0, j]
        h = np.bincount(x.ravel(), minlength=256)
        ax.bar(np.arange(40), h[:40] / h.sum(), color="#666666", width=1)
        ax.set_title(f"{name}\n giriş histogramı (0–39); r = 0 oranı %{100 * h[0] / h.sum():.0f}",
                     fontsize=7.2)
        ax.set_ylim(0, 0.65)
        ax.tick_params(labelsize=6)
        ax = axes[1, j]
        h2 = np.bincount(he.ravel(), minlength=256)
        ax.bar(np.arange(256), h2 / h2.sum(), color=C_FIN, width=1.5)
        ax.set_title("histogram eşitleme sonrası", fontsize=7.2)
        ax.set_ylim(0, 0.65)
        ax.tick_params(labelsize=6)
        ax = axes[2, j]
        ax.imshow(lab > 0, cmap="gray")
        ax.set_title(f"maske → {c} nesne", fontsize=7.2)
        ax.axis("off")
    fig.suptitle("Seq 02, kare 30: 5,3 / −10,1 piksellik öteleme (Lect03 s.47). Gerçek sayı 25.", fontsize=8)
    fig.tight_layout()
    fig.savefig(FIG_DIR / "course_fig3_interpolation_mechanism.png", bbox_inches="tight")
    plt.close(fig)


def main():
    fig_ablation()
    fig_geometric()
    fig_interp_mechanism()
    print("Ders şekilleri yazıldı.")


if __name__ == "__main__":
    main()
