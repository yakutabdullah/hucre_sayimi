"""Bölüm 13-14: kilitli test tahminlerinin referanslarla karşılaştırılması
ve zamansal analiz. Kilitli tahminler YALNIZCA okunur, değiştirilmez.
"""
import hashlib
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from .config import PROJECT_ROOT, FIG_PUBLIC_DIR
from .references import reference_count, metrics


def evaluate():
    locked_path = PROJECT_ROOT / "test_predictions_locked.csv"
    sha = hashlib.sha256(locked_path.read_bytes()).hexdigest()
    df = pd.read_csv(locked_path, dtype={"sequence": str})
    df["ref_count"] = [reference_count(s, int(f), "test") for s, f in zip(df.sequence, df.frame)]
    df["baseline_abs_err"] = (df.baseline_pred - df.ref_count).abs()
    df["final_abs_err"] = (df.final_pred - df.ref_count).abs()
    df["baseline_err"] = df.baseline_pred - df.ref_count
    df["final_err"] = df.final_pred - df.ref_count
    df.insert(0, "Kare", [f"Frame {i}" for i in range(1, len(df) + 1)])
    df.to_csv(PROJECT_ROOT / "test_results.csv", index=False)

    rows = []
    for key, name in (("baseline", "Baseline"), ("final", "Nihai pipeline")):
        m = metrics(df.ref_count, df[f"{key}_pred"])
        rows.append(dict(Yontem=name, MAE=round(m["MAE"], 3), RMSE=round(m["RMSE"], 3),
                         Bias=round(m["Bias"], 3), ExactAcc=round(m["ExactAcc"], 3),
                         Ort_sure_s=round(df[f"{key}_time_s"].mean(), 4),
                         **{f"MAE_{b}": round(g[f"{key}_abs_err"].mean(), 3)
                            for b, g in df.groupby("block")}))
    summary = pd.DataFrame(rows)
    summary["locked_csv_sha256"] = sha
    summary.to_csv(PROJECT_ROOT / "test_summary.csv", index=False)

    # Doğrulama-test karşılaştırması
    val = pd.read_csv(PROJECT_ROOT / "validation_results.csv")
    final = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())
    cmp = pd.DataFrame([
        dict(Yontem="Baseline", Val_MAE=val.loc[val.Pipeline == "Baseline", "Val_MAE"].item(),
             Test_MAE=rows[0]["MAE"]),
        dict(Yontem=f"Nihai ({final['name']})", Val_MAE=final["validation"]["MAE"],
             Test_MAE=rows[1]["MAE"]),
    ])
    cmp.to_csv(PROJECT_ROOT / "validation_vs_test.csv", index=False)

    plot_temporal(df)
    temporal_stats(df).to_csv(PROJECT_ROOT / "temporal_analysis.csv", index=False)
    return df, summary, cmp


def temporal_stats(df):
    """Ardışık karelerdeki sayım değişimleri (Δ) ve blok içi tutarlılık."""
    rows = []
    for b, g in df.sort_values("frame").groupby("block"):
        for key, name in (("ref_count", "Gerçek"), ("baseline_pred", "Baseline"), ("final_pred", "Nihai")):
            d = np.diff(g[key].values)
            rows.append(dict(Blok=b, Seri=name, Kareler=f"{g.frame.min()}-{g.frame.max()}",
                             Sayimlar=" ".join(map(str, g[key].values)),
                             Deltalar=" ".join(f"{x:+d}" for x in d),
                             Ort_abs_delta=round(float(np.mean(np.abs(d))), 2),
                             Max_abs_delta=int(np.max(np.abs(d))),
                             Std=round(float(np.std(g[key].values)), 2)))
    return pd.DataFrame(rows)


def plot_temporal(df):
    blocks = sorted(df.block.unique())
    fig, axes = plt.subplots(1, len(blocks), figsize=(5 * len(blocks), 3.8), sharey=True)
    for ax, b in zip(np.atleast_1d(axes), blocks):
        g = df[df.block == b].sort_values("frame")
        ax.plot(g.frame, g.ref_count, "o-", color="black", lw=2, label="Gerçek (GT/TRA)")
        ax.plot(g.frame, g.baseline_pred, "s--", color="#d62728", label="Baseline (Otsu+CCL)")
        ax.plot(g.frame, g.final_pred, "^-", color="#1f77b4", label="Nihai pipeline")
        ax.set_title(f"Test bloğu {b}: kareler {g.frame.min()}–{g.frame.max()} (Seq 02)")
        ax.set_xlabel("Kare numarası")
        ax.set_xticks(g.frame)
        ax.grid(alpha=0.3)
    np.atleast_1d(axes)[0].set_ylabel("Hücre sayısı")
    np.atleast_1d(axes)[0].legend(fontsize=8)
    fig.suptitle("Şekil 5. Üç test bloğunda gerçek ve tahmin edilen hücre sayılarının zamansal değişimi")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(FIG_PUBLIC_DIR / "fig5_temporal_counts.png", dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    d, s, c = evaluate()
    print(d.to_string())
    print(s.to_string())
    print(c.to_string())
