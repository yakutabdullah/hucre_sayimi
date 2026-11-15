"""Hata ayrıştırması (kilit SONRASI, yalnızca analiz amaçlı; tahminleri değiştirmez).

Her TRA referans işaretçisi için, tespit edilen etiketlerle örtüşmesine bakılır:
  kaçırılan  : işaretçi hiçbir tespitle örtüşmüyor (eksik sayım)
  birleşik   : bir tespit birden fazla işaretçiyi kapsıyor (fazladan işaretçi sayısı)
  fazla      : hiçbir işaretçiyle örtüşmeyen tespit (gürültü / aşırı bölme)
Sayım hatası = fazla - kaçırılan - birleşik
"""
import json
import numpy as np
import pandas as pd
import cv2

from .config import PROJECT_ROOT, data_root
from .data_selection import load_selection
from .pipeline import read_image, run_pipeline


def decompose(seq, frame, cfg):
    im = read_image(f"{seq}/t{frame:03d}.tif")
    gt = cv2.imread(str(data_root() / f"{seq}_GT" / "TRA" / f"man_track{frame:03d}.tif"), cv2.IMREAD_UNCHANGED)
    _, lab = run_pipeline(im, cfg)
    hits, missed_int = {}, []
    for i in np.unique(gt):
        if i == 0:
            continue
        ov = lab[gt == i]
        ov = ov[ov > 0]
        if len(ov) == 0:
            missed_int.append(float(im[gt == i].mean()))
        else:
            hits.setdefault(int(np.bincount(ov).argmax()), []).append(int(i))
    merged = sum(len(v) - 1 for v in hits.values())
    false_pos = sum(1 for l in range(1, int(lab.max()) + 1) if l not in hits)
    return dict(kacirilan=len(missed_int), birlesik=merged, fazla=false_pos,
                kacirilan_ort_yogunluk=round(float(np.mean(missed_int)), 1) if missed_int else None)


def run():
    final = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())
    sel = load_selection().sort_values(["group", "frame"])
    rows = []
    for _, r in sel.iterrows():
        for key, cfg in (("Baseline", final["baseline"]), ("Nihai", final["pipeline"])):
            rows.append(dict(group=r.group, block=r.block, frame=int(r.frame), yontem=key,
                             **decompose(r.sequence, int(r.frame), cfg)))
    df = pd.DataFrame(rows)
    df.to_csv(PROJECT_ROOT / "error_analysis.csv", index=False)
    return df


if __name__ == "__main__":
    d = run()
    print(d.groupby(["group", "yontem"])[["kacirilan", "birlesik", "fazla"]].sum())
