"""Referans hücre sayıları (Bölüm 4) ve metrikler.

Referans: XX_GT/TRA/man_trackTTT.tif içindeki sıfır dışı benzersiz etiket sayısı.
Test referansları yalnızca test_predictions_locked.csv ve final_pipeline.json
oluşturulduktan sonra okunabilir (aşağıdaki kilit kontrolü).
"""
import numpy as np
import pandas as pd
import cv2

from .config import data_root, PROJECT_ROOT

LOCK_FILES = ["final_pipeline.json", "test_predictions_locked.csv"]


def _tra_path(seq: str, frame: int):
    return data_root() / f"{seq}_GT" / "TRA" / f"man_track{frame:03d}.tif"


def reference_count(seq: str, frame: int, group: str) -> int:
    if group == "test":
        missing = [f for f in LOCK_FILES if not (PROJECT_ROOT / f).exists()]
        if missing:
            raise PermissionError(
                f"Test referansları kilitlenmeden okunamaz. Eksik: {missing}")
    lab = cv2.imread(str(_tra_path(seq, frame)), cv2.IMREAD_UNCHANGED)
    ids = np.unique(lab)
    return int((ids > 0).sum())


def build_references(selection: pd.DataFrame, groups=("development", "validation")) -> pd.DataFrame:
    df = selection[selection.group.isin(groups)].copy()
    df["ref_count"] = [reference_count(s, int(f), g)
                       for s, f, g in zip(df.sequence, df.frame, df.group)]
    return df


def metrics(y_true, y_pred) -> dict:
    y_true = np.asarray(y_true, float)
    y_pred = np.asarray(y_pred, float)
    e = y_pred - y_true
    return dict(MAE=float(np.mean(np.abs(e))),
                RMSE=float(np.sqrt(np.mean(e ** 2))),
                Bias=float(np.mean(e)),
                ExactAcc=float(np.mean(e == 0)))
