"""Bölüm 12: nihai pipeline'ın kilitlenmesi ve test tahminlerinin kaydı.

Bu betik test REFERANSLARINI OKUMAZ. Yalnızca test görüntülerini okur,
final_pipeline.json içindeki nihai pipeline ve baseline ile sayım yapar ve
sonuçları test_predictions_locked.csv dosyasına yazar. Dosya varsa üzerine yazmaz.
Bu adımdan sonra ayrı bir git commit'i atılmalıdır.
"""
import json
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT
from .data_selection import load_selection
from .pipeline import read_image, count_timed

N_TIMING_REPEATS = 3


def predict_test():
    out = PROJECT_ROOT / "test_predictions_locked.csv"
    if out.exists():
        raise FileExistsError("test_predictions_locked.csv zaten var; kilitli tahminler değiştirilemez.")
    final = json.loads((PROJECT_ROOT / "final_pipeline.json").read_text())
    sel = load_selection()
    test = sel[sel.group == "test"].sort_values(["block", "frame"])
    rows = []
    for _, r in test.iterrows():
        im = read_image(r.filename)
        rec = dict(block=r.block, sequence=r.sequence, frame=int(r.frame), filename=r.filename)
        for key, cfg in (("baseline", final["baseline"]), ("final", final["pipeline"])):
            res = [count_timed(im, cfg) for _ in range(N_TIMING_REPEATS)]
            rec[f"{key}_pred"] = res[0][0]
            rec[f"{key}_time_s"] = round(float(np.median([t for _, t in res])), 4)
        rows.append(rec)
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    return df


if __name__ == "__main__":
    print(predict_test().to_string())
