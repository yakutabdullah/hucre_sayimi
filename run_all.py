"""Komut satırından aşamalı çalıştırma.

  python run_all.py select     # 1) seed ile kare seçimi -> selected_frames.csv
  python run_all.py dev        # 2) baseline + kontrollü deneyler -> experiments.csv
  python run_all.py validate   # 3) aday pipeline doğrulaması -> validation_results.csv, final_pipeline.json
  python run_all.py lock       # 4) test tahminleri (referans okumadan) -> test_predictions_locked.csv
                               #    >>> burada AYRI bir git commit atın <<<
  python run_all.py evaluate   # 5) test referansları + metrikler + zamansal analiz
  python run_all.py figures    # 6) rapor şekilleri
"""
import os
import sys
os.environ.setdefault("OPENCV_LOG_LEVEL", "ERROR")

from src import data_selection, experiments, validation, lock_test, evaluate_test, figures


def main(step):
    if step == "select":
        print(data_selection.make_selection().to_string())
    elif step == "dev":
        experiments.run_all()
    elif step == "validate":
        df, final = validation.run_validation()
        print(df[["Pipeline", "Val_MAE", "Val_RMSE", "Ort_sure_s", "Secim"]].to_string())
        print("final_pipeline.json ->", validation.write_final(final))
    elif step == "lock":
        print(lock_test.predict_test().to_string())
    elif step == "evaluate":
        d, s, c = evaluate_test.evaluate()
        print(s.to_string())
    elif step == "figures":
        figures.make_pre_test_figures()
        if (figures.PROJECT_ROOT / "test_results.csv").exists():
            import json
            figures.fig6_examples(json.loads((figures.PROJECT_ROOT / "final_pipeline.json").read_text()))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["-h"]:
        main(s)
