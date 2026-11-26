"""Komut satırından aşamalı çalıştırma.

  python run_all.py select     # 1) seed ile kare seçimi -> selected_frames.csv
  python run_all.py dev        # 2) baseline + kontrollü deneyler -> experiments.csv
  python run_all.py validate   # 3) aday pipeline doğrulaması -> validation_results.csv, final_pipeline.json
  python run_all.py lock       # 4) test tahminleri (referans okumadan) -> test_predictions_locked.csv
                               #    >>> burada AYRI bir git commit atın <<<
  python run_all.py evaluate   # 5) test referansları + metrikler + zamansal analiz
  python run_all.py figures    # 6) rapor şekilleri
  python run_all.py robust     # 7) EK: 184 karede kapsamlı değerlendirme, çapraz doğrulama,
                               #    hücre düzeyi P/R/F1, sağlamlık, istatistiksel testler
  python run_all.py robust_figs # 8) EK: bu değerlendirmenin şekilleri
  python run_all.py course     # 9) EK: ders notlarıyla (Lect02/03/04) ilişkili deneyler
  python run_all.py course_figs # 10) EK: bu deneylerin şekilleri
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
    elif step == "robust":
        from src import robust_eval
        robust_eval.main()
    elif step == "robust_figs":
        from src import robust_figures
        robust_figures.main()
    elif step == "course":
        from src import course_eval
        course_eval.main()
    elif step == "course_figs":
        from src import course_figures
        course_figures.main()
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    for s in sys.argv[1:] or ["-h"]:
        main(s)
