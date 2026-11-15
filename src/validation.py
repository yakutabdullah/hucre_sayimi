"""Bölüm 11: aday pipeline'ların DOĞRULAMA kümesinde karşılaştırılması ve
nihai pipeline'ın seçilip final_pipeline.json'a yazılması.

Adaylar geliştirme deneylerinden deterministik olarak türetilir:
  A  : aşamalı deneylerin geliştirme kümesindeki en iyi konfigürasyonu
  B  : A'nın segmentasyonu, segmentasyon grubunda en iyi sonucu veren
       FARKLI segmentasyon yöntemiyle değiştirilmiş hali
  C  : A + temas eden hücreler için en iyi watershed ayırma seçeneği
  D  : A'nın yoğunluk dönüşümü, ikinci en iyi yoğunluk dönüşümüyle değiştirilmiş hali
Seçim kuralı: en düşük doğrulama MAE; eşitlikte RMSE, sonra ortalama süre,
sonra karmaşıklık (aşama sayısı).
"""
import json
import datetime as dt
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, RESULTS_DIR, SEED
from .data_selection import load_selection
from .references import build_references, metrics
from .pipeline import read_image, count_timed, merge
from .experiments import describe

N_TIMING_REPEATS = 3


def build_candidates(state):
    A = state["best_dev"]
    seg_method_A = A["segment"]["method"]
    alt_seg = next(r for r in state["segment_ranking"]
                   if r["config"]["segment"]["method"] != seg_method_A)
    B = merge(A, segment=alt_seg["config"]["segment"])
    ws = next(r for r in state["split_ranking"]
              if r["config"]["split"]["method"] == "watershed")
    C = merge(A, split=ws["config"]["split"])
    exp = pd.read_csv(PROJECT_ROOT / "experiments.csv")
    intens = exp[exp.Grup == "Yoğunluk dönüşümü"].sort_values(["MAE", "RMSE"])
    second_int = json.loads(intens.iloc[1].config)["intensity"]
    D = merge(A, intensity=second_int)
    return {
        "Pipeline A": (A, "Geliştirmede en iyi (aşamalı seçim)"),
        "Pipeline B": (B, f"A + alternatif segmentasyon ({alt_seg['exp']})"),
        "Pipeline C": (C, f"A + watershed ayırma ({ws['exp']})"),
        "Pipeline D": (D, f"A + 2. en iyi yoğunluk dönüşümü ({intens.iloc[1].ExpID})"),
    }


def complexity(cfg):
    n = 0
    n += cfg["intensity"]["method"] != "none"
    n += cfg["filter"]["method"] != "none"
    n += 1
    n += len(cfg["morph"]["ops"]) + int(cfg["morph"].get("fill_holes", False))
    n += cfg["split"]["method"] != "none"
    return n


def run_validation(verbose=True):
    state = json.loads((RESULTS_DIR / "dev_state.json").read_text())
    sel = load_selection()
    val = build_references(sel, groups=("validation",)).sort_values("frame")
    images = [read_image(p) for p in val.filename]
    refs = val.ref_count.values

    cands = build_candidates(state)
    rows, per_frame = [], []
    for name, (cfg, note) in cands.items():
        counts, times = [], []
        for im in images:
            ts = []
            for _ in range(N_TIMING_REPEATS):
                c, t = count_timed(im, cfg)
                ts.append(t)
            counts.append(c)
            times.append(float(np.median(ts)))
        m = metrics(refs, counts)
        rows.append(dict(Pipeline=name, Aciklama=note, **describe(cfg),
                         Val_MAE=round(m["MAE"], 3), Val_RMSE=round(m["RMSE"], 3),
                         Val_Bias=round(m["Bias"], 3), Ort_sure_s=round(float(np.mean(times)), 4),
                         Karmasiklik=complexity(cfg), config=json.dumps(cfg)))
        for fr, c, r in zip(val.frame, counts, refs):
            per_frame.append(dict(Pipeline=name, frame=fr, ref=r, pred=c))
        if verbose:
            print(f"{name}: MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} t={np.mean(times):.3f}s {counts} ref={list(refs)}")

    df = pd.DataFrame(rows)
    order = df.sort_values(["Val_MAE", "Val_RMSE", "Ort_sure_s", "Karmasiklik"]).index
    df["Secim"] = ""
    df.loc[order[0], "Secim"] = "NİHAİ"
    # Bilgi amaçlı: baseline'ın doğrulama başarımı (seçime katılmaz)
    bl = state["baseline"]
    bc, bt = zip(*[count_timed(im, bl) for im in images])
    bm = metrics(refs, bc)
    df = pd.concat([df, pd.DataFrame([dict(
        Pipeline="Baseline", Aciklama="Otsu + CCL (karşılaştırma)", **describe(bl),
        Val_MAE=round(bm["MAE"], 3), Val_RMSE=round(bm["RMSE"], 3), Val_Bias=round(bm["Bias"], 3),
        Ort_sure_s=round(float(np.mean(bt)), 4), Karmasiklik=complexity(bl),
        config=json.dumps(bl), Secim="referans (seçime katılmaz)")])], ignore_index=True)
    for fr, c, r in zip(val.frame, bc, refs):
        per_frame.append(dict(Pipeline="Baseline", frame=fr, ref=r, pred=c))
    df.to_csv(PROJECT_ROOT / "validation_results.csv", index=False)
    pd.DataFrame(per_frame).to_csv(RESULTS_DIR / "validation_per_frame.csv", index=False)

    win = df.loc[order[0]]
    final = {
        "name": win.Pipeline,
        "description": win.Aciklama,
        "selection_rule": "min validation MAE; ties -> RMSE -> mean time -> complexity",
        "validation": {"MAE": win.Val_MAE, "RMSE": win.Val_RMSE, "mean_time_s": win.Ort_sure_s},
        "stage_order": ["intensity", "filter", "segment", "morph", "split", "min_area", "CCL count"],
        "pipeline": json.loads(win.config),
        "baseline": state["baseline"],
        "seed": SEED,
        "locked_at_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
    }
    return df, final


def write_final(final):
    p = PROJECT_ROOT / "final_pipeline.json"
    if p.exists():
        raise FileExistsError("final_pipeline.json zaten var: nihai pipeline kilitlendikten sonra değiştirilemez.")
    p.write_text(json.dumps(final, indent=2, ensure_ascii=False))
    return p


if __name__ == "__main__":
    df, final = run_validation()
    print(df[["Pipeline", "Val_MAE", "Val_RMSE", "Ort_sure_s", "Secim"]])
    print(json.dumps(final, indent=2, ensure_ascii=False))
