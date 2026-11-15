"""Bölüm 5-10: baseline ve kontrollü deneyler (yalnızca GELİŞTİRME kümesi).

Deney tasarımı: aşamalı, tek-faktörlü (one-factor-at-a-time) koordinat araması.
  * Her grupta, o ana kadarki en iyi referans konfigürasyonda YALNIZCA bir aşama
    (yoğunluk, filtre, segmentasyon, morfoloji, ayırma, alan eşiği) değiştirilir.
  * Grubun kazananı geliştirme MAE'sine göre seçilir (eşitlikte RMSE, sonra
    listede önce gelen = daha basit seçenek) ve sonraki grubun referansı olur.
  * Doğrulama ve test kümeleri bu dosyada hiç kullanılmaz.
"""
import json
import numpy as np
import pandas as pd

from .config import PROJECT_ROOT, RESULTS_DIR
from .data_selection import load_selection
from .references import build_references, metrics
from .pipeline import read_image, run_pipeline, merge, count_timed

BASELINE_AREA_GRID = [0, 10, 20, 50, 100, 200]

# Başlangıç referans konfigürasyonu (R0): gürültü için Gaussian + Otsu +
# basit morfoloji. Grup 1 (yoğunluk) bu referans üzerinde karşılaştırılır.
R0 = {
    "intensity": {"method": "none"},
    "filter": {"method": "gaussian", "ksize": 9},
    "segment": {"method": "otsu"},
    "morph": {"ops": [["open", 5]], "fill_holes": True},
    "split": {"method": "none"},
    "min_area": 300,
}


def _dev_ref_match(dev):
    # Histogram eşleme referansı: geliştirme kümesinin ilk (en küçük indeksli) karesi
    return dev.sort_values("frame").filename.iloc[0]


def experiment_groups(dev):
    ref_img = _dev_ref_match(dev)
    return [
        ("intensity", "Yoğunluk dönüşümü", [
            {"method": "none"},
            {"method": "stretch", "p_low": 1, "p_high": 99.8},
            {"method": "gamma", "gamma": 0.5},
            {"method": "log"},
            {"method": "he"},
            {"method": "clahe", "clip": 2.0, "tile": 8},
            {"method": "match", "ref": ref_img},
        ]),
        ("filter", "Uzamsal filtre", [
            {"method": "none"},
            {"method": "gaussian", "ksize": 3},
            {"method": "gaussian", "ksize": 5},
            {"method": "gaussian", "ksize": 9},
            {"method": "gaussian", "ksize": 15},
            {"method": "box", "ksize": 9},
            {"method": "median", "ksize": 5},
            {"method": "median", "ksize": 9},
            {"method": "unsharp", "ksize": 9, "amount": 1.0},
            {"method": "laplacian", "c": 0.5, "pre_gauss": 9},
        ]),
        ("segment", "Segmentasyon", [
            {"method": "otsu"},
            {"method": "fixed", "T": 50},
            {"method": "fixed", "T": 100},
            {"method": "fixed", "T": 150},
            {"method": "triangle"},
            {"method": "adaptive", "kind": "gaussian", "block": 101, "C": 5},
            {"method": "adaptive", "kind": "gaussian", "block": 201, "C": 5},
            {"method": "adaptive", "kind": "gaussian", "block": 201, "C": 30},
            {"method": "adaptive", "kind": "mean", "block": 401, "C": 30},
            {"method": "kmeans", "k": 3, "bg_clusters": 1},
        ]),
        ("morph", "Morfoloji", [
            {"ops": [], "fill_holes": False},
            {"ops": [["erode", 5]], "fill_holes": False},
            {"ops": [["dilate", 5]], "fill_holes": False},
            {"ops": [["open", 3]], "fill_holes": False},
            {"ops": [["open", 9]], "fill_holes": False},
            {"ops": [["close", 9]], "fill_holes": False},
            {"ops": [["open", 5]], "fill_holes": True},
            {"ops": [["open", 9]], "fill_holes": True},
            {"ops": [["open", 9], ["close", 9]], "fill_holes": True},
            {"ops": [["close", 9], ["open", 9]], "fill_holes": True},
        ]),
        ("split", "Nesne ayırma", [
            {"method": "none"},
            {"method": "watershed", "marker": "hmax", "h": 2.0},
            {"method": "watershed", "marker": "hmax", "h": 4.0},
            {"method": "watershed", "marker": "hmax", "h": 8.0},
            {"method": "watershed", "marker": "peaks", "min_distance": 20},
        ]),
        ("min_area", "Min. nesne alanı", [100, 300, 600, 1000]),
    ]


def describe(cfg):
    """Konfigürasyonu tablo sütunları için okunur metne çevirir."""
    def kv(d):
        d = {k: v for k, v in d.items() if k != "method"}
        if "ref" in d:
            d["ref"] = d["ref"].split("/")[-1]
        return ",".join(f"{k}={v}" for k, v in d.items())
    i, f, s, m, sp = (cfg.get(k, {}) for k in ("intensity", "filter", "segment", "morph", "split"))
    ops = "→".join(f"{o}{k}" for o, k in m.get("ops", [])) or "yok"
    if m.get("fill_holes"):
        ops += "+fill"
    if sp.get("method", "none") != "none":
        ops += f"+watershed({kv(sp)})"
    return dict(
        Yogunluk=f"{i.get('method', 'none')}" + (f"({kv(i)})" if kv(i) else ""),
        Filtre=f"{f.get('method', 'none')}" + (f"({kv(f)})" if kv(f) else ""),
        Segmentasyon=f"{s.get('method', 'otsu')}" + (f"({kv(s)})" if kv(s) else ""),
        Morfoloji=ops,
        MinAlan=cfg.get("min_area", 0),
    )


def evaluate(cfg, images, refs):
    counts, times = zip(*[count_timed(im, cfg) for im in images])
    m = metrics(refs, counts)
    m["time_s"] = float(np.mean(times))
    return m, list(counts)


def run_all(verbose=True):
    sel = load_selection()
    dev = build_references(sel, groups=("development",))
    dev = dev.sort_values("frame").reset_index(drop=True)
    images = [read_image(p) for p in dev.filename]
    refs = dev.ref_count.values

    rows, per_frame = [], []

    def log(exp_id, group, changed, cfg, chosen=False):
        m, counts = evaluate(cfg, images, refs)
        row = dict(ExpID=exp_id, Grup=group, Degisen=changed, **describe(cfg),
                   MAE=round(m["MAE"], 3), RMSE=round(m["RMSE"], 3),
                   Bias=round(m["Bias"], 3), ExactAcc=round(m["ExactAcc"], 3),
                   Sure_s=round(m["time_s"], 4), Secildi="", config=json.dumps(cfg))
        rows.append(row)
        for fr, c, r in zip(dev.frame, counts, refs):
            per_frame.append(dict(ExpID=exp_id, frame=fr, ref=r, pred=c))
        if verbose:
            print(f"{exp_id:5s} {group:18s} {changed:45s} MAE={m['MAE']:.2f} RMSE={m['RMSE']:.2f} {counts}")
        return m

    # ---- E00: Baseline (Otsu + CCL), min alan eşiği geliştirme verisinde seçilir
    best_a, best_m = None, None
    for a in BASELINE_AREA_GRID:
        cfg = {"segment": {"method": "otsu"}, "min_area": a}
        m, _ = evaluate(cfg, images, refs)
        if best_m is None or (m["MAE"], m["RMSE"]) < (best_m["MAE"], best_m["RMSE"]):
            best_a, best_m = a, m
        if verbose:
            print(f"   baseline min_area={a}: MAE={m['MAE']:.2f}")
    baseline = {"intensity": {"method": "none"}, "filter": {"method": "none"},
                "segment": {"method": "otsu"}, "morph": {"ops": [], "fill_holes": False},
                "split": {"method": "none"}, "min_area": best_a}
    log("E00", "Baseline", f"Otsu+CCL, min_area={best_a} (dev ızgara araması)", baseline)
    rows[-1]["Secildi"] = "baseline"

    # ---- Aşamalı tek-faktörlü deneyler
    current = json.loads(json.dumps(R0))
    n = 1
    group_winners = {}
    for key, gname, options in experiment_groups(dev):
        results = []
        for opt in options:
            cfg = merge(current, **{key: opt})
            label = _label(key, opt)
            m = log(f"E{n:02d}", gname, label, cfg)
            results.append((m["MAE"], m["RMSE"], len(results), f"E{n:02d}", cfg))
            n += 1
        results.sort(key=lambda t: (t[0], t[1], t[2]))
        win = results[0]
        current = win[4]
        group_winners[key] = dict(exp=win[3], config=current, all=results)
        for r in rows:
            if r["ExpID"] == win[3]:
                r["Secildi"] = f"{gname} kazananı"
        if verbose:
            print(f"   -> {gname} kazananı: {win[3]} (MAE={win[0]:.2f})\n")

    df = pd.DataFrame(rows)
    df.to_csv(PROJECT_ROOT / "experiments.csv", index=False)
    pd.DataFrame(per_frame).to_csv(RESULTS_DIR / "experiments_per_frame.csv", index=False)
    state = dict(baseline=baseline, best_dev=current,
                 group_winners={k: dict(exp=v["exp"], config=v["config"]) for k, v in group_winners.items()},
                 segment_ranking=[dict(exp=e, MAE=a, RMSE=b, config=c)
                                  for a, b, _, e, c in group_winners["segment"]["all"]],
                 split_ranking=[dict(exp=e, MAE=a, RMSE=b, config=c)
                                for a, b, _, e, c in group_winners["split"]["all"]])
    (RESULTS_DIR / "dev_state.json").write_text(json.dumps(state, indent=2, ensure_ascii=False))
    return df, state


def _label(key, opt):
    if key == "min_area":
        return f"min_area={opt}"
    if key == "split":
        if opt.get("method") == "none":
            return "split=yok"
        p = ",".join(f"{k}={v}" for k, v in opt.items() if k != "method")
        return f"split=watershed({p})"
    col = {"intensity": "Yogunluk", "filter": "Filtre", "segment": "Segmentasyon",
           "morph": "Morfoloji"}[key]
    return f"{key}={describe({key: opt})[col]}"


if __name__ == "__main__":
    run_all()
