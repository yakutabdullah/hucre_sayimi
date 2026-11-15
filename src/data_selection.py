"""Seed tabanlı, tekrarlanabilir veri seçimi (Bölüm 3).

Kurallar:
  1. Sequence 01'den rastgele 5 doğrulama karesi.
  2. Aynı sekanstan rastgele 10 geliştirme karesi; doğrulama kareleriyle
     çakışmaz ve her (geliştirme, doğrulama) çifti arasında en az MIN_GAP
     kare boşluk vardır:  |d - v| > MIN_GAP  (yani aralarında >= 5 kare).
  3. Sequence 02'den 3 rastgele başlangıç noktası, her birinden ardışık 5 kare.
  4. Test blokları çakışmaz; bloklar arasında en az MIN_GAP kare boşluk.
  5. Koşul sağlanmazsa aynı RNG akışından yeni çekiliş yapılır
     (deterministik tekrar prosedürü, deneme sayısı kaydedilir).

Bu dosya yalnızca dosya adlarını listeler; görüntü veya referans okumaz.
"""
import re
import numpy as np
import pandas as pd

from .config import (SEED, N_VAL, N_DEV, N_TEST_BLOCKS, TEST_BLOCK_LEN,
                     MIN_GAP, PROJECT_ROOT, data_root)

MAX_ATTEMPTS = 10_000


def list_frames(seq: str):
    files = sorted((data_root() / seq).glob("t*.tif"))
    idx = [int(re.findall(r"t(\d+)\.tif", f.name)[0]) for f in files]
    return idx, {i: f.name for i, f in zip(idx, files)}


def select_dev_val(frames, rng):
    frames = np.array(sorted(frames))
    for attempt in range(1, MAX_ATTEMPTS + 1):
        val = np.sort(rng.choice(frames, size=N_VAL, replace=False))
        allowed = [f for f in frames if np.all(np.abs(val - f) > MIN_GAP)]
        if len(allowed) >= N_DEV:
            dev = np.sort(rng.choice(allowed, size=N_DEV, replace=False))
            return dev.tolist(), val.tolist(), attempt
    raise RuntimeError("Geliştirme/doğrulama seçimi koşulları sağlanamadı")


def select_test_blocks(frames, rng):
    frames = sorted(frames)
    lo, hi = frames[0], frames[-1] - TEST_BLOCK_LEN + 1   # olası başlangıçlar
    starts_all = np.arange(lo, hi + 1)
    for attempt in range(1, MAX_ATTEMPTS + 1):
        starts = np.sort(rng.choice(starts_all, size=N_TEST_BLOCKS, replace=False))
        # blok i: [s, s+4]; sonraki blok en erken s+4+MIN_GAP+1'de başlayabilir
        ok = np.all(np.diff(starts) >= TEST_BLOCK_LEN + MIN_GAP)
        if ok:
            blocks = [list(range(s, s + TEST_BLOCK_LEN)) for s in starts]
            return blocks, attempt
    raise RuntimeError("Test blokları koşulları sağlanamadı")


def make_selection(save=True) -> pd.DataFrame:
    rng = np.random.default_rng(SEED)
    f01, names01 = list_frames("01")
    f02, names02 = list_frames("02")

    dev, val, att_dv = select_dev_val(f01, rng)
    blocks, att_t = select_test_blocks(f02, rng)

    rows = []
    for f in dev:
        rows.append(dict(group="development", sequence="01", frame=f,
                         filename=f"01/{names01[f]}", block="", seed=SEED, attempts=att_dv))
    for f in val:
        rows.append(dict(group="validation", sequence="01", frame=f,
                         filename=f"01/{names01[f]}", block="", seed=SEED, attempts=att_dv))
    for b, blk in enumerate(blocks, 1):
        for f in blk:
            rows.append(dict(group="test", sequence="02", frame=f,
                             filename=f"02/{names02[f]}", block=f"B{b}", seed=SEED, attempts=att_t))
    df = pd.DataFrame(rows)
    _check(df)
    if save:
        df.to_csv(PROJECT_ROOT / "selected_frames.csv", index=False)
    return df


def _check(df):
    dev = df[df.group == "development"].frame.values
    val = df[df.group == "validation"].frame.values
    assert len(dev) == N_DEV and len(val) == N_VAL
    assert not set(dev) & set(val)
    assert min(abs(d - v) for d in dev for v in val) > MIN_GAP
    t = df[df.group == "test"]
    assert len(t) == N_TEST_BLOCKS * TEST_BLOCK_LEN
    ends = t.groupby("block").frame.agg(["min", "max"]).sort_values("min").values
    for (s0, e0), (s1, e1) in zip(ends[:-1], ends[1:]):
        assert s1 - e0 - 1 >= MIN_GAP


def load_selection() -> pd.DataFrame:
    p = PROJECT_ROOT / "selected_frames.csv"
    return pd.read_csv(p, dtype={"sequence": str}) if p.exists() else make_selection()


if __name__ == "__main__":
    print(make_selection().to_string())
