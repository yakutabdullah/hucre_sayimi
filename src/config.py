"""Proje genel ayarları: yollar, seed ve veri grubu tanımları."""
import os
from pathlib import Path

# Öğrenci no: 264309003 -> son 5 hane 09003 -> 9003 + 2026
STUDENT_LAST5 = 9003
SEED = STUDENT_LAST5 + 2026  # = 11029

PROJECT_ROOT = Path(__file__).resolve().parents[1]
RESULTS_DIR = PROJECT_ROOT / "results"
FIG_DIR = PROJECT_ROOT / "figures"          # GitHub'a yüklenmez (.gitignore)
FIG_PUBLIC_DIR = PROJECT_ROOT / "figures_public"  # yalnızca grafik, veri görüntüsü içermez

# Veri seti konumu: DATA_ROOT ortam değişkeni veya aşağıdaki adaylardan ilki
_CANDIDATES = [
    os.environ.get("DATA_ROOT", ""),
    str(PROJECT_ROOT / "data" / "Fluo-N2DH-GOWT1"),
    str(PROJECT_ROOT.parent / "Fluo-N2DH-GOWT1"),
    "/content/data/Fluo-N2DH-GOWT1",  # Google Colab
]


def data_root() -> Path:
    for c in _CANDIDATES:
        if c and (Path(c) / "01").is_dir() and (Path(c) / "02").is_dir():
            return Path(c)
    raise FileNotFoundError(
        "Fluo-N2DH-GOWT1 bulunamadı. Arşivi "
        "https://data.celltrackingchallenge.net/training-datasets/Fluo-N2DH-GOWT1.zip "
        "adresinden indirip data/ klasörüne açın veya DATA_ROOT ortam değişkenini ayarlayın.")


N_VAL = 5          # Sequence 01
N_DEV = 10         # Sequence 01
N_TEST_BLOCKS = 3  # Sequence 02
TEST_BLOCK_LEN = 5
MIN_GAP = 5        # gruplar/bloklar arasında en az 5 karelik boşluk (aradaki kare sayısı)

for d in (RESULTS_DIR, FIG_DIR, FIG_PUBLIC_DIR):
    d.mkdir(parents=True, exist_ok=True)
