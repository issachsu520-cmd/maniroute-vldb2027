"""Portable path configuration for ManiRoute (PVLDB Vol. 20 / VLDB 2027)."""

import os
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent
SRC_ROOT = PROJECT_ROOT / "src"
RESULTS_ROOT = PROJECT_ROOT / "results"
COLAB_ROOT = PROJECT_ROOT / "colab"
PAPER_ROOT = PROJECT_ROOT / "paper"
FIGURES_ROOT = PAPER_ROOT / "figures"
TABLES_ROOT = PAPER_ROOT / "tables"

CACHE_ROOT = Path(os.environ.get("MANIROUTE_CACHE_DIR", PROJECT_ROOT / "cache"))
DATASETS_ROOT = CACHE_ROOT / "datasets"
RAW_DOWNLOADS_ROOT = CACHE_ROOT / "raw_downloads"
HF_CACHE_ROOT = CACHE_ROOT / "hf_cache"
CHECKPOINTS_ROOT = CACHE_ROOT / "checkpoints"
INDEX_CACHE_ROOT = CACHE_ROOT / "indexes"

_LOCAL_DATA_ROOT = Path(os.environ.get("MANIROUTE_LOCAL_DATA_DIR", PROJECT_ROOT / "local_data"))
LOCAL_POI_DIR = Path(os.environ.get("MANIROUTE_LOCAL_POI_DIR", _LOCAL_DATA_ROOT / "poi"))
LOCAL_PATENTS_CSV = Path(os.environ.get("MANIROUTE_LOCAL_PATENTS_CSV", _LOCAL_DATA_ROOT / "patents_1985_2024.csv"))
LOCAL_ADMIN_ZIP = Path(os.environ.get("MANIROUTE_LOCAL_ADMIN_ZIP", _LOCAL_DATA_ROOT / "admin_boundaries_2025.zip"))
LOCAL_GLOBAL_CITIES_ZIP = Path(os.environ.get("MANIROUTE_GLOBAL_CITIES_2025_ZIP", _LOCAL_DATA_ROOT / "global_cities_2025.zip"))

LOCAL_TIANDITU_2026_ZIP = Path(os.environ.get("MANIROUTE_TIANDITU_2026_ZIP", _LOCAL_DATA_ROOT / "tianditu_2026.zip"))
LOCAL_JOBS_2026_DIR = Path(os.environ.get("MANIROUTE_JOBS_2026_DIR", _LOCAL_DATA_ROOT / "china_jobs_2024_2026"))
LOCAL_PATENTS_2025_XLSX = Path(os.environ.get("MANIROUTE_PATENTS_2025_XLSX", _LOCAL_DATA_ROOT / "china_patents_2025.xlsx"))
LOCAL_CMAB_2025_DIR = Path(os.environ.get("MANIROUTE_CMAB_2025_DIR", _LOCAL_DATA_ROOT / "china_cmab_2025"))
LOCAL_GLOBAL_CITIES_2026_ZIP = Path(os.environ.get("MANIROUTE_GLOBAL_CITIES_2026_ZIP", _LOCAL_DATA_ROOT / "global_cities_2026.zip"))

DEFAULT_SEED = 42
SEEDS = [42, 1024, 2027]

for _d in [
    SRC_ROOT / "maniroute",
    RESULTS_ROOT,
    COLAB_ROOT,
    PROJECT_ROOT / "scripts",
    PROJECT_ROOT / "tests",
    CACHE_ROOT,
    DATASETS_ROOT,
    RAW_DOWNLOADS_ROOT,
    HF_CACHE_ROOT,
    CHECKPOINTS_ROOT,
    INDEX_CACHE_ROOT,
]:
    _d.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_CACHE_ROOT))
os.environ.setdefault("HF_HUB_CACHE", str(HF_CACHE_ROOT / "hub"))
os.environ.setdefault("TRANSFORMERS_CACHE", str(HF_CACHE_ROOT / "transformers"))
os.environ.setdefault("TORCH_HOME", str(CACHE_ROOT / "torch_cache"))
