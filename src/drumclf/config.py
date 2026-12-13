"""Settings: config.yaml and the project data layout."""
import os
from functools import lru_cache
from pathlib import Path

import yaml

ROOT = Path(os.environ.get("DRUMCLF_ROOT", Path(__file__).resolve().parents[2]))

DATA = ROOT / "data"
POOL = DATA / "pool.csv"            # all labeled library samples (drumclf scan)
SPLICE = DATA / "splice.csv"        # external test set (drumclf scan)
SPLIT = DATA / "split.csv"          # train/test from the pool (drumclf split)
MD5_CACHE = DATA / "md5_cache.csv"  # md5 keyed by (path, size, mtime)
FEATURES_DIR = DATA / "features"    # feature cache, parquet keyed by md5

ARTIFACTS = ROOT / "artifacts"
MODELS_DIR = ARTIFACTS / "models"
EVAL_DIR = ARTIFACTS / "eval"


@lru_cache
def load():
    with open(ROOT / "config.yaml", encoding="utf-8") as f:
        return yaml.safe_load(f)
