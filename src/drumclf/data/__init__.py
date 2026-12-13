"""Prepared data tables: path, label, md5, pack (+ split)."""
import pandas as pd

from .. import config

# Test sets: key (folder name in artifacts/eval) -> human-readable name
TEST_SETS = {"own": "Свой test", "splice": "Splice"}


def load_split():
    return pd.read_csv(config.SPLIT)


def load_test_sets():
    split = load_split()
    sets = {"own": split[split["split"] == "test"]}
    if config.SPLICE.exists():
        sets["splice"] = pd.read_csv(config.SPLICE)
    return {k: df.reset_index(drop=True) for k, df in sets.items()}
