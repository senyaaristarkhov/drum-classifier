"""Train/test from the pool: dedup, per-pack and per-class caps, test drawn from packs absent from train."""
import hashlib

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold


def remove_duplicates(df):
    """Removes files with the same md5: conflicting labels are dropped entirely, the rest are kept once."""
    n_labels = df.groupby("md5")["label"].nunique()
    conflict = n_labels[n_labels > 1].index
    return df[~df["md5"].isin(conflict)].drop_duplicates(subset="md5")


def cap(df, by, n, seed):
    """Random n samples from each group (or all, if fewer)."""
    return df.sample(frac=1, random_state=seed).groupby(by).head(n)


def cap_per_pack(df, per_pack, rare, seed):
    df = df.sample(frac=1, random_state=seed)
    rank = df.groupby(["pack", "label"]).cumcount()
    return df[rank < df["label"].map(rare).fillna(per_pack)]


def make_split(pool, exclude_md5, cfg):
    """cfg is the split section of config.yaml. exclude_md5 holds the external test files."""
    df = remove_duplicates(pool)
    df = df[~df["md5"].isin(exclude_md5)]
    df = cap_per_pack(df, cfg["per_pack"], cfg["per_pack_rare"], cfg["seed"]).reset_index(drop=True)

    folds = StratifiedGroupKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    train_idx, test_idx = next(folds.split(df, df["label"], df["pack"]))
    train = cap(df.iloc[train_idx], "label", cfg["train_max"], cfg["seed"]).assign(split="train")
    test = cap(df.iloc[test_idx], "label", cfg["test_max"], cfg["seed"]).assign(split="test")
    return pd.concat([train, test], ignore_index=True)


def data_hash(df):
    """Dataset fingerprint (md5 + class): shows whether a model was trained on the current data."""
    items = sorted(df["md5"] + ":" + df["label"])
    return hashlib.md5("\n".join(items).encode()).hexdigest()[:12]
