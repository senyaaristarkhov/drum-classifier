"""Pack-wise cross-validation: n_folds splits of the whole split.csv, packs never overlap between
train and test. Each model is also evaluated on Splice (in full and without exclude_pack)."""
from datetime import datetime

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from .. import config
from ..data import load_split, load_test_sets
from ..features import FeatureStore, get_extractor
from ..models import registry
from .metrics import scores


def everything(train):
    return train


def no_drum_machines(train):
    return train[~train["pack"].str.startswith("dm:")]


# Experiments: name -> (features, row filter for the train fold)
EXPERIMENTS = {
    "mfcc":        ("mfcc", everything),
    "mfcc без DM": ("mfcc", no_drum_machines),
    "clap":        ("clap", everything),
}


def run(experiments=None, names=None, log=print):
    """-> mean ± std table by model and experiment; the full per-fold table is written to artifacts/eval."""
    cfg = config.load()["cv"]
    experiments = {k: EXPERIMENTS[k] for k in experiments or EXPERIMENTS}
    names = names or registry.names()
    stores = {kind: FeatureStore(get_extractor(kind)) for kind, _ in experiments.values()}

    # Same rows in every experiment so the folds match
    pool, splice = load_split(), load_test_sets().get("splice")
    for store in stores.values():
        pool = store.available(pool)
        splice = store.available(splice) if splice is not None else None
    pool = pool.reset_index(drop=True)

    rows = []
    folds = StratifiedGroupKFold(n_splits=cfg["n_folds"], shuffle=True, random_state=cfg["seed"])
    for k, (train_idx, test_idx) in enumerate(folds.split(pool, pool["label"], pool["pack"])):
        test = pool.iloc[test_idx]
        for experiment, (kind, select) in experiments.items():
            X, train = stores[kind], select(pool.iloc[train_idx])
            for name in names:
                log(f"фолд {k + 1}/{cfg['n_folds']}: {experiment}, {name}...")
                model = registry.build(name).fit(X(train), train["label"])
                row = {"фолд": k + 1, "эксперимент": experiment, "модель": name}
                row["CV acc"], row["CV F1"] = scores(test["label"], model.predict(X(test)))
                if splice is not None:
                    pred = model.predict(X(splice))
                    clean = (splice["pack"] != cfg["exclude_pack"]).to_numpy()
                    row["Splice acc"], row["Splice F1"] = scores(splice["label"], pred)
                    row[f"−{cfg['exclude_pack']} acc"], row[f"−{cfg['exclude_pack']} F1"] = \
                        scores(splice["label"][clean], pred[clean])
                rows.append(row)

    folds_table = pd.DataFrame(rows)
    config.EVAL_DIR.mkdir(parents=True, exist_ok=True)
    folds_table.to_csv(config.EVAL_DIR / f"cv_{datetime.now():%Y-%m-%d_%H%M}.csv", index=False)

    grouped = folds_table.drop(columns="фолд").groupby(["модель", "эксперимент"])
    mean, std = grouped.mean(), grouped.std()
    return mean.round(3).astype(str) + " ± " + std.round(3).astype(str)
