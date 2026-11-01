"""Кросс-валидация по пакам: N_FOLDS разбиений пула split_v2, паки не пересекаются
между train и test. Каждая модель также проверяется на Splice. Печатает среднее ± std."""
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedGroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import Features
from model import models

N_FOLDS = 6
EXCLUDE_PACK = "Swamps"  # Splice-пак с полевыми записями (лягушки, грязь) — считаем и без него


def everything(train):
    return train


def no_drum_machines(train):
    return train[~train["pack"].str.startswith("dm:")]


# Эксперименты: название -> (набор признаков, фильтр строк train-фолда)
EXPERIMENTS = {
    "mfcc":        ("mfcc", everything),
    "mfcc без DM": ("mfcc", no_drum_machines),
    "clap":        ("clap", everything),
}


def scores(y_true, pred):
    labels = sorted(set(y_true))  # только классы, которые есть в наборе
    return accuracy_score(y_true, pred), f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)


def main():
    X = Features()
    experiments = {k: v for k, v in EXPERIMENTS.items() if v[0] != "clap" or X.clap is not None}
    # Одни и те же строки для всех экспериментов, чтобы фолды совпадали
    pool = X.available(pd.read_csv("features_v2.csv")).reset_index(drop=True)
    splice = X.available(pd.read_csv("features_splice.csv"))
    rows = []

    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=0)
    for k, (train_idx, test_idx) in enumerate(folds.split(pool, pool["label"], pool["pack"])):
        test = pool.iloc[test_idx]
        for experiment, (kind, select) in experiments.items():
            train = select(pool.iloc[train_idx])
            for name, model in models.items():
                print(f"фолд {k + 1}/{N_FOLDS}: {experiment}, {name}...")
                m = make_pipeline(StandardScaler(), clone(model)).fit(X(train, kind), train["label"])
                cv_acc, cv_f1 = scores(test["label"], m.predict(X(test, kind)))
                sp_pred = m.predict(X(splice, kind))
                sp_acc, sp_f1 = scores(splice["label"], sp_pred)
                clean = (splice["pack"] != EXCLUDE_PACK).to_numpy()
                cl_acc, cl_f1 = scores(splice["label"][clean], sp_pred[clean])
                rows.append({"эксперимент": experiment, "модель": name, "CV acc": cv_acc, "CV F1": cv_f1,
                             "Splice acc": sp_acc, "Splice F1": sp_f1,
                             f"−{EXCLUDE_PACK} acc": cl_acc, f"−{EXCLUDE_PACK} F1": cl_f1})

    table = pd.DataFrame(rows).groupby(["модель", "эксперимент"], sort=True)
    mean, std = table.mean(), table.std()
    n_clean = (splice["pack"] != EXCLUDE_PACK).sum()
    print(f"\nПул: {len(pool)} сэмплов, Splice: {len(splice)}, без {EXCLUDE_PACK}: {n_clean}")
    print((mean.round(3).astype(str) + " ± " + std.round(3).astype(str)).to_string())


if __name__ == "__main__":
    main()
