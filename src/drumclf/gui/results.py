"""Результаты моделей для GUI: читаются из artifacts/eval (их пишет drumclf eval)."""
import os
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .. import config
from ..data import TEST_SETS
from ..evaluation.metrics import per_class
from ..labels import CLASSES
from ..models import registry


@dataclass
class ModelResult:
    name: str
    accuracy: float
    mistakes: pd.DataFrame  # name, path, label, pred, confidence
    metrics: pd.DataFrame   # index: классы + "macro avg"; precision, recall, f1, support
    classes: list
    y_true: pd.Series
    y_pred: np.ndarray


def from_predictions(name, df):
    wrong = df["pred"] != df["label"]
    mistakes = (df.loc[wrong, ["path", "label", "pred", "confidence"]]
                .assign(name=lambda d: d["path"].map(os.path.basename))
                .sort_values("confidence", ascending=False).reset_index(drop=True))
    return ModelResult(name, float((~wrong).mean()), mistakes, per_class(df["label"], df["pred"], CLASSES),
                       CLASSES, df["label"], df["pred"].to_numpy())


def load_results():
    """-> {название набора: [ModelResult]}; модели в порядке config.yaml, незнакомые — в конце."""
    order = {name: i for i, name in enumerate(registry.names())}
    results = {}
    for key, title in TEST_SETS.items():
        files = sorted((config.EVAL_DIR / key).glob("*.parquet"),
                       key=lambda f: (order.get(f.stem, len(order)), f.stem))
        if files:
            results[title] = [from_predictions(f.stem, pd.read_parquet(f)) for f in files]
    return results
