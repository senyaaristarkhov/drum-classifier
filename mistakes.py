import os
from dataclasses import dataclass

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, precision_recall_fscore_support
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import Features
from model import models

# Датасет с train/test: features.csv (старый split) или features_v2.csv (Sorted + Packs, разбиение по пакам)
DATASET = "features_v2.csv"
# Признаки: "clap" (эмбеддинги из clap_embeddings.csv) или "mfcc" (колонки f* самого датасета)
KIND = "clap"
# Сохранённые модели (train_models.py) берутся отсюда вместо обучения
MODELS_DIR = "models"

# Дополнительные тестовые наборы: название -> csv с признаками
EXTRA_TEST_SETS = {
    "Splice": "features_splice.csv",
}


@dataclass
class ModelResult:
    name: str
    accuracy: float
    mistakes: pd.DataFrame  # name, path, label, pred, confidence
    metrics: pd.DataFrame   # index: классы + "macro avg"; precision, recall, f1, support
    classes: list
    y_true: pd.Series
    y_pred: np.ndarray


def evaluate(dataset=DATASET, kind=KIND, progress=None):
    """Возвращает {название тестового набора: [ModelResult для каждой модели]}."""
    X = Features()
    available = X.available if kind == "clap" else (lambda df: df)

    df = available(pd.read_csv(dataset))
    train = df[df["split"] == "train"]

    test_sets = {"Свой test": df[df["split"] == "test"]}
    for set_name, path in EXTRA_TEST_SETS.items():
        if os.path.exists(path):
            test_sets[set_name] = available(pd.read_csv(path))

    results = {set_name: [] for set_name in test_sets}
    for name in models:
        model = _load_saved(name, dataset, kind)
        if model is None:
            if progress:
                progress(f"Обучение модели: {name} ({kind})...")
            model = make_pipeline(StandardScaler(), clone(models[name]))
            model.fit(X(train, kind), train["label"])
        for set_name, test in test_sets.items():
            test = test.reset_index(drop=True)
            results[set_name].append(_check(name, model, test, X(test, kind)))
    return results


def _load_saved(name, dataset, kind):
    """Модель из models/<name>.joblib, если она обучена на тех же признаках и только на train
    этого датасета (иначе «Свой test» был бы нечестным)."""
    path = os.path.join(MODELS_DIR, f"{name}.joblib")
    if not os.path.exists(path):
        return None
    bundle = joblib.load(path)
    if bundle["kind"] == kind and bundle["trained_on"].startswith(f"{dataset} (train,"):
        return bundle["model"]
    return None


def _check(name, model, test, X_test):
    y_test = test["label"]
    pred = model.predict(X_test)
    confidence = model.predict_proba(X_test).max(axis=1)

    wrong = pred != y_test
    mistakes = pd.DataFrame({
        "name": test["path"][wrong].map(os.path.basename),
        "path": test["path"][wrong],
        "label": y_test[wrong],
        "pred": pred[wrong],
        "confidence": confidence[wrong],
    }).sort_values("confidence", ascending=False).reset_index(drop=True)

    classes = list(model.classes_)
    p, r, f1, support = precision_recall_fscore_support(y_test, pred, labels=classes, zero_division=0)
    metrics = pd.DataFrame({"precision": p, "recall": r, "f1": f1, "support": support}, index=classes)
    present = metrics["support"] > 0  # классы, которых нет в наборе, не портят среднее
    metrics.loc["macro avg"] = [*metrics.loc[present, ["precision", "recall", "f1"]].mean(),
                                metrics["support"].sum()]

    return ModelResult(name, accuracy_score(y_test, pred), mistakes, metrics, classes, y_test, pred)
