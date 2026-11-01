"""Метрики. Средние считаются только по классам, которые есть в наборе (в Splice почти нет OH)."""
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support


def scores(y_true, pred):
    """-> (accuracy, macro F1)"""
    labels = sorted(set(y_true))
    return accuracy_score(y_true, pred), f1_score(y_true, pred, labels=labels, average="macro", zero_division=0)


def per_class(y_true, pred, classes):
    """-> DataFrame с индексом классы + "macro avg": precision, recall, f1, support."""
    p, r, f1, support = precision_recall_fscore_support(y_true, pred, labels=classes, zero_division=0)
    metrics = pd.DataFrame({"precision": p, "recall": r, "f1": f1, "support": support}, index=classes)
    present = metrics["support"] > 0
    metrics.loc["macro avg"] = [*metrics.loc[present, ["precision", "recall", "f1"]].mean(),
                                metrics["support"].sum()]
    return metrics
