import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, classification_report
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from model import models

EXCLUDE_PACK = "Swamps"  # пак с полевыми записями (лягушки, грязь) — сильно отличается от обычных драмов


def main():
    df = pd.read_csv("features.csv")
    splice = pd.read_csv("features_splice.csv")
    features_columns = [c for c in df.columns if c.startswith('f')]
    train = df[df["split"] == "train"]
    no_swamps = splice["pack"] != EXCLUDE_PACK

    result = {}
    for name, model in models.items():
        model = make_pipeline(StandardScaler(), clone(model))
        model.fit(train[features_columns], train["label"])
        pred = model.predict(splice[features_columns])

        acc = accuracy_score(splice["label"], pred)
        acc_clean = accuracy_score(splice["label"][no_swamps], pred[no_swamps])
        result[name] = (acc, acc_clean)

        print(f"\n===== {name}: accuracy = {acc:.3f} (без {EXCLUDE_PACK}: {acc_clean:.3f}) =====")
        print(classification_report(splice["label"], pred, zero_division=0))

    print(f"\nИтог на Splice ({len(splice)} сэмплов, без {EXCLUDE_PACK}: {no_swamps.sum()}):")
    for name, (acc, acc_clean) in result.items():
        print(f"{name:8s} {acc:.3f}   {acc_clean:.3f}")


if __name__ == "__main__":
    main()
