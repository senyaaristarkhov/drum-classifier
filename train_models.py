"""Обучает выбранные модели на CLAP-эмбеддингах и сохраняет их в models/<name>.joblib."""
import os
from datetime import date

import joblib
import pandas as pd
import sklearn
from sklearn.base import clone
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from features import Features
from model import models

SAVE = ["rf", "knn"]
DATASET = "features_v2.csv"
KIND = "clap"
ALL_DATA = True  # True — учить на train + test (итоговая модель, models/<name>_full.joblib), False — только train
OUT_DIR = "models"
CLAP_MODEL = "laion/clap-htsat-unfused"  # тот же, что в extract_clap.py (там он грузится при импорте)


def main():
    X = Features()
    df = X.available(pd.read_csv(DATASET))
    train = df if ALL_DATA else df[df["split"] == "train"]
    os.makedirs(OUT_DIR, exist_ok=True)

    for name in SAVE:
        print(f"Обучение {name} на {len(train)} сэмплах...")
        pipeline = make_pipeline(StandardScaler(), clone(models[name]))
        pipeline.fit(X(train, KIND), train["label"])

        # train-only модели не перезаписываются: GUI оценивает по ним «Свой test»
        path = os.path.join(OUT_DIR, f"{name}_full.joblib" if ALL_DATA else f"{name}.joblib")
        joblib.dump({
            "model": pipeline,
            "kind": KIND,
            "clap_model": CLAP_MODEL,
            "classes": list(pipeline.classes_),
            "trained_on": f"{DATASET} ({'train+test' if ALL_DATA else 'train'}, {len(train)} сэмплов)",
            "date": date.today().isoformat(),
            "sklearn": sklearn.__version__,
        }, path, compress=3)
        print(f"  -> {path} ({os.path.getsize(path) / 1e6:.1f} МБ)")


if __name__ == "__main__":
    main()
