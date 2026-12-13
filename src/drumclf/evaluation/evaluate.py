"""Runs saved train models on the test sets. Predictions are written to
artifacts/eval/<set>/<model>.parquet, which the GUI reads."""
import pandas as pd

from .. import config
from ..data import TEST_SETS, load_test_sets
from ..data.split import data_hash
from ..features import FeatureStore
from ..models import Classifier, bundle as bundles, registry
from ..models.training import training_rows
from .metrics import scores

INFO_COLUMNS = ["path", "md5", "pack", "label"]


def predictions_path(test_set, model):
    return config.EVAL_DIR / test_set / f"{model}.parquet"


def run(names=None):
    """-> (summary table, {model: why it was skipped})"""
    test_sets = load_test_sets()
    summary, skipped = [], {}
    for name in names or registry.names():
        path = bundles.path_for(name)
        if not path.exists():
            skipped[name] = "нет сохранённой модели — drumclf train"
            continue
        clf = Classifier.load(path)
        store = FeatureStore(clf.extractor)
        # Otherwise the "own" test set could have leaked into training, or the model is from another split
        if clf.bundle.all_data or clf.bundle.data_hash != data_hash(training_rows(store)):
            skipped[name] = "обучена не на текущем train — drumclf train"
            continue

        for key, test in test_sets.items():
            test = store.available(test).reset_index(drop=True)
            result = pd.concat([test[INFO_COLUMNS], clf.predict(store(test))], axis=1)
            out = predictions_path(key, name)
            out.parent.mkdir(parents=True, exist_ok=True)
            result.to_parquet(out)
            acc, f1 = scores(result["label"], result["pred"])
            summary.append({"набор": TEST_SETS[key], "модель": name, "accuracy": acc, "macro F1": f1,
                            "N": len(result)})

    table = pd.DataFrame(summary)
    if len(table):
        table.to_csv(config.EVAL_DIR / "summary.csv", index=False)
    return table, skipped
