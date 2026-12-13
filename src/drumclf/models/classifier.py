import numpy as np
import pandas as pd
from tqdm import tqdm

from ..features import get_extractor
from . import bundle as bundles


class Classifier:
    """A trained model plus its preprocessing. Single entry point for classify, the GUI, an API, etc.

        clf = Classifier.load("artifacts/models/rf_full.joblib")
        result, errors = clf.predict_files(["kick.wav", ...])
    """

    def __init__(self, bundle):
        self.bundle = bundle
        self.extractor = get_extractor(bundle.extractor)

    @classmethod
    def load(cls, path):
        return cls(bundles.load(path))

    @property
    def classes(self):
        return self.bundle.classes

    def predict(self, X):
        """X is a feature matrix. -> DataFrame: pred, confidence, p_<class>..."""
        proba = self.bundle.model.predict_proba(X)
        result = pd.DataFrame(proba, columns=[f"p_{c}" for c in self.classes])
        result.insert(0, "pred", np.array(self.classes)[proba.argmax(axis=1)])
        result.insert(1, "confidence", proba.max(axis=1))
        return result

    def predict_files(self, paths, progress=False):
        """-> (DataFrame of path, pred, confidence, p_*; {path: error} for unreadable files)"""
        ok, features, errors = [], [], {}
        for path in tqdm(paths, desc=self.extractor.name, disable=not progress):
            try:
                features.append(self.extractor(path))
                ok.append(str(path))
            except Exception as e:
                errors[str(path)] = str(e)
        if not ok:
            return pd.DataFrame(columns=["path", "pred", "confidence"]), errors
        result = self.predict(np.stack(features))
        result.insert(0, "path", ok)
        return result, errors
