"""Model file: the trained pipeline plus everything needed to apply it to new files."""
import warnings
from dataclasses import asdict, dataclass, field
from datetime import date
from pathlib import Path

import joblib
import sklearn

from .. import __version__, config

FORMAT = 2


@dataclass
class Bundle:
    model: object       # sklearn pipeline with predict_proba
    name: str           # name from config.yaml (rf, knn, ...)
    extractor: dict     # Extractor.spec()
    all_data: bool      # True: trained on train + test, so the "own" test set is not fair for it
    data_hash: str      # data_hash() of the training rows
    n_samples: int
    created: str = field(default_factory=lambda: date.today().isoformat())
    sklearn: str = sklearn.__version__
    drumclf: str = __version__

    @property
    def classes(self):
        return list(self.model.classes_)

    def describe(self):
        data = "train + test" if self.all_data else "train"
        return f"{self.name}, {self.extractor['name']}, {data} ({self.n_samples} сэмплов), {self.created}"


def path_for(name, all_data=False):
    return config.MODELS_DIR / f"{name}{'_full' if all_data else ''}.joblib"


def save(bundle, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"format": FORMAT, **asdict(bundle)}, path, compress=3)


def load(path):
    data = joblib.load(path)
    if data.pop("format", None) != FORMAT:
        raise ValueError(f"{path}: старый формат модели, переобучи её (drumclf train)")
    bundle = Bundle(**data)
    if bundle.sklearn != sklearn.__version__:
        warnings.warn(f"{path}: модель сохранена в sklearn {bundle.sklearn}, "
                      f"установлен {sklearn.__version__} — результат может отличаться")
    return bundle
