"""Models from the models section of config.yaml."""
import importlib

from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from .. import config


def names():
    return list(config.load()["models"])


def build(name):
    """An untrained StandardScaler + model pipeline."""
    spec = config.load()["models"][name]
    module, cls = spec["class"].rsplit(".", 1)
    estimator = getattr(importlib.import_module(module), cls)(**spec.get("params", {}))
    return make_pipeline(StandardScaler(), estimator)
