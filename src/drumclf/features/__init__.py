"""Feature extractors. To add a feature type: subclass Extractor and add an entry to EXTRACTORS."""
from .. import config
from .base import Extractor
from .clap import ClapExtractor
from .mfcc import MfccExtractor
from .store import FeatureStore

EXTRACTORS = {cls.name: cls for cls in (ClapExtractor, MfccExtractor)}


def get_extractor(spec=None):
    """spec is a name (parameters from config.yaml; None means features.default) or a dict from a model."""
    if spec is None or isinstance(spec, str):
        cfg = config.load()["features"]
        name = spec or cfg["default"]
        return EXTRACTORS[name](**cfg["extractors"].get(name, {}))

    params = dict(spec)
    cls = EXTRACTORS[params.pop("name")]
    version = params.pop("version")
    if version != cls.version:
        raise ValueError(f"Модель обучена на {cls.name} v{version}, а код извлечения — v{cls.version}. "
                         "Переобучи модель.")
    return cls(**params)


__all__ = ["Extractor", "FeatureStore", "get_extractor", "EXTRACTORS"]
