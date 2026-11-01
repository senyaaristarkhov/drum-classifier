"""Экстракторы признаков. Новый тип признаков: класс-наследник Extractor + строка в EXTRACTORS."""
from .. import config
from .base import Extractor
from .clap import ClapExtractor
from .mfcc import MfccExtractor
from .store import FeatureStore

EXTRACTORS = {cls.name: cls for cls in (ClapExtractor, MfccExtractor)}


def get_extractor(spec=None):
    """spec — имя (параметры из config.yaml; None — features.default) или словарь из модели."""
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
