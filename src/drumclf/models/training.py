from ..data import load_split
from ..data.split import data_hash
from ..features import FeatureStore, get_extractor
from . import registry
from .bundle import Bundle


def training_rows(store, all_data=False):
    """Rows of split.csv the model trains on: train (or everything) with computed features."""
    split = load_split()
    return store.available(split if all_data else split[split["split"] == "train"])


def train(name, features=None, all_data=False):
    store = FeatureStore(get_extractor(features))
    rows = training_rows(store, all_data)
    model = registry.build(name).fit(store(rows), rows["label"])
    return Bundle(model=model, name=name, extractor=store.extractor.spec(), all_data=all_data,
                  data_hash=data_hash(rows), n_samples=len(rows))
