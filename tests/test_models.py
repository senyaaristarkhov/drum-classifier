"""Bundle, Classifier and FeatureStore on a dummy extractor, without CLAP or real files."""
import numpy as np
import pandas as pd
import pytest

from drumclf import config, features
from drumclf.features import Extractor, FeatureStore, get_extractor
from drumclf.models import Bundle, Classifier, bundle as bundles, registry
from drumclf.organize import organize

CLASSES = ["Kick", "Snare"]


class FakeExtractor(Extractor):
    """The feature is the class index from the file name plus noise, so the model learns easily."""
    name = "fake"

    def __init__(self, scale=1.0):
        self.scale = scale

    def params(self):
        return {"scale": self.scale}

    def __call__(self, path):
        if "broken" in str(path):
            raise ValueError("не читается")
        label = next(i for i, c in enumerate(CLASSES) if c.lower() in str(path).lower())
        rng = np.random.default_rng(abs(hash(str(path))) % 2**32)
        return np.array([label * self.scale, *rng.normal(0, 0.1, 3)])


@pytest.fixture(autouse=True)
def fake_extractor(monkeypatch, tmp_path):
    monkeypatch.setitem(features.EXTRACTORS, "fake", FakeExtractor)
    monkeypatch.setattr(config, "FEATURES_DIR", tmp_path / "features")


def trained_bundle():
    ex = FakeExtractor()
    paths = [f"{c}_{i}.wav" for c in CLASSES for i in range(20)]
    X = np.stack([ex(p) for p in paths])
    y = [p.split("_")[0] for p in paths]
    model = registry.build("logreg").fit(X, y)
    return Bundle(model=model, name="logreg", extractor=ex.spec(), all_data=False,
                  data_hash="test", n_samples=len(paths))


def test_bundle_roundtrip(tmp_path):
    path = tmp_path / "m.joblib"
    bundles.save(trained_bundle(), path)
    loaded = bundles.load(path)
    assert loaded.classes == CLASSES
    assert loaded.extractor == {"name": "fake", "version": 1, "scale": 1.0}


def test_classifier_predict_files():
    clf = Classifier(trained_bundle())
    result, errors = clf.predict_files(["new_kick.wav", "new_snare.wav", "broken_kick.wav"])
    assert list(result["pred"]) == ["Kick", "Snare"]
    assert list(errors) == ["broken_kick.wav"]
    assert np.allclose(result[["p_Kick", "p_Snare"]].sum(axis=1), 1)
    assert (result["confidence"] == result[["p_Kick", "p_Snare"]].max(axis=1)).all()


def test_classifier_rejects_other_extractor_version():
    bundle = trained_bundle()
    bundle.extractor = {**bundle.extractor, "version": 99}
    with pytest.raises(ValueError, match="Переобучи"):
        Classifier(bundle)


def test_extractor_key_depends_on_params():
    assert FakeExtractor(1.0).key() != FakeExtractor(2.0).key()
    assert get_extractor({"name": "fake", "version": 1, "scale": 2.0}).scale == 2.0


def test_feature_store_caches():
    df = pd.DataFrame({"path": ["a_kick.wav", "b_snare.wav", "broken_kick.wav"], "md5": ["a", "b", "c"]})
    store = FeatureStore(FakeExtractor())
    errors = store.update(df)
    assert list(errors) == ["broken_kick.wav"]
    assert list(store.available(df)["md5"]) == ["a", "b"]

    reopened = FeatureStore(FakeExtractor())
    assert reopened(df.head(2)).shape == (2, 4)
    assert reopened.update(df.head(2)) == {}  # everything is already cached


def test_organize(tmp_path):
    src = tmp_path / "in"
    src.mkdir()
    for name in ("a.wav", "b.wav"):
        (src / name).write_bytes(b"x")
    result = pd.DataFrame({"path": [str(src / "a.wav"), str(src / "b.wav")],
                           "pred": ["Kick", "Snare"], "confidence": [0.9, 0.2]})
    organize(result, tmp_path / "out", min_conf=0.5)
    organize(result.head(1), tmp_path / "out")  # second run must not overwrite
    out = sorted(p.relative_to(tmp_path / "out").as_posix() for p in (tmp_path / "out").rglob("*.wav"))
    assert out == ["Kick/a.wav", "Kick/a_1.wav", "_unsure/b.wav"]
