"""Zero-shot CLAP: the class is the nearest text prompt, no training. Audio embeddings come from the cache."""
import numpy as np
from sklearn.metrics import classification_report

from drumclf.data import TEST_SETS, load_test_sets
from drumclf.evaluation.metrics import scores
from drumclf.features import FeatureStore, get_extractor

# Prompts per class. Several may be given; their embeddings are averaged.
PROMPTS = {
    "Kick":       ["a kick drum"],
    "Snare":      ["a snare drum"],
    "Clap":       ["a clap"],
    "Tom":        ["a tom drum"],
    "HH":         ["a hi-hat"],
    "OH":         ["a open hat"],
    "Cymbal":     ["a cymbal like a crash or ride"],
    "Percussion": ["a percussion instrument, like a shaker or tambourine, or some other percussive sound"],
}


def normalize(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def main():
    clap = get_extractor("clap")
    store = FeatureStore(clap)
    text = normalize(np.stack([normalize(clap.embed_text(texts)).mean(axis=0) for texts in PROMPTS.values()]))
    labels = np.array(list(PROMPTS))

    for key, test in load_test_sets().items():
        test = store.available(test)
        pred = labels[(normalize(store(test)) @ text.T).argmax(axis=1)]
        acc, f1 = scores(test["label"], pred)
        print(f"\n===== {TEST_SETS[key]}: accuracy {acc:.3f}, macro F1 {f1:.3f} =====")
        print(classification_report(test["label"], pred, zero_division=0))


if __name__ == "__main__":
    main()
