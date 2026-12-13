# drumclf

Drum one-shot classifier: **Kick, Snare, Clap, Tom, HH, OH, Cymbal, Percussion**.
Features are CLAP embeddings (`laion/clap-htsat-unfused`) with a sklearn model on top (random forest by default).

| model (clap) | own test acc | own test macro F1 | Splice (external) acc | Splice macro F1 |
|---|---|---|---|---|
| logreg | 0.822 | 0.804 | 0.685 | 0.524 |
| knn | 0.832 | 0.818 | 0.715 | 0.519 |
| rf | 0.852 | 0.835 | 0.805 | 0.567 |

Pack-wise cross-validation, rf: accuracy 0.84 ± 0.03, macro F1 0.82 ± 0.04.

Splice macro F1 is low mostly because the set is small (410 samples) and has almost no Cymbal, Tom and OH,
so a few mistakes in those classes pull the average down.

## Installation

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
```

For GPU, torch is installed separately; the command is in `requirements.txt`.

## Classifying new samples

```
drumclf classify "D:\new samples"                                  # table + classified.csv
drumclf classify "D:\new samples" --sort "D:\sorted" --min-conf 0.4   # copy into class folders
drumclf classify "D:\new samples" --sort "D:\sorted" --move           # move instead of copy
```

Low-confidence samples (< `--min-conf`) go to `_unsure`. The default model is `classify.model` in `config.yaml`
(`rf_full`, trained on all data); use `--model path.joblib` for another one.

From code:

```python
from drumclf.models import Classifier

clf = Classifier.load("artifacts/models/rf_full.joblib")
result, errors = clf.predict_files(["kick.wav", "snare.wav"])  # path, pred, confidence, p_<class>
```

## Training from scratch

```
drumclf scan        # libraries from config.yaml -> data/pool.csv, data/splice.csv
drumclf split       # pack-wise train/test -> data/split.csv
drumclf features    # CLAP embeddings cached in data/features/ (slow only the first time)
drumclf train       # train models -> artifacts/models/<name>.joblib
drumclf eval        # predictions on test and Splice -> artifacts/eval/
drumclf gui         # browse mistakes
drumclf train rf knn --all-data   # final models on all data -> <name>_full.joblib
```

`drumclf cv` runs pack-wise cross-validation (experiments are defined in `src/drumclf/evaluation/cv.py`);
the full per-fold table is saved to `artifacts/eval/cv_<date>.csv`.

After changing the data or the split, rerun `train` and `eval`: `eval` skips models trained on a different
train set (checked via a data fingerprint) so that the own test set stays fair.

## How it works

```
config.yaml                library paths, split limits, feature parameters, models
src/drumclf/
  labels.py                path-based labeling (Sorted, packs, Drum Machines)
  data/sources.py          library scanning, cached md5
  data/split.py            deduplication, per-pack/per-class caps, test from separate packs
  features/                extractors (clap, mfcc) and an md5-keyed feature cache
  models/registry.py       models from config.yaml
  models/bundle.py         model file format (model + feature parameters + data fingerprint)
  models/classifier.py     Classifier: single entry point for applying a model
  evaluation/              metrics, eval, cross-validation
  gui/                     tkinter mistake browser (reads artifacts/eval)
  organize.py              sorting files into class folders
  cli.py                   the drumclf command
experiments/               one-off experiments (zero-shot CLAP)
tests/                     pytest: labeling, split, models
```

**Data.** The source is a personal sample library; labels come from folder and file names, not manual tagging.
`pool` holds every labeled sample from Sorted, Packs and Drum Machines (about 40k files from 277 packs;
hi-hats from Drum Machines are skipped because they are poorly labeled). `split` caps how many samples of one
class can come from one pack and puts only packs absent from train into test (about 12k samples: 10k train,
2k test). Otherwise near-identical samples from one pack end up on both sides and accuracy is inflated.
Splice (410 samples from 24 packs) is an external test set and is never used for training.

### Extending

- **New model**: add an entry to `models` in `config.yaml`; `train`, `eval`, `cv` and the GUI pick it up automatically.
- **New features**: subclass `Extractor` in `features/`, add an entry to `EXTRACTORS`
  and parameters to `config.yaml`. If the extraction code changes, bump `version`: old models
  will refuse to load and the cache will be recomputed.
- **New sample library**: add its path to `config.yaml` and a scanner to `data/sources.py`.
- **Labeling bug**: add an example to `tests/test_labels.py`, then fix `labels.py`.

## Tests

```
pytest
```
