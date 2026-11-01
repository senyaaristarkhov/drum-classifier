# drumclf

Классификатор драм-ваншотов: **Kick, Snare, Clap, Tom, HH, OH, Cymbal, Percussion**.
Признаки — эмбеддинги CLAP (`laion/clap-htsat-unfused`), поверх них sklearn-модель (по умолчанию random forest).

| модель (clap) | свой test | Splice (внешний) |
|---|---|---|
| logreg | 0.822 | 0.685 |
| knn | 0.832 | 0.715 |
| rf | 0.852 | 0.805 |

Кросс-валидация по пакам, rf: 0.84 ± 0.02.

## Установка

```
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt
.venv\Scripts\pip install -e .
```

Для GPU torch ставится отдельно, команда — в `requirements.txt`.

## Классификация новых сэмплов

```
drumclf classify "D:\новые сэмплы"                                  # таблица + classified.csv
drumclf classify "D:\новые сэмплы" --sort "D:\разобрано" --min-conf 0.4   # копировать по папкам классов
drumclf classify "D:\новые сэмплы" --sort "D:\разобрано" --move     # перемещать
```

Неуверенные (< `--min-conf`) попадают в `_unsure`. Модель по умолчанию — `classify.model` в `config.yaml`
(`rf_full`, обучена на всех данных); другая — `--model путь.joblib`.

Из кода:

```python
from drumclf.models import Classifier

clf = Classifier.load("artifacts/models/rf_full.joblib")
result, errors = clf.predict_files(["kick.wav", "snare.wav"])  # path, pred, confidence, p_<класс>
```

## Обучение с нуля

```
drumclf scan        # библиотеки из config.yaml -> data/pool.csv, data/splice.csv
drumclf split       # train/test по пакам -> data/split.csv
drumclf features    # CLAP-эмбеддинги в кэш data/features/ (долго только в первый раз)
drumclf train       # train-модели -> artifacts/models/<имя>.joblib
drumclf eval        # предсказания на test и Splice -> artifacts/eval/
drumclf gui         # просмотр ошибок
drumclf train rf knn --all-data   # итоговые модели на всех данных -> <имя>_full.joblib
```

`drumclf cv` — кросс-валидация по пакам (эксперименты — в `src/drumclf/evaluation/cv.py`),
полная таблица фолдов сохраняется в `artifacts/eval/cv_<дата>.csv`.

После изменения данных или split перезапусти `train` и `eval`: `eval` пропускает модели,
обученные на другом train (проверка по отпечатку данных), чтобы «Свой test» оставался честным.

## Как устроено

```
config.yaml                пути к библиотекам, лимиты split, параметры признаков, модели
src/drumclf/
  labels.py                разметка по пути (Sorted, паки, Drum Machines)
  data/sources.py          сканирование библиотек, md5 с кэшем
  data/split.py            дедупликация, лимиты на пак/класс, test из отдельных паков
  features/                экстракторы (clap, mfcc) и кэш признаков по md5
  models/registry.py       модели из config.yaml
  models/bundle.py         формат файла модели (модель + параметры признаков + отпечаток данных)
  models/classifier.py     Classifier — единая точка входа для применения модели
  evaluation/              метрики, eval, кросс-валидация
  gui/                     tkinter-просмотрщик ошибок (читает artifacts/eval)
  organize.py              раскладка файлов по папкам классов
  cli.py                   команда drumclf
experiments/               разовые эксперименты (zero-shot CLAP)
tests/                     pytest: разметка, split, модели
```

**Данные.** `pool` — все размеченные сэмплы из Sorted, Packs и Drum Machines (хэты из Drum Machines
не берутся — плохо подписаны). `split` ограничивает число сэмплов одного класса из одного пака
и кладёт в test только паки, которых нет в train, — иначе почти одинаковые сэмплы одного пака
попадают и туда, и туда, и точность завышается. Splice — внешний тест, в обучение не попадает.

### Расширение

- **Новая модель** — строка в `models` в `config.yaml`; `train`, `eval`, `cv`, GUI подхватят её сами.
- **Новые признаки** — класс-наследник `Extractor` в `features/` + строка в `EXTRACTORS`
  и параметры в `config.yaml`. Если меняется код извлечения — увеличь `version`: старые модели
  откажутся загружаться, а кэш посчитается заново.
- **Новая библиотека сэмплов** — путь в `config.yaml` и сканер в `data/sources.py`.
- **Ошибка разметки** — пример в `tests/test_labels.py`, потом правка в `labels.py`.

## Тесты

```
pytest
```
