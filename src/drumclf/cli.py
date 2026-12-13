"""drumclf command line.

Preparation and training:  scan -> split -> features -> train -> eval
Other:                     cv, classify, gui
"""
import argparse
import os
import sys

import pandas as pd

from . import config


def cmd_scan(args):
    from .data.sources import scan_library

    pool, splice = scan_library()
    config.DATA.mkdir(exist_ok=True)
    pool.to_csv(config.POOL, index=False)
    splice.to_csv(config.SPLICE, index=False)
    print(f"Пул: {len(pool)} -> {config.POOL}")
    print(pool.groupby([pool["pack"].str.split(":").str[0], "label"]).size().unstack(fill_value=0))
    print(f"\nSplice: {len(splice)} -> {config.SPLICE}")
    print(splice["label"].value_counts().to_string())


def cmd_split(args):
    from .data.split import make_split

    pool = pd.read_csv(config.POOL)
    exclude = set(pd.read_csv(config.SPLICE)["md5"]) if config.SPLICE.exists() else set()
    split = make_split(pool, exclude, config.load()["split"])
    split.to_csv(config.SPLIT, index=False)
    print(f"{len(split)} сэмплов -> {config.SPLIT}")
    print(split.groupby(["label", "split"]).size().unstack())
    print(split.groupby("split")["pack"].nunique().rename("паков").to_string())


def cmd_features(args):
    from .data import load_test_sets, load_split
    from .features import FeatureStore, get_extractor

    rows = pd.concat([load_split(), *load_test_sets().values()])
    for name in args.extractors:
        store = FeatureStore(get_extractor(name))
        errors = store.update(rows)
        for path, error in errors.items():
            print(f"Ошибка: {path}: {error}")
        print(f"{name}: {len(store.table)} в кэше, ошибок: {len(errors)} -> {store.path}")


def cmd_train(args):
    from .models import bundle as bundles
    from .models.training import train

    for name in args.models:
        print(f"Обучение {name}...")
        bundle = train(name, args.features, args.all_data)
        path = bundles.path_for(name, args.all_data)
        bundles.save(bundle, path)
        print(f"  {bundle.describe()} -> {path}")


def cmd_eval(args):
    from .evaluation.evaluate import run

    table, skipped = run(args.models)
    for name, reason in skipped.items():
        print(f"Пропущена {name}: {reason}")
    if len(table):
        print(table.round(3).to_string(index=False))


def cmd_cv(args):
    from .evaluation.cv import run

    print(run(args.experiments, args.models).to_string())


def cmd_classify(args):
    from .models import Classifier
    from .models.bundle import path_for
    from .organize import find_audio, organize

    files = list(find_audio(args.paths))
    if not files:
        sys.exit("Аудиофайлы не найдены")
    clf = Classifier.load(args.model or path_for(config.load()["classify"]["model"]))
    print(f"Модель: {clf.bundle.describe()}")

    result, errors = clf.predict_files(files, progress=True)
    for path, error in errors.items():
        print(f"Ошибка: {path}: {error}")
    result = result[["path", "pred", "confidence"]].round({"confidence": 3})
    result.to_csv(args.out, index=False, encoding="utf-8-sig")

    pd.set_option("display.max_colwidth", 70)
    print(result.assign(path=result["path"].map(os.path.basename)).to_string(index=False))
    print(f"\nВсего: {len(result)}, ошибок чтения: {len(errors)} -> {args.out}")
    print(result["pred"].value_counts().to_string())

    if args.sort:
        organize(result, args.sort, args.move, args.min_conf)
        print(f"{'Перемещено' if args.move else 'Скопировано'} в {args.sort}")


def cmd_gui(args):
    from .gui.app import App

    App().mainloop()


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):  # the Windows console defaults to cp1252
        stream.reconfigure(encoding="utf-8")
    from .models.registry import names as model_names

    parser = argparse.ArgumentParser(prog="drumclf", description="Классификатор драм-сэмплов")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("scan", help="просканировать библиотеки -> data/pool.csv, data/splice.csv") \
        .set_defaults(func=cmd_scan)
    sub.add_parser("split", help="собрать train/test -> data/split.csv").set_defaults(func=cmd_split)

    p = sub.add_parser("features", help="досчитать признаки в кэш")
    p.set_defaults(func=cmd_features)
    p.add_argument("extractors", nargs="*", default=[config.load()["features"]["default"]])

    p = sub.add_parser("train", help="обучить модели -> artifacts/models")
    p.set_defaults(func=cmd_train)
    p.add_argument("models", nargs="*", default=model_names())
    p.add_argument("--features", help="clap / mfcc (по умолчанию из config.yaml)")
    p.add_argument("--all-data", action="store_true",
                   help="учить на train + test (итоговая модель, <имя>_full.joblib)")

    p = sub.add_parser("eval", help="прогнать train-модели по тестовым наборам -> artifacts/eval")
    p.set_defaults(func=cmd_eval)
    p.add_argument("models", nargs="*")

    p = sub.add_parser("cv", help="кросс-валидация по пакам")
    p.set_defaults(func=cmd_cv)
    p.add_argument("--experiments", nargs="*")
    p.add_argument("--models", nargs="*")

    p = sub.add_parser("classify", help="классифицировать новые сэмплы")
    p.set_defaults(func=cmd_classify)
    p.add_argument("paths", nargs="+", help="файлы или папки (рекурсивно)")
    p.add_argument("--model", help="путь к .joblib (по умолчанию classify.model из config.yaml)")
    p.add_argument("--out", default="classified.csv")
    p.add_argument("--sort", metavar="ПАПКА", help="разложить файлы по папкам классов")
    p.add_argument("--move", action="store_true", help="перемещать вместо копирования")
    p.add_argument("--min-conf", type=float, default=0.0, help="ниже этой уверенности — в _unsure")

    sub.add_parser("gui", help="просмотр ошибок моделей").set_defaults(func=cmd_gui)

    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
