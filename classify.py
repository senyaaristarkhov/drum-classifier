"""Классифицирует новые сэмплы: CLAP-эмбеддинг + сохранённая модель (по умолчанию rf_full).

    python classify.py <папка или файлы...> [--out result.csv] [--sort ПАПКА] [--move]

Без --sort только печатает таблицу и пишет csv. С --sort копирует файлы в ПАПКА/<класс>/,
с --move — перемещает. Сэмплы с уверенностью ниже --min-conf идут в ПАПКА/_unsure/."""
import argparse
import os
import shutil

import joblib
import pandas as pd
from tqdm import tqdm

MODEL = os.path.join("models", "rf_full.joblib")
AUDIO_EXT = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg")
UNSURE = "_unsure"


def find_audio(paths):
    for p in paths:
        if os.path.isdir(p):
            for root, _, files in os.walk(p):
                for f in sorted(files):
                    if f.lower().endswith(AUDIO_EXT):
                        yield os.path.join(root, f)
        elif p.lower().endswith(AUDIO_EXT):
            yield p


def unique_path(path):
    """path, а если такой файл уже есть — path с суффиксом _1, _2..."""
    base, ext = os.path.splitext(path)
    i = 1
    while os.path.exists(path):
        path, i = f"{base}_{i}{ext}", i + 1
    return path


def main():
    parser = argparse.ArgumentParser(description="Классификация драм-сэмплов")
    parser.add_argument("paths", nargs="+", help="файлы или папки (ищет рекурсивно)")
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--out", default="classified.csv", help="куда записать результат")
    parser.add_argument("--sort", metavar="ПАПКА", help="разложить файлы по папкам классов")
    parser.add_argument("--move", action="store_true", help="перемещать вместо копирования")
    parser.add_argument("--min-conf", type=float, default=0.0,
                        help="ниже этой уверенности (0..1) — в _unsure при --sort")
    args = parser.parse_args()

    files = list(find_audio(args.paths))
    if not files:
        parser.error("аудиофайлы не найдены")

    bundle = joblib.load(args.model)
    if bundle["kind"] != "clap":
        parser.error(f"модель обучена на признаках {bundle['kind']}, а скрипт считает только CLAP")
    print(f"Модель: {args.model} — {bundle['trained_on']}, {bundle['date']}")

    import extract_clap  # грузит CLAP при импорте, поэтому после проверки аргументов
    if extract_clap.MODEL_ID != bundle["clap_model"]:
        parser.error(f"модель обучена на эмбеддингах {bundle['clap_model']}, а extract_clap — {extract_clap.MODEL_ID}")

    ok, embeddings = [], []
    for path in tqdm(files, desc="CLAP"):
        try:
            embeddings.append(extract_clap.extract(path))
            ok.append(path)
        except Exception as e:
            tqdm.write(f"Ошибка: {path}: {e}")

    model = bundle["model"]
    proba = model.predict_proba(embeddings)
    result = pd.DataFrame({
        "path": ok,
        "pred": model.classes_[proba.argmax(axis=1)],
        "confidence": proba.max(axis=1).round(3),
    })
    result.to_csv(args.out, index=False, encoding="utf-8-sig")

    pd.set_option("display.max_colwidth", 70)
    print(result.assign(path=result["path"].map(os.path.basename)).to_string(index=False))
    print(f"\nВсего: {len(result)}, ошибок чтения: {len(files) - len(ok)} -> {args.out}")
    print(result["pred"].value_counts().to_string())

    if args.sort:
        action = shutil.move if args.move else shutil.copy2
        for path, pred, conf in result.itertuples(index=False):
            folder = os.path.join(args.sort, UNSURE if conf < args.min_conf else pred)
            os.makedirs(folder, exist_ok=True)
            action(path, unique_path(os.path.join(folder, os.path.basename(path))))
        print(f"{'Перемещено' if args.move else 'Скопировано'} в {args.sort}")


if __name__ == "__main__":
    main()
