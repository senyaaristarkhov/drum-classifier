"""CLAP-эмбеддинги для split_v2.csv и splice_test.csv -> clap_embeddings.csv (md5 + f0..f511).
Уже посчитанные (features_clap.csv, прошлые прогоны) берутся из кэша по md5."""
import os

import pandas as pd
from tqdm import tqdm

from extract_clap import extract

OUT = "clap_embeddings.csv"


def load_cache():
    parts = [pd.read_csv(f).drop_duplicates("md5") for f in ("features_clap.csv", OUT) if os.path.exists(f)]
    if not parts:
        return pd.DataFrame()
    cache = pd.concat(parts).drop_duplicates("md5").set_index("md5")
    return cache[[c for c in cache.columns if c.startswith('f')]]


def main():
    todo = pd.concat([pd.read_csv("split_v2.csv"), pd.read_csv("splice_test.csv")])
    todo = todo.drop_duplicates("md5").set_index("md5")["path"]
    cache = load_cache()
    cached = todo.index.isin(cache.index)
    print(f"Нужно: {len(todo)}, в кэше: {cached.sum()}, считаем: {(~cached).sum()}")

    rows = {}
    for md5, path in tqdm(todo[~cached].items(), total=(~cached).sum()):
        try:
            rows[md5] = extract(path)
        except Exception as e:
            tqdm.write(f"Ошибка: {path}: {e}")

    new = pd.DataFrame.from_dict(rows, orient="index", columns=cache.columns if len(cache) else None)
    if not len(cache):
        new.columns = [f"f{i}" for i in range(new.shape[1])]
    result = pd.concat([cache.loc[todo.index[cached]], new])
    result.index.name = "md5"
    result.to_csv(OUT)
    print(f"Готово: {len(result)} из {len(todo)}, ошибок: {len(todo) - len(result)}")


if __name__ == "__main__":
    main()
