import os

import pandas as pd
from tqdm import tqdm

from extract_features import extract


def main():
    df = pd.read_csv("split_v2.csv")

    # Уже посчитанные признаки берём из прошлых прогонов по md5
    old = pd.concat([pd.read_csv(f) for f in ("features.csv", "features_v2.csv") if os.path.exists(f)])
    features_columns = [c for c in old.columns if c.startswith('f')]
    cached = old.drop_duplicates("md5").set_index("md5")[features_columns]

    rows = []
    ok_idx = []
    todo = ~df["md5"].isin(cached.index)
    print(f"Уже посчитано: {(~todo).sum()}, считаем: {todo.sum()}")

    for i, row in tqdm(df.iterrows(), total=len(df)):
        try:
            if row["md5"] in cached.index:
                rows.append(cached.loc[row["md5"]].to_numpy())
            else:
                rows.append(extract(row["path"]))
            ok_idx.append(i)
        except Exception as e:
            tqdm.write(f"Ошибка: {row['path']}: {e}")

    df_features = pd.DataFrame(rows, columns=features_columns)
    info = df.loc[ok_idx].reset_index(drop=True)
    result = pd.concat([info, df_features], axis=1)
    result.to_csv("features_v2.csv", index=False)
    print(f"Готово: {len(result)} из {len(df)} файлов, ошибок: {len(df) - len(result)}")


if __name__ == "__main__":
    main()
