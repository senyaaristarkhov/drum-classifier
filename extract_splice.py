import pandas as pd
from tqdm import tqdm

from extract_features import extract


def main():
    df = pd.read_csv("splice_test.csv")
    rows = []
    ok_idx = []

    for i, path in tqdm(df["path"].items(), total=len(df)):
        try:
            rows.append(extract(path))
            ok_idx.append(i)
        except Exception as e:
            tqdm.write(f"Ошибка: {path}: {e}")

    df_features = pd.DataFrame(rows, columns=[f"f{i}" for i in range(len(rows[0]))])
    info = df.loc[ok_idx].reset_index(drop=True)
    result = pd.concat([info, df_features], axis=1)
    result.to_csv("features_splice.csv", index=False)
    print(f"Готово: {len(result)} из {len(df)} файлов, ошибок: {len(df) - len(result)}")


if __name__ == "__main__":
    main()
