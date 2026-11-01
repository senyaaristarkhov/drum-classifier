import pandas as pd

N_MAX = 900
N_TEST = 150


def remove_duplicates(df):   
    print("До чистки:", len(df))

    n_labels = df.groupby("md5")["label"].nunique()
    conflict = n_labels[n_labels > 1].index

    df = df[~df["md5"].isin(conflict)]
    print("После удаления дубликатов из разных классов:", len(df))
    df = df.drop_duplicates(subset="md5")
    print("После удаления оставшихся дубликатов:", len(df))
    return df

def balance_labels(df, n):
    parts = []
    for label, group in df.groupby("label"):
        if len(group) < n:
            print(f"Внимание: {label} — только {len(group)} файлов (< {n})")
        parts.append(group.sample(n=min(n, len(group)), random_state=42))
    return pd.concat(parts)

def split_dataset(df, n_train_max, n_test):
    df = df.reset_index(drop=True)
    test_df = balance_labels(df, n_test)
    train_df = balance_labels(df.drop(test_df.index), n_train_max)
    test_df["split"] = "test"
    train_df["split"] = "train"
    return pd.concat([train_df, test_df], ignore_index=True)

def main():
    df = pd.read_csv("dataset.csv")
    df = remove_duplicates(df)
    print(df["label"].value_counts())
    df = split_dataset(df, n_train_max=N_MAX, n_test=N_TEST)
    print(df.groupby(["split", "label"]).size().unstack())
    df.to_csv("split.csv", index=False)

if __name__ == "__main__":
    main()