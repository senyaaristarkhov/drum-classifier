"""Train/test из Sorted + Packs + Drum Machines: не больше PER_PACK сэмплов одного класса
из одного пака, test состоит из паков, которых нет в train."""
import re
from pathlib import Path, PureWindowsPath

import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from prepare_split import remove_duplicates
from prepare_splice import get_label, file_md5

SORTED = r"E:\Music\Samples\Shots\Sorted"
PACKS = Path(r"E:\Music\Samples\Shots\Packs")
DRUM_MACHINES = Path(r"E:\Music\Samples\Shots\Sorted\Drum Machines")

# Drum Machines: класс по сокращениям в пути (BD, SD, Tom, ...). Без хэтов — они плохо подписаны.
DM_PATTERNS = {
    "Kick":       r"(?<![a-z])(bd|kicks?(?![a-z]))|kik|bass drum",
    "Snare":      r"(?<![a-z])sd|snare",
    "Clap":       r"clap",
    "Tom":        r"(?<![a-z])toms?",
    "Cymbal":     r"(?<![a-z])(cym|cymbal|crash|ride)",
    "Percussion": r"conga|cow|clave|tabla|perc|agogo|gogo|timb|tamb|cabasa|shak|triangle|bongo|taiko|block",
}
DM_SKIP = r"(?<![a-z])(hh|hho|oh)(?![a-z])|hat|rim|fx|zap|orch|(?<![a-z])snaps?(?![a-z])|trigger"

PER_PACK = 40      # максимум сэмплов одного класса из одного пака
PER_PACK_RARE = {"Tom": 120, "Cymbal": 80, "OH": 80}  # у этих классов мало паков
TRAIN_MAX = 1500   # потолок на класс в train
TEST_MAX = 300     # потолок на класс в test
N_FOLDS = 6        # test ≈ 1/6 паков

# Папки в Sorted, которые обозначают категорию, а не пак
SORTED_GENERIC = {"Acoustic"}


def sorted_pack(path, generic):
    parts = PureWindowsPath(path).relative_to(SORTED).parts[:-1]
    for part in parts[1:]:
        if part not in generic:
            return part
    return "/".join(parts)


def load_sorted():
    df = pd.read_csv("dataset.csv")
    parts = df["path"].map(lambda p: PureWindowsPath(p).relative_to(SORTED).parts[:-1])
    # первые два уровня Sorted — всегда категории (Kick/Kick, Percussion/Shaker, ...)
    generic = SORTED_GENERIC | {p for ps in parts for p in ps[:2]}
    df["pack"] = df["path"].map(lambda p: "sorted:" + sorted_pack(p, generic))
    return df


def load_packs():
    rows = []
    for p in PACKS.rglob("*.wav"):
        rel = p.relative_to(PACKS)
        label = get_label(rel)
        if label:
            rows.append({"path": str(p), "label": label, "md5": file_md5(p),
                         "pack": "packs:" + rel.parts[0]})
    return pd.DataFrame(rows)


def drum_machine_label(rel):
    path = str(rel.with_suffix("")).lower()
    if re.search(DM_SKIP, path):
        return None
    found = [label for label, pattern in DM_PATTERNS.items() if re.search(pattern, path)]
    return found[0] if len(found) == 1 else None


def load_drum_machines():
    rows = []
    for p in DRUM_MACHINES.rglob("*.wav"):
        rel = p.relative_to(DRUM_MACHINES)
        label = drum_machine_label(rel)
        if label:
            rows.append({"path": str(p), "label": label, "md5": file_md5(p),
                         "pack": "dm:" + rel.parts[0]})
    return pd.DataFrame(rows)


def cap(df, by, n):
    """Случайные n сэмплов из каждой группы (или все, если меньше)."""
    return df.sample(frac=1, random_state=42).groupby(by).head(n)


def cap_per_pack(df):
    df = df.sample(frac=1, random_state=42)
    rank = df.groupby(["pack", "label"]).cumcount()
    return df[rank < df["label"].map(PER_PACK_RARE).fillna(PER_PACK)]


def main():
    dm = load_drum_machines()
    print("Drum Machines:", dict(dm["label"].value_counts()))
    df = pd.concat([load_sorted(), load_packs(), dm], ignore_index=True)
    print("Sorted + Packs + Drum Machines:", len(df))
    df = remove_duplicates(df)

    splice = set(pd.read_csv("splice_test.csv")["md5"])
    df = df[~df["md5"].isin(splice)]

    df = cap_per_pack(df).reset_index(drop=True)
    print("После ограничения на пак/класс:", len(df))

    folds = StratifiedGroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=42)
    train_idx, test_idx = next(folds.split(df, df["label"], df["pack"]))
    train = cap(df.iloc[train_idx], "label", TRAIN_MAX).assign(split="train")
    test = cap(df.iloc[test_idx], "label", TEST_MAX).assign(split="test")

    result = pd.concat([train, test], ignore_index=True)
    result.to_csv("split_v2.csv", index=False)

    print(result.groupby(["label", "split"]).size().unstack())
    print(result.groupby("split")["pack"].nunique().rename("паков"))
    top = result[result.split == "train"].groupby("label")["pack"].agg(
        lambda s: s.value_counts(normalize=True).iloc[0])
    print("Доля самого большого пака в классе (train):")
    print(top.round(2).to_string())


if __name__ == "__main__":
    main()
