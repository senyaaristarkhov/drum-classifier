import re
import hashlib
from pathlib import Path

import pandas as pd

ROOT = Path(r"G:\Splice samples\Samples\packs")

# Ключевые слова в именах папок/файлов -> класс
KEYWORDS = {
    "Kick":       {"kick", "kicks"},
    "Snare":      {"snare", "snares"},
    "Clap":       {"clap", "claps"},
    "Tom":        {"tom", "toms"},
    "HH":         {"hat", "hats", "hihat", "hihats"},
    "Cymbal":     {"cymbal", "cymbals", "crash", "ride"},
    "Percussion": {"perc", "percs", "percussion", "shaker", "shakers",
                   "tambourine", "tambourines", "castanets", "mallets", "sticks"},
}
# Папки, которые точно не барабанные ваншоты (или класс неоднозначен)
SKIP = {"loop", "loops", "fx", "transitions", "fills", "rims", "rimshots", "808"}
DRUM_CONTEXT = {"drum", "drums", "perc", "percussion", "hits"}


def tokens(name):
    name = name.lower().replace("hi_hat", "hihat").replace("hi-hat", "hihat")
    return set(re.split(r"[^a-z0-9]+", name))


def classes_in(name):
    t = tokens(name)
    found = {label for label, words in KEYWORDS.items() if t & words}
    if "HH" in found and "open" in t:
        found = (found - {"HH"}) | {"OH"}
    return found


def get_label(rel):
    folders = [tokens(p) for p in rel.parts[:-1]]
    all_tokens = set().union(*folders)
    if all_tokens & SKIP or not all_tokens & (DRUM_CONTEXT | set().union(*KEYWORDS.values())):
        return None

    # Самая глубокая папка с одним классом; если в папке несколько классов — решает имя файла
    for part in reversed(rel.parts[:-1]):
        found = classes_in(part)
        if len(found) > 1:
            found &= classes_in(rel.stem)
        if len(found) == 1:
            return found.pop()
        if found:
            return None
    found = classes_in(rel.stem)
    return found.pop() if len(found) == 1 else None


def file_md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()


def main():
    rows = []
    for p in ROOT.rglob("*.wav"):
        rel = p.relative_to(ROOT)
        label = get_label(rel)
        if label:
            rows.append({"path": str(p), "label": label, "md5": file_md5(p),
                         "split": "splice", "pack": rel.parts[0]})
    df = pd.DataFrame(rows).drop_duplicates(subset="md5")

    # Убираем файлы, которые уже есть в обучающем датасете
    known = set(pd.read_csv("dataset.csv")["md5"])
    overlap = df["md5"].isin(known)
    print("Совпадений с dataset.csv:", overlap.sum())
    df = df[~overlap]

    df.to_csv("splice_test.csv", index=False)
    print(df["label"].value_counts())


if __name__ == "__main__":
    main()
