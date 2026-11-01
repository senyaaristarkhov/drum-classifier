from pathlib import Path
import pandas as pd
import hashlib

LABELS = {
    ("Kick",): "Kick",
    ("Snare", "Clap"): "Clap",
    ("Snare", "Snare"): "Snare",
    ("HiHat", "HiHat"): "HH",
    ("HiHat", "Open HiHat"): "OH",
    ("Percussion",): "Percussion",
    ("Toms",): "Tom",
    ("Cymbals",): "Cymbal",
}

def main():
    root = Path(r"E:\Music\Samples\Shots\Sorted")
    rows = []

    for p in root.rglob("*.wav"):
        label = get_label(p.relative_to(root))
        if label is None:
            continue
        rows.append({"path": str(p), "label": label, "md5": file_md5(p)})


    if not rows:
        print("No matching files found.")
        return

    df = pd.DataFrame(rows)
    df.to_csv("dataset.csv", index=False)
    print(df["label"].value_counts())
    print(df["md5"].duplicated().sum(), "duplicate files found.")

def get_label(rel):
    parts = rel.parts
    return LABELS.get(parts[:2]) or LABELS.get(parts[:1])

def file_md5(path):
    return hashlib.md5(path.read_bytes()).hexdigest()

if __name__ == "__main__":
    main()
