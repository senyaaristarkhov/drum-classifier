"""Scans sample libraries -> tables of path, label, md5, pack."""
import hashlib
import os
from pathlib import Path, PurePath

import pandas as pd
from tqdm import tqdm

from .. import config, labels

COLUMNS = ["path", "label", "md5", "pack"]


class Md5Cache:
    """File md5s cached by (path, size, mtime), so a rescan does not reread the whole library."""

    def __init__(self, path=config.MD5_CACHE):
        self.path = path
        self.rows = {}
        if path.exists():
            for r in pd.read_csv(path).itertuples(index=False):
                self.rows[r.path] = (r.size, r.mtime, r.md5)

    def __call__(self, path):
        st = os.stat(path)
        hit = self.rows.get(str(path))
        if hit and hit[:2] == (st.st_size, st.st_mtime_ns):
            return hit[2]
        md5 = hashlib.md5(Path(path).read_bytes()).hexdigest()
        self.rows[str(path)] = (st.st_size, st.st_mtime_ns, md5)
        return md5

    def save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame([(p, *v) for p, v in self.rows.items()],
                     columns=["path", "size", "mtime", "md5"]).to_csv(self.path, index=False)


def scan(root, label_of, pack_of, md5):
    """All .wav files under root that label_of(rel) assigns a class to."""
    root = Path(root)
    rows = []
    for p in tqdm(root.rglob("*.wav"), desc=root.name, unit=" файлов"):
        rel = p.relative_to(root)
        label = label_of(rel)
        if label:
            rows.append((str(p), label, md5(p), pack_of(rel)))
    return pd.DataFrame(rows, columns=COLUMNS)


def sorted_packs(rels, generic):
    """Pack for Sorted: the first folder below the categories. The first two levels of Sorted are
    always categories (Kick/Kick, Percussion/Shaker, ...)."""
    parts = [PurePath(rel).parts[:-1] for rel in rels]
    generic = set(generic) | {p for ps in parts for p in ps[:2]}

    def pack(ps):
        for part in ps[1:]:
            if part not in generic:
                return part
        return "/".join(ps)

    return ["sorted:" + pack(ps) for ps in parts]


def scan_library():
    """-> (pool, splice): the train/test pool and the external Splice test set."""
    lib = config.load()["library"]
    md5 = Md5Cache()

    sorted_ = scan(lib["sorted"], labels.sorted_label, lambda rel: None, md5)
    rels = [PurePath(p).relative_to(lib["sorted"]) for p in sorted_["path"]]
    sorted_["pack"] = sorted_packs(rels, lib["sorted_generic"])

    packs = scan(lib["packs"], labels.pack_label, lambda rel: "packs:" + rel.parts[0], md5)
    dm = scan(lib["drum_machines"], labels.drum_machine_label, lambda rel: "dm:" + rel.parts[0], md5)
    pool = pd.concat([sorted_, packs, dm], ignore_index=True)

    splice = pd.DataFrame(columns=COLUMNS)
    if Path(lib["splice"]).exists():
        splice = scan(lib["splice"], labels.pack_label, lambda rel: rel.parts[0], md5)
        splice = splice.drop_duplicates("md5")
        # Files already in Sorted are not part of the external test
        splice = splice[~splice["md5"].isin(sorted_["md5"])]

    md5.save()
    return pool, splice.reset_index(drop=True)
