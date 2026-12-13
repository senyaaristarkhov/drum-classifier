import pandas as pd

from drumclf.data.split import cap_per_pack, data_hash, make_split, remove_duplicates

CFG = {"per_pack": 5, "per_pack_rare": {"Tom": 8}, "train_max": 1000, "test_max": 1000,
       "n_folds": 4, "seed": 0}


def make_pool(n_packs=12, per_class=10):
    rows = [{"path": f"{p}/{c}{i}.wav", "label": c, "md5": f"{p}-{c}-{i}", "pack": f"pack{p}"}
            for p in range(n_packs) for c in ("Kick", "Snare", "Tom") for i in range(per_class)]
    return pd.DataFrame(rows)


def test_remove_duplicates():
    df = pd.DataFrame({
        "md5":   ["a", "a", "b", "b", "c"],
        "label": ["Kick", "Kick", "Kick", "Snare", "Tom"],
    })
    out = remove_duplicates(df)
    assert list(out["md5"]) == ["a", "c"]  # b has conflicting labels, so it is dropped entirely


def test_cap_per_pack():
    out = cap_per_pack(make_pool(), CFG["per_pack"], CFG["per_pack_rare"], seed=0)
    counts = out.groupby(["pack", "label"]).size()
    assert counts.xs("Kick", level="label").max() == 5
    assert counts.xs("Tom", level="label").max() == 8


def test_make_split_packs_do_not_overlap():
    pool = make_pool()
    excluded = {"0-Kick-0", "1-Snare-3"}
    split = make_split(pool, excluded, CFG)
    train, test = split[split["split"] == "train"], split[split["split"] == "test"]
    assert set(train["pack"]).isdisjoint(test["pack"])
    assert not split["md5"].isin(excluded).any()
    assert len(test) > 0 and set(test["label"]) == {"Kick", "Snare", "Tom"}


def test_make_split_is_reproducible():
    pool = make_pool()
    a, b = make_split(pool, set(), CFG), make_split(pool, set(), CFG)
    pd.testing.assert_frame_equal(a, b)


def test_data_hash_ignores_order():
    df = make_pool().head(20)
    assert data_hash(df) == data_hash(df.iloc[::-1])
    assert data_hash(df) != data_hash(df.assign(label="Kick"))
