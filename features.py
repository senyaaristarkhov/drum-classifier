import os

import pandas as pd

CLAP = "clap_embeddings.csv"


class Features:
    """Матрица признаков для строк датасета: mfcc из самого csv, clap — по md5 из clap_embeddings.csv."""

    def __init__(self):
        self.clap = pd.read_csv(CLAP).set_index("md5") if os.path.exists(CLAP) else None

    def available(self, df):
        """Оставляет строки, для которых есть все признаки."""
        return df if self.clap is None else df[df["md5"].isin(self.clap.index)]

    def __call__(self, df, kind):
        if kind == "clap":
            return self.clap.loc[df["md5"]].to_numpy()
        return df[[c for c in df.columns if c.startswith('f')]].to_numpy()
