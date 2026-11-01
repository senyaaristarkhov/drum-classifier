import numpy as np
import pandas as pd
from tqdm import tqdm

from .. import config


class FeatureStore:
    """Кэш признаков на диске: data/features/<extractor.key()>.parquet, индекс — md5 файла."""

    def __init__(self, extractor):
        self.extractor = extractor
        self.path = config.FEATURES_DIR / f"{extractor.key()}.parquet"
        self.table = pd.read_parquet(self.path) if self.path.exists() else pd.DataFrame()

    def available(self, df):
        """Строки df, для которых признаки уже посчитаны."""
        return df[df["md5"].isin(self.table.index)]

    def __call__(self, df):
        """Матрица признаков для строк df (все должны быть в кэше)."""
        return self.table.loc[df["md5"]].to_numpy()

    def update(self, df):
        """Досчитывает недостающие строки df и сохраняет кэш. -> {path: ошибка}"""
        todo = df.drop_duplicates("md5")
        todo = todo[~todo["md5"].isin(self.table.index)]
        rows, errors = {}, {}
        for md5, path in tqdm(zip(todo["md5"], todo["path"]), total=len(todo), desc=self.extractor.name):
            try:
                rows[md5] = self.extractor(path)
            except Exception as e:
                errors[path] = str(e)
        if rows:
            self.add(pd.DataFrame.from_dict(rows, orient="index"))
        return errors

    def add(self, features):
        """Добавляет готовые признаки (индекс — md5) и сохраняет."""
        features = features.astype(np.float32)
        features.columns = [f"f{i}" for i in range(features.shape[1])]
        features.index.name = "md5"
        new = features[~features.index.isin(self.table.index)]
        self.table = pd.concat([self.table, new]) if len(self.table) else new
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.table.to_parquet(self.path)
