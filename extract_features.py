import numpy as np
import librosa
import pandas as pd
from tqdm import tqdm

SR = 22050
MONO = True

def extract(path):
    y, sr = librosa.load(path, sr=SR, mono=MONO, duration=2.0)
    peak = np.max(np.abs(y))
    if peak == 0:
        raise ValueError("тишина")
    y = y / peak   
    length = len(y)/sr
    rms = librosa.feature.rms(y=y)
    brightness = librosa.feature.spectral_centroid(y=y, sr=sr)
    rolloff = librosa.feature.spectral_rolloff(y=y, sr=sr)
    zero_crossing_rate = librosa.feature.zero_crossing_rate(y=y)
    timbre = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
    parts = [[length]]
    for feature in [rms, brightness, rolloff, zero_crossing_rate, timbre]:
        parts.extend([np.mean(feature, axis=1), np.std(feature, axis=1)])
    return np.concatenate(parts)

def main():
    df = pd.read_csv("split.csv")
    rows = []        
    ok_idx = []     

    for i, path in tqdm(df["path"].items(), total=len(df)):
        try:
            rows.append(extract(path))
            ok_idx.append(i)
        except Exception as e:
            tqdm.write(f"Ошибка: {path}: {e}")
    n_features = len(rows[0])
    df_features =pd.DataFrame(rows, columns=[f"f{i}" for i in range(n_features)])
    info = df.loc[ok_idx].reset_index(drop=True)
    result = pd.concat([info, df_features], axis=1)
    result.to_csv("features.csv", index=False)
    print(f"Готово: {len(result)} из {len(df)} файлов, ошибок: {len(df) - len(result)}")
    print(result.shape)

if __name__ == "__main__":
    main()