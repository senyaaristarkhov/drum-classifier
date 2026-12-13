import librosa
import numpy as np

from .base import Extractor


class MfccExtractor(Extractor):
    """Duration + mean/std of rms, centroid, rolloff, zcr and n_mfcc MFCCs (35 values with n_mfcc=13)."""

    name = "mfcc"

    def __init__(self, sr=22050, duration=2.0, n_mfcc=13):
        self.sr, self.duration, self.n_mfcc = sr, duration, n_mfcc

    def params(self):
        return {"sr": self.sr, "duration": self.duration, "n_mfcc": self.n_mfcc}

    def __call__(self, path):
        y, sr = librosa.load(path, sr=self.sr, mono=True, duration=self.duration)
        peak = np.max(np.abs(y))
        if peak == 0:
            raise ValueError("тишина")
        y = y / peak
        parts = [[len(y) / sr]]
        for feature in (
            librosa.feature.rms(y=y),
            librosa.feature.spectral_centroid(y=y, sr=sr),
            librosa.feature.spectral_rolloff(y=y, sr=sr),
            librosa.feature.zero_crossing_rate(y=y),
            librosa.feature.mfcc(y=y, sr=sr, n_mfcc=self.n_mfcc),
        ):
            parts.extend([np.mean(feature, axis=1), np.std(feature, axis=1)])
        return np.concatenate(parts)
