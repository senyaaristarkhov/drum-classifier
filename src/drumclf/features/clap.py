import librosa
import numpy as np

from .base import Extractor


class ClapExtractor(Extractor):
    """512-мерный аудио-эмбеддинг CLAP. Модель грузится при первом вызове, а не при импорте."""

    name = "clap"

    def __init__(self, model_id="laion/clap-htsat-unfused", sr=48000, duration=2.0):
        self.model_id, self.sr, self.duration = model_id, sr, duration
        self._model = self._processor = self._device = None

    def params(self):
        return {"model_id": self.model_id, "sr": self.sr, "duration": self.duration}

    def _load(self):
        if self._model is None:
            import torch
            from transformers import ClapModel, ClapProcessor

            self._device = "cuda" if torch.cuda.is_available() else "cpu"
            self._model = ClapModel.from_pretrained(self.model_id).to(self._device).eval()
            self._processor = ClapProcessor.from_pretrained(self.model_id)
        return self._model, self._processor

    def __call__(self, path):
        import torch

        model, processor = self._load()
        y, _ = librosa.load(path, sr=self.sr, mono=True, duration=self.duration)
        if not np.any(y):
            raise ValueError("тишина")
        inputs = processor(audio=[y], sampling_rate=self.sr, return_tensors="pt").to(self._device)
        with torch.no_grad():
            emb = model.get_audio_features(**inputs).pooler_output
        return emb[0].cpu().numpy()

    def embed_text(self, texts):
        """Текстовые эмбеддинги в том же пространстве (для zero-shot). -> (len(texts), 512)"""
        import torch

        model, processor = self._load()
        inputs = processor(text=texts, padding=True, return_tensors="pt").to(self._device)
        with torch.no_grad():
            emb = model.get_text_features(**inputs).pooler_output
        return emb.cpu().numpy()
