import numpy as np
import pandas as pd
import torch
from transformers import ClapModel, ClapProcessor
from sklearn.metrics import accuracy_score, classification_report

MODEL_ID = "laion/clap-htsat-unfused"
device = "cuda" if torch.cuda.is_available() else "cpu"

# Промты для каждого класса. Можно указать несколько — их эмбеддинги усредняются.
PROMPTS = {
    "Kick":       ["a kick drum"],
    "Snare":      ["a snare drum"],
    "Clap":       ["a clap"],
    "Tom":        ["a tom drum"],
    "HH":         ["a hi-hat"],
    "OH":         ["a open hat"],
    "Cymbal":     ["a cymbal like a crash or ride"],
    "Percussion": ["a percussion instrument, like a shaker or tambourine, or some other percussive sound"],
}


def text_embeddings(prompts):
    model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()
    processor = ClapProcessor.from_pretrained(MODEL_ID)
    class_embs = []
    for label, texts in prompts.items():
        if not texts:
            raise ValueError(f"Нет промтов для класса {label}")
        inputs = processor(text=texts, padding=True, return_tensors="pt").to(device)
        with torch.no_grad():
            emb = model.get_text_features(**inputs).pooler_output
        emb = torch.nn.functional.normalize(emb, dim=-1).mean(dim=0)
        class_embs.append(emb.cpu().numpy())
    return normalize(np.stack(class_embs))


def normalize(x):
    return x / np.linalg.norm(x, axis=1, keepdims=True)


def main():
    df = pd.read_csv("features_clap.csv")
    features_columns = [c for c in df.columns if c.startswith('f')]
    test = df[df["split"] == "test"]

    audio = normalize(test[features_columns].to_numpy())
    text = text_embeddings(PROMPTS)

    labels = np.array(list(PROMPTS))
    pred = labels[(audio @ text.T).argmax(axis=1)]

    print(f"Zero-shot accuracy: {accuracy_score(test['label'], pred):.3f}")
    print(classification_report(test["label"], pred))


if __name__ == "__main__":
    main()
