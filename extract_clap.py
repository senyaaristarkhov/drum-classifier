
import librosa
import torch
from transformers import ClapModel, ClapProcessor
from tqdm import tqdm
import pandas as pd

MODEL_ID = "laion/clap-htsat-unfused"
device = "cuda" if torch.cuda.is_available() else "cpu"
model = ClapModel.from_pretrained(MODEL_ID).to(device).eval()
processor = ClapProcessor.from_pretrained(MODEL_ID)



def extract(path):
    y, _ = librosa.load(path, sr=48000, mono=True, duration=2.0)
    inputs = processor(audio=[y], sampling_rate=48000, return_tensors="pt").to(device)
    with torch.no_grad():
        emb = model.get_audio_features(**inputs).pooler_output
    return emb[0].cpu().numpy()        # shape (512,)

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
    df_features = pd.DataFrame(rows, columns=[f"f{i}" for i in range(n_features)])
    info = df.loc[ok_idx].reset_index(drop=True)
    result = pd.concat([info, df_features], axis=1)
    result.to_csv("features_clap.csv", index=False)
    print(f"Готово: {len(result)} из {len(df)} файлов, ошибок: {len(df) - len(result)}")
    print(result.shape)

if __name__ == "__main__":
    main()