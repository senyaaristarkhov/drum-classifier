"""Раскладка классифицированных файлов по папкам классов."""
import shutil
from pathlib import Path

AUDIO_EXT = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg")
UNSURE = "_unsure"


def find_audio(paths):
    """Аудиофайлы из списка файлов и папок (папки — рекурсивно)."""
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXT)
        elif p.suffix.lower() in AUDIO_EXT:
            yield p


def unique_path(path):
    """path, а если такой файл уже есть — с суффиксом _1, _2..."""
    path, i = Path(path), 1
    candidate = path
    while candidate.exists():
        candidate, i = path.with_stem(f"{path.stem}_{i}"), i + 1
    return candidate


def organize(result, dest, move=False, min_conf=0.0):
    """result — DataFrame path, pred, confidence. Неуверенные (< min_conf) — в dest/_unsure."""
    action = shutil.move if move else shutil.copy2
    for path, pred, conf in result[["path", "pred", "confidence"]].itertuples(index=False):
        folder = Path(dest) / (UNSURE if conf < min_conf else pred)
        folder.mkdir(parents=True, exist_ok=True)
        action(path, unique_path(folder / Path(path).name))
