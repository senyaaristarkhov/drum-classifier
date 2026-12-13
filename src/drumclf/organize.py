"""Sorts classified files into per-class folders."""
import shutil
from pathlib import Path

AUDIO_EXT = (".wav", ".aif", ".aiff", ".flac", ".mp3", ".ogg")
UNSURE = "_unsure"


def find_audio(paths):
    """Audio files from a list of files and folders (folders are searched recursively)."""
    for p in map(Path, paths):
        if p.is_dir():
            yield from sorted(f for f in p.rglob("*") if f.suffix.lower() in AUDIO_EXT)
        elif p.suffix.lower() in AUDIO_EXT:
            yield p


def unique_path(path):
    """path, or with a _1, _2... suffix if that file already exists."""
    path, i = Path(path), 1
    candidate = path
    while candidate.exists():
        candidate, i = path.with_stem(f"{path.stem}_{i}"), i + 1
    return candidate


def organize(result, dest, move=False, min_conf=0.0):
    """result is a DataFrame of path, pred, confidence. Low-confidence ones (< min_conf) go to dest/_unsure."""
    action = shutil.move if move else shutil.copy2
    for path, pred, conf in result[["path", "pred", "confidence"]].itertuples(index=False):
        folder = Path(dest) / (UNSURE if conf < min_conf else pred)
        folder.mkdir(parents=True, exist_ok=True)
        action(path, unique_path(folder / Path(path).name))
