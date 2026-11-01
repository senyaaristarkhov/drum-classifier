"""Разметка сэмплов по пути относительно корня библиотеки. Возвращает класс или None."""
import re
from pathlib import PurePath

CLASSES = ["Clap", "Cymbal", "HH", "Kick", "OH", "Percussion", "Snare", "Tom"]


# --- Sorted: класс задают первые уровни папок ---

SORTED_LABELS = {
    ("Kick",): "Kick",
    ("Snare", "Clap"): "Clap",
    ("Snare", "Snare"): "Snare",
    ("HiHat", "HiHat"): "HH",
    ("HiHat", "Open HiHat"): "OH",
    ("Percussion",): "Percussion",
    ("Toms",): "Tom",
    ("Cymbals",): "Cymbal",
}


def sorted_label(rel):
    parts = PurePath(rel).parts
    return SORTED_LABELS.get(parts[:2]) or SORTED_LABELS.get(parts[:1])


# --- Паки (Packs, Splice): ключевые слова в именах папок и файла ---

KEYWORDS = {
    "Kick":       {"kick", "kicks"},
    "Snare":      {"snare", "snares"},
    "Clap":       {"clap", "claps"},
    "Tom":        {"tom", "toms"},
    "HH":         {"hat", "hats", "hihat", "hihats"},
    "Cymbal":     {"cymbal", "cymbals", "crash", "ride"},
    "Percussion": {"perc", "percs", "percussion", "shaker", "shakers",
                   "tambourine", "tambourines", "castanets", "mallets", "sticks"},
}
# Папки, которые точно не барабанные ваншоты (или класс неоднозначен)
SKIP = {"loop", "loops", "fx", "transitions", "fills", "rims", "rimshots", "808"}
DRUM_CONTEXT = {"drum", "drums", "perc", "percussion", "hits"}


def tokens(name):
    name = name.lower().replace("hi_hat", "hihat").replace("hi-hat", "hihat")
    return set(re.split(r"[^a-z0-9]+", name))


def classes_in(name):
    t = tokens(name)
    found = {label for label, words in KEYWORDS.items() if t & words}
    if "HH" in found and "open" in t:
        found = (found - {"HH"}) | {"OH"}
    return found


def pack_label(rel):
    rel = PurePath(rel)
    folders = [tokens(p) for p in rel.parts[:-1]]
    all_tokens = set().union(*folders)
    if all_tokens & SKIP or not all_tokens & (DRUM_CONTEXT | set().union(*KEYWORDS.values())):
        return None

    # Самая глубокая папка с одним классом; если в папке несколько классов — решает имя файла
    for part in reversed(rel.parts[:-1]):
        found = classes_in(part)
        if len(found) > 1:
            found &= classes_in(rel.stem)
        if len(found) == 1:
            return found.pop()
        if found:
            return None
    found = classes_in(rel.stem)
    return found.pop() if len(found) == 1 else None


# --- Drum Machines: сокращения в пути (BD, SD, Tom, ...). Без хэтов — они плохо подписаны ---

DM_PATTERNS = {
    "Kick":       r"(?<![a-z])(bd|kicks?(?![a-z]))|kik|bass drum",
    "Snare":      r"(?<![a-z])sd|snare",
    "Clap":       r"clap",
    "Tom":        r"(?<![a-z])toms?",
    "Cymbal":     r"(?<![a-z])(cym|cymbal|crash|ride)",
    "Percussion": r"conga|cow|clave|tabla|perc|agogo|gogo|timb|tamb|cabasa|shak|triangle|bongo|taiko|block",
}
DM_SKIP = r"(?<![a-z])(hh|hho|oh)(?![a-z])|hat|rim|fx|zap|orch|(?<![a-z])snaps?(?![a-z])|trigger"


def drum_machine_label(rel):
    path = str(PurePath(rel).with_suffix("")).lower()
    if re.search(DM_SKIP, path):
        return None
    found = [label for label, pattern in DM_PATTERNS.items() if re.search(pattern, path)]
    return found[0] if len(found) == 1 else None
