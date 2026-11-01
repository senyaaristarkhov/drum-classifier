"""Разметка по путям. Сюда стоит добавлять каждый найденный случай неправильной разметки."""
import pytest

from drumclf.labels import drum_machine_label, pack_label, sorted_label


@pytest.mark.parametrize("rel, label", [
    ("Kick/Acoustic/kick 1.wav", "Kick"),
    ("Snare/Clap/clap 1.wav", "Clap"),
    ("Snare/Snare/Acoustic/snare 1.wav", "Snare"),
    ("HiHat/HiHat/hh 1.wav", "HH"),
    ("HiHat/Open HiHat/oh 1.wav", "OH"),
    ("Toms/tom 1.wav", "Tom"),
    ("Cymbals/Crash/crash 1.wav", "Cymbal"),
    ("Percussion/Shaker/shaker 1.wav", "Percussion"),
    ("Drum Machines/TR-808/BD/BD7510.wav", None),
    ("HiHat/Other/x.wav", None),
])
def test_sorted_label(rel, label):
    assert sorted_label(rel) == label


@pytest.mark.parametrize("rel, label", [
    ("Pack/Drums/Kicks/kick_01.wav", "Kick"),
    ("Pack/One Shots/Hi-Hats/hat_01.wav", "HH"),
    ("Pack/Drums/Open Hats/oh_01.wav", "OH"),
    ("Pack/Drums/Closed Hi_Hat/hat.wav", "HH"),
    # в папке несколько классов — решает имя файла
    ("Pack/Drums/Kick & Snare/kick_01.wav", "Kick"),
    ("Pack/Drums/Kick & Snare/snare_01.wav", "Snare"),
    ("Pack/Drums/Kick & Snare/hit_01.wav", None),
    # класс только в имени файла
    ("Pack/Drum Hits/PK_clap_bright.wav", "Clap"),
    # не ваншоты / не барабаны
    ("Pack/Loops/Kicks/kick_loop.wav", None),
    ("Pack/Drums/Fills/tom_fill.wav", None),
    ("Pack/Synths/lead_kick.wav", None),
])
def test_pack_label(rel, label):
    assert pack_label(rel) == label


@pytest.mark.parametrize("rel, label", [
    ("TR-808/BD/BD7510.wav", "Kick"),
    ("Kit/BDvinyl.wav", "Kick"),            # сокращение слитно с названием
    ("Kit/SDvinyl.wav", "Snare"),
    ("LinnDrum/Snare snappy.wav", "Snare"),  # snappy — не snap
    ("LinnDrum/Tom hi.wav", "Tom"),
    ("Kit/Crash.wav", "Cymbal"),
    ("Kit/Ride Bell.wav", "Cymbal"),
    ("Kit/Tambourine.wav", "Percussion"),
    ("Kit/Conga low.wav", "Percussion"),
    ("Kit/Clap.wav", "Clap"),
    # хэты и прочее неоднозначное не берём
    ("TR-909/HH/HH01.wav", None),
    ("TR-909/OH/OH01.wav", None),
    ("Kit/Closed Hat.wav", None),
    ("Kit/Rimshot.wav", None),
    ("Kit/Snap.wav", None),
    ("Kit/Kick Snare layer.wav", None),
    ("TR-808/CB/CB.wav", None),
])
def test_drum_machine_label(rel, label):
    assert drum_machine_label(rel) == label
