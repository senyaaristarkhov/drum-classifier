import os
import tempfile
import winsound

import soundfile as sf


class Player:
    """Plays wav files via winsound. Files are re-encoded to 16-bit PCM first,
    because winsound can't play 24-bit / float wavs directly."""

    def __init__(self):
        fd, self._tmp = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    def play(self, path):
        self.stop()
        data, sr = sf.read(path, always_2d=True)
        sf.write(self._tmp, data, sr, subtype="PCM_16")
        winsound.PlaySound(self._tmp, winsound.SND_FILENAME | winsound.SND_ASYNC)

    def stop(self):
        winsound.PlaySound(None, 0)

    def close(self):
        self.stop()
        try:
            os.remove(self._tmp)
        except OSError:
            pass
