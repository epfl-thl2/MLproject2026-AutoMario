"""
Audio for the narrator: left/right ear routing baked into the sound itself (robust:
pygame resets per-channel stereo volume on every play()), and a voice channel with
ducking while the guide's jump tone plays.
"""
import numpy as np
import pygame

GUIDE_CHANNEL = 0  # the scripts' jump tone (pygame.mixer.Channel(0))
VOICE_CHANNEL = 1


def pan_sound(sound, ear):
    """Return a copy of `sound` that plays only in `ear` ('left' | 'right' | 'both')."""
    if ear == "both" or sound is None:
        return sound
    arr = pygame.sndarray.array(sound)
    if arr.ndim != 2 or arr.shape[1] != 2:
        print("WARNING: mixer is mono - cannot route sounds to one ear")
        return sound
    arr = arr.copy()
    arr[:, 1 if ear == "left" else 0] = 0
    return pygame.sndarray.make_sound(np.ascontiguousarray(arr))


class VoiceOut:
    """Connects to the pygame mixer lazily, so it can be created before the mixer starts."""

    def __init__(self, ear="right", volume=0.9, duck=0.5):
        self.ear, self.volume, self.duck_level = ear, float(volume), float(duck)
        self.cache = {}
        self.pending = []
        self.ducked = False
        self.ch = None

    @property
    def ok(self):
        if self.ch is None and pygame.mixer.get_init() is not None:
            pygame.mixer.set_num_channels(max(8, pygame.mixer.get_num_channels()))
            pygame.mixer.set_reserved(VOICE_CHANNEL + 1)  # keep channels 0-1 for guide + voice
            self.ch = pygame.mixer.Channel(VOICE_CHANNEL)
            paths, self.pending = self.pending, []
            self.preload(paths)
        return self.ch is not None

    def _load(self, path):
        snd = self.cache.get(path)
        if snd is None:
            snd = pan_sound(pygame.mixer.Sound(str(path)), self.ear)
            self.cache[path] = snd
        return snd

    def preload(self, paths):
        if not self.ok:
            self.pending += list(paths)  # load once the mixer is up
            return
        if self.ok:
            for p in paths:
                try:
                    self._load(p)
                except pygame.error as e:
                    print(f"WARNING: cannot load {p}: {e}")

    def play(self, path):
        if not self.ok:
            return
        try:
            snd = self._load(path)
        except pygame.error as e:
            print(f"WARNING: cannot play {path}: {e}")
            return
        self.ch.play(snd)
        self._apply()

    def duck(self, on):
        if self.ok and on != self.ducked:
            self.ducked = on
            self._apply()

    def _apply(self):
        self.ch.set_volume(self.volume * (self.duck_level if self.ducked else 1.0))

    def stop(self):
        if self.ok:
            self.ch.stop()
