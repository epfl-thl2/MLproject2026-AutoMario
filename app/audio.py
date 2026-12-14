"""
Audio for the app: mixer start-up and the jump GUIDE cue (left ear by default).

Two guide styles, chosen in the app:
  tone  : steady 700 Hz square beep while the model wants A held (used with the narrator)
  glide : NES-style rising pitch while A is held + a short "pop" on release
          (used with the obstacle callouts)

Channels: 0 = guide, 1 = voice (narrator or obstacle callouts), 2 = release pop.
"""
import os
import sys
import tempfile
import wave
from pathlib import Path

import numpy as np
import pygame

GUIDE_CH, VOICE_CH, POP_CH = 0, 1, 2
JUMP_HZ = 700


def init_mixer():
    """Start pygame.mixer, trying the usual Linux audio drivers. Call BEFORE importing torch/cv2.

    Returns (driver_name or None, error or None)."""
    if pygame.mixer.get_init():
        return os.environ.get("SDL_AUDIODRIVER", "default"), None
    if "SDL_AUDIODRIVER" in os.environ:
        candidates = [os.environ["SDL_AUDIODRIVER"]]
    elif sys.platform.startswith("linux"):
        candidates = ["pulseaudio", "pipewire", None]
    else:
        candidates = [None]
    last_err = None
    for drv in candidates:
        if drv is None:
            os.environ.pop("SDL_AUDIODRIVER", None)
        else:
            os.environ["SDL_AUDIODRIVER"] = drv
        try:
            pygame.mixer.pre_init(44100, -16, 2, 256)
            pygame.mixer.init()
            pygame.mixer.set_num_channels(8)
            return drv or "default", None
        except pygame.error as e:
            last_err = e
            try:
                pygame.mixer.quit()
            except pygame.error:
                pass
    return None, last_err


def _square(n, rate, hz, vol):
    wave_data = np.sign(np.sin(2 * np.pi * hz * np.arange(n) / rate))
    return (wave_data * vol * 32767).astype(np.int16)


def _stereo(pcm, ear):
    st = np.column_stack([pcm, pcm])
    if ear in ("left", "right"):
        st[:, 1 if ear == "left" else 0] = 0
    return np.ascontiguousarray(st)


class GuideCue:
    """start() when the model starts asking for A, release() when it stops, stop() to cut it."""

    def __init__(self, style="tone", volume=0.10, ear="left", max_seconds=2.5):
        from object_detection.predictor import SubprocessAudioChannel, make_rising_jump_cue

        self.style = style
        self._tmp = []
        self._glide = None
        self._snd = None
        if pygame.mixer.get_init():
            self.ch = pygame.mixer.Channel(GUIDE_CH)
            if style == "glide":
                self._glide = make_rising_jump_cue(self.ch, pygame.mixer.Channel(POP_CH), seconds=max_seconds,
                                                   volume=volume, use_pygame=True, ear=ear)
            else:
                rate = pygame.mixer.get_init()[0]
                self._snd = pygame.sndarray.make_sound(_stereo(_square(int(rate * 0.1), rate, JUMP_HZ, volume), ear))
        else:
            self.ch = SubprocessAudioChannel()
            if self.ch.player is None:
                self.ch = None
            elif style == "glide":
                self._glide = make_rising_jump_cue(self.ch, SubprocessAudioChannel(), seconds=max_seconds,
                                                   volume=volume, use_pygame=False, ear=ear)
            else:
                tmp = tempfile.NamedTemporaryFile(prefix="mario_beep_", suffix=".wav", delete=False)
                tmp.close()
                with wave.open(tmp.name, "wb") as wf:
                    wf.setnchannels(2), wf.setsampwidth(2), wf.setframerate(44100)
                    wf.writeframes(_stereo(_square(int(44100 * max_seconds), 44100, JUMP_HZ, volume), ear).tobytes())
                self._snd = Path(tmp.name)
                self._tmp.append(self._snd)

    def start(self):
        if self._glide is not None:
            self._glide.start()
        elif self.ch is not None and self._snd is not None:
            self.ch.play(self._snd, loops=-1)

    def release(self):
        if self._glide is not None:
            self._glide.release()
        elif self.ch is not None:
            self.ch.fadeout(15)

    def stop(self):
        if self._glide is not None:
            self._glide.stop()
        elif self.ch is not None:
            self.ch.fadeout(15)

    def close(self):
        self.stop()
        if self._glide is not None:
            self._glide.close()
        for p in self._tmp:
            p.unlink(missing_ok=True)
