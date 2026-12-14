"""
The assistant: one decision per agent step (15 per second), the same for the emulator and the camera.

    assistant = Assistant(model_path, settings)
    hud = assistant.step(nes_rgb, obs, ram_on_ground)   # every agent step
    assistant.configure(settings)                       # after a setting changed in the app

What one step does:
  1. the jump model reads the 4 stacked frames and picks an action
  2. GUIDE: while that action contains A, the jump cue plays (left ear). A NEW cue may only
     start while Mario is on the ground (RAM in the emulator, the ground detector, or no check)
  3. COMMENTARY (right ear), depending on the cue style:
       tone  -> the narrator (camera/narrator/) comments on the run
       glide -> the obstacle detector calls out goombas, pipes and holes ahead
"""
from pathlib import Path

import numpy as np
import torch

from camera.model_loader import load_policy
from camera.narrator import Narrator
from camera.narrator.core import NARRATOR_SOUNDS, resolve_voice_dirs
from object_detection.predictor import (DEFAULT_GROUND_MODEL, DEFAULT_OBSTACLE_MODEL, DEFAULT_SOUNDS_DIR,
                                        GroundDetector, ObstacleAnnouncer, ObstacleDetector,
                                        load_obstacle_sounds)

from .audio import VOICE_CH, GuideCue

LEVEL = "1-1"
MAX_CUE_STEPS = 25  # safety cap on one jump cue (agent steps)
GROUND_THRESH = 0.3  # ground detector: P(on ground) above this counts as standing (0.3 misses fewer real jumps)
SKIP_RATE = 4


def ears(settings):
    """(guide ear, voice ear)"""
    return ("right", "left") if settings.get("swap_ears") else ("left", "right")


class Assistant:
    def __init__(self, model_path, settings):
        self.model, self.actions, self.hidden_size = load_policy(model_path)
        self.model_path = Path(model_path)
        self.s = {}
        self.cue = self.narrator = self.obstacle = self.announcer = self.ground = None
        self._obs_sounds_key = None
        self.reset()
        self.configure(settings)

    # ------------------------------------------------------------------ settings
    def configure(self, settings):
        """(Re)build only the parts whose settings changed."""
        old, s = self.s, dict(settings)
        changed = {k for k in s if s.get(k) != old.get(k)}
        guide_ear, voice_ear = ears(s)
        style = "glide" if s["mode"] == "obstacle" else "tone"

        if changed & {"mode", "beep_volume", "swap_ears"} or self.cue is None:
            if self.cue is not None:
                self.cue.close()
            self.cue = GuideCue(style, s["beep_volume"], guide_ear,
                                max_seconds=max(2.5, MAX_CUE_STEPS * SKIP_RATE / 60 + 0.5))
            self.cue_active = False

        want_narr = s["mode"] == "narrator" and s["narrator"]
        if not want_narr:
            self._close_narrator()
        elif self.narrator is None or changed & {"voice", "chatty", "swap_ears", "mode", "narrator"}:
            self._close_narrator()
            dirs = resolve_voice_dirs("en", s["voice"])
            self.narrator = Narrator(self.actions, voice_dirs=dirs, level=LEVEL, chatty=s["chatty"],
                                     voice_ear=voice_ear, voice_volume=s["voice_volume"])
        if self.narrator is not None and self.narrator.director is not None:
            self.narrator.director.voice.volume = s["voice_volume"]

        want_obs = s["mode"] == "obstacle" and s["callouts"]
        if want_obs:
            if self.obstacle is None:
                self.obstacle = ObstacleDetector(DEFAULT_OBSTACLE_MODEL)
            key = (s["obs_volume"],)
            if self.announcer is None or key != self._obs_sounds_key:
                import pygame
                sounds = load_obstacle_sounds(DEFAULT_SOUNDS_DIR, self.obstacle.classes, volume=s["obs_volume"]) \
                    if pygame.mixer.get_init() else {}
                ch = pygame.mixer.Channel(VOICE_CH) if pygame.mixer.get_init() else None
                self.announcer = ObstacleAnnouncer(sounds, ch, conf_thresh=s["obs_conf"])
                self._obs_sounds_key = key
            self.announcer.conf_thresh = s["obs_conf"]
        else:
            self.announcer = None

        if s["ground"] == "detector" and self.ground is None:
            self.ground = GroundDetector(DEFAULT_GROUND_MODEL)
        self.s = s

    def _close_narrator(self):
        if self.narrator is not None and self.narrator.director is not None:
            self.narrator.director.voice.stop()
        self.narrator = None

    # --------------------------------------------------------------------- state
    def reset(self, level_restart=False):
        """New attempt: fresh LSTM memory and no cue. The narrator is NOT told (it detects
        restarts from the picture, exactly as it must with a camera)."""
        self.hx = torch.zeros(1, self.hidden_size)
        self.cx = torch.zeros(1, self.hidden_size)
        if self.cue is not None:
            self.cue.stop()
        self.cue_active = False
        self.cue_steps = 0
        self.cue_was_in_air = False
        self.wait_release = False
        if self.announcer is not None:
            self.announcer.reset()

    def set_level_start(self, nes_rgb):
        if self.narrator is not None:
            self.narrator.set_reference(nes_rgb)

    def new_level(self, level, nes_rgb):
        """The game moved on to another level (the model playing the whole game): this frame is
        the new level's start, and its length is used once the narrator has seen the change."""
        from camera.narrator.events import load_level_lengths

        self.level = level
        if self.narrator is not None:
            self.narrator.set_reference(nes_rgb)
            self._pending_length = load_level_lengths().get(level)

    def close(self):
        if self.cue is not None:
            self.cue.close()
        self._close_narrator()

    # ---------------------------------------------------------------------- step
    @torch.no_grad()
    def step(self, nes_rgb, obs, ram_on_ground=None):
        s = self.s
        value, logit, self.hx, self.cx = self.model(torch.from_numpy(np.asarray(obs, dtype=np.float32)),
                                                    self.hx, self.cx)
        action = int(logit.argmax(1).item())
        jump = "A" in self.actions[action]
        hud = {"action": action, "buttons": "+".join(self.actions[action]), "obs": None, "said": None}

        # where is Mario? (only used to decide whether a NEW cue may start)
        detector_on = s["ground"] == "detector" and self.ground is not None
        if detector_on:
            on_ground, p = self.ground.predict(nes_rgb, thresh=GROUND_THRESH)
            hud["mario"] = f"{'ground' if on_ground else 'air'} ({p:.0%})"
        elif s["ground"] == "ram" and ram_on_ground is not None:
            on_ground = bool(ram_on_ground)
            hud["mario"] = "ground" if on_ground else "air"
        else:
            on_ground = True
            hud["mario"] = "-"

        # guide cue
        if not s["cues"]:
            if self.cue_active:
                self.cue.stop()
            self.cue_active = False
        else:
            if not jump:
                self.wait_release = False
            if not self.cue_active:
                if jump and not self.wait_release and on_ground:
                    self.cue.start()
                    self.cue_active, self.cue_steps, self.cue_was_in_air = True, 0, False
            else:
                self.cue_steps += 1
                if detector_on and not on_ground:
                    self.cue_was_in_air = True
                landed = detector_on and self.cue_was_in_air and on_ground
                if not jump or landed or self.cue_steps >= MAX_CUE_STEPS:
                    self.cue.release()
                    self.cue_active, self.cue_was_in_air = False, False
                    self.wait_release = jump
        hud["cue"] = self.cue_active

        # commentary
        if self.announcer is not None:
            label, conf = self.obstacle.predict(nes_rgb)
            self.announcer.update(label, conf)
            hud["obs"] = f"{label} ({conf:.0%})" if label != "none" else "none"
        self.narr_out = None
        if self.narrator is not None:
            out = self.narr_out = self.narrator.step(nes_rgb, value, logit, self.cue_active)
            if out["said"]:
                hud["said"] = out["said"]["text"]
            if getattr(self, "_pending_length", False) is not False:
                self.narrator.detector.level_length = self._pending_length
                self._pending_length = False
        hud["jump"] = jump
        return hud

    def log_row(self):
        """Narrator signals of the last step, for the CSV log (tools/eval_events.py, plot_signals.py)."""
        return self.narrator.log_fields(self.narr_out) if self.narr_out is not None else {}


def voice_options():
    """[(value, label)] for the voice picker: every rendered voice + 'mix'."""
    labels = {}
    try:
        import yaml

        cfg = yaml.safe_load(open(Path(__file__).resolve().parents[1] / "camera" / "narrator" / "voices.yaml"))
        labels = {k: v.get("label", k) for k, v in cfg["languages"]["en"]["voices"].items()}
    except (ImportError, OSError, KeyError, TypeError):
        pass
    found = sorted(p.parent.name for p in (NARRATOR_SOUNDS / "en").glob("*/manifest.json"))
    opts = [("mix", "Mix (all voices)")] if len(found) > 1 else []
    return opts + [(v, labels.get(v, v)) for v in found]
