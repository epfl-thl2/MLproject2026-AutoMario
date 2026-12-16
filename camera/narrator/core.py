"""
Narrator = signals + event detector + director + voice output, behind one call per step.

    narrator = Narrator(actions, voice_dirs=resolve_voice_dirs("en", "mario"), level="1-1")
    ...every agent step, after the guide decided cue_active:
    out = narrator.step(nes_rgb, value, logit, cue_active)
    out["sig"], out["events"], out["said"]

Works the same for the camera (warped 256x240 frame) and the emulator (base.screen).
"""
from pathlib import Path

from .director import Director, load_manifest
from .events import EventDetector
from .signals import SignalTracker

NARRATOR_SOUNDS = Path(__file__).resolve().parents[2] / "sounds" / "narrator"


def resolve_voice_dirs(lang="en", voice="mix"):
    """sounds/narrator/<voice>/ ; voice 'mix' = every rendered voice. (lang is kept for callers; all
    voices are English.)"""
    base = NARRATOR_SOUNDS
    if voice == "mix":
        return sorted(p.parent for p in base.glob("*/manifest.json"))
    return [base / voice]


class Narrator:
    def __init__(self, actions, voice_dirs=None, level=None, chatty="normal",
                 voice_ear="right", voice_volume=0.9, voice_duck=0.5, enabled=True,
                 p_temp=1.0, seed=None, log=False, reset_match=None):
        self.tracker = SignalTracker(actions, temperature=p_temp)
        self.detector = EventDetector(level=level, **({"reset_match": reset_match} if reset_match else {}))
        self.log = log
        self.director = None
        if level and self.detector.level_length is None:
            print(f"Narrator: no length for level {level} in levels.json - "
                  f"resets will use neutral 'retry' lines")
        if enabled:
            try:
                voice_dirs = resolve_voice_dirs() if voice_dirs is None else voice_dirs
                if not voice_dirs:
                    raise OSError("no rendered voices")
                manifest = load_manifest(voice_dirs)
            except (OSError, ValueError, KeyError) as e:
                where = ", ".join(str(d) for d in voice_dirs) if voice_dirs else "sounds/narrator"
                print(f"Narrator: no voice clips in {where} ({e.__class__.__name__}) - "
                      f"render them with tools/render_lines.py. Events are still detected.")
            else:
                print(f"Narrator voice: {', '.join(d.name for d in map(Path, voice_dirs))} "
                      f"({manifest.get('lang', '?')})")
                from .audio import VoiceOut  # pygame only needed with a voice
                voice = VoiceOut(voice_ear, voice_volume, voice_duck)
                self.director = Director(manifest, voice, chatty=chatty, seed=seed)

    def set_reference(self, nes_rgb):
        """Use this frame as the level's start frame (camera: press S at the level start)."""
        self.tracker.set_reference(nes_rgb)

    def step(self, nes_rgb, value, logit, cue_active):
        sig = self.tracker.update(nes_rgb, value, logit)
        events = self.detector.update(sig, cue_active)
        said = None
        if self.director is not None:
            said = self.director.update(self.detector.step, events, cue_active,
                                        sig["p_jump_s"], self.detector.state())
        if self.log:
            for e in events:
                print(f"  [event] {e['name']}  attempt={e['attempt']} dist={e['dist']}", flush=True)
            if said:
                print(f"  [voice:{said.get('voice')}] {said['name']}: \"{said['text']}\"", flush=True)
        return {"sig": sig, "events": events, "said": said}

    def log_fields(self, out):
        """Flat dict for the CSV logger."""
        row = dict(out["sig"])
        row["events"] = "|".join(e["name"] for e in out["events"])
        row["said"] = f"{out['said']['name']}: {out['said']['text']}" if out["said"] else ""
        row["dist"] = round(self.detector.dist, 1)
        row["attempt"] = self.detector.attempt
        return row
