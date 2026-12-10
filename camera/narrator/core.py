"""
Narrator = signals + event detector + director + voice output, behind one call per step.

    narrator = Narrator(actions, voice_dir="sounds/narrator", level="1-1")
    ...every agent step, after the guide decided cue_active:
    out = narrator.step(nes_rgb, value, logit, cue_active)
    out["sig"], out["events"], out["said"]

Works the same for the camera (warped 256x240 frame) and the emulator (base.screen).
"""
from pathlib import Path

from .director import Director, load_manifest
from .events import EventDetector
from .signals import SignalTracker

DEFAULT_VOICE_DIR = Path(__file__).resolve().parents[2] / "sounds" / "narrator"


def add_narrator_args(parser):
    g = parser.add_argument_group("narrator")
    g.add_argument("--narrator", choices=["on", "off"], default="on",
                   help="spoken commentary (needs clips from tools/render_lines.py)")
    g.add_argument("--chatty", choices=["quiet", "normal", "chatty"], default="normal")
    g.add_argument("--voice-dir", default=str(DEFAULT_VOICE_DIR), help="rendered clips + manifest.json")
    g.add_argument("--voice-ear", choices=["left", "right", "both"], default="right")
    g.add_argument("--guide-ear", choices=["left", "right", "both"], default="left",
                   help="ear for the jump tone")
    g.add_argument("--voice-volume", type=float, default=0.9)
    g.add_argument("--voice-duck", type=float, default=0.5,
                   help="voice volume factor while the jump tone plays")
    g.add_argument("--level", default=None,
                   help="level being played, e.g. 1-1 (for clear/death + halfway; see levels.json)")
    g.add_argument("--p-temp", type=float, default=1.0, help="softmax temperature for p_jump")
    return g


class Narrator:
    def __init__(self, actions, voice_dir=DEFAULT_VOICE_DIR, level=None, chatty="normal",
                 voice_ear="right", voice_volume=0.9, voice_duck=0.5, enabled=True,
                 p_temp=1.0, seed=None, log=False):
        self.tracker = SignalTracker(actions, temperature=p_temp)
        self.detector = EventDetector(level=level)
        self.log = log
        self.director = None
        if level and self.detector.level_length is None:
            print(f"Narrator: no length for level {level} in levels.json - "
                  f"resets will use neutral 'retry' lines")
        if enabled:
            try:
                manifest = load_manifest(voice_dir)
            except (OSError, ValueError, KeyError) as e:
                print(f"Narrator: no voice clips in {voice_dir} ({e.__class__.__name__}) - "
                      f"run tools/render_lines.py first. Events are still detected/logged.")
            else:
                from .audio import VoiceOut  # pygame only needed with a voice
                voice = VoiceOut(voice_ear, voice_volume, voice_duck)
                self.director = Director(manifest, voice, chatty=chatty, seed=seed)

    @classmethod
    def from_args(cls, args, actions, level=None):
        return cls(actions, voice_dir=args.voice_dir, level=args.level or level,
                   chatty=args.chatty, voice_ear=args.voice_ear, voice_volume=args.voice_volume,
                   voice_duck=args.voice_duck, enabled=args.narrator == "on",
                   p_temp=args.p_temp, log=getattr(args, "log", False))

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
                print(f"  [voice] {said['name']}: \"{said['text']}\"", flush=True)
        return {"sig": sig, "events": events, "said": said}

    def log_fields(self, out):
        """Flat dict for the CSV logger."""
        row = dict(out["sig"])
        row["events"] = "|".join(e["name"] for e in out["events"])
        row["said"] = f"{out['said']['name']}: {out['said']['text']}" if out["said"] else ""
        row["dist"] = round(self.detector.dist, 1)
        row["attempt"] = self.detector.attempt
        return row
