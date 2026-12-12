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
PLACEHOLDERS = ("say", "espeak", "silent")


def resolve_voice_dirs(lang="en", voice="say", voice_dir=None):
    """sounds/narrator/<lang>/<voice>/ ; voice 'mix' = every cloned voice of that language."""
    if voice_dir:
        return [Path(voice_dir)]
    base = NARRATOR_SOUNDS / lang
    if voice == "mix":
        dirs = sorted(p.parent for p in base.glob("*/manifest.json"))
        cloned = [d for d in dirs if d.name not in PLACEHOLDERS]
        return cloned or dirs
    d = base / voice
    if not (d / "manifest.json").exists() and lang == "en" and voice in PLACEHOLDERS \
            and (NARRATOR_SOUNDS / "manifest.json").exists():
        return [NARRATOR_SOUNDS]  # clips rendered before languages existed
    return [d]


def add_narrator_args(parser):
    g = parser.add_argument_group("narrator")
    g.add_argument("--narrator", choices=["on", "off"], default="on",
                   help="spoken commentary (needs clips from tools/render_lines.py)")
    g.add_argument("--chatty", choices=["quiet", "normal", "chatty"], default="normal")
    g.add_argument("--lang", default="en", help="commentary language: en | sv")
    g.add_argument("--voice", default="say",
                   help="voice from voices.yaml (e.g. mario, vader, me, zlatan), 'mix' = the whole cast "
                        "taking turns, or the placeholder 'say' (default)")
    g.add_argument("--voice-dir", default=None, help="explicit clip folder (overrides --lang/--voice)")
    g.add_argument("--voice-ear", choices=["left", "right", "both"], default="right")
    g.add_argument("--guide-ear", choices=["left", "right", "both"], default="left",
                   help="ear for the jump tone")
    g.add_argument("--voice-volume", type=float, default=0.9)
    g.add_argument("--voice-duck", type=float, default=0.5,
                   help="voice volume factor while the jump tone plays")
    g.add_argument("--level", default=None,
                   help="level being played, e.g. 1-1 (for clear/death + halfway; see levels.json)")
    g.add_argument("--p-temp", type=float, default=1.0, help="softmax temperature for p_jump")
    g.add_argument("--reset-match", type=float, default=None,
                   help="reset detection threshold (default 5.5); raise it if deaths are missed with "
                        "a camera, lower it if resets fire mid-level. Check start_diff in a --log-csv")
    return g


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
                      f"run tools/render_lines.py first. Events are still detected/logged.")
            else:
                print(f"Narrator voice: {', '.join(d.name for d in map(Path, voice_dirs))} "
                      f"({manifest.get('lang', '?')})")
                from .audio import VoiceOut  # pygame only needed with a voice
                voice = VoiceOut(voice_ear, voice_volume, voice_duck)
                self.director = Director(manifest, voice, chatty=chatty, seed=seed)

    @classmethod
    def from_args(cls, args, actions, level=None):
        dirs = resolve_voice_dirs(args.lang, args.voice, args.voice_dir)
        return cls(actions, voice_dirs=dirs, level=args.level or level,
                   chatty=args.chatty, voice_ear=args.voice_ear, voice_volume=args.voice_volume,
                   voice_duck=args.voice_duck, enabled=args.narrator == "on",
                   p_temp=args.p_temp, log=getattr(args, "log", False),
                   reset_match=getattr(args, "reset_match", None))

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
