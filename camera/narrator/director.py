"""
Director: decides WHICH line plays and WHEN.

Rules (time in game seconds = steps / 15):
  * every event type has priority / expiry / cooldown / chance (from lines.yaml via the manifest)
  * at most one line at a time, and a minimum gap between lines (by chattiness preset)
  * a new line never STARTS while the guide is cueing or about to cue a jump
    (cue on, p_jump rising, or < calm_after_cue_s since the last cue). Priority-3 lines
    (resets, level clear) only need the cue to be off.
  * a line that is already playing continues, ducked while the jump tone plays
  * filler fills silences: only when calm, after filler_gap_s without any line
  * no line repeats until all variants of that event have been used
  * events with the same `group` share one cooldown (e.g. all the death lines)
"""
import json
import random
from pathlib import Path

STEPS_PER_S = 15.0

PRESETS = {
    "quiet": dict(min_gap_s=6.0, filler_gap_s=20.0, chance=0.8),
    "normal": dict(min_gap_s=2.5, filler_gap_s=12.0, chance=1.2),
    "chatty": dict(min_gap_s=1.8, filler_gap_s=7.0, chance=1.4),
}


def load_manifest(voice_dirs):
    """One voice dir, or several (a cast): their clips are pooled per event."""
    if isinstance(voice_dirs, (str, Path)):
        voice_dirs = [voice_dirs]
    merged = None
    for d in voice_dirs:
        with open(Path(d) / "manifest.json", encoding="utf-8") as f:
            m = json.load(f)
        for ev in m["events"].values():
            for clip in ev["clips"]:
                clip["path"] = str(Path(d) / clip["file"])
                clip["voice"] = m.get("voice", Path(d).name)
        if merged is None:
            merged = m
        else:
            for name, ev in m["events"].items():
                merged["events"].setdefault(name, {**ev, "clips": []})["clips"] += ev["clips"]
    return merged


class Director:
    def __init__(self, manifest, voice, chatty="normal", seed=None,
                 calm_after_cue_s=0.5, calm_p_jump=0.3):
        self.events = manifest["events"]
        self.voice = voice
        self.p = PRESETS[chatty]
        self.rng = random.Random(seed)
        self.calm_after = calm_after_cue_s
        self.calm_p = calm_p_jump
        self.queue = []
        self.busy_until = -1.0
        self.last_end = -1e9
        self.current_prio = None
        self.last_said = {}
        self.used = {}
        self.cue_was_on = False
        self.last_cue_end = -1e9
        self.p_high_since = None
        self.fillers = [k for k in self.events if k.startswith("filler")]
        if voice is not None:
            voice.preload([c["path"] for ev in self.events.values() for c in ev["clips"]])

    # ------------------------------------------------------------ choose clip
    def _pick_clip(self, name, slot):
        clips = self.events[name]["clips"]
        idx = [i for i, c in enumerate(clips) if slot is not None and c.get("slot") == slot]
        if not idx:
            idx = [i for i, c in enumerate(clips) if c.get("slot") is None]
        if not idx:
            return None
        # no-repeat goes by TEXT, so a voice cast doesn't say the same sentence twice in a row
        used = self.used.setdefault(name, [])
        texts = {clips[i]["text"] for i in idx}
        fresh = [i for i in idx if clips[i]["text"] not in used]
        if not fresh:
            last = used[-1] if used else None
            used[:] = [u for u in used if u not in texts]
            fresh = [i for i in idx if clips[i]["text"] != last] or idx
        i = self.rng.choice(fresh)
        used.append(clips[i]["text"])
        return clips[i]

    @staticmethod
    def _slot_for(name, ev, ctx):
        if name in ("attempt", "jump_streak"):
            return ev.get("n")
        if name == "filler_attempt":
            return ctx.get("attempt")
        if name == "stuck":
            return "start" if ev.get("at_start") else None
        return None

    # ----------------------------------------------------------------- queue
    def _enqueue(self, ev, now, ctx):
        name = ev["name"]
        cfg = self.events.get(name)
        if cfg is None or not cfg["clips"]:
            return
        if now - self.last_said.get(cfg.get("group", name), -1e9) < cfg.get("cooldown_s", 0.0):
            return
        if self.rng.random() > min(1.0, cfg.get("chance", 1.0) * self.p["chance"]):
            return
        if any(q["name"] == name for q in self.queue):
            return
        slot = self._slot_for(name, ev, ctx)
        if slot is not None and not any(c.get("slot") == slot for c in cfg["clips"]) \
                and not any(c.get("slot") is None for c in cfg["clips"]):
            return
        self.queue.append({
            "name": name, "slot": slot, "prio": cfg.get("priority", 1),
            "created": now, "expires": now + cfg.get("expiry_s", 2.0),
        })

    def _filler(self, now, ctx):
        options = []
        for name in self.fillers:
            cfg = self.events[name]
            if now - self.last_said.get(name, -1e9) < cfg.get("cooldown_s", 0.0):
                continue
            if name == "filler_attempt" and ctx.get("attempt", 1) < 2:
                continue
            ev = {"name": name}
            slot = self._slot_for(name, ev, ctx)
            if slot is not None and not any(c.get("slot") == slot for c in cfg["clips"]):
                continue
            options += [name] * max(1, int(cfg.get("weight", 1)))
        if options:
            self._enqueue({"name": self.rng.choice(options)}, now, ctx)

    # ------------------------------------------------------------------ main
    def update(self, step, events, cue_active, p_jump_s, ctx):
        """Call once per agent step. Returns the line started this step (dict) or None."""
        now = step / STEPS_PER_S
        if self.cue_was_on and not cue_active:
            self.last_cue_end = now
        self.cue_was_on = cue_active
        if self.voice is not None:
            self.voice.duck(cue_active)

        for ev in events:
            self._enqueue(ev, now, ctx)

        # A high p_jump without a tone only holds lines back briefly: if the model keeps
        # "wanting" to jump for > 2 s (stuck at a wall, tone capped), talking is fine.
        if p_jump_s >= self.calm_p:
            self.p_high_since = now if self.p_high_since is None else self.p_high_since
        else:
            self.p_high_since = None
        jump_building = self.p_high_since is not None and now - self.p_high_since < 2.0
        calm = (not cue_active and not jump_building
                and now - self.last_cue_end >= self.calm_after)
        free = now >= self.busy_until
        if free and self.current_prio is not None:
            self.current_prio = None
        if free and not self.queue and calm and now - self.last_end >= self.p["filler_gap_s"]:
            self._filler(now, ctx)

        self.queue = [q for q in self.queue if q["expires"] >= now]
        if not self.queue:
            return None
        item = max(self.queue, key=lambda q: (q["prio"], q["created"]))

        interrupt = (not free and self.current_prio == 0 and item["prio"] >= 3)
        gap = min(self.p["min_gap_s"], 1.0) if item["prio"] >= 3 else self.p["min_gap_s"]
        if not (free or interrupt) or now - self.last_end < gap and not interrupt:
            return None
        if not (calm or (item["prio"] >= 3 and not cue_active)):
            return None

        clip = self._pick_clip(item["name"], item["slot"])
        self.queue.remove(item)
        if clip is None:
            return None
        if self.voice is not None:
            if interrupt:
                self.voice.stop()
            self.voice.play(clip["path"])
        dur = float(clip.get("duration", 2.0))
        self.busy_until = now + dur
        self.last_end = now + dur
        self.current_prio = item["prio"]
        self.last_said[item["name"]] = now
        group = self.events[item["name"]].get("group")
        if group:
            self.last_said[group] = now
        return {"name": item["name"], "text": clip["text"], "file": clip["file"],
                "voice": clip.get("voice"), "waited_s": round(now - item["created"], 2)}
