"""
Event detector: turns per-step signals (signals.py) + the guide's cue state into
narrator events. Camera-only: no RAM. Time is counted in agent steps (15 per second).

Every event is a dict: {"name": ..., "step": ..., plus context such as attempt / dist}.

Reset events (death or level clear makes the screen jump back to the level's start frame):
    session_start   first step of the session
    level_clear     distance at the reset >= clear_frac * level length (needs levels.json)
    quick_death     died within quick_death_s of the (re)start
    near_miss       died during a jump cue or right after one
    same_spot       died within same_spot_px of an earlier death
    attempt         milestone attempt numbers (ctx: n)
    death           any other death
    retry           reset when the level length is unknown (can't tell death from clear)

During play:
    new_best        further than the best attempt so far
    danger_spot     approaching a place where Mario died before
    past_spot       got past the most common death spot
    halfway, almost_there
    ahead_of_pace   further than the best attempt was at the same time
    jump_streak     N successful cues in a row (ctx: n)
    big_jump        a long cue (high jump) that worked
    busy_survived   many cues in a short time, then calm
    stuck           no scrolling for a while (ctx: at_start)
    on_a_roll       fast scrolling for a while
    underground, outside
    points          HUD score digits changed
"""
import json
from collections import deque
from pathlib import Path

STEPS_PER_S = 15.0
LEVELS_FILE = Path(__file__).with_name("levels.json")

DEFAULTS = dict(
    reset_match=5.5,        # start_diff (edge difference) below this = the level start again
                            # (emulator: 0 at a reset; camera with moiré: ~1-4; normal play: 8+)
    reset_far=8.0,          # ...and since the last reset it must have been further away than this
    reset_drop=2.5,         # ...and it must have dropped by at least max(this, half) in ONE step:
                            # a real reset is a cut; repeating backgrounds only line up gradually
    min_conf=0.2,           # scroll estimates below this phase-correlation response are ignored
    max_scroll=16.0,        # px per step; NES scrolls at most ~3 px/frame = 12 px/step
    clear_frac=0.9,
    quick_death_s=3.0,
    near_miss_s=1.5,
    same_spot_px=120.0,
    spot_warn_px=(400.0, 150.0),  # warn while the next death spot is this far ahead (max, min)
    past_spot_px=120.0,
    min_best_px=300.0,      # "new best" / pace only once an earlier attempt got this far
    best_margin_px=48.0,
    pace_ahead_px=160.0,
    jump_ok_s=1.5,          # a cue counts as successful if no reset follows within this time
    jump_ok_px=16.0,        # ...and the screen scrolled at least this far
    big_jump_steps=12,      # cue held >= 0.8 s = big jump
    busy_cues=4, busy_window_s=5.0, busy_calm_s=2.0,
    streak_milestones=(5, 10, 15, 20, 30, 40, 50),
    attempt_milestones=(3, 5, 10, 15, 20, 25, 30, 40, 50),
    stuck_s=5.0, stuck_scroll=0.5,
    roll_s=8.0, roll_scroll=9.0,
    dark_level=40.0, dark_hold_s=1.0,
    score_thresh=1.0,       # % of score-digit pixels flipped
    score_debounce_steps=8, score_ignore_after_reset=6,
)


def load_level_lengths(path=LEVELS_FILE):
    try:
        with open(path) as f:
            return {k: float(v) for k, v in json.load(f).items() if not k.startswith("_")}
    except (OSError, ValueError):
        return {}


class EventDetector:
    def __init__(self, level=None, level_length=None, **overrides):
        self.cfg = dict(DEFAULTS)
        self.cfg.update(overrides)
        if level_length is None and level:
            level_length = load_level_lengths().get(level)
        self.level_length = level_length
        self.step = 0
        self.attempt = 1
        self.best_dist = 0.0
        self.best_curve = []
        self.death_spots = []
        self.dark = None
        self.prev_diff = None
        self._new_attempt()

    # ---------------------------------------------------------------- helpers
    def _s(self, seconds):
        return int(round(seconds * STEPS_PER_S))

    def _new_attempt(self):
        self.start_step = self.step
        self.dist = 0.0
        self.curve = []
        self.max_diff = 0.0
        self.said = set()          # once-per-attempt events already emitted
        self.streak = 0
        self.cue_on = False
        self.cue_start = None
        self.last_cue_end = -10 ** 9
        self.cue_onsets = deque()
        self.pending = []          # (end_step, cue_len, dist_at_end)
        self.still = 0
        self.scrolls = deque(maxlen=self._s(self.cfg["roll_s"]))
        self.rolling = False
        self.busy_mark = -10 ** 9
        self.last_score = -10 ** 9
        self.dark_count = 0

    def _ev(self, name, **ctx):
        return {"name": name, "step": self.step, "attempt": self.attempt, "dist": round(self.dist), **ctx}

    # ------------------------------------------------------------------ reset
    def _on_reset(self, cue_active):
        c = self.cfg
        dur_s = (self.step - self.start_step) / STEPS_PER_S
        dist = self.dist
        near = cue_active or (self.step - self.last_cue_end) <= self._s(c["near_miss_s"])
        cleared = self.level_length is not None and dist >= c["clear_frac"] * self.level_length

        if self.level_length is None:
            name, death = "retry", True
        elif cleared:
            name, death = "level_clear", False
        elif self.attempt + 1 in c["attempt_milestones"]:
            name, death = "attempt", True
        elif near:
            name, death = "near_miss", True
        elif any(abs(dist - s) <= c["same_spot_px"] for s in self.death_spots):
            name, death = "same_spot", True
        elif dur_s < c["quick_death_s"]:
            name, death = "quick_death", True
        else:
            name, death = "death", True

        if death:  # (with an unknown level length every reset is treated as a death here)
            self.death_spots.append(dist)
        if dist > self.best_dist:
            self.best_dist, self.best_curve = dist, list(self.curve)
        self.attempt = 1 if name == "level_clear" else self.attempt + 1  # a clear starts a new run
        ev = self._ev(name, n=self.attempt, prev_dist=round(dist), duration_s=round(dur_s, 1))
        self._new_attempt()
        return ev

    # --------------------------------------------------------------- spots
    def _spot_clusters(self):
        """Death spots grouped within same_spot_px -> list of (centre, count)."""
        out = []
        for s in sorted(self.death_spots):
            if out and s - out[-1][0] <= self.cfg["same_spot_px"]:
                centre, n = out[-1]
                out[-1] = ((centre * n + s) / (n + 1), n + 1)
            else:
                out.append((s, 1))
        return out

    # ------------------------------------------------------------------- main
    def update(self, sig, cue_active):
        """sig: dict from SignalTracker.update(); cue_active: is the guide's jump tone on."""
        c = self.cfg
        events = []
        self.step += 1

        if self.step == 1:
            self.dark = sig["bg_dark"] < c["dark_level"]
            events.append(self._ev("session_start"))

        # ---- reset: the screen CUTS back to the level start after having left it
        d, prev = sig["start_diff"], self.prev_diff
        self.prev_diff = d
        if (d < c["reset_match"] and self.max_diff > c["reset_far"] and prev is not None
                and prev - d >= max(c["reset_drop"], 0.5 * prev)):
            events.append(self._on_reset(cue_active))
            self.dark = sig["bg_dark"] < c["dark_level"]  # level start decides, silently
            self.cue_on = cue_active
            if cue_active:
                self.cue_start = self.step
            return events
        self.max_diff = max(self.max_diff, sig["start_diff"])

        # ---- distance travelled this attempt
        scroll = sig["scroll"]
        if sig["scroll_conf"] >= c["min_conf"] and 0.0 <= scroll <= c["max_scroll"]:
            self.dist += scroll
        self.curve.append(self.dist)
        k = len(self.curve) - 1

        # ---- cues: onsets, ends, success checks
        if cue_active and not self.cue_on:
            self.cue_start = self.step
            self.cue_onsets.append(self.step)
        elif self.cue_on and not cue_active:
            self.last_cue_end = self.step
            self.pending.append((self.step, self.step - self.cue_start, self.dist))
        self.cue_on = cue_active
        while self.cue_onsets and self.step - self.cue_onsets[0] > self._s(c["busy_window_s"]):
            self.cue_onsets.popleft()

        still_pending = []
        for end_step, cue_len, d_end in self.pending:
            if self.step - end_step < self._s(c["jump_ok_s"]):
                still_pending.append((end_step, cue_len, d_end))
            elif self.dist - d_end >= c["jump_ok_px"]:
                self.streak += 1
                if self.streak in c["streak_milestones"]:
                    events.append(self._ev("jump_streak", n=self.streak))
                elif cue_len >= c["big_jump_steps"]:
                    events.append(self._ev("big_jump"))
        self.pending = still_pending

        calm_for = self.step - self.last_cue_end
        if (not cue_active and calm_for == self._s(c["busy_calm_s"])
                and sum(1 for o in self.cue_onsets if o > self.busy_mark) >= c["busy_cues"]):
            events.append(self._ev("busy_survived"))
            self.busy_mark = self.step

        # ---- progress events (once per attempt each)
        def once(name, **ctx):
            if name not in self.said:
                self.said.add(name)
                events.append(self._ev(name, **ctx))

        if self.attempt > 1 and self.best_dist >= c["min_best_px"]:
            if self.dist > self.best_dist + c["best_margin_px"]:
                once("new_best", best=round(self.best_dist))
            if k < len(self.best_curve) and self.dist - self.best_curve[k] > c["pace_ahead_px"]:
                once("ahead_of_pace")

        clusters = self._spot_clusters()
        warn_max, warn_min = c["spot_warn_px"]
        for centre, n in clusters:
            if warn_min <= centre - self.dist <= warn_max:
                once(f"danger_spot@{int(centre)}", deaths=n)
        if clusters:
            centre, n = max(clusters, key=lambda x: x[1])
            if n >= 2 and self.dist > centre + c["past_spot_px"]:
                once(f"past_spot@{int(centre)}", deaths=n)

        L = self.level_length
        if L:
            if self.dist >= 0.5 * L:
                once("halfway")
            if self.dist >= 0.85 * L:
                once("almost_there")

        # ---- stuck / on a roll
        if not cue_active and abs(scroll) < c["stuck_scroll"]:
            self.still += 1
        else:
            self.still = 0
        if self.still == self._s(c["stuck_s"]):
            events.append(self._ev("stuck", at_start=self.dist < 50))

        self.scrolls.append(max(scroll, 0.0) if sig["scroll_conf"] >= c["min_conf"] else 0.0)
        if len(self.scrolls) == self.scrolls.maxlen:
            mean = sum(self.scrolls) / len(self.scrolls)
            if not self.rolling and mean >= c["roll_scroll"]:
                self.rolling = True
                events.append(self._ev("on_a_roll"))
            elif self.rolling and mean < 0.6 * c["roll_scroll"]:
                self.rolling = False

        # ---- scene: underground / outside (with hold time)
        dark_now = sig["bg_dark"] < c["dark_level"]
        if dark_now != self.dark:
            self.dark_count += 1
            if self.dark_count >= self._s(c["dark_hold_s"]):
                self.dark = dark_now
                self.dark_count = 0
                events.append(self._ev("underground" if dark_now else "outside"))
        else:
            self.dark_count = 0

        # ---- points
        if (sig["score_change"] > c["score_thresh"]
                and self.step - self.last_score > c["score_debounce_steps"]
                and self.step - self.start_step > c["score_ignore_after_reset"]):
            self.last_score = self.step
            events.append(self._ev("points"))

        # normalise "danger_spot@123" -> name "danger_spot" (+ where)
        for e in events:
            if "@" in e["name"]:
                e["name"], e["at"] = e["name"].split("@")
        return events

    def state(self):
        """Context the director can use for slot lines (attempt number, best distance, ...)."""
        L = self.level_length
        return {
            "attempt": self.attempt,
            "dist": self.dist,
            "best": self.best_dist,
            "frac": (self.dist / L) if L else None,
            "best_frac": (self.best_dist / L) if L else None,
        }
