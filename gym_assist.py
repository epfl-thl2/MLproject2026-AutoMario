"""
Human plays Mario; the trained agent gives AUDIO CUES, driven by RAM position and
height instead of by time. The agent has three actions (--action-set assist):
STOP (noop), RUN (right), JUMP (right+A). The human is always free to play however
they like: every key combination works, the cues are only suggestions.

Controls (click the game window first):
    Arrow keys = move / duck     Z or SPACE = A (jump)     X = B (run / fireball)     ESC = quit
    (the agent never uses B, so its suggestions assume you are not sprinting)

Sounds (all synthesized, so no extract_sound.py needed):
    HIGH tone  = JUMP. Press jump when it starts, let go when it stops.
                 short blip = quick tap, long tone = hold.
    LOW  tone  = STOP. Let go of right and wait while it plays; carry on when it stops.
    falling sweep = Mario died.
    Silence    = RUN: keep holding right.

How it works:
    1. When no cue is pending, the agent plays up to --horizon steps on its own
       (emulator saved, then restored) and we record WHERE (world x) it next starts a
       ground jump (and HOW FAR it rises before releasing A) or a stop that lasts at
       least --min-stop-steps.
    2. That target x is kept fixed. Each step we estimate the human's speed from
       their real movement and play the cue when they are --reaction seconds away.
    3. After a HOLD cue, the tone keeps playing until the human has risen as far as the
       agent did (or hits the jump apex, since holding does nothing after it), then stops.
    4. After a STOP cue, the tone keeps playing while the agent, looking at the human's
       real current state, still wants to stop (so it adapts to e.g. a goomba that has
       not passed yet), then ends.
"""
from __future__ import division
import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import math
from collections import deque

import gym
import numpy as np
import pygame
import torch
import sys

from environment import process_frame, frame_stack, NormalizedEnv, ACTION_SETS, mario_env
from model import MarioNET
if sys.platform.startswith("linux"):
    os.environ["SDL_AUDIODRIVER"] = "pulseaudio"


gym.logger.set_level(40)

parser = argparse.ArgumentParser(description="MARIO_ASSIST")
parser.add_argument("-ev", "--env", default="SuperMarioBros-v0")
parser.add_argument("-lmr", "--load-model-dir", default="trained_models/")
parser.add_argument("-as", "--action-set", default="assist", choices=sorted(ACTION_SETS),
                    help="assist = noop/right/right+A, full = the original 10 actions. "
                         "Default: detected from the checkpoint")
parser.add_argument("-mel", "--max-episode-length", type=int, default=100000)
parser.add_argument("-sr", "--skip-rate", type=int, default=4)
parser.add_argument("-hs", "--hidden-size", type=int, default=512)
parser.add_argument("-tps", "--time-per-stage", type=int, default=400)
parser.add_argument("-s", "--seed", type=int, default=1)
parser.add_argument("-lrs", "--load-rms-stats", action=argparse.BooleanOptionalAction, default=True,
                    help="load the observation stats in test_env_data/ the models were trained with (-lrs). "
                         "On by default: without them the policy sees wrongly scaled frames and gives no cues")
parser.add_argument("--fps", type=int, default=60, help="emulator frames per second")
parser.add_argument("--scale", type=int, default=2, help="window size multiplier")

# --- cue timing (the knobs you will actually tune)
parser.add_argument("--reaction", type=float, default=0.40,
                    help="seconds before the jump point at which the cue plays")
parser.add_argument("--horizon", type=int, default=8,
                    help="agent steps to look ahead for its next jump (16 = ~1 s at skip 4)")
parser.add_argument("--tap-steps", type=int, default=2,
                    help="agent holds of <= this many steps are cued as a TAP (no release tick)")
parser.add_argument("--max-hold", type=int, default=10,
                    help="longest jump hold (steps) followed in the rollout")
parser.add_argument("--min-stop-steps", type=int, default=3,
                    help="the agent must want to stop for at least this many steps (1 step = 67 ms) "
                         "before a STOP cue is given; filters one-step flickers")
parser.add_argument("--max-stop", type=int, default=45,
                    help="failsafe: end a STOP tone after this many steps even if the agent still stops")
parser.add_argument("--resume-steps", type=int, default=2,
                    help="the STOP tone ends once the agent has wanted to move for this many steps in a row")

# --- robustness
parser.add_argument("--min-ground-steps", type=int, default=2,
                    help="steps Mario must be on the ground before a cue (time to release A)")
parser.add_argument("--target-ttl", type=int, default=150,
                    help="steps before an unused jump target is discarded")
parser.add_argument("--pass-px", type=int, default=8,
                    help="discard a target once the player is this many px past it")
parser.add_argument("--replan-every", type=int, default=2,
                    help="when no target is pending, re-run the rollout every N steps (saves CPU)")
parser.add_argument("--cue-timeout", type=int, default=12,
                    help="steps to wait for the player to jump after a cue")

# --- audio / debugging
parser.add_argument("--audio-buffer", type=int, default=256,
                    help="mixer buffer in samples (256 = ~6 ms; use 512 if audio crackles)")
parser.add_argument("--log", action="store_true", help="print cue events and takeoff errors")
args = parser.parse_args()

torch.manual_seed(args.seed)

# ----------------------------------------------------------------- env / model
# The checkpoint decides the action set: its actor head has one row per action.
ckpt_path = f"{args.load_model_dir}{args.env}.dat"
checkpoint = torch.load(ckpt_path, map_location=lambda s, l: s)
n_actions = checkpoint["actor_linear.weight"].shape[0]
set_for_size = {len(v): k for k, v in ACTION_SETS.items()}
if n_actions not in set_for_size:
    raise SystemExit(f"{ckpt_path} has {n_actions} actions, expected one of {sorted(set_for_size)}")
if args.action_set is None:
    args.action_set = set_for_size[n_actions]
    print(f"checkpoint has {n_actions} actions -> using --action-set {args.action_set}")
elif len(ACTION_SETS[args.action_set]) != n_actions:
    raise SystemExit(f"--action-set {args.action_set} has {len(ACTION_SETS[args.action_set])} actions "
                     f"but {ckpt_path} has {n_actions}; use --action-set {set_for_size[n_actions]} or drop the flag")

env = mario_env(args.env, args)  # outermost wrapper is JoypadSpace
joy = env
base = env.unwrapped


def find_wrapper(e, cls):
    while e is not None:
        if isinstance(e, cls):
            return e
        e = getattr(e, "env", None)
    raise RuntimeError(f"{cls.__name__} not found in wrapper chain")


def rebuild_start_backup():
    """nes-py has ONE emulator save slot: reset() restores it, and the level start is stored there.
    rollout() reuses that slot for its look-ahead, so after a game over the game would restart from
    the last look-ahead snapshot (possibly mid-death, dying again every frame). Before a real reset,
    rebuild the level-start snapshot the same way gym_super_mario_bros does when it is created."""
    base._has_backup = False
    base.reset()               # hard reset of the console (no backup -> real power-on reset)
    base._skip_start_screen()  # also writes the stage for single-stage envs
    base._backup()


norm = find_wrapper(env, NormalizedEnv)
stack = find_wrapper(env, frame_stack)
if args.load_rms_stats:
    norm.load("test_env_data")
norm.set_training_off()

model = MarioNET(env.observation_space.shape[0], env.action_space, args)
model.load_state_dict(checkpoint)
model.eval()

# --------------------------------------------------------------------- display
pygame.mixer.pre_init(44100, -16, 2, args.audio_buffer)  # must come before pygame.init()
pygame.init()
H, W = base.screen.shape[:2]
window = pygame.display.set_mode((W * args.scale, H * args.scale))
pygame.display.set_caption("Mario - you're in control (ESC to quit)")
clock = pygame.time.Clock()

raw_step = base.step  # real emulator step (no drawing)


def draw_step(action):
    """Emulator step that also draws the frame and paces the game to real time."""
    result = raw_step(action)
    surf = pygame.surfarray.make_surface(np.ascontiguousarray(base.screen.swapaxes(0, 1)))
    window.blit(pygame.transform.scale(surf, window.get_size()), (0, 0))
    pygame.display.flip()
    pygame.event.pump()
    clock.tick(args.fps)
    return result


base.step = draw_step  # every frame the wrappers request now gets drawn

# ---------------------------------------------------------------------- sounds
mix_freq, _, mix_ch = pygame.mixer.get_init()


def make_tone(seconds, hz, hz_end=None, vol=0.10, fade_ms=4):
    """Square-wave beep, optionally sweeping hz -> hz_end, with short fades (no clicks)."""
    n = max(int(mix_freq * seconds), 2)
    freq = np.linspace(hz, hz_end if hz_end else hz, n)
    wave = np.sign(np.sin(2 * np.pi * np.cumsum(freq) / mix_freq))
    fade = max(1, min(int(fade_ms / 1000 * mix_freq), n // 2))
    env_ = np.ones(n)
    if fade_ms:
        env_[:fade] = np.linspace(0, 1, fade)
        env_[-fade:] = np.linspace(1, 0, fade)
    data = (wave * env_ * vol * 32767).astype(np.int16)
    if mix_ch == 2:
        data = np.column_stack([data, data])
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))


JUMP_HZ = 700
STOP_HZ = 250
snd_tap = make_tone(0.08, JUMP_HZ)                      # quick blip = tap
snd_hold = make_tone(0.1, JUMP_HZ, fade_ms=0)           # 70 whole cycles: loops seamlessly
snd_stop = make_tone(0.1, STOP_HZ, fade_ms=0)           # 25 whole cycles: low tone, loops seamlessly
snd_death = make_tone(0.70, 500, 120)                   # descending sweep
ch_cue, ch_death = pygame.mixer.Channel(0), pygame.mixer.Channel(1)

# ------------------------------------------------------------ human -> action id
ACTIONS = ACTION_SETS[args.action_set]
action_for = {frozenset(set(b) - {"NOOP"}): i for i, b in enumerate(ACTIONS)}


def human_action():
    k = pygame.key.get_pressed()
    pressed = set()
    if k[pygame.K_RIGHT]:
        pressed.add("right")
    elif k[pygame.K_LEFT]:
        pressed.add("left")
    if k[pygame.K_DOWN]:
        pressed.add("down")
    if k[pygame.K_z] or k[pygame.K_SPACE]:
        pressed.add("A")
    if k[pygame.K_x]:
        pressed.add("B")
    pressed = frozenset(pressed)
    if pressed not in action_for:
        # Button combo the agent's action set doesn't have (e.g. plain "left").
        # Register it as an extra, human-only action; the model's action space is untouched.
        byte = sum(joy._button_map[b] for b in pressed)
        idx = max(joy._action_map) + 1
        joy._action_map[idx] = byte
        action_for[pressed] = idx
    return action_for[pressed]


# ------------------------------------------------------------------ RAM helpers
# Addresses are from memory of the SMB RAM map: verify them with --log / by printing.
def s8(v):
    return v - 256 if v > 127 else v


def world_x():   return int(base.ram[0x6D]) * 256 + int(base.ram[0x86])  # page*256 + x in page
def y_pos():     return int(base.ram[0xCE])                              # screen y, grows downward
def y_speed():   return s8(int(base.ram[0x9F]))                          # negative = rising
def on_ground(): return int(base.ram[0x1D]) == 0                         # 0 = standing on ground


def is_jump(a):
    return "A" in ACTIONS[a]


def is_stop(a):
    return ACTIONS[a] == ["NOOP"]


def note(msg):
    if args.log:
        print(msg, flush=True)


# ----------------------------------------------------------------- agent logic
@torch.no_grad()
def policy(obs, hx, cx):
    _, logit, hx, cx = model(torch.from_numpy(obs), hx, cx)
    return int(logit.argmax(1).item()), hx, cx


def normalize(x):
    return np.clip((x - norm.obs_rms.mean) / np.sqrt(norm.obs_rms.var + 1e-8), -10.0, 10.0)


def rollout(a0, hx, cx):
    """Let the agent play on its own and find what it does NEXT from the ground: a jump or a stop.

    Returns one of
        {"kind": "jump", "x": takeoff world x, "rise": px it climbs before releasing A, "hold": steps A is held}
        {"kind": "stop", "x": world x where it stops}      (it wanted to stop >= --min-stop-steps steps)
    or None if neither happens within --horizon steps. The emulator is rewound afterwards."""
    base._backup()
    saved = {k: v for k, v in vars(base).items() if isinstance(v, (bool, int, float))}
    frames = deque(list(stack.frames), maxlen=4)
    action, prev_jump, onset, cand, n = a0, False, None, None, 0
    try:
        while n <= args.horizon + max(args.max_hold, args.min_stop_steps):
            jump, stop = is_jump(action), is_stop(action)
            if onset is None:
                # a stop candidate may run past the horizon, only to be confirmed
                if n > args.horizon and cand is None:
                    break
                if jump and not prev_jump and on_ground():
                    onset = {"kind": "jump", "x": world_x(), "y": y_pos(), "n": n}
                    cand = None
                elif stop and on_ground():
                    if cand is None:
                        cand = {"kind": "stop", "x": world_x(), "n": n}
                    elif n - cand["n"] >= args.min_stop_steps:
                        onset = cand          # confirmed: nothing to follow, the cue ends on the live policy
                        break
                else:
                    cand = None               # the stop was too short to be worth a cue
            # following the jump: stop at release, at the apex, or at the hold cap
            elif (not jump) or y_speed() >= 0 or n - onset["n"] >= args.max_hold:
                break
            prev_jump = jump

            byte = joy._action_map[action]
            done = False
            for _ in range(args.skip_rate):
                screen, _, done, _ = raw_step(byte)  # raw_step: no drawing, no pacing
                if done:
                    break
            n += 1
            if done:
                break
            frames.append(process_frame(screen))
            obs = normalize(np.stack(frames, axis=0).reshape(1, 4, 80, 80))
            action, hx, cx = policy(obs, hx, cx)

        if onset is not None and onset["kind"] == "jump":
            onset["rise"] = onset["y"] - y_pos()   # height gained when A was released
            onset["hold"] = n - onset["n"]
    finally:
        base._restore()
        vars(base).update(saved)
    return onset


# ---------------------------------------------------------------- cue state
class Cue:
    """idle -> cued (beep played, waiting for takeoff) -> airborne (waiting for release height) -> idle
    idle -> stopping (low tone playing while the agent still wants to stop) -> idle"""

    def __init__(self):
        self.reset()

    def reset(self):
        self.target = None          # pending jump point from the rollout (kept fixed)
        self.phase = "idle"
        self.cued_steps = 0
        self.tap = False
        self.rise = 0
        self.fired_x = 0
        self.takeoff_y = 0
        self.last_ground_y = 0
        self.last_ground_x = 0
        self.click_done = True
        self.ground_steps = 0
        self.plan_wait = 0
        self.dying = False
        self.stop_steps = 0         # how long the STOP tone has been playing
        self.move_steps = 0         # consecutive steps the agent has wanted to move during a STOP tone


V_MIN = 0.3   # px/frame: slower than this counts as "not approaching" (no cue, no division blowup)
st = Cue()
x_hist = deque(maxlen=4)
errs = []     # takeoff x minus target x for each guided jump (+ = player jumped late)
zeros = lambda: torch.zeros(1, args.hidden_size)

# ------------------------------------------------------------------- main loop
obs = env.reset()
hx, cx = zeros(), zeros()
running = True
try:
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
        if not running:
            break

        # ---- read the human's real state
        g, x, y, vy = on_ground(), world_x(), y_pos(), y_speed()
        x_hist.append(x)
        vx = (x_hist[-1] - x_hist[0]) / (max(len(x_hist) - 1, 1) * args.skip_rate)  # px per frame
        st.ground_steps = st.ground_steps + 1 if g else 0
        if g:
            st.last_ground_y, st.last_ground_x = y, x

        a0, hx_next, cx_next = policy(obs, hx, cx)  # also keeps the LSTM state in sync

        # ---- 1) follow a guided jump: takeoff, then the release tick by height
        if st.phase == "cued":
            st.cued_steps += 1
            if not g and vy < 0:
                st.phase = "airborne"
                st.takeoff_y = st.last_ground_y
                st.click_done = st.tap            # taps are a single blip, nothing to stop
                errs.append(st.last_ground_x - st.fired_x)
                note(f"takeoff x={st.last_ground_x} target={st.fired_x} err={errs[-1]:+d}px")
            elif st.cued_steps > args.cue_timeout:
                st.phase = "idle"
                ch_cue.fadeout(15)
        elif st.phase == "airborne":
            if g:
                st.phase = "idle"
                ch_cue.fadeout(15)
            elif not st.click_done and (st.takeoff_y - y >= st.rise or vy >= 0):
                ch_cue.fadeout(15)                # tone stops = let go (or apex: holding is pointless)
                st.click_done = True
                note(f"release  rose={st.takeoff_y - y}px (agent rose {st.rise}px)")

        elif st.phase == "stopping":
            st.stop_steps += 1
            st.move_steps = 0 if is_stop(a0) else st.move_steps + 1
            if st.move_steps >= args.resume_steps or st.stop_steps > args.max_stop or not g:
                st.phase = "idle"
                ch_cue.fadeout(15)                # tone stops = carry on
                note(f"resume after {st.stop_steps} steps")

        # ---- 2) drop a stale target
        if st.target:
            st.target["ttl"] -= 1
            if st.target["ttl"] <= 0 or x - st.target["x"] > args.pass_px:
                st.target = None

        # ---- 3) look for the agent's next jump (only when nothing is pending)
        if st.phase == "idle" and st.target is None and not st.dying:
            st.plan_wait -= 1
            if st.plan_wait <= 0:
                st.plan_wait = args.replan_every
                st.target = rollout(a0, hx_next, cx_next)
                if st.target:
                    st.target["ttl"] = args.target_ttl
                    if st.target["kind"] == "jump":
                        note(f"target JUMP x={st.target['x']} (now {x}) hold={st.target['hold']} "
                             f"rise={st.target['rise']}px")
                    else:
                        note(f"target STOP x={st.target['x']} (now {x})")

        # ---- 4) fire the cue when the human is --reaction seconds from the jump point
        if (st.target and st.phase == "idle" and g and not st.dying
                and st.ground_steps >= args.min_ground_steps):
            dx = st.target["x"] - x
            if dx <= 0:
                eta = 0.0
            elif vx > V_MIN:
                eta = dx / vx / 60.0
            else:
                eta = math.inf
            if eta <= args.reaction:
                t = st.target
                st.target = None
                if t["kind"] == "stop":
                    ch_cue.play(snd_stop, loops=-1)   # keeps sounding while the agent still wants to stop
                    st.phase, st.stop_steps, st.move_steps = "stopping", 0, 0
                    note(f"CUE STOP at x={x} (target {t['x']}, eta={eta:.2f}s)")
                else:
                    st.tap = t["hold"] <= args.tap_steps
                    if st.tap:
                        ch_cue.play(snd_tap)
                    else:
                        ch_cue.play(snd_hold, loops=-1)   # keeps sounding until release height
                    st.phase, st.cued_steps = "cued", 0
                    st.rise, st.fired_x = t["rise"], t["x"]
                    note(f"CUE {'TAP' if st.tap else 'HOLD'} at x={x} (target {st.fired_x}, eta={eta:.2f}s)")
        hx, cx = hx_next, cx_next

        # ---- the human's move
        obs, _, done, _ = env.step(human_action())

        # ---- death sound, once per death
        dying_now = bool(base._is_dying or base._is_dead)
        if dying_now and not st.dying:
            pygame.mixer.stop()
            ch_death.play(snd_death)
            st.target, st.phase = None, "idle"
        st.dying = dying_now

        if done:
            if env.was_real_done:      # game over / out of time: the real reset restores the save slot
                rebuild_start_backup()
            obs = env.reset()
            hx, cx = zeros(), zeros()
            st.reset()
            x_hist.clear()
except KeyboardInterrupt:
    pass
finally:
    if errs:
        print(f"guided jumps: {len(errs)}  mean takeoff error: {np.mean(errs):+.1f}px  "
              f"mean |error|: {np.mean(np.abs(errs)):.1f}px  (+ = player jumped late)")
    env.close()
    pygame.quit()