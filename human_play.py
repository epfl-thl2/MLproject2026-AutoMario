"""
Human plays Mario; the trained agent gives LIVE AUDIO CUES for jumps directly from
its real-time policy output (no shadow emulator / lookahead rollout).

Controls (click the game window first):
    Arrow keys = move / duck     Z or SPACE = A (jump)     X = B (run / fireball)     ESC = quit

Sounds (all synthesized):
    A tone plays while you should hold jump. Press when it starts, let go when it stops.
    falling sweep = Mario died.
"""
from __future__ import division
import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import sys

import gym
import numpy as np
import pygame
import torch

from environment import mario_env, NormalizedEnv, CUSTOM_MOVEMENT
from model import MarioNET


gym.logger.set_level(40)

if sys.platform.startswith("linux"):
    os.environ["SDL_AUDIODRIVER"] = "pulseaudio"


parser = argparse.ArgumentParser(description="MARIO_ASSIST_LIVE")
parser.add_argument("-ev", "--env", default="SuperMarioBros-v0")
parser.add_argument("-lmr", "--load-model-dir", default="trained_models/")
parser.add_argument("-mel", "--max-episode-length", type=int, default=100000)
parser.add_argument("-sr", "--skip-rate", type=int, default=4)
parser.add_argument("-hs", "--hidden-size", type=int, default=512)
parser.add_argument("-tps", "--time-per-stage", type=int, default=400)
parser.add_argument("-s", "--seed", type=int, default=1)
parser.add_argument("-lrs", "--load-rms-stats", action="store_true",
                    help="load saved running-mean obs stats from test_env_data/")
parser.add_argument("--fps", type=int, default=60, help="emulator frames per second")
parser.add_argument("--scale", type=int, default=2, help="window size multiplier")

# --- cue & audio settings
parser.add_argument("--min-ground-steps", type=int, default=2,
                    help="steps Mario must be on the ground before allowing a new jump cue")
parser.add_argument("--max-cue-steps", type=int, default=25,
                    help="safety cap (in agent steps) on how long a hold tone plays")
parser.add_argument("--audio-buffer", type=int, default=256,
                    help="mixer buffer in samples (256 = ~6 ms; use 512 if audio crackles)")
parser.add_argument("--log", action="store_true", help="print live cue events")
args = parser.parse_args()

torch.manual_seed(args.seed)

# ----------------------------------------------------------------- env / model
env = mario_env(args.env, args)  # outermost wrapper is JoypadSpace
joy = env
base = env.unwrapped


def find_wrapper(e, cls):
    while e is not None:
        if isinstance(e, cls):
            return e
        e = getattr(e, "env", None)
    raise RuntimeError(f"{cls.__name__} not found in wrapper chain")


norm = find_wrapper(env, NormalizedEnv)
if args.load_rms_stats:
    norm.load("test_env_data")
norm.set_training_off()

model = MarioNET(env.observation_space.shape[0], env.action_space, args)
model.load_state_dict(
    torch.load(f"{args.load_model_dir}{args.env}.dat", map_location=lambda s, l: s)
)
model.eval()

# --------------------------------------------------------------------- display
pygame.mixer.pre_init(44100, -16, 2, args.audio_buffer)
pygame.init()
H, W = base.screen.shape[:2]
window = pygame.display.set_mode((W * args.scale, H * args.scale))
pygame.display.set_caption("Mario - live cues (ESC to quit)")
clock = pygame.time.Clock()

raw_step = base.step


def draw_step(action):
    """Emulator step that draws the frame and paces the game to real time."""
    result = raw_step(action)
    surf = pygame.surfarray.make_surface(np.ascontiguousarray(base.screen.swapaxes(0, 1)))
    window.blit(pygame.transform.scale(surf, window.get_size()), (0, 0))
    pygame.display.flip()
    pygame.event.pump()
    clock.tick(args.fps)
    return result


base.step = draw_step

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
snd_hold = make_tone(0.1, JUMP_HZ, fade_ms=0)           # loops seamlessly while A is advised
snd_death = make_tone(0.70, 500, 120)                   # descending sweep
ch_cue, ch_death = pygame.mixer.Channel(0), pygame.mixer.Channel(1)

# ------------------------------------------------------------ human -> action id
action_for = {frozenset(set(b) - {"NOOP"}): i for i, b in enumerate(CUSTOM_MOVEMENT)}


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
        byte = sum(joy._button_map[b] for b in pressed)
        idx = max(joy._action_map) + 1
        joy._action_map[idx] = byte
        action_for[pressed] = idx
    return action_for[pressed]


# ------------------------------------------------------------------ RAM helpers
def s8(v):
    return v - 256 if v > 127 else v


def world_x():   return int(base.ram[0x6D]) * 256 + int(base.ram[0x86])
def y_speed():   return s8(int(base.ram[0x9F]))
def on_ground(): return int(base.ram[0x1D]) == 0


def has_a(a):
    return "A" in CUSTOM_MOVEMENT[a]


def note(msg):
    if args.log:
        print(msg, flush=True)


# ----------------------------------------------------------------- agent logic
@torch.no_grad()
def policy(obs, hx, cx):
    _, logit, hx, cx = model(torch.from_numpy(obs), hx, cx)
    return int(logit.argmax(1).item()), hx, cx


zeros = lambda: torch.zeros(1, args.hidden_size)

# ------------------------------------------------------------------- main loop
obs = env.reset()
hx, cx = zeros(), zeros()

cue_active = False
cue_steps = 0
ground_steps = 0
dying = False
running = True

try:
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
        if not running:
            break

        g, x, vy = on_ground(), world_x(), y_speed()
        ground_steps = ground_steps + 1 if g else 0

        # Query the agent directly on the current real observation (no rollout)
        advised_action, hx, cx = policy(obs, hx, cx)
        advise_jump = has_a(advised_action)

        if not dying:
            if not cue_active:
                # Start tone immediately when the agent outputs 'A' while Mario is grounded
                if advise_jump and g and ground_steps >= args.min_ground_steps:
                    ch_cue.play(snd_hold, loops=-1)
                    cue_active = True
                    cue_steps = 0
                    note(f"CUE START at x={x}")
            else:
                cue_steps += 1
                # Stop tone when the agent releases 'A', Mario hits jump apex, or timeout
                if (not advise_jump) or (not g and vy >= 0) or cue_steps >= args.max_cue_steps:
                    ch_cue.fadeout(15)
                    cue_active = False
                    note(f"CUE STOP  at x={x} (held {cue_steps} steps)")

        # Execute the human's actual input
        obs, _, done, _ = env.step(human_action())

        # Death sound, once per death
        dying_now = bool(base._is_dying or base._is_dead)
        if dying_now and not dying:
            pygame.mixer.stop()
            ch_death.play(snd_death)
            cue_active = False
        dying = dying_now

        if done:
            obs = env.reset()
            hx, cx = zeros(), zeros()
            cue_active = False
            cue_steps = 0
            ground_steps = 0

except KeyboardInterrupt:
    pass
finally:
    env.close()
    pygame.quit()