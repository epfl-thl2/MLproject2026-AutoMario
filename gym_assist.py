"""
Human plays Mario, the trained agent only prints what it WOULD do a bit later.

Controls (click the game window first):
    Arrow keys = move / duck     SPACE = A (jump)     X = B (run / fireball)     ESC = quit

How the "a bit before" part works:
    Every step, the emulator state is saved, the agent plays `--lookahead` steps
    into the future on its own (same frame-skip / preprocessing as training),
    then the emulator is restored. The action the agent would take at the END of
    that look-ahead is printed, so you see it ~lookahead*skip/60 seconds early.
"""
from __future__ import division
import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
from collections import deque

import gym
import numpy as np
import pygame
import torch

from environment import mario_env, process_frame, frame_stack, NormalizedEnv, CUSTOM_MOVEMENT
from model import MarioNET
from extract_sound import jump_sound


gym.logger.set_level(40)

parser = argparse.ArgumentParser(description="MARIO_ASSIST")
parser.add_argument("-ev", "--env", default="SuperMarioBros-v0")
parser.add_argument("-lmr", "--load-model-dir", default="trained_models/")
parser.add_argument("-mel", "--max-episode-length", type=int, default=100000)
parser.add_argument("-sr", "--skip-rate", type=int, default=4)
parser.add_argument("-hs", "--hidden-size", type=int, default=512)
parser.add_argument("-tps", "--time-per-stage", type=int, default=400)
parser.add_argument("-s", "--seed", type=int, default=1)
parser.add_argument("-lrs", "--load-rms-stats", action="store_true",
                    help="load saved running-mean obs stats from test_env_data/")
parser.add_argument("-la", "--lookahead", type=int, default=8,
                    help="how many agent steps to look ahead (default 8 = ~0.5s at skip 4)")
parser.add_argument("-jh", "--jump-hold", type=float, default=0.6,
                    help="seconds a JUMP hint stays locked once shown (default 0.6)")
parser.add_argument("--fps", type=int, default=30, help="emulator frames per second")
parser.add_argument("--scale", type=int, default=2, help="window size multiplier")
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
stack = find_wrapper(env, frame_stack)
if args.load_rms_stats:
    norm.load("test_env_data")
norm.set_training_off()

model = MarioNET(env.observation_space.shape[0], env.action_space, args)
model.load_state_dict(
    torch.load(f"{args.load_model_dir}{args.env}.dat", map_location=lambda s, l: s)
)
model.eval()

# --------------------------------------------------------------------- display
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
    if k[pygame.K_SPACE]:
        pressed.add("A")
    if k[pygame.K_x]:
        pressed.add("B")
    pressed = frozenset(pressed)
    if pressed not in action_for:
        # Button combo the agent's 10-action set doesn't have (e.g. plain "left").
        # Register it as an extra, human-only action; the model's action space is untouched.
        byte = sum(joy._button_map[b] for b in pressed)
        idx = max(joy._action_map) + 1
        joy._action_map[idx] = byte
        action_for[pressed] = idx
    return action_for[pressed]

def on_ground():
    # 0x001D: 0 = standing on ground, 1 = jumping, 2 = falling, 3 = flagpole
    return int(base.ram[0x001D]) == 0

# ----------------------------------------------------------------- agent logic
@torch.no_grad()
def policy(obs, hx, cx):
    _, logit, hx, cx = model(torch.from_numpy(obs), hx, cx)
    return int(logit.argmax(1).item()), hx, cx


def normalize(x):
    return np.clip((x - norm.obs_rms.mean) / np.sqrt(norm.obs_rms.var + 1e-8), -10.0, 10.0)


def look_ahead(a0, hx, cx):
    """Let the agent play `args.lookahead` steps on its own, then rewind the emulator.
    Returns the list of actions it chose (index 0 = the action for the current frame)."""
    base._backup()
    saved = {k: v for k, v in vars(base).items() if isinstance(v, (bool, int, float))}
    frames = deque(list(stack.frames), maxlen=4)
    plan, action = [a0], a0
    try:
        for _ in range(args.lookahead):
            byte = joy._action_map[action]
            done = False
            for _ in range(args.skip_rate):
                screen, _, done, _ = raw_step(byte)  # raw_step: no drawing, no pacing
                if done:
                    break
            if done:
                break
            frames.append(process_frame(screen))
            obs = normalize(np.stack(frames, axis=0).reshape(1, 4, 80, 80))
            action, hx, cx = policy(obs, hx, cx)
            plan.append(action)
    finally:
        base._restore()
        vars(base).update(saved)
    return plan


NICE = {"right": "RIGHT", "left": "LEFT", "down": "DOWN", "A": "JUMP", "B": "RUN", "NOOP": "nothing"}


def describe(a):
    return " + ".join(NICE[b] for b in CUSTOM_MOVEMENT[a])


# ------------------------------------------------------------------- main loop
lead_s = args.lookahead * args.skip_rate / 60.0
zeros = lambda: torch.zeros(1, args.hidden_size)

obs = env.reset()
hx, cx = zeros(), zeros()
last_hint = None
lock_steps = 0
jump_lock_steps = max(1, int(args.jump_hold * 60 / args.skip_rate))
running = True
try:
    while running:
        for e in pygame.event.get():
            if e.type == pygame.QUIT or (e.type == pygame.KEYDOWN and e.key == pygame.K_ESCAPE):
                running = False
        if not running:
            break

        grounded = on_ground()          # read BEFORE look_ahead (it rewinds anyway, but this is cleaner)
        a0, hx_next, cx_next = policy(obs, hx, cx)
        plan = look_ahead(a0, hx_next, cx_next)
        hint = plan[-1]
        wants_jump = "A" in CUSTOM_MOVEMENT[hint]

        if lock_steps > 0:
            lock_steps -= 1             # a jump hint is active: ignore flicker until it expires
        elif wants_jump and grounded:
            if jump_sound:
                jump_sound.play()
            lock_steps = jump_lock_steps
        # wants_jump but airborne: stay silent and don't lock
        hx, cx = hx_next, cx_next

        obs, _, done, _ = env.step(human_action())
        if done:
            obs = env.reset()
            hx, cx = zeros(), zeros()
            last_hint = None
            lock_steps = 0
except KeyboardInterrupt:
    pass
finally:
    env.close()
    pygame.quit()