"""
Auto-generate labeled World 1-1 frames using NES RAM from gym-super-mario-bros,
saved into ImageFolder format.

Tasks:
    --task obstacles (default): none / goomba / hole / pipe -> dataset_obstacles/
    --task ground             : in_air / on_ground          -> dataset_ground/

Run from repo root:
    python object_detection/collect_data.py --task ground
    python object_detection/collect_data.py --task obstacles
"""

import argparse
import random
import shutil
import sys
from collections import Counter, deque
from pathlib import Path

import cv2
import gym_super_mario_bros
import numpy as np
from nes_py.wrappers import JoypadSpace
import torch

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from camera.model_loader import load_policy  # noqa: E402
from jump_model.environment import load_obs_rms, process_frame  # noqa: E402

# --- Config ---
ENV_ID = "SuperMarioBros-1-1-v0"
DEFAULT_MODELS = (
    ROOT / "trained_models" / "original_jump_model" / "SuperMarioBros-v0.dat",
    ROOT / "trained_models" / "original_jump_model" / "SuperMarioBros-v0.dat",
)
RMS_PATH = ROOT / "test_env_data" / "obs_rms.pkl"

TASK_DEFAULTS = {
    "obstacles": {
        "out_dir": ROOT / "dataset_obstacles",
        "classes": ["none", "goomba", "hole", "pipe"],
        "max_train": 1000,
        "max_val": 250,
    },
    "ground": {
        "out_dir": ROOT / "dataset_ground",
        "classes": ["in_air", "on_ground"],
        "max_train": 2000,
        "max_val": 500,
    },
}

SKIP_RATE = 4           # emulator frames per agent step (matches training)
TRAIN_EPISODES = 40     # episodes 0..39 -> train/
VAL_EPISODES = 10       # episodes 40..49 -> val/ (separate episodes = no leakage!)
EPSILON = 0.05          # 5% random actions on top of probabilistic sampling
TEMPERATURE = 1.2       # >1.0 makes MarioNET sample more varied natural jumps
MAX_NOOP_RESET = 30     # random idle frames at episode start to shift enemy cycles
LOOKAHEAD_PX = 88       # ~5.5 tiles in front of Mario
DEBUG_SAMPLES = 8       # labeled preview images per class to visually verify


def resolve_default_model():
    for candidate in DEFAULT_MODELS:
        if candidate.exists():
            return candidate
    return DEFAULT_MODELS[0]


def parse_args():
    p = argparse.ArgumentParser(description="Collect RAM-labeled Mario frames for MobileNetV3")
    p.add_argument("--task", choices=sorted(TASK_DEFAULTS), default="obstacles")
    p.add_argument("--model", type=Path, default=None, help="MarioNET weights for rollouts")
    p.add_argument("--out-dir", type=Path, default=None, help="override output dataset directory")
    p.add_argument("--train-episodes", type=int, default=TRAIN_EPISODES)
    p.add_argument("--val-episodes", type=int, default=VAL_EPISODES)
    p.add_argument("--max-per-class-train", type=int, default=None)
    p.add_argument("--max-per-class-val", type=int, default=None)
    return p.parse_args()


def get_tile(ram, tile_x: int, row: int) -> int:
    """Read SMB1 2-page metatile buffer (0x0500-0x069F, 13 rows x 16 cols/page)."""
    page = (tile_x // 16) % 2
    col = tile_x % 16
    return int(ram[0x0500 + page * 0xD0 + row * 16 + col])


def detect_obstacle_ahead(ram, mario_x: int) -> str:
    """Return the closest obstacle in front of Mario: goomba, hole, pipe, or none."""
    candidates = []

    # 1) Goombas in the 5 NES enemy slots (0x000F..0x0013 active, 0x0016.. type 0x06)
    for i in range(5):
        active = ram[0x000F + i] != 0
        is_goomba = ram[0x0016 + i] == 0x06
        alive = ram[0x001E + i] in (0, 1)  # 0=walking, 1=falling (ignore squished)
        if active and is_goomba and alive:
            enemy_x = int(ram[0x006E + i]) * 256 + int(ram[0x0087 + i])
            dx = enemy_x - mario_x
            if 8 <= dx <= LOOKAHEAD_PX:
                candidates.append((dx, "goomba"))

    # 2) Holes & Pipes in the tile grid ahead of Mario (1..5 tiles ahead)
    mario_tile = mario_x // 16
    for offset in range(1, (LOOKAHEAD_PX // 16) + 1):
        tx = mario_tile + offset
        dx = tx * 16 - mario_x

        # Hole: both ground rows (11 and 12) are empty sky (0x00)
        if get_tile(ram, tx, 11) == 0x00 and get_tile(ram, tx, 12) == 0x00:
            candidates.append((dx, "hole"))

        # Pipe: vertical pipe metatiles (0x10..0x17) right above ground (row 9 or 10)
        if (0x10 <= get_tile(ram, tx, 10) <= 0x17) or (0x10 <= get_tile(ram, tx, 9) <= 0x17):
            candidates.append((dx, "pipe"))

    if not candidates:
        return "none"
    # Pick whichever obstacle is closest in front of Mario
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def make_obs(rgb_frame, stack, obs_rms):
    gray = process_frame(rgb_frame)
    if len(stack) == 0:
        for _ in range(stack.maxlen):
            stack.append(gray)
    else:
        stack.append(gray)
    obs = np.stack(stack, axis=0).reshape((1, 4, 80, 80)).astype(np.float32)
    if obs_rms is not None:
        obs = np.clip((obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8), -10.0, 10.0)
    return torch.from_numpy(obs.astype(np.float32))


def main():
    args = parse_args()
    cfg = TASK_DEFAULTS[args.task]
    out_dir = args.out_dir or cfg["out_dir"]
    classes = cfg["classes"]
    max_train = args.max_per_class_train or cfg["max_train"]
    max_val = args.max_per_class_val or cfg["max_val"]
    model_path = args.model or resolve_default_model()

    obs_rms = load_obs_rms(RMS_PATH) if RMS_PATH.exists() else None
    model, actions, hidden_size = load_policy(model_path, gpu_id=-1)

    env = JoypadSpace(gym_super_mario_bros.make(ENV_ID), actions)

    # Clear previous run so old files don't mix into the new dataset
    if out_dir.exists():
        shutil.rmtree(out_dir)

    # Create output folders
    for split in ("train", "val"):
        for cls in classes:
            (out_dir / split / cls).mkdir(parents=True, exist_ok=True)
    debug_dir = out_dir / "debug_preview"
    debug_dir.mkdir(parents=True, exist_ok=True)

    counts = {"train": Counter(), "val": Counter()}
    debug_saved = Counter()
    total_episodes = args.train_episodes + args.val_episodes
    print(f"Collecting task='{args.task}' -> {out_dir} (classes={classes})")

    try:
        for ep in range(total_episodes):
            split = "train" if ep < args.train_episodes else "val"
            cap = max_train if split == "train" else max_val

            frame = env.reset()
            for _ in range(random.randint(0, MAX_NOOP_RESET)):
                frame, _, _, _ = env.step(0)  # action 0 = NOOP
            stack = deque(maxlen=4)
            hx = torch.zeros(1, hidden_size)
            cx = torch.zeros(1, hidden_size)
            step = 0
            prev_on_ground = None

            while True:
                obs_t = make_obs(frame, stack, obs_rms)
                with torch.no_grad():
                    _, logit, hx, cx = model(obs_t, hx, cx)
                    probs = torch.softmax(logit / TEMPERATURE, dim=1)
                    action = int(torch.multinomial(probs, 1).item())

                # Add slight randomness so Mario visits varied positions/heights
                if random.random() < EPSILON:
                    action = random.randrange(len(actions))

                done = False
                for _ in range(SKIP_RATE):
                    frame, _, done, info = env.step(action)
                    if done:
                        break
                step += 1

                ram = env.unwrapped.ram
                player_alive = ram[0x000E] == 0x08   # normal gameplay (not dying/transition)
                overworld = ram[0x074E] == 1         # skip bonus room if entered

                if player_alive and overworld:
                    mario_x = int(ram[0x006D]) * 256 + int(ram[0x0086])
                    float_state = int(ram[0x001D])   # 0=ground, 1=jumping, 2=falling, 3=flagpole
                    on_ground = float_state == 0

                    if args.task == "obstacles":
                        label = detect_obstacle_ahead(ram, mario_x) if on_ground else "none"
                        # Keep every 'hole' frame (rare on ground), subsample others
                        if label == "hole":
                            keep = True
                        elif label == "none":
                            keep = step % 4 == 0
                        else:
                            keep = step % 2 == 0
                    else:
                        if float_state not in (0, 1, 2):
                            prev_on_ground = None
                            keep = False
                            label = None
                        else:
                            label = "on_ground" if on_ground else "in_air"
                            # Always keep landing/takeoff transition frames; subsample steady states
                            is_transition = prev_on_ground is not None and on_ground != prev_on_ground
                            prev_on_ground = on_ground
                            keep = is_transition or (step % 2 == 0 if label == "in_air" else step % 3 == 0)

                    if keep and label is not None and counts[split][label] < cap:
                        idx = counts[split][label]
                        bgr = cv2.cvtColor(frame, cv2.COLOR_RGB2BGR)
                        cv2.imwrite(str(out_dir / split / label / f"ep{ep:02d}_{idx:05d}.png"), bgr)
                        counts[split][label] += 1

                        # Save a few labeled preview images so you can visually check accuracy
                        if debug_saved[label] < DEBUG_SAMPLES:
                            vis = cv2.resize(bgr, (512, 480), interpolation=cv2.INTER_NEAREST)
                            cv2.putText(
                                vis,
                                f"{label.upper()} (x={mario_x})",
                                (12, 36),
                                cv2.FONT_HERSHEY_SIMPLEX,
                                1.0,
                                (0, 255, 0),
                                2,
                            )
                            cv2.imwrite(str(debug_dir / f"{label}_{debug_saved[label]:02d}.png"), vis)
                            debug_saved[label] += 1

                if done or step >= 1500:
                    break

            print(f"Episode {ep + 1:02d}/{total_episodes} ({split}) -> {dict(counts[split])}")
    finally:
        env.close()

    print("\nFinished! Dataset counts:")
    print("  train:", dict(counts["train"]))
    print("  val  :", dict(counts["val"]))
    print(f"Check {debug_dir} to visually verify the labels before training!")


if __name__ == "__main__":
    main()
