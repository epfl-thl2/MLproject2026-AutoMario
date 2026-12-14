"""
Measure how far each level SCROLLS from start to flag, the way the camera narrator
counts distance (sum of positive scroll), and store it in camera/narrator/levels.json.

The narrator uses these lengths to tell a level clear from a death, and for
"halfway" / "almost there". Run once (any model that can finish the levels works):

    python tools/measure_levels.py --model trained_models/original_jump_model/SuperMarioBros-v0.dat
    python tools/measure_levels.py --model trained_models/original_jump_model/SuperMarioBros-v0.dat --levels 1-1 1-2

Levels the model can't finish within --attempts are skipped (the narrator then falls
back to neutral "retry" lines on that level).
"""
import argparse
import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from camera.model_loader import load_policy  # noqa: E402
from camera.narrator.events import DEFAULTS, LEVELS_FILE  # noqa: E402
from camera.narrator.signals import SignalTracker  # noqa: E402
from jump_model.environment import CUSTOM_MOVEMENT, NormalizedEnv, RunningMeanStd, load_obs_rms, mario_env  # noqa: E402

ALL_LEVELS = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]


def find_wrapper(env, cls):
    e = env
    while e is not None:
        if isinstance(e, cls):
            return e
        e = getattr(e, "env", None)
    return None


def run_level(level, model, actions, hidden, obs_rms, attempts, max_steps):
    args = SimpleNamespace(time_per_stage=400, skip_rate=4, max_episode_length=100000)
    env = mario_env(f"SuperMarioBros-{level}-v0", args)
    norm = find_wrapper(env, NormalizedEnv)
    norm.obs_rms = obs_rms
    norm.set_training_off()
    base = env.unwrapped
    to_env = [CUSTOM_MOVEMENT.index(a) if a in CUSTOM_MOVEMENT else 1 for a in actions]
    lengths = []
    try:
        for _ in range(attempts):
            obs = env.reset()
            hx = cx = torch.zeros(1, hidden)
            tracker = SignalTracker(actions)
            dist = 0.0
            for _ in range(max_steps):
                with torch.no_grad():
                    _, logit, hx, cx = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)), hx, cx)
                obs, _, done, info = env.step(to_env[int(logit.argmax(1))])
                if done:
                    break
                sig = tracker.update(base.screen, 0.0, logit)
                if sig["scroll_conf"] >= DEFAULTS["min_conf"] and 0 <= sig["scroll"] <= DEFAULTS["max_scroll"]:
                    dist += sig["scroll"]
            if done and info.get("flag_get"):
                lengths.append(dist)
                if len(lengths) >= 2:
                    break
    finally:
        env.close()
    return lengths


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="trained_models/original_jump_model/SuperMarioBros-v0.dat")
    ap.add_argument("--rms-path", default="test_env_data/obs_rms.pkl")
    ap.add_argument("--levels", nargs="*", default=ALL_LEVELS)
    ap.add_argument("--attempts", type=int, default=6)
    ap.add_argument("--max-steps", type=int, default=3000)
    ap.add_argument("--out", default=str(LEVELS_FILE))
    a = ap.parse_args()

    model, actions, hidden = load_policy(a.model, -1)
    model.eval()
    _ = RunningMeanStd
    obs_rms = load_obs_rms(a.rms_path)  # handles pickles saved before environment.py moved

    out = Path(a.out)
    table = json.loads(out.read_text()) if out.exists() else {}
    table["_note"] = "scroll distance (NES px) from level start to flag, from tools/measure_levels.py"
    for level in a.levels:
        lengths = run_level(level, model, actions, hidden, obs_rms, a.attempts, a.max_steps)
        if lengths:
            table[level] = round(float(np.median(lengths)))
            print(f"{level}: {table[level]} px  (runs: {[round(x) for x in lengths]})", flush=True)
        else:
            print(f"{level}: not finished in {a.attempts} attempts - skipped", flush=True)
        out.write_text(json.dumps(table, indent=1))
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
