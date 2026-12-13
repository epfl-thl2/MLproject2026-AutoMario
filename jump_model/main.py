from __future__ import print_function, division
import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import sys
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import torch
import torch.multiprocessing as mp
from jump_model.environment import mario_env, STAGE_LIST
from jump_model.utils import read_config
from jump_model.model import MarioNET
from jump_model.train import train
from jump_model.test import test
from jump_model.shared_optim import SharedRMSprop, SharedAdam
import time
import json
import csv


parser = argparse.ArgumentParser(description="MARIORL")
parser.add_argument(
    "-l", "--lr", type=float, default=0.0001, help="learning rate (default: 0.0001)"
)
parser.add_argument(
    "-g",
    "--gamma",
    type=float,
    default=0.99,
    help="discount factor for rewards (default: 0.99)",
)
parser.add_argument(
    "-t", "--tau", type=float, default=1.00, help="parameter for GAE (default: 1.00)"
)
parser.add_argument(
    "-ec",
    "--entropy-coef",
    type=float,
    default=0.01,
    help="parameter for entropy loss coefficient (default: 0.01)",
)
parser.add_argument(
    "-vc",
    "--value-coef",
    type=float,
    default=0.5,
    help="parameter for value loss coefficient (default: 0.5)",
)
parser.add_argument(
    "-s", "--seed", type=int, default=1, help="random seed (default: 1)"
)
parser.add_argument(
    "-w",
    "--workers",
    type=int,
    default=32,
    help="how many training processes to use (default: 32)",
)
parser.add_argument(
    "-ns",
    "--num-steps",
    type=int,
    default=20,
    help="number of forward steps per update (default: 20)",
)
parser.add_argument(
    "-mel",
    "--max-episode-length",
    type=int,
    default=100000,
    help="maximum length of an episode (default: 100000)",
)
parser.add_argument(
    "-ev",
    "--env",
    default="SuperMarioBros-v0",
    help="environment to train on (default: SuperMarioBros-v0)",
)
parser.add_argument(
    "-so",
    "--shared-optimizer",
    default=True,
    help="use an optimizer without shared statistics.",
)
parser.add_argument("-ld", "--load", action="store_true", help="load a trained model")
parser.add_argument(
    "-o",
    "--optimizer",
    default="Adam",
    choices=["Adam", "RMSprop"],
    help="optimizer choice of Adam or RMSprop",
)
parser.add_argument(
    "-lmd",
    "--load-model-dir",
    default="trained_models/",
    help="folder to load trained models from",
)
parser.add_argument(
    "-smd",
    "--save-model-dir",
    default="trained_models/",
    help="folder to save trained models",
)
parser.add_argument("-lg", "--log-dir", default="logs/", help="folder to save logs")
parser.add_argument(
    "-gp",
    "--gpu-ids",
    type=int,
    default=[-1],
    nargs="+",
    help="GPUs to use [-1 CPU only] (default: -1)",
)
parser.add_argument(
    "-a", "--amsgrad", action="store_true", help="Adam optimizer amsgrad parameter"
)
parser.add_argument(
    "-sr",
    "--skip-rate",
    type=int,
    default=4,
    help="frame skip rate (default: 4)",
)
parser.add_argument(
    "-hs",
    "--hidden-size",
    type=int,
    default=512,
    help="LSTM Cell number of features in the hidden state h",
)
parser.add_argument(
    "-tl",
    "--tensorboard-logger",
    action="store_true",
    help="Creates tensorboard logger to see graph of model, view model weights and biases, and monitor test agent reward progress",
)
parser.add_argument(
    "-tps",
    "--time-per-stage",
    type=int,
    default=300,
    help="time allowed for agent to complete stage",
)
parser.add_argument(
    "-lrs",
    "--load-rms-stats",
    action="store_true",
    help="load saved running mean stats for observations, running mean is no longer updated",
)
parser.add_argument(
    "-as",
    "--action-set",
    default="full",
    choices=["full", "assist"],
    help="full: original 10 actions. assist: {noop, right, right+A}, B is never pressed",
)
parser.add_argument(
    "--delay",
    type=int,
    nargs="+",
    default=None,
    metavar="N",
    help="human reaction delay in env steps. One value = fixed delay (--delay 4), "
         "two values = random range (--delay 3 5). Omit for no delay.",
)
parser.add_argument(
    "-ts",
    "--train_stages",
    action="store_true",
    help="train on stages with a agent training on individual stage. Will need to set workers parameter to 32 or greater to train on all stages",
)
parser.add_argument(
    "--stages",
    nargs="+",
    default=None,
    help="comma- or space-separated stages to train on, e.g. 1-1,1-2 or 1-1 1-2",
)
parser.add_argument(
    "--max-hours",
    type=float,
    default=0,
    help="stop after this many hours of training (0 = never). Counted across restarts "
         "of the same -smd folder (kept in run_state.json there).",
)
parser.add_argument(
    "--plateau-hours",
    type=float,
    default=0,
    help="stop when the test reward has not improved for this many training hours (0 = off)",
)
parser.add_argument(
    "--plateau-window",
    type=int,
    default=100,
    help="test episodes in the rolling mean used for --plateau-hours (default 100)",
)
parser.add_argument(
    "--plateau-gain",
    type=float,
    default=0.02,
    help="relative gain of the rolling mean that counts as an improvement (default 0.02 = 2%%)",
)
parser.add_argument(
    "--min-hours",
    type=float,
    default=6,
    help="never stop for a plateau before this many training hours (default 6)",
)


# Based on
# https://github.com/pytorch/examples/tree/master/mnist_hogwild
# Training settings
# Implemented multiprocessing using locks but was not beneficial. Hogwild
# training was far superior

if __name__ == "__main__":
    args = parser.parse_args()
    if args.stages is not None:
        args.stages = [
            s.strip() for item in args.stages for s in item.split(",") if s.strip()
        ]
        if not args.stages:
            parser.error("--stages requires at least one stage")
        invalid = [s for s in args.stages if s not in STAGE_LIST]
        if invalid:
            parser.error(f"invalid stage(s): {', '.join(invalid)}")
    torch.manual_seed(args.seed)
    if args.gpu_ids != [-1]:
        torch.cuda.manual_seed(args.seed)
        mp.set_start_method("spawn")
    env = mario_env(args.env, args)
    shared_model = MarioNET(env.observation_space.shape[0], env.action_space, args)
    if args.load:
        saved_state = torch.load(
            f"{args.load_model_dir}{args.env}.dat",
            map_location=lambda storage, loc: storage,
        )
        shared_model.load_state_dict(saved_state)
    shared_model.share_memory()

    if args.shared_optimizer:
        if args.optimizer == "RMSprop":
            optimizer = SharedRMSprop(shared_model.parameters(), lr=args.lr)
        if args.optimizer == "Adam":
            optimizer = SharedAdam(
                shared_model.parameters(), lr=args.lr, amsgrad=args.amsgrad
            )
        optimizer.share_memory()
    else:
        optimizer = None

    processes = []

    # training hours so far: kept in run_state.json so a preempted/restarted job keeps counting
    state_path = f"{args.save_model_dir}run_state.json"
    try:
        with open(state_path) as f:
            elapsed = float(json.load(f).get("train_hours", 0)) * 3600
    except (OSError, ValueError):
        elapsed = 0.0
    if args.max_hours and elapsed >= args.max_hours * 3600:
        print(f"Already trained {elapsed / 3600:.1f} h >= --max-hours {args.max_hours}: nothing to do.")
        raise SystemExit(0)
    train_hours = mp.Value("d", elapsed / 3600)

    p = mp.Process(target=test, args=(args, shared_model, train_hours))
    p.start()
    processes.append(p)
    time.sleep(0.001)
    for rank in range(0, args.workers):
        p = mp.Process(target=train, args=(rank, args, shared_model, optimizer))
        p.start()
        processes.append(p)
        time.sleep(0.001)
    def stop_reason():
        h = train_hours.value
        if args.max_hours and h >= args.max_hours:
            return f"reached --max-hours {args.max_hours}"
        if not args.plateau_hours or h < args.min_hours:
            return None
        try:
            with open(f"{args.save_model_dir}test_episodes.csv") as f:
                rows = [(float(r["train_hours"]), float(r["reward"])) for r in csv.DictReader(f)]
        except (OSError, ValueError, KeyError):
            return None
        w = args.plateau_window
        if len(rows) < 2 * w:
            return None
        best, best_h, run = None, rows[w - 1][0], sum(r for _, r in rows[:w])
        for i in range(w - 1, len(rows)):
            if i >= w:
                run += rows[i][1] - rows[i - w][1]
            mean = run / w
            if best is None or mean > best * (1 + args.plateau_gain) + 1e-9:
                best, best_h = mean, rows[i][0]
        if h - best_h >= args.plateau_hours:
            return (f"plateau: best rolling mean reward {best:.0f} (last {w} tests) reached at "
                    f"{best_h:.1f} h, no {args.plateau_gain:.0%} gain since ({h:.1f} h now)")
        return None

    last = time.time()
    reason = None
    while reason is None and all(p.is_alive() for p in processes):
        time.sleep(60)
        now = time.time()
        train_hours.value += (now - last) / 3600
        last = now
        try:
            with open(state_path + ".tmp", "w") as f:
                json.dump({"train_hours": train_hours.value}, f)
            os.replace(state_path + ".tmp", state_path)
        except OSError as e:
            print(f"cannot write {state_path}: {e}")
        reason = stop_reason()
    if reason is None:
        reason = "a training/test process exited"
    print(f"Stopping after {train_hours.value:.1f} training hours: {reason}", flush=True)
    for p in processes:
        if p.is_alive():
            p.terminate()
    for p in processes:
        p.join()
