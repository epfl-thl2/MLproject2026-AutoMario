"""Phase 0 evaluation harness: how good is a checkpoint as the brain of the audio assistant?

Three groups of numbers, all from deterministic (argmax) play with fixed seeds:

  1. COMPLETION      clean runs: does the agent finish the stage?
  2. RECOVERY        scripted "sidetracks" injected mid-stage (stand still, walk backwards,
                     hop in place). The agent's policy keeps running on the frames it sees, exactly
                     like gym_assist does when a human takes over the controls. We then ask whether
                     the agent can still finish. This is the benchmark for problem 1.
  3. CUE LOAD        what the agent would ask a human to do, measured on the clean runs:
                     jump cues per 100 px, hold lengths, gaps between cues, chorded A+B presses,
                     stops. This is the benchmark for problem 2.

Usage (from the project root):
    python eval_robustness.py --action-set full   --model trained_models/SuperMarioBros-v0.dat -lrs
    python eval_robustness.py --action-set assist --model trained_models/assist/SuperMarioBros-v0.dat -lrs
"""
from __future__ import division
import os

os.environ["OMP_NUM_THREADS"] = "1"
import argparse
import json
import random
import time
import types
import multiprocessing as mp
from collections import Counter

import numpy as np
import torch

from environment import mario_env, ACTION_SETS
from model import MarioNET

AGENT_STEP_SECONDS = 4 / 60.0  # skip-rate 4 at 60 fps

# name -> (buttons held while the sidetrack is active, duration in agent steps)
# No sidetrack presses B: the target player never sprints.
PERTURBATIONS = {
    "stall15": (["NOOP"], 15),         # stand still for 1.0 s
    "stall40": (["NOOP"], 40),         # stand still for 2.7 s
    "back10": (["left"], 10),          # walk backwards for 0.7 s
    "hop8": (["A"], 8),                # hop on the spot for 0.5 s
}

# x positions (px) at which the sidetrack starts, chosen to be spread over the stage
DEFAULT_TRIGGERS = {"1-1": [600, 1300, 2000], "1-2": [500, 1200, 2000]}
FALLBACK_TRIGGERS = [500, 1200, 2000]


def parse_args():
    p = argparse.ArgumentParser(description="MARIO_ROBUSTNESS_EVAL")
    p.add_argument("--model", default="trained_models/SuperMarioBros-v0.dat")
    p.add_argument("-as", "--action-set", default="full", choices=sorted(ACTION_SETS))
    p.add_argument("--stages", default="1-1,1-2", help="comma separated, e.g. 1-1,1-2,1-3")
    p.add_argument("--kinds", default=",".join(PERTURBATIONS), help="sidetrack kinds, or 'none'")
    p.add_argument("--clean-seeds", type=int, default=3, help="clean episodes per stage")
    p.add_argument("--max-steps", type=int, default=1500, help="agent steps before an episode is cut")
    p.add_argument("--stuck-steps", type=int, default=250, help="cut an episode if x does not grow for this long")
    p.add_argument("-p", "--procs", type=int, default=2)
    p.add_argument("-hs", "--hidden-size", type=int, default=512)
    p.add_argument("-sr", "--skip-rate", type=int, default=4)
    p.add_argument("-tps", "--time-per-stage", type=int, default=400)
    p.add_argument("-mel", "--max-episode-length", type=int, default=100000)
    p.add_argument("-lrs", "--load-rms-stats", action="store_true")
    p.add_argument("--out", default="eval_results/latest.json")
    return p.parse_args()


# --------------------------------------------------------------------------- one episode
_model = None
_args = None


def _init_worker(args):
    global _model, _args
    _args = args
    torch.set_num_threads(1)
    probe = mario_env("SuperMarioBros-1-1-v0", args)
    _model = MarioNET(probe.observation_space.shape[0], probe.action_space, args)
    probe.close()
    _model.load_state_dict(torch.load(args.model, map_location="cpu"))
    _model.eval()


def run_episode(job):
    """Play one episode, optionally injecting one sidetrack. Returns a dict of raw facts."""
    args = _args
    stage, kind, trigger_x, seed = job["stage"], job["kind"], job["trigger_x"], job["seed"]
    random.seed(seed)  # NoopResetEnv draws its random start delay from the global RNG
    np.random.seed(seed)
    env = mario_env(f"SuperMarioBros-{stage}-v0", args)
    if args.load_rms_stats:
        env.load("test_env_data")
    env.set_training_off()
    base = env.unwrapped
    actions = ACTION_SETS[args.action_set]

    # make the sidetrack an extra, policy-invisible discrete action
    pert_id = None
    if kind != "clean":
        buttons, pert_len = PERTURBATIONS[kind]
        pert_id = max(env._action_map) + 1
        env._action_map[pert_id] = sum(env._button_map[b] for b in buttons)

    state = env.reset()
    hx = torch.zeros(1, args.hidden_size)
    cx = torch.zeros(1, args.hidden_size)

    trace = []  # per step: (policy_action, on_ground, x)
    pert_left, pert_started, pert_end_step, pert_end_x = 0, None, None, None
    best_x, best_x_step, outcome, step = 0, 0, "timeout", 0
    done, flag = False, False
    while step < args.max_steps:
        with torch.no_grad():
            _, logit, hx, cx = _model(torch.from_numpy(state), hx, cx)
        a = int(logit.argmax(1).item())  # the policy always keeps "thinking", even when overridden

        x = int(base._x_position)
        if kind != "clean" and pert_started is None and x >= trigger_x:
            pert_left, pert_started = pert_len, step
        executed = a
        if pert_left > 0:
            executed = pert_id
            pert_left -= 1
            if pert_left == 0:
                pert_end_step = step
        trace.append((a, int(base.ram[0x1D]) == 0, x))

        state, _, done, info = env.step(executed)
        step += 1
        if pert_end_step == step - 1 and pert_end_x is None:
            pert_end_x = int(base._x_position)
        x_now = int(base._x_position)
        if x_now > best_x:
            best_x, best_x_step = x_now, step
        if done:
            flag = bool(info.get("flag_get", False))
            break
        if step - best_x_step > args.stuck_steps:
            outcome = "stuck"
            break
    env.close()

    if done:
        if flag:
            outcome = "completed"
        elif pert_started is not None and step <= (pert_end_step if pert_end_step is not None else step) + 10:
            outcome = "died_in_sidetrack"  # killed by the sidetrack itself (or right after it)
        elif pert_started is not None:
            outcome = "died_after_sidetrack"
        else:
            outcome = "died"
    return {
        "job": job, "outcome": outcome, "steps": step, "max_x": best_x,
        "sidetrack_started": pert_started is not None, "sidetrack_end_x": pert_end_x,
        "gain_after_sidetrack": (best_x - pert_end_x) if pert_end_x is not None else None,
        "trace": trace if kind == "clean" else None,
    }


# --------------------------------------------------------------------------- cue load
def cue_load(traces, action_set):
    """Statistics of what the agent would ask a human to do, from clean-run policy actions."""
    actions = ACTION_SETS[action_set]
    has = lambda a, b: b in actions[a]

    hist = Counter()
    onsets, holds, gaps, chords, b_toggles, switches, stops, stop_len, left_steps, steps_total, px = (
        0, [], [], 0, 0, 0, 0, [], 0, 0, 0)
    for trace in traces:
        prev_a, prev_hold, since_onset, run_stop = None, 0, None, 0
        for i, (a, ground, x) in enumerate(trace):
            hist["+".join(actions[a])] += 1
            steps_total += 1
            jump = has(a, "A")
            was_jump = prev_a is not None and has(prev_a, "A")
            if jump and not was_jump and ground:
                onsets += 1
                if since_onset is not None:
                    gaps.append(since_onset * AGENT_STEP_SECONDS)
                since_onset = 0
                if has(a, "B"):
                    chords += 1  # A and B pressed together = the two-sound problem
                prev_hold = 1
            elif jump and was_jump:
                prev_hold += 1
            if (not jump) and was_jump and prev_hold:
                holds.append(prev_hold)
                prev_hold = 0
            if since_onset is not None and not (jump and not was_jump and ground):
                since_onset += 1
            if prev_a is not None:
                switches += a != prev_a
                b_toggles += has(a, "B") != has(prev_a, "B")
            if has(a, "left"):
                left_steps += 1
            stopped = not has(a, "right") and not has(a, "left") and not has(a, "A")
            if stopped:
                run_stop += 1
            elif run_stop:
                stops += 1
                stop_len.append(run_stop)
                run_stop = 0
            prev_a = a
        px += trace[-1][2] - trace[0][2] if trace else 0

    per100 = lambda n: round(100.0 * n / max(px, 1), 2)
    q = lambda v, p: float(np.percentile(v, p)) if len(v) else None
    return {
        "action_histogram": {k: round(v / max(steps_total, 1), 4) for k, v in hist.most_common()},
        "jump_cues_per_100px": per100(onsets),
        "hold_steps_median": q(holds, 50), "hold_steps_p90": q(holds, 90),
        "tap_fraction(<=2 steps)": round(float(np.mean([h <= 2 for h in holds])), 3) if holds else None,
        "gap_between_jumps_s_p10": q(gaps, 10), "gap_between_jumps_s_median": q(gaps, 50),
        "crowded_gaps(<0.6s)": round(float(np.mean([g < 0.6 for g in gaps])), 3) if gaps else None,
        "chorded_A+B_cues_per_100px": per100(chords),
        "sprint_toggles_per_100px": per100(b_toggles),
        "stops_per_100px": per100(stops), "stop_len_steps_median": q(stop_len, 50),
        "left_step_fraction": round(left_steps / max(steps_total, 1), 4),
        "action_switches_per_100px": per100(switches),
    }


# --------------------------------------------------------------------------- main
def main():
    args = parse_args()
    stages = [s for s in args.stages.split(",") if s]
    kinds = [] if args.kinds == "none" else [k for k in args.kinds.split(",") if k]
    jobs = []
    for st in stages:
        for seed in range(args.clean_seeds):
            jobs.append({"stage": st, "kind": "clean", "trigger_x": None, "seed": seed})
        for kind in kinds:
            for tx in DEFAULT_TRIGGERS.get(st, FALLBACK_TRIGGERS):
                jobs.append({"stage": st, "kind": kind, "trigger_x": tx, "seed": 0})

    t0 = time.time()
    ctx = mp.get_context("fork")
    with ctx.Pool(args.procs, initializer=_init_worker, initargs=(args,)) as pool:
        results = pool.map(run_episode, jobs, chunksize=1)
    print(f"{len(jobs)} episodes in {time.time() - t0:.0f}s")

    report = {"model": args.model, "action_set": args.action_set, "per_stage": {}, "episodes": []}
    for st in stages:
        rs = [r for r in results if r["job"]["stage"] == st]
        clean = [r for r in rs if r["job"]["kind"] == "clean"]
        side = [r for r in rs if r["job"]["kind"] != "clean" and r["sidetrack_started"]]
        survived = [r for r in side if r["outcome"] != "died_in_sidetrack"]
        entry = {
            "clean_completion": round(float(np.mean([r["outcome"] == "completed" for r in clean])), 3),
            "clean_mean_max_x": round(float(np.mean([r["max_x"] for r in clean])), 1),
            "sidetracks_run": len(side),
            "sidetrack_completion": round(float(np.mean([r["outcome"] == "completed" for r in side])), 3) if side else None,
            "completion_if_survived_sidetrack": round(float(np.mean([r["outcome"] == "completed" for r in survived])), 3) if survived else None,
            "by_kind": {},
            "outcomes_sidetrack": dict(Counter(r["outcome"] for r in side)),
            "cue_load": cue_load([r["trace"] for r in clean], args.action_set),
        }
        for kind in kinds:
            ks = [r for r in side if r["job"]["kind"] == kind]
            if ks:
                entry["by_kind"][kind] = {
                    "completion": round(float(np.mean([r["outcome"] == "completed" for r in ks])), 3),
                    "n": len(ks),
                    "outcomes": dict(Counter(r["outcome"] for r in ks)),
                }
        report["per_stage"][st] = entry
    for r in results:
        r = dict(r)
        r.pop("trace", None)
        report["episodes"].append(r)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(report, f, indent=1)

    print(f"\nmodel={args.model}  action_set={args.action_set}")
    for st, e in report["per_stage"].items():
        print(f"\n== stage {st} ==")
        print(f"clean completion            {e['clean_completion']:.0%}  (mean max x {e['clean_mean_max_x']})")
        print(f"sidetrack completion        {e['sidetrack_completion']}   [{e['sidetracks_run']} runs]")
        print(f"  ... if sidetrack survived {e['completion_if_survived_sidetrack']}")
        for k, v in e["by_kind"].items():
            print(f"  {k:8s} completion {v['completion']:.0%}  {v['outcomes']}")
        print("cue load:")
        for k, v in e["cue_load"].items():
            print(f"  {k:32s} {v}")
    print(f"\nwritten to {args.out}")


if __name__ == "__main__":
    main()
