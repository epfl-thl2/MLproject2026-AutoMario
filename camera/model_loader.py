"""
Load a MarioNET checkpoint without having to know its action space in advance.

The number of actions and the LSTM hidden size are read from the weights
themselves (actor_linear.weight is [num_actions, hidden], fc.weight is
[hidden, 3200]), so the same call works for the 10-head and the 3-head model.

The action list (which index means which buttons) is chosen in this order:
  1. an explicit `actions` argument (e.g. from --actions on the command line)
  2. a sidecar JSON next to the weights:  <model>.actions.json
  3. an "actions" entry stored inside the checkpoint dict
  4. environment.ACTIONS_BY_SIZE looked up by number of heads
"""
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from jump_model.environment import ACTIONS_BY_SIZE  # noqa: E402
from jump_model.model import MarioNET  # noqa: E402


def _unwrap_state_dict(ckpt):
    """Accept a bare state_dict or a dict wrapping one; strip DataParallel 'module.' prefixes."""
    embedded_actions = None
    if isinstance(ckpt, dict) and "actor_linear.weight" not in ckpt:
        embedded_actions = ckpt.get("actions")
        for key in ("state_dict", "model_state_dict", "model"):
            if key in ckpt and isinstance(ckpt[key], dict):
                ckpt = ckpt[key]
                break
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in ckpt.items()}
    if "actor_linear.weight" not in state:
        raise KeyError("Checkpoint has no 'actor_linear.weight' - is this a MarioNET file?")
    return state, embedded_actions


def _parse_actions(spec):
    """'NOOP;right;right+A' -> [['NOOP'], ['right'], ['right', 'A']]"""
    return [part.strip().split("+") for part in spec.split(";") if part.strip()]


def load_policy(model_path, gpu_id=-1, actions=None):
    """Return (model, actions, hidden_size) ready for inference."""
    model_path = Path(model_path)
    state, embedded_actions = _unwrap_state_dict(
        torch.load(model_path, map_location="cpu")
    )

    num_actions = state["actor_linear.weight"].shape[0]
    hidden_size = state["fc.weight"].shape[0]

    if isinstance(actions, str):
        actions = _parse_actions(actions)
    source = "--actions"
    if actions is None:
        sidecar = model_path.with_suffix(".actions.json")
        if sidecar.exists():
            actions = json.loads(sidecar.read_text())
            source = sidecar.name
    if actions is None and embedded_actions is not None:
        actions, source = embedded_actions, "checkpoint"
    if actions is None:
        if num_actions not in ACTIONS_BY_SIZE:
            raise ValueError(
                f"Model has {num_actions} action heads but no action list is known for that size. "
                f"Add one to environment.ACTIONS_BY_SIZE, create {model_path.stem}.actions.json, or pass --actions."
            )
        actions, source = ACTIONS_BY_SIZE[num_actions], "environment.ACTIONS_BY_SIZE"

    if len(actions) != num_actions:
        raise ValueError(
            f"Action list from {source} has {len(actions)} entries but the model has {num_actions} heads."
        )

    model = MarioNET(4, SimpleNamespace(n=num_actions), SimpleNamespace(hidden_size=hidden_size))
    model.load_state_dict(state)
    model.eval()
    if gpu_id >= 0:
        model = model.cuda(gpu_id)

    print(f"Loaded {model_path.name}: {num_actions} actions (from {source}), hidden={hidden_size}")
    for i, a in enumerate(actions):
        print(f"  {i}: {'+'.join(a)}")
    return model, actions, hidden_size
