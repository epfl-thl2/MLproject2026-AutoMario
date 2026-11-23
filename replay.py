import random, datetime, time, argparse
from pathlib import Path

import gym
import gym_super_mario_bros
from gym.wrappers import FrameStack, GrayScaleObservation
from nes_py.wrappers import JoypadSpace

from metrics import MetricLogger
from agent import Mario
from wrappers import ResizeObservation, SkipFrame

parser = argparse.ArgumentParser(description="Watch a trained Mario agent play")
parser.add_argument(
    "--checkpoint",
    type=str,
    default="trained_mario.chkpt",
    help="Path to the checkpoint file (e.g., checkpoints/.../mario_net_12.chkpt)"
)
parser.add_argument("--episodes", type=int, default=10, help="Number of episodes to play")
parser.add_argument("--fps", type=int, default=30, help="Playback speed FPS (default: 30)")
args = parser.parse_args()

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')

env = JoypadSpace(
    env,
    [['right'],
    ['right', 'A']]
)

env = SkipFrame(env, skip=4)
env = GrayScaleObservation(env, keep_dim=False)
env = ResizeObservation(env, shape=84)
env = FrameStack(env, num_stack=4)

env.reset()

checkpoint = Path(args.checkpoint)
if not checkpoint.exists():
    raise FileNotFoundError(f"Checkpoint not found at: {checkpoint}")

save_dir = Path('checkpoints') / f"replay_{datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')}"
save_dir.mkdir(parents=True, exist_ok=True)

mario = Mario(state_dim=(4, 84, 84), action_dim=env.action_space.n, save_dir=save_dir, checkpoint=checkpoint)
# Pure exploitation (no random actions)
mario.exploration_rate = 0.0

logger = MetricLogger(save_dir)
sleep_time = 1.0 / args.fps

print(f"Loaded {checkpoint}. Playing {args.episodes} episodes at ~{args.fps} FPS...")

try:
    for e in range(args.episodes):
        state = env.reset()
        total_reward = 0

        while True:
            env.render()
            time.sleep(sleep_time)

            action = mario.act(state)
            next_state, reward, done, info = env.step(action)
            total_reward += reward

            state = next_state

            if done or info['flag_get']:
                result = "FLAG REACHED!" if info['flag_get'] else "Died"
                print(f"Episode {e + 1}: {result} | Total Reward: {total_reward} | Stage x_pos: {info.get('x_pos', 0)}")
                break
finally:
    env.close()
