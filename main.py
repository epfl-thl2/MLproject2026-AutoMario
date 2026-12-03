import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import random, datetime
from pathlib import Path

import gym
import gym_super_mario_bros
from gym.wrappers import FrameStack, GrayScaleObservation, TransformObservation
from nes_py.wrappers import JoypadSpace

from metrics import MetricLogger
from agent import Mario
from wrappers import ResizeObservation, SkipFrame

import os
os.environ['KMP_DUPLICATE_LIB_OK']='True'

import random, datetime, time, argparse
from pathlib import Path
import numpy as np

import gym
import gym_super_mario_bros
from gym.wrappers import FrameStack, GrayScaleObservation, TransformObservation
from nes_py.wrappers import JoypadSpace

from metrics import MetricLogger
from agent import Mario
from wrappers import ResizeObservation, SkipFrame

def make_env():
    def _thunk():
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
        return env
    return _thunk

if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="Train Mario RL agent")
    parser.add_argument(
        "--checkpoint",
        type=str,
        default=None,
        help="Path to checkpoint to resume training from (e.g. checkpoints/.../mario_net_12.chkpt)"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=40000,
        help="Number of episodes to train in this session (default: 40000)"
    )
    args = parser.parse_args()

    # Dynamically scale to all available CPU threads
    num_envs = os.cpu_count() or 12

    env = gym.vector.AsyncVectorEnv([make_env() for _ in range(num_envs)])
    states = env.reset()

    save_dir = Path('checkpoints') / datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
    save_dir.mkdir(parents=True)

    checkpoint = Path(args.checkpoint) if args.checkpoint else None
    action_space_n = 2  # right, jump right
    mario = Mario(
        state_dim=(4, 84, 84),
        action_dim=action_space_n,
        save_dir=save_dir,
        checkpoint=checkpoint,
        learn_every=num_envs
    )

    logger = MetricLogger(save_dir)

    episodes_trained_this_run = 0
    episodes_target = args.episodes
    total_episodes_completed = 0

    # If resuming from checkpoint, restore previous episode count as baseline
    if checkpoint:
        log_file = checkpoint.parent / 'log'
        if log_file.exists():
            try:
                with open(log_file) as f:
                    lines = [l.strip() for l in f if l.strip()]
                if len(lines) > 1:
                    last_parts = lines[-1].split()
                    total_episodes_completed = int(last_parts[0])
                    print(f"Resuming training from episode {total_episodes_completed} (step {mario.curr_step})")
            except Exception as e:
                print(f"Could not parse prior episode count from log: {e}")

    # Per-env episode tracking
    ep_rewards = [0.0] * num_envs
    ep_lengths = [0] * num_envs
    ep_start_times = [time.time()] * num_envs

    print(f"Starting training for {episodes_target} episodes with {num_envs} parallel environments on {mario.device}...")

    try:
        while episodes_trained_this_run < episodes_target:
            # 1. Batched agent action selection
            actions = mario.act(states)

            # 2. Parallel environment step
            next_states, rewards, dones, infos = env.step(actions)

            # 3. Store experiences and track episode stats
            for i in range(num_envs):
                mario.cache(states[i], next_states[i], actions[i], rewards[i], dones[i])
                ep_rewards[i] += rewards[i]
                ep_lengths[i] += 1

                if dones[i]:
                    episodes_trained_this_run += 1
                    total_episodes_completed += 1
                    duration = np.round(time.time() - ep_start_times[i], 3)
                    logger.log_episode(
                        ep_reward=ep_rewards[i],
                        ep_length=ep_lengths[i],
                        ep_time=duration
                    )

                    if episodes_trained_this_run % 20 == 0:
                        logger.record(
                            episode=total_episodes_completed,
                            epsilon=mario.exploration_rate,
                            step=mario.curr_step
                        )

                    # Reset env stats
                    ep_rewards[i] = 0.0
                    ep_lengths[i] = 0
                    ep_start_times[i] = time.time()

            # 4. Learn from replay buffer
            q, loss = mario.learn()
            if loss is not None:
                logger.log_step(0, loss, q)

            # 5. Advance states
            states = next_states
    except KeyboardInterrupt:
        print("\n[!] Training interrupted by user (Ctrl+C). Cleaning up environments...")
    finally:
        env.close()
        print("Parallel environments closed successfully.")
