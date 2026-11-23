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

import random, datetime, time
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
        env = TransformObservation(env, f=lambda x: x / 255.)
        env = FrameStack(env, num_stack=4)
        return env
    return _thunk

if __name__ == '__main__':
    # Dynamically scale to all available CPU threads
    num_envs = os.cpu_count() or 12

    env = gym.vector.AsyncVectorEnv([make_env() for _ in range(num_envs)])
    states = env.reset()

    save_dir = Path('checkpoints') / datetime.datetime.now().strftime('%Y-%m-%dT%H-%M-%S')
    save_dir.mkdir(parents=True)

    checkpoint = None
    action_space_n = 2  # right, jump right
    mario = Mario(
        state_dim=(4, 84, 84),
        action_dim=action_space_n,
        save_dir=save_dir,
        checkpoint=checkpoint,
        learn_every=num_envs
    )

    logger = MetricLogger(save_dir)

    target_episodes = 40000
    completed_episodes = 0

    # Per-env episode tracking
    ep_rewards = [0.0] * num_envs
    ep_lengths = [0] * num_envs
    ep_start_times = [time.time()] * num_envs

    print(f"Starting training with {num_envs} parallel environments on {mario.device}...")

    try:
        while completed_episodes < target_episodes:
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
                    completed_episodes += 1
                    duration = np.round(time.time() - ep_start_times[i], 3)
                    logger.log_episode(
                        ep_reward=ep_rewards[i],
                        ep_length=ep_lengths[i],
                        ep_time=duration
                    )

                    if completed_episodes % 20 == 0:
                        logger.record(
                            episode=completed_episodes,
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
