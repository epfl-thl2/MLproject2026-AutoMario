"""
Play Super Mario Bros directly with keyboard controls using the existing environment.
No AI agent, no audio cues, no sound.

Controls (click the game window first):
    Arrow keys = move / duck     Z or SPACE = A (jump)     X = B (run / fireball)     ESC = quit
"""
from __future__ import division
import argparse

import gym
import numpy as np
import pygame
import cv2

from jump_model.environment import mario_env, CUSTOM_MOVEMENT


gym.logger.set_level(40)


def parse_args():
    parser = argparse.ArgumentParser(description="Play Super Mario Bros (no sound)")
    parser.add_argument("-ev", "--env", default="SuperMarioBros-v0")
    parser.add_argument("-mel", "--max-episode-length", type=int, default=100000)
    parser.add_argument("-sr", "--skip-rate", type=int, default=4)
    parser.add_argument("-tps", "--time-per-stage", type=int, default=400)
    parser.add_argument("--fps", type=int, default=60, help="emulator frames per second")
    parser.add_argument("--scale", type=int, default=2, help="window size multiplier")
    return parser.parse_args()


def main():
    args = parse_args()

    env = mario_env(args.env, args)
    joy = env
    base = env.unwrapped

    pygame.display.init()
    h, w = base.screen.shape[:2]
    window = pygame.display.set_mode((w * args.scale, h * args.scale))
    pygame.display.set_caption("Super Mario Bros (ESC to quit)")
    clock = pygame.time.Clock()

    raw_step = base.step

    def draw_step(action):
        """Step the emulator, draw the frame, and pace the game to real time."""
        result = raw_step(action)
        surf = pygame.surfarray.make_surface(
            np.ascontiguousarray(base.screen.swapaxes(0, 1))
        )
        window.blit(pygame.transform.scale(surf, window.get_size()), (0, 0))
        pygame.display.flip()
        pygame.event.pump()
        clock.tick(args.fps)
        return result

    base.step = draw_step

    action_for = {
        frozenset(set(b) - {"NOOP"}): i for i, b in enumerate(CUSTOM_MOVEMENT)
    }

    def human_action():
        keys = pygame.key.get_pressed()
        pressed = set()
        if keys[pygame.K_RIGHT]:
            pressed.add("right")
        elif keys[pygame.K_LEFT]:
            pressed.add("left")
        if keys[pygame.K_DOWN]:
            pressed.add("down")
        if keys[pygame.K_z] or keys[pygame.K_SPACE]:
            pressed.add("A")
        if keys[pygame.K_x]:
            pressed.add("B")
        pressed = frozenset(pressed)
        if pressed not in action_for:
            byte = sum(joy._button_map[b] for b in pressed)
            idx = max(joy._action_map) + 1
            joy._action_map[idx] = byte
            action_for[pressed] = idx
        return action_for[pressed]

    env.reset()
    cv2.imwrite("emu.png", cv2.cvtColor(base.screen, cv2.COLOR_RGB2BGR))
    running = True

    try:
        while running:
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (
                    event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE
                ):
                    running = False
            if not running:
                break

            _, _, done, _ = env.step(human_action())
            if done:
                env.reset()
    except KeyboardInterrupt:
        pass
    finally:
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
