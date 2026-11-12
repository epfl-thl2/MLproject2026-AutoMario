"""
Human plays Super Mario Bros with the trained agent suggesting moves.

Controls
  Left / Right arrows : move
  Space               : jump (A)
  Down arrow          : crouch
  P                   : toggle autopilot (agent plays instead of you)
  Esc / close window  : quit

Requires: pip install pygame
Run from the same folder as agent.py, wrappers.py and trained_mario.chkpt.
"""
from pathlib import Path

import numpy as np
import pygame
import torch
import gym_super_mario_bros
from gym.wrappers import FrameStack, GrayScaleObservation, TransformObservation
from nes_py.wrappers import JoypadSpace

from agent import Mario
from wrappers import ResizeObservation, SkipFrame

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------
# The human gets a larger action set than the agent was trained on.
# The agent only knows 'right' and 'right+A', so we map its 2 outputs
# onto the matching entries of this bigger list.
ACTIONS = [
    ['NOOP'],
    ['right'],
    ['right', 'A'],
    ['left'],
    ['left', 'A'],
    ['A'],
    ['down'],
]
AGENT_ACTIONS = [['right'], ['right', 'A']]   # what the network was trained on
AGENT_TO_ENV = [ACTIONS.index(a) for a in AGENT_ACTIONS]
AGENT_LABELS = ['right', 'right + jump']

env = gym_super_mario_bros.make('SuperMarioBros-1-1-v0')
env = JoypadSpace(env, ACTIONS)
env = SkipFrame(env, skip=4)
env = GrayScaleObservation(env, keep_dim=False)
env = ResizeObservation(env, shape=84)
env = TransformObservation(env, f=lambda x: x / 255.)
env = FrameStack(env, num_stack=4)

# --------------------------------------------------------------------------
# Agent (advice only, never explores)
# --------------------------------------------------------------------------
save_dir = Path('checkpoints') / 'assist'
save_dir.mkdir(parents=True, exist_ok=True)

mario = Mario(
    state_dim=(4, 84, 84),
    action_dim=len(AGENT_ACTIONS),            # 2, matches the trained weights
    save_dir=save_dir,
    checkpoint=Path('trained_mario.chkpt'),
)
mario.exploration_rate = 0.0
device = next(mario.net.parameters()).device


def suggest(state):
    """Return (best_action_index, probabilities) without acting."""
    obs = torch.as_tensor(np.array(state), dtype=torch.float32, device=device).unsqueeze(0)
    with torch.no_grad():
        q = mario.net(obs, model='online')[0]
    probs = torch.softmax(q, dim=0).cpu().numpy()
    return int(q.argmax().item()), probs


# --------------------------------------------------------------------------
# Human input
# --------------------------------------------------------------------------
def human_action_index():
    keys = pygame.key.get_pressed()
    buttons = set()
    if keys[pygame.K_RIGHT]:
        buttons.add('right')
    if keys[pygame.K_LEFT] and 'right' not in buttons:
        buttons.add('left')
    if keys[pygame.K_DOWN]:
        buttons.add('down')
    if keys[pygame.K_SPACE]:
        buttons.add('A')
    if not buttons:
        return ACTIONS.index(['NOOP'])
    for i, combo in enumerate(ACTIONS):
        if set(combo) == buttons:
            return i
    # Unsupported combo (e.g. down + right): fall back to movement only
    for fallback in (['right'], ['left'], ['A']):
        if set(fallback) <= buttons:
            return ACTIONS.index(fallback)
    return ACTIONS.index(['NOOP'])


# --------------------------------------------------------------------------
# Display
# --------------------------------------------------------------------------
SCALE = 2
GAME_W, GAME_H = 256 * SCALE, 240 * SCALE
PANEL_H = 110

pygame.init()
screen = pygame.display.set_mode((GAME_W, GAME_H + PANEL_H))
pygame.display.set_caption('Mario: human + AI assist')
font = pygame.font.SysFont('menlo,consolas,monospace', 16)
clock = pygame.time.Clock()


def draw(advice, probs, human_idx, autopilot):
    frame = env.unwrapped.screen            # raw 240x256x3 RGB from the emulator
    surf = pygame.surfarray.make_surface(np.transpose(frame, (1, 0, 2)))
    surf = pygame.transform.scale(surf, (GAME_W, GAME_H))
    screen.blit(surf, (0, 0))

    pygame.draw.rect(screen, (20, 20, 20), (0, GAME_H, GAME_W, PANEL_H))

    # One confidence bar per agent action; the suggested one is highlighted
    for i, label in enumerate(AGENT_LABELS):
        y = GAME_H + 12 + i * 28
        best = (i == advice)
        color = (80, 220, 120) if best else (110, 110, 110)
        pygame.draw.rect(screen, (50, 50, 50), (150, y, 250, 18))
        pygame.draw.rect(screen, color, (150, y, int(250 * probs[i]), 18))
        screen.blit(font.render(f'{label:<13}', True, (230, 230, 230)), (10, y))
        screen.blit(font.render(f'{probs[i]*100:4.0f}%', True, (230, 230, 230)), (410, y))

    # Does the human agree with the agent?
    human_label = '+'.join(ACTIONS[human_idx])
    agreed = human_idx == AGENT_TO_ENV[advice]
    status = 'AUTOPILOT' if autopilot else ('agree' if agreed else 'differs')
    status_color = (80, 160, 255) if autopilot else ((80, 220, 120) if agreed else (240, 190, 60))
    screen.blit(font.render(f'you: {human_label:<12} {status}', True, status_color),
                (10, GAME_H + 72))
    pygame.display.flip()


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    state = env.reset()
    autopilot = False
    running = True

    while running:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    running = False
                elif event.key == pygame.K_p:
                    autopilot = not autopilot

        advice, probs = suggest(state)
        human_idx = human_action_index()
        action = AGENT_TO_ENV[advice] if autopilot else human_idx

        draw(advice, probs, human_idx, autopilot)

        state, reward, done, info = env.step(action)

        if done or info['flag_get']:
            state = env.reset()

        clock.tick(15)   # 60 NES fps / skip=4 = 15 steps per second

    env.close()
    pygame.quit()


if __name__ == '__main__':
    main()