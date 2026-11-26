import pygame
import time
import os
import sys
import numpy as np

from environment import mario_env, CUSTOM_MOVEMENT

if sys.platform.startswith("linux"):
    os.environ["SDL_AUDIODRIVER"] = "pulseaudio"


try:
    pygame.mixer.pre_init(44100, -16, 2, 256)
    pygame.mixer.init()
    jump_sound = pygame.mixer.Sound("sounds/jump_trimmed.mp3")
except pygame.error as e:
    print("Audio disabled:", e)
    jump_sound = None

JUMP_IDS = {i for i, a in enumerate(CUSTOM_MOVEMENT) if "A" in a}
ACTION_NAMES = ["+".join(a) for a in CUSTOM_MOVEMENT]
state = {"was_jumping": False, "last_play": 0.0}

def hook_step(env):
    orig_step = env.step
    def step(action):
        a = int(np.asarray(action).reshape(-1)[0])
        is_jumping = a in JUMP_IDS
        now = time.time()
        if is_jumping and not state["was_jumping"] and now - state["last_play"] > 0.25:
            print(f"JUMP ({ACTION_NAMES[a]})")
            if jump_sound:
                jump_sound.play()
            state["last_play"] = now
        state["was_jumping"] = is_jumping
        return orig_step(action)
    env.step = step
    return env
