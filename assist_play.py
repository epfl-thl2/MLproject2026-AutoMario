"""
Play Super Mario Bros yourself while the model gives jump cues - no camera involved.

The model sees the real emulator frames, processed exactly like in training
(4-frame skip, crop/resize to 80x80, 4-frame stack, obs_rms normalisation), so this
tests the model + the audio cue idea on their own, without any camera error.

A tone plays while the model wants A (jump) held, exactly like camera/cam_predict.py.
RAM is read ONLY to gate the cues: a NEW tone may start only when Mario is on the
ground (--gate ground), or already falling back down (--gate falling). A tone that
started on the ground keeps playing in the air for as long as the model wants A held.

Controls (click the game window first):
    Arrows = move / duck    Z or SPACE = A (jump)    X = B (run / fireball)
    P = pause               ESC = quit

Examples:
    python assist_play.py --model trained_models/remove-b-with-latency-1-1.dat
    python assist_play.py --model trained_models/original.dat --gate off
    python assist_play.py --model trained_models/remove-b-with-latency-1-1.dat --autoplay --delay 4
"""
from __future__ import division

import argparse
import os
import sys
import time
from collections import deque

os.environ.setdefault("OMP_NUM_THREADS", "1")

import pygame


def _init_mixer():
    """Try initializing pygame.mixer across common Linux SDL audio drivers."""
    pygame.mixer.pre_init(44100, -16, 2, 256)
    if "SDL_AUDIODRIVER" in os.environ:
        drivers = [os.environ["SDL_AUDIODRIVER"]]
    elif sys.platform.startswith("linux"):
        drivers = [None, "pulseaudio", "pulse", "pipewire", "alsa"]
    else:
        drivers = [None]

    errors = []
    for drv in drivers:
        if drv is None:
            os.environ.pop("SDL_AUDIODRIVER", None)
        else:
            os.environ["SDL_AUDIODRIVER"] = drv
        try:
            pygame.mixer.init()
            return drv or "default", errors
        except pygame.error as e:
            errors.append(f"{drv or 'default'}: {e}")
    os.environ.pop("SDL_AUDIODRIVER", None)
    return None, errors


_MIXER_DRIVER, _MIXER_ERRORS = _init_mixer()

import gym
import numpy as np
import torch

from jump_model.environment import (  # noqa: E402
    NoopResetEnv,
    NormalizedEnv,
    RunningMeanStd,
    load_obs_rms,
    mario_env,
)
from camera.model_loader import load_policy  # noqa: E402
from nes_py.wrappers import JoypadSpace  # noqa: E402
from object_detection.predictor import (  # noqa: E402
    AUDIO_MODES,
    DEFAULT_OBSTACLE_MODEL,
    DEFAULT_SOUNDS_DIR,
    ObstacleAnnouncer,
    ObstacleDetector,
    SubprocessAudioChannel,
    find_obstacle_sound_files,
    load_obstacle_sounds,
    make_rising_jump_cue,
    make_temp_beep_wav,
)

gym.logger.set_level(40)

JUMP_HZ = 700
BAR_H = 64

# RAM addresses (Super Mario Bros, NTSC)
RAM_FLOAT_STATE = 0x001D  # 0 = on ground, 1 = jumping, 2 = falling off a ledge, 3 = flagpole
RAM_Y_SPEED = 0x009F      # signed vertical speed, > 0 = moving down


def parse_args():
    p = argparse.ArgumentParser(description="Play Mario with model jump cues (no camera)")
    p.add_argument("--model", default="trained_models/original.dat", help="path to .dat weights")
    p.add_argument("--actions", default=None, help='override action list, e.g. "NOOP;right;right+A"')
    p.add_argument("-ev", "--env", default="SuperMarioBros-1-1-v0")
    p.add_argument("--rms-path", default="test_env_data/obs_rms.pkl")
    p.add_argument("--no-rms", action="store_true", help="disable obs_rms normalisation")
    p.add_argument(
        "--gate",
        choices=["ground", "falling", "off"],
        default="ground",
        help="when a NEW tone may start: ground = only when Mario is on the ground; "
        "falling = also once he is coming back down; off = whenever the model says A",
    )
    p.add_argument("--max-cue-steps", type=int, default=25, help="safety cap on one tone, in agent steps")
    p.add_argument("--volume", type=float, default=0.10)
    p.add_argument("--autoplay", action="store_true", help="let the model play itself (keyboard ignored)")
    p.add_argument(
        "--delay",
        type=int,
        default=0,
        help="autoplay only: hold the model's actions back N agent steps, like HumanNoise in training",
    )
    p.add_argument("-sr", "--skip-rate", type=int, default=4)
    p.add_argument("-tps", "--time-per-stage", type=int, default=400)
    p.add_argument("-mel", "--max-episode-length", type=int, default=100000)
    p.add_argument("--fps", type=int, default=60, help="emulator frames per second (60 = real speed)")
    p.add_argument("--scale", type=int, default=3, help="window size multiplier")
    p.add_argument("--log", action="store_true", help="print every cue start/stop/block")
    p.add_argument(
        "--audio-mode",
        choices=AUDIO_MODES,
        default="copilot",
        help="copilot = early obstacle voice callout (Ch 1) + NES rising pitch glide on jump hold & release pop (Ch 0/2); "
        "voice-jump = obstacle voice replaces jump beep at jump onset; "
        "voice-only = only announce obstacles (no jump cue); beep-only = original 700 Hz beep only",
    )
    p.add_argument(
        "--obstacle-model",
        default=str(DEFAULT_OBSTACLE_MODEL),
        help="path to trained obstacle_mobilenet.pt checkpoint",
    )
    p.add_argument("--no-obstacles", action="store_true", help="shortcut for --audio-mode beep-only")
    p.add_argument("--sounds-dir", default=str(DEFAULT_SOUNDS_DIR), help="folder with goomba/hole/pipe audio clips")
    p.add_argument("--obs-conf", type=float, default=0.75, help="min confidence to use an obstacle detection")
    p.add_argument("--obs-confirm", type=int, default=2, help="copilot/voice-only: consecutive steps needed before announcing")
    p.add_argument("--obs-cooldown", type=float, default=1.5, help="copilot/voice-only: seconds before repeating same obstacle")
    p.add_argument("--obs-memory", type=float, default=0.45, help="voice-jump: seconds to remember a recent obstacle")
    p.add_argument("--obs-volume", type=float, default=1.0, help="voice clip volume (0.0 - 1.0)")
    p.add_argument("--obs-every", type=int, default=1, help="run obstacle detector every N agent steps")
    p.add_argument("--max-steps", type=int, default=0, help=argparse.SUPPRESS)  # for quick tests
    return p.parse_args()


def find_wrapper(env, cls):
    e = env
    while e is not None:
        if isinstance(e, cls):
            return e
        e = getattr(e, "env", None)
    return None


def make_tone(seconds, hz, vol):
    mix_freq, _, mix_ch = pygame.mixer.get_init()
    n = max(int(mix_freq * seconds), 2)
    wave = np.sign(np.sin(2 * np.pi * hz * np.arange(n) / mix_freq))
    data = (wave * vol * 32767).astype(np.int16)
    if mix_ch == 2:
        data = np.column_stack([data, data])
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))


def buttons_to_byte(buttons):
    byte = 0
    for b in buttons:
        if b != "NOOP":
            byte |= JoypadSpace._button_map[b]
    return byte


def keyboard_byte():
    keys = pygame.key.get_pressed()
    pressed = []
    if keys[pygame.K_RIGHT]:
        pressed.append("right")
    elif keys[pygame.K_LEFT]:
        pressed.append("left")
    if keys[pygame.K_DOWN]:
        pressed.append("down")
    if keys[pygame.K_z] or keys[pygame.K_SPACE]:
        pressed.append("A")
    if keys[pygame.K_x]:
        pressed.append("B")
    return buttons_to_byte(pressed)


def main():
    args = parse_args()
    torch.manual_seed(0)

    # ------------------------------------------------------------------ env
    env = mario_env(args.env, args)
    base = env.unwrapped

    noop = find_wrapper(env, NoopResetEnv)
    if noop is not None:
        noop.override_num_noops = 0  # start immediately instead of 0-30 random idle steps

    norm = find_wrapper(env, NormalizedEnv)
    if args.no_rms:
        norm.obs_rms = RunningMeanStd(shape=())  # mean 0, var 1 -> raw pixels
    else:
        norm.obs_rms = load_obs_rms(args.rms_path)
    norm.set_training_off()

    # ---------------------------------------------------------------- model
    model, actions, hidden_size = load_policy(args.model, -1, args.actions)
    action_bytes = [buttons_to_byte(a) for a in actions]

    audio_mode = "beep-only" if args.no_obstacles else args.audio_mode
    obs_detector = None
    if audio_mode != "beep-only":
        obs_detector = ObstacleDetector(args.obstacle_model, gpu_id=-1)

    def init_hidden():
        return torch.zeros(1, hidden_size), torch.zeros(1, hidden_size)

    # --------------------------------------------------------------- pygame
    pygame.init()
    h, w = base.screen.shape[:2]
    gw, gh = w * args.scale, h * args.scale
    window = pygame.display.set_mode((gw, gh + BAR_H))
    pygame.display.set_caption("Mario - model jump cues (ESC quit, P pause)")
    font = pygame.font.SysFont(None, 26)
    clock = pygame.time.Clock()

    obs_sounds = {}
    snd_hold = ch_cue = ch_voice = None
    rising_cue = None
    temp_beep_wav = None
    cue_dur = max(2.5, args.max_cue_steps * max(1, args.skip_rate) / 60.0 + 0.5)
    if pygame.mixer.get_init():
        snd_hold = make_tone(0.1, JUMP_HZ, args.volume)
        ch_cue = pygame.mixer.Channel(0)
        ch_voice = pygame.mixer.Channel(1)
        ch_pop = pygame.mixer.Channel(2)
        if audio_mode == "copilot":
            rising_cue = make_rising_jump_cue(
                ch_hold=ch_cue,
                ch_pop=ch_pop,
                seconds=cue_dur,
                volume=args.volume,
                use_pygame=True,
            )
        if obs_detector is not None:
            obs_sounds = load_obstacle_sounds(args.sounds_dir, obs_detector.classes, volume=args.obs_volume)
        print(f"Audio ready: {pygame.mixer.get_init()} (driver={_MIXER_DRIVER}, mode={audio_mode})")
    else:
        print(f"WARNING: pygame.mixer unavailable ({'; '.join(_MIXER_ERRORS)})")
        fallback_ch = SubprocessAudioChannel()
        if fallback_ch.player is not None:
            ch_cue = fallback_ch
            ch_voice = SubprocessAudioChannel()
            ch_pop = SubprocessAudioChannel()
            if audio_mode == "copilot":
                rising_cue = make_rising_jump_cue(
                    ch_hold=ch_cue,
                    ch_pop=ch_pop,
                    seconds=cue_dur,
                    volume=args.volume,
                    use_pygame=False,
                )
            elif audio_mode != "voice-only":
                temp_beep_wav = make_temp_beep_wav(seconds=cue_dur, hz=JUMP_HZ, volume=args.volume)
                snd_hold = temp_beep_wav
            if obs_detector is not None:
                obs_sounds = find_obstacle_sound_files(args.sounds_dir, obs_detector.classes)
            print(f"Using '{fallback_ch.player}' fallback audio (mode={audio_mode})")
        else:
            print("WARNING: no audio player available - cues will only show on screen")

    announcer_ch = ch_voice if audio_mode in ("copilot", "voice-only") else ch_cue
    obs_announcer = (
        ObstacleAnnouncer(
            obs_sounds,
            announcer_ch,
            conf_thresh=args.obs_conf,
            confirm_steps=args.obs_confirm,
            cooldown_s=args.obs_cooldown,
            memory_s=args.obs_memory,
        )
        if obs_detector is not None
        else None
    )

    hud = {
        "model": "-",
        "cue": False,
        "cue_kind": "-",
        "mario": "-",
        "obs": "off" if obs_detector is None else "none",
        "onsets": 0,
        "blocked": 0,
    }
    state = {"running": True, "paused": False, "auto_byte": 0}

    raw_step = base.step

    def draw():
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(base.screen.swapaxes(0, 1)))
        window.blit(pygame.transform.scale(surf, (gw, gh)), (0, 0))
        bar = pygame.Rect(0, gh, gw, BAR_H)
        window.fill((25, 25, 25), bar)
        if hud["cue"]:
            window.fill((0, 140, 0), pygame.Rect(0, gh, 14, BAR_H))
        cue_str = hud["cue_kind"].upper() if hud["cue"] else "-"
        line1 = f"Model: {hud['model']:<10}  Cue: {cue_str:<7}  Mario: {hud['mario']:<11}  Obs: {hud['obs']}"
        line2 = f"mode: {audio_mode}   cues: {hud['onsets']}   blocked: {hud['blocked']}   gate: {args.gate}" + (
            f"   AUTOPLAY delay={args.delay}" if args.autoplay else ""
        ) + ("   [PAUSED]" if state["paused"] else "")
        window.blit(font.render(line1, True, (255, 255, 255)), (22, gh + 8))
        window.blit(font.render(line2, True, (170, 170, 170)), (22, gh + 36))
        pygame.display.flip()

    def handle_events():
        for event in pygame.event.get():
            if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                state["running"] = False
            elif event.type == pygame.KEYDOWN and event.key == pygame.K_p:
                state["paused"] = not state["paused"]
                if pygame.mixer.get_init():
                    pygame.mixer.pause() if state["paused"] else pygame.mixer.unpause()

    def frame_step(_action_from_wrappers):
        """Called by the wrappers once per EMULATOR frame. The buttons come from the
        keyboard (read every frame, so hold length is exact) or from the model in autoplay."""
        handle_events()
        while state["paused"] and state["running"]:
            draw()
            clock.tick(30)
            handle_events()
        byte = state["auto_byte"] if args.autoplay else keyboard_byte()
        result = raw_step(byte)
        draw()
        clock.tick(args.fps)
        return result

    base.step = frame_step

    # ------------------------------------------------------------ main loop
    obs = env.reset()
    hx, cx = init_hidden()
    delay_queue = deque()
    cue_active = False
    cue_steps = 0
    wait_release = False
    blocked_run = False
    steps = 0
    max_x = 0
    clears = 0
    deaths = 0
    t0 = time.monotonic()

    def stop_cue(play_release=False):
        nonlocal cue_active
        if play_release and hud["cue_kind"] == "glide" and rising_cue is not None:
            rising_cue.release()
        elif rising_cue is not None and hud["cue_kind"] == "glide":
            rising_cue.stop()
        elif ch_cue:
            ch_cue.fadeout(30)
        cue_active = False
        hud["cue_kind"] = "-"

    try:
        while state["running"]:
            with torch.no_grad():
                _, logit, hx, cx = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)), hx, cx)
            a = int(logit.argmax(1).item())
            advise_jump = "A" in actions[a]
            hud["model"] = "+".join(actions[a])

            # Run obstacle classifier BEFORE jump cue onset so spotter / voice-jump uses the freshest label
            if obs_detector is not None and steps % max(1, args.obs_every) == 0:
                obs_label, obs_conf = obs_detector.predict(base.screen)
                hud["obs"] = f"{obs_label} {obs_conf:.0%}" if obs_label != "none" else "none"
                if audio_mode == "voice-jump":
                    obs_announcer.observe(obs_label, obs_conf)
                elif audio_mode in ("copilot", "voice-only"):
                    announced = obs_announcer.update(obs_label, obs_conf)
                    if announced:
                        if audio_mode == "voice-only":
                            hud["onsets"] += 1
                        if args.log:
                            tag = "SPOTTER    " if audio_mode == "copilot" else "OBSTACLE   "
                            print(f"step {steps:5d}  {tag} ({obs_label}, conf={obs_conf:.2f})")

            # Mario's state from RAM (used only for gating cue onsets)
            ram = base.ram
            float_state = int(ram[RAM_FLOAT_STATE])
            y_speed = int(np.int8(ram[RAM_Y_SPEED]))
            on_ground = float_state == 0
            falling = float_state in (1, 2) and y_speed > 0
            hud["mario"] = "ground" if on_ground else ("air, falling" if falling else "air, rising")
            gate_open = args.gate == "off" or on_ground or (args.gate == "falling" and falling)

            if audio_mode != "voice-only":
                if not advise_jump:
                    wait_release = False
                    blocked_run = False

                if not cue_active:
                    if advise_jump and not wait_release:
                        if gate_open:
                            if audio_mode == "copilot" and rising_cue is not None:
                                rising_cue.start()
                                cue_kind = "glide"
                            else:
                                recent = obs_announcer.recent_obstacle() if (audio_mode == "voice-jump" and obs_announcer) else "none"
                                if recent in obs_sounds:
                                    if ch_cue:
                                        ch_cue.play(obs_sounds[recent], loops=0)
                                    cue_kind = recent
                                else:
                                    if ch_cue and snd_hold is not None:
                                        ch_cue.play(snd_hold, loops=-1)
                                    cue_kind = "beep"
                            cue_active = True
                            cue_steps = 0
                            blocked_run = False
                            hud["cue_kind"] = cue_kind
                            hud["onsets"] += 1
                            if args.log:
                                print(f"step {steps:5d}  CUE START   ({cue_kind}, {hud['model']}, Mario {hud['mario']})")
                        elif not blocked_run:
                            blocked_run = True
                            hud["blocked"] += 1
                            if args.log:
                                print(f"step {steps:5d}  blocked     ({hud['model']}, Mario {hud['mario']})")
                else:
                    cue_steps += 1
                    if (not advise_jump) or cue_steps >= args.max_cue_steps:
                        stop_cue(play_release=True)
                        wait_release = advise_jump
                        if args.log:
                            why = "timeout" if advise_jump else "release"
                            print(f"step {steps:5d}  cue stop    (held {cue_steps} steps, {why})")
            hud["cue"] = cue_active

            # autoplay: execute the model's own action, optionally delayed like HumanNoise
            if args.autoplay:
                delay_queue.append(action_bytes[a])
                state["auto_byte"] = delay_queue.popleft() if len(delay_queue) > args.delay else 0

            obs, _, done, info = env.step(0)  # buttons are injected per frame in frame_step
            steps += 1
            max_x = max(max_x, int(info.get("x_pos", 0)))
            if args.max_steps and steps >= args.max_steps:
                break
            if done:
                if info.get("flag_get"):
                    clears += 1
                    print(f"Level cleared at step {steps}!")
                else:
                    deaths += 1
                obs = env.reset()
                hx, cx = init_hidden()
                delay_queue.clear()
                stop_cue()
                if obs_announcer is not None:
                    obs_announcer.reset()
                    hud["obs"] = "none"
                wait_release = blocked_run = False
    except KeyboardInterrupt:
        pass
    finally:
        dur = time.monotonic() - t0
        print(
            f"\n{steps} agent steps in {dur:.0f}s  |  cues played: {hud['onsets']}  |  "
            f"onsets blocked in air: {hud['blocked']}\n"
            f"furthest x: {max_x}  |  levels cleared: {clears}  |  lives lost: {deaths}"
        )
        if rising_cue is not None:
            rising_cue.close()
        if ch_voice is not None and ch_voice is not ch_cue:
            ch_voice.stop()
        if ch_cue:
            ch_cue.stop()
        if temp_beep_wav is not None:
            temp_beep_wav.unlink(missing_ok=True)
        if pygame.mixer.get_init():
            pygame.mixer.stop()
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
