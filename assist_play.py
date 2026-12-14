"""
Play Super Mario Bros yourself while the model gives jump cues - no camera involved.

The model sees the real emulator frames, processed exactly like in training
(4-frame skip, crop/resize to 80x80, 4-frame stack, obs_rms normalisation), so this
tests the model + the audio cue idea on their own, without any camera error.

Supports two modes (--mode):
    narrator (default): 700 Hz jump hold tone (left ear) + commentator narrator (right ear)
                        from camera/narrator/ (render clips with: python tools/render_lines.py).
    obstacle          : NES rising pitch glide on jump hold + release pop (Ch 0/2) +
                        early obstacle voice callouts (Ch 1) from sounds/.

RAM is read ONLY to gate the cues: a NEW cue may start only when Mario is on the
ground (--gate ground), or already falling back down (--gate falling). A cue that
started on the ground keeps playing in the air for as long as the model wants A held.

Controls (click the game window first):
    Arrows = move / duck    Z or SPACE = A (jump)    X = B (run / fireball)
    P = pause               ESC = quit

Examples:
    python assist_play.py --model trained_models/original.dat
    python assist_play.py --mode obstacle --model trained_models/original.dat
    python assist_play.py --model trained_models/original.dat --gate off
    python assist_play.py --model trained_models/original.dat --autoplay --delay 4
"""
from __future__ import division

import argparse
import os
import re
import sys
import tempfile
import time
import wave
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

import numpy as np
import pygame


def _init_pygame_mixer_early():
    """Initialize pygame.mixer BEFORE importing torch/cv2/gym (avoids Linux SDL audio conflicts)."""
    if pygame.mixer.get_init():
        return os.environ.get("SDL_AUDIODRIVER", "default"), None

    if "SDL_AUDIODRIVER" in os.environ:
        candidates = [os.environ["SDL_AUDIODRIVER"]]
    elif sys.platform.startswith("linux"):
        candidates = ["pulseaudio", "pipewire", None]
    else:
        candidates = [None]

    last_err = None
    for drv in candidates:
        if drv is None:
            os.environ.pop("SDL_AUDIODRIVER", None)
        else:
            os.environ["SDL_AUDIODRIVER"] = drv
        try:
            pygame.mixer.pre_init(44100, -16, 2, 256)
            pygame.mixer.init()
            return drv or "default", None
        except pygame.error as e:
            last_err = e
            try:
                pygame.mixer.quit()
            except pygame.error:
                pass
    return None, last_err


_MIXER_DRIVER, _MIXER_ERR = _init_pygame_mixer_early()

import gym  # noqa: E402
import torch  # noqa: E402

from jump_model.environment import (  # noqa: E402
    NoopResetEnv,
    NormalizedEnv,
    RunningMeanStd,
    load_obs_rms,
    mario_env,
)
from camera.model_loader import load_policy  # noqa: E402
from camera.narrator import Narrator, SignalLogger, add_narrator_args  # noqa: E402
from camera.narrator.audio import pan_sound  # noqa: E402
from camera.narrator.logger import resolve_log_path  # noqa: E402
from nes_py.wrappers import JoypadSpace  # noqa: E402
from object_detection.predictor import (  # noqa: E402
    DEFAULT_GROUND_MODEL,
    DEFAULT_OBSTACLE_MODEL,
    DEFAULT_SOUNDS_DIR,
    GroundDetector,
    ObstacleAnnouncer,
    ObstacleDetector,
    SubprocessAudioChannel,
    find_obstacle_sound_files,
    load_obstacle_sounds,
    make_rising_jump_cue,
)

gym.logger.set_level(40)

JUMP_HZ = 700
BAR_H = 64

# RAM addresses (Super Mario Bros, NTSC)
RAM_FLOAT_STATE = 0x001D  # 0 = on ground, 1 = jumping, 2 = falling off a ledge, 3 = flagpole
RAM_Y_SPEED = 0x009F      # signed vertical speed, > 0 = moving down


def parse_args():
    p = argparse.ArgumentParser(description="Play Mario with model jump cues (no camera)")
    p.add_argument(
        "--mode",
        choices=["narrator", "obstacle"],
        default="narrator",
        help="narrator = 700 Hz jump tone + narrator commentary (main); "
        "obstacle = rising jump glide/pop + obstacle voice callouts",
    )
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
    p.add_argument(
        "--audio-backend",
        choices=["auto", "pygame", "subprocess"],
        default="auto",
        help="audio backend: auto (pygame.mixer, else paplay/pw-play), pygame, or subprocess",
    )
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
    # --- obstacle mode options
    p.add_argument(
        "--obstacle-model",
        default=str(DEFAULT_OBSTACLE_MODEL),
        help="obstacle mode: path to trained obstacle_mobilenet.pt checkpoint",
    )
    p.add_argument("--sounds-dir", default=str(DEFAULT_SOUNDS_DIR), help="obstacle mode: folder with goomba/hole/pipe audio clips")
    p.add_argument("--obs-conf", type=float, default=0.75, help="obstacle mode: min confidence to use an obstacle detection")
    p.add_argument("--obs-confirm", type=int, default=2, help="obstacle mode: consecutive steps needed before announcing")
    p.add_argument("--obs-cooldown", type=float, default=1.5, help="obstacle mode: seconds before repeating same obstacle")
    p.add_argument("--obs-volume", type=float, default=1.0, help="obstacle mode: voice clip volume (0.0 - 1.0)")
    p.add_argument("--obs-every", type=int, default=1, help="obstacle mode: run obstacle detector every N agent steps")
    p.add_argument(
        "--ground-model",
        nargs="?",
        const=str(DEFAULT_GROUND_MODEL),
        default=None,
        help="optional MobileNetV3 ground detector .pt (pass with no value for default checkpoint; "
        "gates mid-air starts and stops cue on landing instead of RAM)",
    )
    p.add_argument(
        "--ground-thresh",
        type=float,
        default=0.5,
        help="probability threshold for classifying Mario as on_ground when --ground-model is used (default: 0.5)",
    )
    # --- narrator mode options
    p.add_argument(
        "--log-csv",
        nargs="?",
        const="auto",
        default=None,
        help="narrator mode: write per-step narrator signals + RAM ground truth to a CSV; "
        "without a path -> logs/emu_signals_<time>.csv",
    )
    p.add_argument("--max-steps", type=int, default=0, help=argparse.SUPPRESS)  # for quick tests
    add_narrator_args(p)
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
    wave_data = np.sign(np.sin(2 * np.pi * hz * np.arange(n) / mix_freq))
    data = (wave_data * vol * 32767).astype(np.int16)
    if mix_ch == 2:
        data = np.column_stack([data, data])
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))


def make_temp_beep_wav(seconds, hz, vol, sample_rate=44100, ear="both"):
    n = max(int(sample_rate * seconds), 2)
    wave_data = np.sign(np.sin(2 * np.pi * hz * np.arange(n) / sample_rate))
    pcm = (wave_data * vol * 32767).astype(np.int16)
    stereo = np.column_stack([pcm, pcm])
    if ear in ("left", "right"):  # same panning as pan_sound: tone only in the guide ear
        stereo[:, 1 if ear == "left" else 0] = 0
    tmp = tempfile.NamedTemporaryFile(prefix="mario_beep_", suffix=".wav", delete=False)
    tmp.close()
    with wave.open(tmp.name, "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(np.ascontiguousarray(stereo).tobytes())
    return Path(tmp.name)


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
    # assist_play applies --delay itself (autoplay only, see delay_queue), so the env must not add
    # the training HumanNoise delay on top: that would delay the human player's keys too.
    env = mario_env(args.env, argparse.Namespace(**{**vars(args), "delay": None}))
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

    def init_hidden():
        return torch.zeros(1, hidden_size), torch.zeros(1, hidden_size)

    # ----------------------------------------------------------- mode setup
    obs_detector = None
    ground_detector = None
    narrator = None
    sig_log = None
    if args.ground_model:
        ground_detector = GroundDetector(args.ground_model, gpu_id=-1)
    if args.mode == "obstacle":
        obs_detector = ObstacleDetector(args.obstacle_model, gpu_id=-1)
    else:
        # Signals use only what a camera would see (screen + model outputs). RAM goes into
        # the log as truth_* columns, purely to check those signals against reality.
        m = re.search(r"SuperMarioBros-(\d-\d)", args.env)
        narrator = Narrator.from_args(args, actions, level=m.group(1) if m else None)
        log_path = resolve_log_path(args.log_csv, "emu_signals")
        sig_log = SignalLogger(log_path) if log_path else None
        if sig_log:
            print(f"Logging signals to {log_path}")

    # --------------------------------------------------------------- pygame
    pygame.init()
    h, w = base.screen.shape[:2]
    gw, gh = w * args.scale, h * args.scale
    window = pygame.display.set_mode((gw, gh + BAR_H))
    pygame.display.set_caption(f"Mario - model jump cues [{args.mode}] (ESC quit, P pause)")
    font = pygame.font.SysFont(None, 26)
    clock = pygame.time.Clock()

    obs_sounds = {}
    snd_hold = ch_cue = ch_voice = ch_pop = None
    rising_cue = None
    temp_beep_path = None
    cue_dur = max(2.5, args.max_cue_steps * max(1, args.skip_rate) / 60.0 + 0.5)

    if args.audio_backend in ("auto", "pygame"):
        try:
            if not pygame.mixer.get_init():
                pygame.mixer.init()
            ch_cue = pygame.mixer.Channel(0)
            if args.mode == "obstacle":
                ch_voice = pygame.mixer.Channel(1)
                ch_pop = pygame.mixer.Channel(2)
                rising_cue = make_rising_jump_cue(
                    ch_hold=ch_cue,
                    ch_pop=ch_pop,
                    seconds=cue_dur,
                    volume=args.volume,
                    use_pygame=True,
                )
                obs_sounds = load_obstacle_sounds(args.sounds_dir, obs_detector.classes, volume=args.obs_volume)
            else:
                snd_hold = pan_sound(make_tone(0.1, JUMP_HZ, args.volume), args.guide_ear)
            print(f"Audio: pygame.mixer (driver={_MIXER_DRIVER or 'default'}, init={pygame.mixer.get_init()}, mode={args.mode})")
        except pygame.error as e:
            print(f"WARNING: pygame.mixer failed ({_MIXER_ERR or e})")
            snd_hold = ch_cue = ch_voice = ch_pop = None
            rising_cue = None

    if ch_cue is None and args.audio_backend in ("auto", "subprocess"):
        fallback_ch = SubprocessAudioChannel()
        if fallback_ch.player is not None:
            ch_cue = fallback_ch
            if args.mode == "obstacle":
                ch_voice = SubprocessAudioChannel()
                ch_pop = SubprocessAudioChannel()
                rising_cue = make_rising_jump_cue(
                    ch_hold=ch_cue,
                    ch_pop=ch_pop,
                    seconds=cue_dur,
                    volume=args.volume,
                    use_pygame=False,
                )
                obs_sounds = find_obstacle_sound_files(args.sounds_dir, obs_detector.classes)
            else:
                temp_beep_path = make_temp_beep_wav(
                    seconds=cue_dur, hz=JUMP_HZ, vol=args.volume, ear=args.guide_ear
                )
                snd_hold = temp_beep_path
            print(f"Audio: subprocess fallback ({fallback_ch.player}, mode={args.mode})")
        else:
            print("WARNING: no audio backend available - cues will only show on screen")

    obs_announcer = (
        ObstacleAnnouncer(
            obs_sounds,
            ch_voice,
            conf_thresh=args.obs_conf,
            confirm_steps=args.obs_confirm,
            cooldown_s=args.obs_cooldown,
        )
        if obs_detector is not None
        else None
    )

    hud = {
        "model": "-",
        "cue": False,
        "mario": "-",
        "obs": "none",
        "onsets": 0,
        "blocked": 0,
    }
    state = {"running": True, "paused": False, "auto_byte": 0, "last_byte": 0}

    raw_step = base.step

    def draw():
        surf = pygame.surfarray.make_surface(np.ascontiguousarray(base.screen.swapaxes(0, 1)))
        window.blit(pygame.transform.scale(surf, (gw, gh)), (0, 0))
        bar = pygame.Rect(0, gh, gw, BAR_H)
        window.fill((25, 25, 25), bar)
        if hud["cue"]:
            window.fill((0, 140, 0), pygame.Rect(0, gh, 14, BAR_H))
        if args.mode == "obstacle":
            cue_str = "GLIDE" if hud["cue"] else "-"
            line1 = f"Model: {hud['model']:<10}  Cue: {cue_str:<7}  Mario: {hud['mario']:<11}  Obs: {hud['obs']}"
            line2 = f"mode: obstacle   cues: {hud['onsets']}   blocked: {hud['blocked']}   gate: {args.gate}"
        else:
            line1 = f"Model: {hud['model']:<12}  Cue: {'HOLD A' if hud['cue'] else '-':<7}  Mario: {hud['mario']}"
            line2 = f"mode: narrator   tones: {hud['onsets']}   blocked: {hud['blocked']}   gate: {args.gate}"
        line2 += (f"   AUTOPLAY delay={args.delay}" if args.autoplay else "") + ("   [PAUSED]" if state["paused"] else "")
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
        state["last_byte"] = byte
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
    cue_was_in_air = False
    wait_release = False
    blocked_run = False
    steps = 0
    max_x = 0
    clears = 0
    deaths = 0
    t0 = time.monotonic()

    def stop_cue(play_release=False):
        nonlocal cue_active
        if args.mode == "obstacle":
            if rising_cue is not None:
                if play_release:
                    rising_cue.release()
                else:
                    rising_cue.stop()
        elif ch_cue is not None:
            ch_cue.fadeout(15)
        cue_active = False

    try:
        while state["running"]:
            with torch.no_grad():
                value, logit, hx, cx = model(torch.from_numpy(np.asarray(obs, dtype=np.float32)), hx, cx)
            a = int(logit.argmax(1).item())
            advise_jump = "A" in actions[a]
            hud["model"] = "+".join(actions[a])

            # Obstacle mode: run obstacle classifier for early voice callouts on Channel(1)
            if obs_detector is not None and steps % max(1, args.obs_every) == 0:
                obs_label, obs_conf = obs_detector.predict(base.screen)
                hud["obs"] = f"{obs_label} {obs_conf:.0%}" if obs_label != "none" else "none"
                announced = obs_announcer.update(obs_label, obs_conf)
                if announced and args.log:
                    print(f"step {steps:5d}  SPOTTER     ({obs_label}, conf={obs_conf:.2f})")

            # Mario's state: ground detector model (if enabled) or RAM (used only for gating cue onsets)
            ram = base.ram
            float_state = int(ram[RAM_FLOAT_STATE])
            y_speed = int(np.int8(ram[RAM_Y_SPEED]))
            if ground_detector is not None:
                on_ground, p_ground = ground_detector.predict(base.screen, thresh=args.ground_thresh)
                falling = False
                hud["mario"] = f"{'ground' if on_ground else 'air'} {p_ground:.0%}"
                gate_open = args.gate == "off" or on_ground
            else:
                on_ground = float_state == 0
                falling = float_state in (1, 2) and y_speed > 0
                hud["mario"] = "ground" if on_ground else ("air, falling" if falling else "air, rising")
                gate_open = args.gate == "off" or on_ground or (args.gate == "falling" and falling)

            if not advise_jump:
                wait_release = False
                blocked_run = False

            if not cue_active:
                if advise_jump and not wait_release:
                    if gate_open:
                        if args.mode == "obstacle":
                            if rising_cue is not None:
                                rising_cue.start()
                        elif ch_cue is not None:
                            ch_cue.play(snd_hold, loops=-1)
                        cue_active = True
                        cue_steps = 0
                        cue_was_in_air = False
                        blocked_run = False
                        hud["onsets"] += 1
                        if args.log:
                            tag = "CUE START  " if args.mode == "obstacle" else "TONE START "
                            print(f"step {steps:5d}  {tag} ({hud['model']}, Mario {hud['mario']})")
                    elif not blocked_run:
                        blocked_run = True
                        hud["blocked"] += 1
                        if args.log:
                            print(f"step {steps:5d}  blocked     ({hud['model']}, Mario {hud['mario']})")
            else:
                cue_steps += 1
                if ground_detector is not None and not on_ground:
                    cue_was_in_air = True
                landed = ground_detector is not None and cue_was_in_air and on_ground
                if (not advise_jump) or landed or cue_steps >= args.max_cue_steps:
                    stop_cue(play_release=True)
                    cue_was_in_air = False
                    wait_release = advise_jump
                    if args.log:
                        why = "landed" if landed else ("timeout" if advise_jump else "release")
                        tag = "cue stop   " if args.mode == "obstacle" else "tone stop  "
                        print(f"step {steps:5d}  {tag} (held {cue_steps} steps, {why})")
            hud["cue"] = cue_active

            # Narrator mode: sees only the screen + model outputs + the cue (no RAM)
            nout = narrator.step(base.screen, value, logit, cue_active) if narrator is not None else None

            # autoplay: execute the model's own action, optionally delayed like HumanNoise
            if args.autoplay:
                delay_queue.append(action_bytes[a])
                state["auto_byte"] = delay_queue.popleft() if len(delay_queue) > args.delay else 0

            obs, _, done, info = env.step(0)  # buttons are injected per frame in frame_step
            steps += 1
            if sig_log is not None and nout is not None:
                sig_log.write({
                    "step": steps,
                    "action": a,
                    "advise_jump": advise_jump,
                    "cue_active": cue_active,
                    **narrator.log_fields(nout),
                    # ---- ground truth (RAM / env info), NOT available with a camera
                    "truth_on_ground": float_state == 0,
                    "truth_float_state": float_state,
                    "truth_x": int(info.get("x_pos", 0)),
                    "truth_world": int(info.get("world", 0)),
                    "truth_stage": int(info.get("stage", 0)),
                    "truth_life": int(info.get("life", 0)),
                    "truth_done": bool(done),
                    "truth_flag": bool(info.get("flag_get", False)),
                    "truth_dead": bool(done and not info.get("flag_get", False)),
                    "player_a": bool(state["last_byte"] & JoypadSpace._button_map["A"]),
                })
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
                # NOTE: the narrator is NOT told about `done` on purpose - a camera can't
                # see it, so the narrator must detect level resets from the picture itself.
                delay_queue.clear()
                stop_cue()
                cue_was_in_air = False
                if obs_announcer is not None:
                    obs_announcer.reset()
                    hud["obs"] = "none"
                wait_release = blocked_run = False
    except KeyboardInterrupt:
        pass
    finally:
        if sig_log is not None:
            sig_log.close()
        dur = time.monotonic() - t0
        print(
            f"\n{steps} agent steps in {dur:.0f}s  |  cues played: {hud['onsets']}  |  "
            f"onsets blocked in air: {hud['blocked']}\n"
            f"furthest x: {max_x}  |  levels cleared: {clears}  |  lives lost: {deaths}"
        )
        if rising_cue is not None:
            rising_cue.close()
        if ch_voice is not None:
            ch_voice.stop()
        if ch_cue is not None:
            ch_cue.stop()
        if pygame.mixer.get_init():
            pygame.mixer.stop()
        if temp_beep_path is not None:
            try:
                temp_beep_path.unlink()
            except OSError:
                pass
        env.close()
        pygame.quit()


if __name__ == "__main__":
    main()
