"""
Camera-based Mario jump assist: reads live camera frames, warps & preprocesses them
into MarioNET's exact input format, and plays a continuous hold tone while the agent
advises holding jump ('A'), matching human_play.py without emulator access.

Controls (click the OpenCV window first):
    Q or ESC = quit     R = reset LSTM hidden state & frame stack
"""
from __future__ import division

import argparse
import os
import sys
import time
from collections import deque
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
if sys.platform.startswith("linux"):
    os.environ["SDL_AUDIODRIVER"] = "pulseaudio"

import cv2
import numpy as np
import pygame
pygame.mixer.pre_init(44100, -16, 2, 256)
pygame.mixer.init() 
import torch

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from jump_model.environment import load_obs_rms, process_frame  # noqa: E402
from camera.model_loader import load_policy  # noqa: E402
from object_detection.predictor import (  # noqa: E402
    AUDIO_MODES,
    DEFAULT_OBSTACLE_MODEL,
    DEFAULT_SOUNDS_DIR,
    ObstacleAnnouncer,
    ObstacleDetector,
    load_obstacle_sounds,
    make_rising_jump_cue,
)


JUMP_HZ = 700


def resolve_path(path_str):
    """Resolve a path against CWD first, then the repository root."""
    path = Path(path_str)
    if path.exists():
        return path
    root_candidate = ROOT_DIR / path
    if root_candidate.exists():
        return root_candidate
    return path


def has_a(actions, action_id):
    return "A" in actions[action_id]


def make_tone(mix_freq, mix_ch, seconds, hz, hz_end=None, vol=0.10, fade_ms=4):
    """Square-wave beep, optionally sweeping hz -> hz_end, with short fades (no clicks)."""
    n = max(int(mix_freq * seconds), 2)
    freq = np.linspace(hz, hz_end if hz_end else hz, n)
    wave = np.sign(np.sin(2 * np.pi * np.cumsum(freq) / mix_freq))
    fade = max(1, min(int(fade_ms / 1000 * mix_freq), n // 2))
    env_ = np.ones(n)
    if fade_ms:
        env_[:fade] = np.linspace(0, 1, fade)
        env_[-fade:] = np.linspace(1, 0, fade)
    data = (wave * env_ * vol * 32767).astype(np.int16)
    if mix_ch == 2:
        data = np.column_stack([data, data])
    return pygame.sndarray.make_sound(np.ascontiguousarray(data))


def preprocess_obs(nes_rgb, frame_stack, obs_rms=None, denoise=False, emu_stats=None):
    """Convert a 256x240 RGB frame into a normalized (1, 4, 80, 80) float32 array."""
    frame_in = nes_rgb
    if denoise:
        frame_in = cv2.bilateralFilter(frame_in, d=5, sigmaColor=35, sigmaSpace=35)

    gray_80 = process_frame(frame_in)

    ## TODO: remove this, maybe no need later
    if emu_stats is not None:
        target_mean, target_std = emu_stats[0], emu_stats[1]
        gray_80 = (gray_80 - gray_80.mean()) * (target_std / (gray_80.std() + 1e-6)) + target_mean
        gray_80 = np.clip(gray_80, 0.0, 255.0).astype(np.float32)

    if len(frame_stack) == 0:
        for _ in range(frame_stack.maxlen):
            frame_stack.append(gray_80)
    else:
        frame_stack.append(gray_80)

    obs = np.stack(frame_stack, axis=0).reshape((1, 4, 80, 80)).astype(np.float32)

    if obs_rms is not None:
        obs = np.clip(
            (obs - obs_rms.mean) / np.sqrt(obs_rms.var + 1e-8),
            -10.0,
            10.0,
        ).astype(np.float32)

    return obs, gray_80


@torch.no_grad()
def policy(model, obs_tensor, hx, cx):
    _, logit, hx, cx = model(obs_tensor, hx, cx)
    return int(logit.argmax(1).item()), hx, cx


def init_hidden(hidden_size, gpu_id):
    hx = torch.zeros(1, hidden_size)
    cx = torch.zeros(1, hidden_size)
    if gpu_id >= 0:
        hx = hx.cuda(gpu_id)
        cx = cx.cuda(gpu_id)
    return hx, cx


def build_preview(
    nes_bgr,
    gray_80,
    actions,
    action_id,
    cue_active,
    fps,
    cam_fps,
    obs_label="none",
    obs_conf=0.0,
    obs_thresh=0.75,
    cue_kind="-",
):
    nes_big = cv2.resize(nes_bgr, (512, 480), interpolation=cv2.INTER_NEAREST)
    model_vis = cv2.resize(
        np.clip(gray_80, 0, 255).astype(np.uint8),
        (240, 240),
        interpolation=cv2.INTER_NEAREST,
    )
    model_vis = cv2.cvtColor(model_vis, cv2.COLOR_GRAY2BGR)

    canvas = np.zeros((480, 512 + 240, 3), dtype=np.uint8)
    canvas[:, :512] = nes_big
    canvas[:240, 512:] = model_vis

    buttons = "+".join(actions[action_id])
    cue_text = f"HOLD ({cue_kind.upper()})" if cue_active else "RELEASE"
    cue_color = (0, 255, 0) if cue_active else (180, 180, 180)
    obs_active = obs_label not in ("none", "off") and obs_conf >= obs_thresh
    obs_text = f"{obs_label.upper()} ({obs_conf:.0%})" if obs_label not in ("none", "off") else obs_label
    obs_color = (0, 220, 255) if obs_active else (180, 180, 180)

    cv2.putText(canvas, f"Action: {buttons}", (522, 276), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (255, 255, 255), 2)
    cv2.putText(canvas, f"Cue   : {cue_text}", (522, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.62, cue_color, 2)
    cv2.putText(canvas, f"Obs   : {obs_text}", (522, 344), cv2.FONT_HERSHEY_SIMPLEX, 0.62, obs_color, 2)
    cv2.putText(canvas, f"Steps/s: {fps:.1f} (target 15)", (522, 382), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    cv2.putText(canvas, f"Cam fps: {cam_fps:.1f}", (522, 412), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 1)
    cv2.putText(canvas, "Q/ESC: quit  R: reset", (522, 450), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1)
    return canvas


def parse_args():
    parser = argparse.ArgumentParser(description="MARIO_CAM_ASSIST_LIVE")
    parser.add_argument("--source", default="2", help="camera index (e.g. 2) or stream URL")
    parser.add_argument("--matrix", default="M.npy", help="saved perspective transform M.npy")
    parser.add_argument("-lmr", "--load-model-dir", default="trained_models/")
    parser.add_argument("-ev", "--env", default="SuperMarioBros-v0")
    parser.add_argument("--model", default=None, help="explicit path to .dat weights (overrides -lmr/-ev)")
    parser.add_argument(
        "-sr",
        "--skip-rate",
        type=int,
        default=4,
        help="emulator frames per agent step used in TRAINING (default: 4 -> one decision every 4/60 s = 66.7 ms)",
    )
    parser.add_argument(
        "--step-ms",
        type=float,
        default=None,
        help="override the decision interval in ms (default: skip-rate * 1000 / 60)",
    )
    parser.add_argument(
        "--actions",
        default=None,
        help="override action list, e.g. \"NOOP;right;right+A\" (default: picked from the number of model heads)",
    )
    parser.add_argument("-s", "--seed", type=int, default=1)
    parser.add_argument("--gpu-id", type=int, default=-1, help="GPU to use [-1 CPU only]")
    parser.add_argument("--rms-path", default="test_env_data/obs_rms.pkl")
    parser.add_argument("--no-rms", action="store_true", help="disable obs_rms normalization")
    parser.add_argument("--denoise", action="store_true", help="apply mild bilateral filter before process_frame")
    parser.add_argument(
        "--emu-stats",
        default=None,
        help="optional path to [mean, std] .npy file (e.g. emu_stats.npy) for linear contrast matching",
    )
    # --- cue & audio settings (matching human_play.py)
    parser.add_argument(
        "--max-cue-steps",
        type=int,
        default=25,
        help="safety cap (in agent steps) on how long a hold tone plays",
    )
    parser.add_argument(
        "--audio-buffer",
        type=int,
        default=256,
        help="mixer buffer in samples (256 = ~6 ms; use 512 if audio crackles)",
    )
    # --- obstacle detection & voice callouts
    parser.add_argument(
        "--audio-mode",
        choices=AUDIO_MODES,
        default="copilot",
        help="copilot = early obstacle voice callout (Ch 1) + NES rising pitch glide on jump hold & release pop (Ch 0/2); "
        "voice-jump = obstacle voice replaces jump beep at jump onset; "
        "voice-only = only announce obstacles (no jump cue); beep-only = original 700 Hz beep only",
    )
    parser.add_argument(
        "--obstacle-model",
        default=str(DEFAULT_OBSTACLE_MODEL),
        help="path to trained obstacle_mobilenet.pt checkpoint",
    )
    parser.add_argument("--no-obstacles", action="store_true", help="shortcut for --audio-mode beep-only")
    parser.add_argument("--sounds-dir", default=str(DEFAULT_SOUNDS_DIR), help="folder with goomba/hole/pipe audio clips")
    parser.add_argument("--obs-conf", type=float, default=0.75, help="min confidence to use an obstacle detection")
    parser.add_argument("--obs-confirm", type=int, default=2, help="copilot/voice-only: consecutive steps needed before announcing")
    parser.add_argument("--obs-cooldown", type=float, default=1.5, help="copilot/voice-only: seconds before repeating same obstacle")
    parser.add_argument("--obs-memory", type=float, default=0.45, help="voice-jump: seconds to remember a recent obstacle")
    parser.add_argument("--obs-volume", type=float, default=1.0, help="voice clip volume (0.0 - 1.0)")
    parser.add_argument("--obs-every", type=int, default=1, help="run obstacle detector every N agent steps")
    parser.add_argument("--no-display", action="store_true", help="run headless without OpenCV preview")
    parser.add_argument("--log", action="store_true", help="print live cue events")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)

    source = int(args.source) if args.source.isdigit() else args.source
    matrix_path = resolve_path(args.matrix)
    model_path = resolve_path(args.model if args.model else f"{args.load_model_dir}{args.env}.dat")

    if not matrix_path.exists():
        raise FileNotFoundError(f"Perspective matrix not found: {matrix_path}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model weights not found: {model_path}")

    M = np.load(matrix_path)

    obs_rms = None
    if not args.no_rms:
        rms_path = resolve_path(args.rms_path)
        if not rms_path.exists():
            raise FileNotFoundError(f"obs_rms stats not found: {rms_path} (use --no-rms to skip)")
        obs_rms = load_obs_rms(rms_path)

    ## TODO: remove this, maybe no need later
    emu_stats = None
    if args.emu_stats:
        stats_path = resolve_path(args.emu_stats)
        if not stats_path.exists():
            raise FileNotFoundError(f"Emulator stats not found: {stats_path}")
        emu_stats = np.load(stats_path)
        if emu_stats.shape != (2,):
            raise ValueError(f"Expected 2-element [mean, std] array, got shape {emu_stats.shape}")
        print(f"Loaded emu_stats: mean={emu_stats[0]:.1f}, std={emu_stats[1]:.1f}")

    # ------------------------------------------------------------------- model
    # Number of actions + hidden size are read from the checkpoint, so the same
    # command works for the 10-head and the 3-head model.
    model, actions, hidden_size = load_policy(model_path, args.gpu_id, args.actions)

    hx, cx = init_hidden(hidden_size, args.gpu_id)

    audio_mode = "beep-only" if args.no_obstacles else args.audio_mode
    obs_detector = None
    if audio_mode != "beep-only":
        obs_detector = ObstacleDetector(resolve_path(args.obstacle_model), gpu_id=args.gpu_id)

    # ------------------------------------------------------------------ sounds
    #pygame.mixer.pre_init(44100, -16, 2, args.audio_buffer)
    #pygame.init()
    mix_freq, _, mix_ch = pygame.mixer.get_init()
    snd_hold = make_tone(mix_freq, mix_ch, 0.1, JUMP_HZ, fade_ms=0)
    ch_cue = pygame.mixer.Channel(0)
    ch_voice = pygame.mixer.Channel(1)
    ch_pop = pygame.mixer.Channel(2)
    cue_dur = max(2.5, args.max_cue_steps * max(1, args.skip_rate) / 60.0 + 0.5)
    rising_cue = (
        make_rising_jump_cue(
            ch_hold=ch_cue,
            ch_pop=ch_pop,
            seconds=cue_dur,
            volume=0.10,
            use_pygame=True,
        )
        if audio_mode == "copilot"
        else None
    )
    obs_sounds = {}
    obs_announcer = None
    if obs_detector is not None:
        obs_sounds = load_obstacle_sounds(
            resolve_path(args.sounds_dir),
            obs_detector.classes,
            volume=args.obs_volume,
        )
        announcer_ch = ch_voice if audio_mode in ("copilot", "voice-only") else ch_cue
        obs_announcer = ObstacleAnnouncer(
            obs_sounds,
            announcer_ch,
            conf_thresh=args.obs_conf,
            confirm_steps=args.obs_confirm,
            cooldown_s=args.obs_cooldown,
            memory_s=args.obs_memory,
        )
    print(f"Audio mode: {audio_mode}")

    # ------------------------------------------------------------------ camera
    cap = cv2.VideoCapture(source)
    cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
    if not cap.isOpened():
        pygame.mixer.quit()
        raise RuntimeError(f"Cannot open camera source: {source}")

    frame_stack = deque(maxlen=4)
    # Decisions are scheduled in REAL TIME so one agent step lasts as long as it did
    # in training (skip_rate emulator frames at 60 fps), whatever the camera's frame rate.
    step_interval = (args.step_ms / 1000.0) if args.step_ms else max(1, args.skip_rate) / 60.0
    print(f"Decision interval: {step_interval * 1000:.1f} ms ({1 / step_interval:.1f} steps/s)")
    next_step_time = None
    frame_count = 0
    step_count = 0
    cam_fps = 0.0
    last_frame_time = time.monotonic()

    cue_active = False
    cue_kind = "-"
    cue_steps = 0
    wait_release = False

    advised_action = 0
    obs_label = "off" if obs_detector is None else "none"
    obs_conf = 0.0
    last_gray_80 = np.zeros((80, 80), dtype=np.float32)
    last_time = time.monotonic()
    fps = 0.0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                continue

            frame_count += 1
            frame_time = time.monotonic()
            fdt = frame_time - last_frame_time
            if fdt > 0:
                cam_fps = 0.9 * cam_fps + 0.1 * (1.0 / fdt) if cam_fps > 0 else (1.0 / fdt)
            last_frame_time = frame_time

            # 1) Flatten raw camera frame to 256x240 NES screen
            nes_bgr = cv2.warpPerspective(frame, M, (256, 240), flags=cv2.INTER_AREA)

            # Take a decision on the frame nearest to the scheduled step time
            # (tolerance = half a camera frame, so a 30 fps camera lands on every 2nd frame).
            tol = 0.5 / cam_fps if cam_fps > 0 else 0.0
            if next_step_time is None or frame_time >= next_step_time - tol:
                if next_step_time is None or frame_time - next_step_time > step_interval:
                    # first step, or we fell more than a full step behind: re-anchor
                    next_step_time = frame_time + step_interval
                else:
                    # keep a fixed cadence (average rate stays exact despite frame jitter)
                    next_step_time += step_interval
                step_count += 1
                # 2) Convert BGR -> RGB like gym and preprocess to (1, 4, 80, 80)
                nes_rgb = cv2.cvtColor(nes_bgr, cv2.COLOR_BGR2RGB)
                obs, last_gray_80 = preprocess_obs(
                    nes_rgb, frame_stack, obs_rms=obs_rms, denoise=args.denoise, emu_stats=emu_stats
                )
                obs_tensor = torch.from_numpy(obs)
                if args.gpu_id >= 0:
                    obs_tensor = obs_tensor.cuda(args.gpu_id)

                # 3) Run obstacle classifier BEFORE jump cue onset so spotter / voice-jump has the freshest label
                if obs_detector is not None and (step_count - 1) % max(1, args.obs_every) == 0:
                    obs_label, obs_conf = obs_detector.predict(nes_rgb)
                    if audio_mode == "voice-jump":
                        obs_announcer.observe(obs_label, obs_conf)
                    elif audio_mode in ("copilot", "voice-only"):
                        announced = obs_announcer.update(obs_label, obs_conf)
                        if announced and args.log:
                            tag = "SPOTTER " if audio_mode == "copilot" else "OBSTACLE"
                            print(
                                f"{tag}  at step={step_count} label={obs_label} conf={obs_conf:.2f}",
                                flush=True,
                            )

                # 4) Query agent directly on the current camera observation
                advised_action, hx, cx = policy(model, obs_tensor, hx, cx)
                advise_jump = has_a(actions, advised_action)

                # 5) Play jump hold cue on Channel(0) (and release pop on Channel(2) in copilot mode)
                if audio_mode != "voice-only":
                    if not advise_jump:
                        wait_release = False

                    if not cue_active:
                        if advise_jump and not wait_release:
                            if audio_mode == "copilot" and rising_cue is not None:
                                rising_cue.start()
                                cue_kind = "glide"
                            else:
                                recent = obs_announcer.recent_obstacle() if (audio_mode == "voice-jump" and obs_announcer) else "none"
                                if recent in obs_sounds:
                                    ch_cue.play(obs_sounds[recent], loops=0)
                                    cue_kind = recent
                                else:
                                    ch_cue.play(snd_hold, loops=-1)
                                    cue_kind = "beep"
                            cue_active = True
                            cue_steps = 0
                            if args.log:
                                print(
                                    f"CUE START at step={step_count} cue={cue_kind} action={actions[advised_action]}",
                                    flush=True,
                                )
                    else:
                        cue_steps += 1
                        if (not advise_jump) or cue_steps >= args.max_cue_steps:
                            if cue_kind == "glide" and rising_cue is not None:
                                rising_cue.release()
                            else:
                                ch_cue.fadeout(30)
                            cue_active = False
                            cue_kind = "-"
                            wait_release = advise_jump
                            if args.log:
                                reason = "timeout" if advise_jump else "release"
                                print(f"CUE STOP  at step={step_count} (held {cue_steps} steps, {reason})", flush=True)

                now = time.monotonic()
                dt = now - last_time
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                last_time = now

            if not args.no_display:
                preview = build_preview(
                    nes_bgr,
                    last_gray_80,
                    actions,
                    advised_action,
                    cue_active,
                    fps,
                    cam_fps,
                    obs_label=obs_label,
                    obs_conf=obs_conf,
                    obs_thresh=args.obs_conf,
                    cue_kind=cue_kind,
                )
                cv2.imshow("Mario Camera - live cues (Q/ESC to quit)", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    hx, cx = init_hidden(hidden_size, args.gpu_id)
                    frame_stack.clear()
                    pygame.mixer.stop()
                    cue_active = False
                    cue_kind = "-"
                    cue_steps = 0
                    wait_release = False
                    if obs_announcer is not None:
                        obs_announcer.reset()
                        obs_label, obs_conf = "none", 0.0
                    if args.log:
                        print("RESET LSTM state and frame stack", flush=True)

    except KeyboardInterrupt:
        pass
    finally:
        if rising_cue is not None:
            rising_cue.close()
        pygame.mixer.stop()
        pygame.mixer.quit()
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
