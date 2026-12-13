"""
Camera-based Mario jump assist: reads live camera frames, warps & preprocesses them
into MarioNET's exact input format, and plays a continuous hold tone while the agent
advises holding jump ('A'), matching human_play.py without emulator access.

A narrator comments on the game in the other ear (see camera/narrator/; clips are made
with tools/render_lines.py). By default the jump tone is in the LEFT ear and the voice in
the RIGHT ear (--guide-ear / --voice-ear). Level resets are detected by comparing frames
with the level's START frame, which is taken from the first camera frame: start the script
while the level start is on screen, or press S when it is.

Controls (click the OpenCV window first):
    Q or ESC = quit     R = reset LSTM hidden state & frame stack
    S = use the current frame as the level start frame (narrator reset detection)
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
from camera.narrator import Narrator, SignalLogger, add_narrator_args  # noqa: E402
from camera.narrator.audio import pan_sound  # noqa: E402
from camera.narrator.logger import resolve_log_path  # noqa: E402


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
    value, logit, hx, cx = model(obs_tensor, hx, cx)
    return int(logit.argmax(1).item()), value, logit, hx, cx


def init_hidden(hidden_size, gpu_id):
    hx = torch.zeros(1, hidden_size)
    cx = torch.zeros(1, hidden_size)
    if gpu_id >= 0:
        hx = hx.cuda(gpu_id)
        cx = cx.cuda(gpu_id)
    return hx, cx


def build_preview(nes_bgr, gray_80, actions, action_id, cue_active, fps, cam_fps, ground_info=None):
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
    cue_text = "HOLD JUMP (A)" if cue_active else "RELEASE"
    cue_color = (0, 255, 0) if cue_active else (180, 180, 180)

    cv2.putText(canvas, f"Action: {buttons}", (522, 275), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2)
    cv2.putText(canvas, f"Cue   : {cue_text}", (522, 310), cv2.FONT_HERSHEY_SIMPLEX, 0.65, cue_color, 2)
    if ground_info is not None:
        is_ground, p_ground = ground_info
        g_text = f"Ground: {'YES' if is_ground else 'AIR'} ({p_ground:.2f})"
        g_color = (0, 220, 255) if is_ground else (120, 160, 255)
        cv2.putText(canvas, g_text, (522, 345), cv2.FONT_HERSHEY_SIMPLEX, 0.6, g_color, 2)
    cv2.putText(canvas, f"Steps/s: {fps:.1f} (target 15)", (522, 380), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
    cv2.putText(canvas, f"Cam fps: {cam_fps:.1f}", (522, 410), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1)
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
    parser.add_argument(
        "--ground-model",
        default=None,
        help="optional MobileNetV3 ground detector .pt (gates mid-air starts and stops beep on landing)",
    )
    parser.add_argument(
        "--ground-thresh",
        type=float,
        default=0.5,
        help="probability threshold for classifying Mario as on_ground (default: 0.5)",
    )
    parser.add_argument("--no-display", action="store_true", help="run headless without OpenCV preview")
    parser.add_argument("--log", action="store_true", help="print live cue events")
    # --- narrator signals (phase 1: logging only)
    parser.add_argument(
        "--log-csv",
        nargs="?",
        const="auto",
        default=None,
        help="write per-step signals (value, p_jump, brightness, scroll, ...) to a CSV; "
        "without a path -> logs/cam_signals_<time>.csv",
    )
    add_narrator_args(parser)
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

    # ---------------------------------------------------------------- narrator
    narrator = Narrator.from_args(args, actions)
    log_path = resolve_log_path(args.log_csv, "cam_signals")
    sig_log = SignalLogger(log_path) if log_path else None
    if sig_log:
        print(f"Logging signals to {log_path}")
    ground_detector = None
    if args.ground_model:
        from object_detection.predictor import GroundDetector

        ground_detector = GroundDetector(resolve_path(args.ground_model), gpu_id=args.gpu_id)

    # ------------------------------------------------------------------ sounds
    #pygame.mixer.pre_init(44100, -16, 2, args.audio_buffer)
    #pygame.init()
    mix_freq, _, mix_ch = pygame.mixer.get_init()
    snd_hold = pan_sound(make_tone(mix_freq, mix_ch, 0.1, JUMP_HZ, fade_ms=0), args.guide_ear)
    ch_cue = pygame.mixer.Channel(0)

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
    cue_steps = 0
    cue_was_in_air = False
    wait_release = False
    ground_info = None

    advised_action = 0
    last_said = ""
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

                # 3) Query agent directly on the current camera observation
                advised_action, value, logit, hx, cx = policy(model, obs_tensor, hx, cx)
                advise_jump = has_a(actions, advised_action)

                if ground_detector is not None:
                    on_ground, p_ground = ground_detector.predict(nes_rgb, thresh=args.ground_thresh)
                    ground_info = (on_ground, p_ground)
                else:
                    on_ground = True

                if not advise_jump:
                    wait_release = False

                # 4) Play tone continuously while player should hold jump ('A')
                if not cue_active:
                    if advise_jump and not wait_release and on_ground:
                        ch_cue.play(snd_hold, loops=-1)
                        cue_active = True
                        cue_steps = 0
                        cue_was_in_air = False
                        if args.log:
                            print(f"CUE START at step={step_count} action={actions[advised_action]}", flush=True)
                else:
                    cue_steps += 1
                    if ground_detector is not None and not on_ground:
                        cue_was_in_air = True
                    landed = ground_detector is not None and cue_was_in_air and on_ground
                    if (not advise_jump) or landed or cue_steps >= args.max_cue_steps:
                        ch_cue.fadeout(15)
                        cue_active = False
                        cue_was_in_air = False
                        wait_release = advise_jump
                        if args.log:
                            if landed:
                                reason = "landed"
                            elif advise_jump:
                                reason = "timeout"
                            else:
                                reason = "release"
                            print(f"CUE STOP  at step={step_count} (held {cue_steps} steps, {reason})", flush=True)

                # 5) Narrator: events + commentary in the other ear (never starts over a cue)
                nout = narrator.step(nes_rgb, value, logit, cue_active)
                if nout["said"]:
                    last_said = nout["said"]["text"]

                if sig_log is not None:
                    sig_log.write({
                        "step": step_count,
                        "action": advised_action,
                        "advise_jump": advise_jump,
                        "cue_active": cue_active,
                        **narrator.log_fields(nout),
                    })

                now = time.monotonic()
                dt = now - last_time
                if dt > 0:
                    fps = 0.9 * fps + 0.1 * (1.0 / dt) if fps > 0 else (1.0 / dt)
                last_time = now

            if not args.no_display:
                preview = build_preview(
                    nes_bgr, last_gray_80, actions, advised_action, cue_active, fps, cam_fps, ground_info=ground_info
                )
                if last_said:
                    cv2.putText(preview, last_said[:34], (522, 430), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (120, 200, 255), 1)
                cv2.imshow("Mario Camera - live cues (Q/ESC to quit)", preview)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("r"):
                    hx, cx = init_hidden(hidden_size, args.gpu_id)
                    frame_stack.clear()
                    narrator.tracker.reset()
                    pygame.mixer.stop()
                    cue_active = False
                    cue_steps = 0
                    cue_was_in_air = False
                    wait_release = False
                    if args.log:
                        print("RESET LSTM state and frame stack", flush=True)
                if key == ord("s"):
                    narrator.set_reference(cv2.cvtColor(nes_bgr, cv2.COLOR_BGR2RGB))
                    print("Level start frame set (narrator reset detection)", flush=True)

    except KeyboardInterrupt:
        pass
    finally:
        if sig_log is not None:
            sig_log.close()
        pygame.mixer.stop()
        pygame.mixer.quit()
        cap.release()
        if not args.no_display:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
