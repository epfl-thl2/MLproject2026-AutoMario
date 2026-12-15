"""
Sound-cue gameplay benchmark for AutoMario (Level 1-1, core jump cue only).

No ground detector, no obstacle detector, no narrator: evaluates ONLY the core
jump-model -> sound-cue loop under four combinations:

    --source emulator --player bot    : clean upper bound (fast, repeatable)
    --source camera   --player bot    : automated Camera-in-the-Loop (HIL) ablation
    --source emulator --player human  : blindfolded / audio-only human on emulator
    --source camera   --player human  : blindfolded / audio-only human via camera

In --source camera mode, EmulatorSource renders Mario on screen (providing exact
RAM ground truth: x_pos, flag_get, death) while CameraSource films that viewport
in a background thread (keeping OpenCV's buffer drained without slowing Mario below
60 FPS). A silent shadow jump model also runs on clean emulator frames so we measure
sim-to-real cue agreement, live camera lag, and death-cause attribution for free.

Examples:
    # 1. Emulator baseline (bot, 10 episodes, fast)
    python tools/benchmark_gameplay.py --source emulator --player bot --episodes 10 --delay-steps 4 --fast

    # 2. Automated Camera-in-the-Loop ablation (noise-trained vs clean model)
    python tools/benchmark_gameplay.py --source camera --player bot --episodes 10 --delay-steps 2 \
        --model trained_models/lat_red_act_noise_cam_jump_model/SuperMarioBros-v0.dat \
        --out gameplay_cam_noise_d2.json

    python tools/benchmark_gameplay.py --source camera --player bot --episodes 10 --delay-steps 2 \
        --model trained_models/latency_red_action/SuperMarioBros-v0.dat \
        --out gameplay_cam_clean_d2.json

    # 3. Eyes-closed human evaluation (emulator vs camera)
    python tools/benchmark_gameplay.py --source emulator --player human --episodes 5 --hide-game \
        --out gameplay_human_emu.json
    python tools/benchmark_gameplay.py --source camera   --player human --episodes 5 \
        --out gameplay_human_cam.json
"""
import argparse
import csv
import json
import os
import sys
import threading
import time
from collections import deque
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pygame  # noqa: E402

from app.audio import GuideCue, init_mixer  # noqa: E402

DRIVER, AUDIO_ERR = init_mixer()  # before torch / cv2 / gym (Linux audio quirk)

import cv2  # noqa: E402
import gym  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

gym.logger.set_level(40)

from app import ui  # noqa: E402
from app.sources import (  # noqa: E402
    CALIB_PATH, NES_H, NES_W, CameraSource, EmulatorSource,
    _find_wrapper, buttons_to_byte, camera_name, compute_calibration,
)
from camera.model_loader import load_policy  # noqa: E402
from jump_model.environment import EpisodicLifeEnv  # noqa: E402

SETTINGS_PATH = ROOT / "settings.json"
BENCHMARK_LOGS_DIR = ROOT / "tools" / "benchmark_logs"
DEFAULT_CAM_MODEL = ROOT / "trained_models" / "lat_red_act_noise_cam_jump_model" / "SuperMarioBros-v0.dat"
DEFAULT_EMU_MODEL = ROOT / "trained_models" / "latency_red_action" / "SuperMarioBros-v0.dat"

WIN_W, WIN_H = 1180, 720
GAME_RECT = pygame.Rect(20, 66, 760, 580)
PANEL_RECT = pygame.Rect(800, 20, 360, 680)
STEP_S = 4.0 / 60.0        # 66.67 ms (15 Hz)
STEP_MS = STEP_S * 1000.0
MAX_CUE_STEPS = 25         # matches app/assistant.py
START_X = 40.0
FLAG_X = 3161.0            # Super Mario Bros 1-1 flagpole x_pos
RIGHT_BYTE = buttons_to_byte(["right"])
RIGHT_A_BYTE = buttons_to_byte(["right", "A"])
A_BIT = buttons_to_byte(["A"])


def hard_reset(src):
    """Force a clean reset to the start of 1-1 (x=40), even after stuck or midway-checkpoint deaths."""
    epi = _find_wrapper(src.env, EpisodicLifeEnv)
    if epi is not None:
        epi.was_real_done = True
    return src.reset()


def load_saved_settings():
    try:
        return json.loads(SETTINGS_PATH.read_text())
    except (OSError, ValueError):
        return {}


def keyboard_byte():
    k = pygame.key.get_pressed()
    pressed = []
    if k[pygame.K_RIGHT]:
        pressed.append("right")
    elif k[pygame.K_LEFT]:
        pressed.append("left")
    if k[pygame.K_DOWN]:
        pressed.append("down")
    if k[pygame.K_z] or k[pygame.K_SPACE]:
        pressed.append("A")
    if k[pygame.K_x]:
        pressed.append("B")
    return buttons_to_byte(pressed)


class LatestFrameReader:
    """Continuously drains CameraSource in a background thread so OpenCV's buffer
    stays empty and the emulator loop never blocks on 30 FPS camera I/O."""

    def __init__(self, cam):
        self.cam = cam
        self._lock = threading.Lock()
        self._frame = None
        self._t = 0.0
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _run(self):
        while not self._stop.is_set():
            f = self.cam.read()
            if f is not None:
                with self._lock:
                    self._frame = f
                    self._t = time.perf_counter()
            else:
                time.sleep(0.002)

    def latest(self):
        with self._lock:
            return (None if self._frame is None else self._frame.copy()), self._t

    def stop(self):
        self._stop.set()
        self._thread.join(timeout=1.0)


class CuePolicy:
    """Jump model + sound-cue state machine (ground='off', exact match to app/assistant.py)."""

    def __init__(self, model_path, cue=None):
        self.model, self.actions, self.hidden_size = load_policy(model_path)
        self.cue = cue
        self.reset()

    def reset(self):
        self.hx = torch.zeros(1, self.hidden_size)
        self.cx = torch.zeros(1, self.hidden_size)
        self.cue_active = False
        self.cue_steps = 0
        self.wait_release = False
        if self.cue is not None:
            self.cue.stop()

    @torch.no_grad()
    def step(self, obs):
        _, logit, self.hx, self.cx = self.model(
            torch.from_numpy(np.asarray(obs, dtype=np.float32)), self.hx, self.cx
        )
        action = int(logit.argmax(1).item())
        jump = "A" in self.actions[action]
        prev = self.cue_active

        if not jump:
            self.wait_release = False
        if not self.cue_active:
            if jump and not self.wait_release:
                if self.cue is not None:
                    self.cue.start()
                self.cue_active = True
                self.cue_steps = 0
        else:
            self.cue_steps += 1
            if not jump or self.cue_steps >= MAX_CUE_STEPS:
                if self.cue is not None:
                    self.cue.release()
                self.cue_active = False
                self.wait_release = jump

        return {
            "action": action,
            "buttons": "+".join(self.actions[action]),
            "jump": jump,
            "cue": self.cue_active,
            "cue_started": self.cue_active and not prev,
            "cue_released": prev and not self.cue_active,
        }


def binary_f1(a, b):
    a = np.asarray(a, dtype=bool)
    b = np.asarray(b, dtype=bool)
    tp = int(np.sum(a & b))
    fp = int(np.sum(a & ~b))
    fn = int(np.sum(~a & b))
    denom = 2 * tp + fp + fn
    return 1.0 if denom == 0 else (2.0 * tp) / denom


def aligned_cue_metrics(clean_cues, cam_cues, max_lag=6):
    """Compare camera cues against clean shadow cues at lag 0 and best lag k in [0..max_lag]."""
    c = np.asarray(clean_cues, dtype=bool)
    m = np.asarray(cam_cues, dtype=bool)
    if c.size < max_lag + 2:
        return {"f1_lag0": None, "best_lag_steps": None, "best_lag_ms": None, "f1_aligned": None}
    f1_0 = binary_f1(m, c)
    best_k, best_f1 = 0, f1_0
    for k in range(1, max_lag + 1):
        f1_k = binary_f1(m[k:], c[:-k])
        if f1_k > best_f1:
            best_k, best_f1 = k, f1_k
    return {
        "f1_lag0": round(float(f1_0), 4),
        "best_lag_steps": int(best_k),
        "best_lag_ms": round(best_k * STEP_MS, 1),
        "f1_aligned": round(float(best_f1), 4),
    }


def classify_failure(trace, is_camera, is_human):
    """Classify the likely cause of a non-clear episode from the last 1.5 s (22 steps)."""
    if not trace:
        return "unknown"
    win = trace[-22:]
    cam_cued = any(r["cue"] for r in win)
    if is_camera and "shadow_cue" in win[0]:
        clean_cued = any(r["shadow_cue"] for r in win)
        if clean_cued and not cam_cued:
            return "camera_missed_cue"
        if not clean_cued and not cam_cued:
            return "policy_no_cue"
        # Both cued: check if camera was >=2 steps late on last onset
        clean_on = [i for i, r in enumerate(win) if r["shadow_cue"] and (i == 0 or not win[i - 1]["shadow_cue"])]
        cam_on = [i for i, r in enumerate(win) if r["cue"] and (i == 0 or not win[i - 1]["cue"])]
        if clean_on and cam_on and (cam_on[-1] - clean_on[-1]) >= 2:
            return "camera_late_cue"
    if is_human and cam_cued:
        human_jumped = any(r["human_a"] for r in win)
        if not human_jumped:
            return "human_missed_cue"
        return "timing_or_execution"
    return "camera_or_timing" if is_camera else "policy_or_delay"


def run_inline_calibration(win, reader, emu_screen):
    """Quick 4-corner calibration without leaving the benchmark."""
    frozen = None
    while frozen is None:
        pygame.event.pump()
        f, _ = reader.latest()
        if f is not None:
            frozen = f
        time.sleep(0.01)

    points = []
    drawn = None
    corners = ["top-left", "top-right", "bottom-right", "bottom-left"]
    clock = pygame.time.Clock()
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return None
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_r:
                points.clear()
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_RETURN) and len(points) == 4:
                return compute_calibration(points)
            if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and drawn is not None \
                    and drawn.collidepoint(ev.pos) and len(points) < 4:
                fh, fw = frozen.shape[:2]
                points.append(((ev.pos[0] - drawn.x) * fw / drawn.w, (ev.pos[1] - drawn.y) * fh / drawn.h))

        win.fill(ui.BG)
        hint = (
            f"Click {corners[len(points)]} corner of the GAME picture (R to reset, ESC cancel)"
            if len(points) < 4 else
            "Check flattened preview on the right. Press SPACE to save, R to redo."
        )
        win.blit(ui.font(24, True).render("Calibrate camera corners", True, ui.FG), (24, 18))
        win.blit(ui.font(16).render(hint, True, ui.MUTED), (24, 46))
        drawn = ui.blit_frame(win, frozen, GAME_RECT)
        for i, (x, y) in enumerate(points):
            p = (drawn.x + x * drawn.w / frozen.shape[1], drawn.y + y * drawn.h / frozen.shape[0])
            pygame.draw.circle(win, ui.ACCENT, p, 6)
            win.blit(ui.font(15, True).render(str(i + 1), True, ui.FG), (p[0] + 8, p[1] - 18))
        if len(points) > 1:
            pts = [(drawn.x + x * drawn.w / frozen.shape[1], drawn.y + y * drawn.h / frozen.shape[0]) for x, y in points]
            pygame.draw.lines(win, (250, 210, 60), len(points) == 4, pts, 2)

        pygame.draw.rect(win, ui.PANEL, PANEL_RECT, border_radius=12)
        if len(points) == 4:
            src_pts = np.array(points, np.float32)
            dst_pts = np.array([[0, 0], [NES_W - 1, 0], [NES_W - 1, NES_H - 1], [0, NES_H - 1]], np.float32)
            flat = cv2.warpPerspective(frozen, cv2.getPerspectiveTransform(src_pts, dst_pts), (NES_W, NES_H))
            ui.blit_frame(win, flat, pygame.Rect(PANEL_RECT.x + 16, PANEL_RECT.y + 40, 328, 280))
        else:
            ui.blit_frame(win, emu_screen, pygame.Rect(PANEL_RECT.x + 16, PANEL_RECT.y + 40, 328, 280))
            win.blit(ui.font(15).render("Target 1-1 game screen", True, ui.MUTED), (PANEL_RECT.x + 18, PANEL_RECT.y + 16))
        pygame.display.flip()
        clock.tick(30)


def camera_setup_preview(win, cam, reader, emu_screen, clean_obs, denoise):
    """Show live Mario 1-1 on the left and flattened camera preview + correlation on the right."""
    clock = pygame.time.Clock()
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return False
            if ev.type == pygame.KEYDOWN and ev.key == pygame.K_c:
                new_m = run_inline_calibration(win, reader, emu_screen)
                if new_m is not None:
                    cam.M = new_m
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_RETURN):
                if cam.M is not None:
                    return True

        win.fill(ui.BG)
        win.blit(ui.font(24, True).render("Camera Alignment Check — Level 1-1", True, ui.FG), (20, 20))
        ui.blit_frame(win, emu_screen, GAME_RECT)

        pygame.draw.rect(win, ui.PANEL, PANEL_RECT, border_radius=12)
        y = PANEL_RECT.y + 18
        win.blit(ui.font(20, True).render("Flattened camera view", True, ui.FG), (PANEL_RECT.x + 16, y))
        y += 32

        frame, _ = reader.latest()
        corr = None
        if frame is not None and cam.M is not None:
            flat = cam.flatten(frame)
            ui.blit_frame(win, flat, pygame.Rect(PANEL_RECT.x + 16, y, 328, 280))
            cam.reset()
            cam_obs = cam.observe(flat, denoise=denoise)
            a_vec = clean_obs[0, -1].ravel()
            b_vec = cam_obs[0, -1].ravel()
            if np.std(a_vec) > 1e-5 and np.std(b_vec) > 1e-5:
                corr = float(np.corrcoef(a_vec, b_vec)[0, 1])
        elif frame is not None:
            ui.blit_frame(win, frame, pygame.Rect(PANEL_RECT.x + 16, y, 328, 280))

        y += 296
        if cam.M is None:
            status = "No M.npy calibration! Press C to calibrate."
            col = (240, 110, 110)
        elif corr is not None:
            good = corr >= 0.65
            status = f"80x80 correlation vs emulator: r = {corr:.3f}"
            col = ui.OK if good else (240, 190, 80)
        else:
            status = "Waiting for camera frame..."
            col = ui.MUTED

        win.blit(ui.font(16, True).render(status, True, col), (PANEL_RECT.x + 16, y))
        lines = [
            "",
            "Point camera at the Mario screen on the left.",
            "Press C to recalibrate the 4 corners.",
            "Aim for r > 0.65 (sharp, aligned Mario).",
            "",
            "Press SPACE to start the benchmark.",
            "Press ESC to cancel.",
        ]
        for line in lines:
            y += 24
            win.blit(ui.font(15).render(line, True, ui.MUTED), (PANEL_RECT.x + 16, y))

        pygame.display.flip()
        clock.tick(30)


def draw_hud(win, screen, info_lines, cue_active, hide_game=False, cam_flat=None):
    win.fill(ui.BG)
    win.blit(ui.font(24, True).render(info_lines[0], True, ui.FG), (20, 20))
    if hide_game:
        pygame.draw.rect(win, (15, 17, 22), GAME_RECT, border_radius=8)
        t = ui.font(28, True).render("GAME HIDDEN (audio-only mode)", True, ui.MUTED)
        win.blit(t, t.get_rect(center=GAME_RECT.center))
    else:
        ui.blit_frame(win, screen, GAME_RECT)

    pygame.draw.rect(win, ui.PANEL, PANEL_RECT, border_radius=12)
    y = PANEL_RECT.y + 16
    pygame.draw.rect(win, ui.OK if cue_active else ui.OFF,
                     (PANEL_RECT.x + 16, y, PANEL_RECT.w - 32, 42), border_radius=8)
    lbl = ui.font(20, True).render("JUMP — HOLD A" if cue_active else "run", True, ui.FG)
    win.blit(lbl, lbl.get_rect(center=(PANEL_RECT.centerx, y + 21)))
    y += 58
    f = ui.font(16)
    for line in info_lines[1:]:
        win.blit(f.render(line, True, ui.FG), (PANEL_RECT.x + 16, y))
        y += 24
    if cam_flat is not None:
        ui.blit_frame(win, cam_flat, pygame.Rect(PANEL_RECT.x + 16, PANEL_RECT.bottom - 266, 328, 250))
    pygame.display.flip()


def stats_summary(values):
    a = np.asarray(values, dtype=np.float64)
    if a.size == 0:
        return {"n": 0, "mean": None, "std": None, "p50": None, "p95": None, "min": None, "max": None}
    return {
        "n": int(a.size),
        "mean": round(float(a.mean()), 2),
        "std": round(float(a.std()), 2),
        "p50": round(float(np.percentile(a, 50)), 2),
        "p95": round(float(np.percentile(a, 95)), 2),
        "min": round(float(a.min()), 2),
        "max": round(float(a.max()), 2),
    }


def print_summary(results):
    s = results["summary"]
    m = results["meta"]
    print("\n" + "=" * 74)
    print("AUTOMARIO SOUND-CUE GAMEPLAY BENCHMARK")
    print("=" * 74)
    print(f"Source  : {m['source']}   |   Player: {m['player']}   |   Delay steps: {m['delay_steps']}")
    print(f"Model   : {m['model']}   |   Denoise: {m['denoise']}")
    if m["source"] == "camera":
        print(f"Camera  : {m['camera_index']} ({m['camera_name']})")
    print("-" * 74)
    print(f"Episodes completed : {s['episodes']}")
    print(f"Clear rate         : {s['clears']}/{s['episodes']} ({s['clear_rate_pct']:.1f}%)   "
          f"[deaths={s['deaths']}, stuck={s['stuck']}]")
    px = s["progress_pct"]
    mx = s["max_x"]
    print(f"Progress (% 1-1)   : mean {px['mean']:.1f} ± {px['std']:.1f}%   "
          f"median {px['p50']:.1f}%   max {px['max']:.1f}%")
    print(f"Max x_pos (px)     : mean {mx['mean']:.0f} ± {mx['std']:.0f}   "
          f"median {mx['p50']:.0f}   max {mx['max']:.0f}")
    if s["death_positions_x"]:
        print(f"Death/stuck x_pos  : {s['death_positions_x']}")

    if s.get("camera_vs_clean"):
        cc = s["camera_vs_clean"]
        print("-" * 74)
        print(f"Image corr (80x80) : {cc['obs_corr_mean']:.3f}")
        print(f"Cue F1 (lag 0)     : {cc['f1_lag0']:.3f}")
        print(f"Cue F1 (aligned)   : {cc['f1_aligned']:.3f}  at lag = {cc['best_lag_steps']} steps "
              f"({cc['best_lag_ms']:.0f} ms)")
    if s.get("human_reaction"):
        hr = s["human_reaction"]
        print("-" * 74)
        print(f"Human onset RT     : p50={hr['onset_ms']['p50']} ms  p95={hr['onset_ms']['p95']} ms  "
              f"(n={hr['onset_ms']['n']})")
        print(f"Human release RT   : p50={hr['release_ms']['p50']} ms  p95={hr['release_ms']['p95']} ms  "
              f"(n={hr['release_ms']['n']})")
        print(f"Cue compliance     : {hr['cue_followed_pct']:.1f}% followed   "
              f"(spurious jumps: {hr['spurious_jumps']})")
    if s.get("failure_causes"):
        print("-" * 74)
        print("Failure causes     :", ", ".join(f"{k}={v}" for k, v in s["failure_causes"].items()))
    print("=" * 74 + "\n")


def main():
    saved = load_saved_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--source", choices=["emulator", "camera"], required=True,
                   help="where the jump model gets its frames")
    p.add_argument("--player", choices=["bot", "human"], required=True,
                   help="who controls Mario (bot following sound cue, or real human on keyboard)")
    p.add_argument("--episodes", type=int, default=10, help="number of Level 1-1 attempts (default 10)")
    p.add_argument("--delay-steps", type=int, default=4,
                   help="bot mode: reaction delay in 15 Hz steps (0=0ms, 2=133ms, 4=267ms)")
    p.add_argument("--model", default=None, help="jump model .dat path (defaults per source)")
    p.add_argument("--camera", type=int, default=saved.get("camera", 0), help="camera index (for --source camera)")
    p.add_argument("--denoise", action="store_true", default=False, help="enable bilateral denoise in camera mode")
    p.add_argument("--cue-style", choices=["tone", "glide"], default="tone", help="sound cue style")
    p.add_argument("--volume", type=float, default=0.15, help="cue volume (human mode, or bot with --sound)")
    p.add_argument("--ear", choices=["left", "right", "both"],
                   default="right" if saved.get("swap_ears") else "left")
    p.add_argument("--sound", action="store_true", help="play audio cues during bot mode too")
    p.add_argument("--hide-game", action="store_true",
                   help="hide Mario viewport (only valid with --source emulator for blind human play)")
    p.add_argument("--fast", action="store_true",
                   help="run faster than 60 FPS (only allowed with --source emulator --player bot)")
    p.add_argument("--stuck-s", type=float, default=8.0,
                   help="end episode if max x_pos does not advance for this many seconds (default 8.0)")
    p.add_argument("--pause-s", type=float, default=1.2,
                   help="seconds to show fresh 1-1 start between episodes (lets camera/human reset)")
    p.add_argument("--no-shadow", action="store_true", help="disable clean shadow model in camera mode")
    p.add_argument("--csv", default=None, help="optional per-step CSV log path")
    p.add_argument("--out", default=None,
                   help="JSON output path in tools/benchmark_logs/ (default gameplay_<...>.json)")
    a = p.parse_args()

    if a.source == "camera" and a.fast:
        print("NOTE: ignoring --fast in camera mode (emulator must run at real 60 FPS for camera).")
        a.fast = False
    if a.source == "camera" and a.hide_game:
        print("NOTE: ignoring --hide-game in camera mode (camera must see Mario; close eyes or turn away).")
        a.hide_game = False
    if a.player == "human" and a.fast:
        a.fast = False

    model_path = a.model or str(DEFAULT_CAM_MODEL if a.source == "camera" else DEFAULT_EMU_MODEL)
    play_audio = (a.player == "human") or a.sound
    if a.player == "human" and DRIVER is None:
        raise SystemExit(f"Cannot run human audio-guided benchmark: no audio driver ({AUDIO_ERR})")

    pygame.init()
    win = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption(f"AutoMario Benchmark — {a.source} / {a.player}")
    clock = pygame.time.Clock()

    cue = GuideCue(style=a.cue_style, volume=a.volume, ear=a.ear) if play_audio else None
    policy = CuePolicy(model_path, cue=cue)
    shadow = CuePolicy(model_path, cue=None) if (a.source == "camera" and not a.no_shadow) else None

    cam = None
    reader = None
    if a.source == "camera":
        cam = CameraSource(a.camera)
        reader = LatestFrameReader(cam)

    # Shared emulator state updated per 60 Hz frame
    st = {
        "bot_byte": RIGHT_BYTE,
        "running": True,
        "paused": False,
        "frame_idx": 0,
        "hud_lines": [f"Benchmark ({a.source} / {a.player})"],
        "cue": False,
        "cam_flat": None,
        "human_a_now": False,
        "human_a_prev": False,
        "human_a_events": [],  # (t_perf, pressed_bool) captured at 60 Hz for accurate RT
    }

    def pump_events():
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                st["running"] = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_p:
                st["paused"] = not st["paused"]
                if cue is not None and st["paused"]:
                    cue.stop()

    def frame_hook():
        pump_events()
        while st["paused"] and st["running"]:
            draw_hud(win, src.screen, st["hud_lines"] + ["PAUSED (press P)"], False, a.hide_game, st["cam_flat"])
            clock.tick(30)
            pump_events()
        if a.player == "human":
            b = keyboard_byte()
            a_now = bool(b & A_BIT)
            if a_now != st["human_a_prev"]:
                st["human_a_events"].append((time.perf_counter(), a_now))
                st["human_a_prev"] = a_now
            st["human_a_now"] = a_now
        else:
            b = st["bot_byte"]

        st["frame_idx"] += 1
        if not a.fast:
            if st["frame_idx"] % 4 == 1:
                draw_hud(win, src.screen, st["hud_lines"], st["cue"], a.hide_game, st["cam_flat"])
            elif not a.hide_game:
                ui.blit_frame(win, src.screen, GAME_RECT)
                pygame.display.update(GAME_RECT)
            clock.tick(60)
        return b

    src = EmulatorSource(frame_hook, level="1-1")
    obs = hard_reset(src)

    episodes_data = []
    all_clean_cues, all_cam_cues, all_obs_corrs = [], [], []
    all_onset_rts, all_release_rts = [], []
    total_cues_seen = 0
    total_cues_followed = 0
    total_spurious_jumps = 0
    csv_file = open(a.csv, "w", newline="") if a.csv else None
    csv_writer = None

    try:
        if a.source == "camera":
            ok = camera_setup_preview(win, cam, reader, src.screen, obs, a.denoise)
            if not ok:
                print("Cancelled during camera setup.")
                return
        elif a.player == "human":
            # Let human get ready with headphones on
            while st["running"]:
                draw_hud(
                    win, src.screen,
                    [
                        f"Human Audio-Only Benchmark ({a.source})",
                        "Hold RIGHT the whole time.",
                        "Hold SPACE only while the tone plays.",
                        f"Episodes: {a.episodes}  |  Press SPACE to begin.",
                    ],
                    False, a.hide_game,
                )
                ready = False
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                        st["running"] = False
                    elif ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_RETURN):
                        ready = True
                if ready:
                    break
                clock.tick(30)

        stuck_steps_limit = max(15, int(round(a.stuck_s / STEP_S)))

        for ep in range(1, a.episodes + 1):
            if not st["running"]:
                break

            obs = hard_reset(src)
            policy.reset()
            if shadow is not None:
                shadow.reset()
            delay_q = deque()
            st["bot_byte"] = RIGHT_BYTE
            st["human_a_events"].clear()
            st["human_a_prev"] = False

            # Settle pause so camera sees fresh 1-1 start (or human hears episode boundary)
            if not a.fast and (a.source == "camera" or a.player == "human"):
                settle_s = max(0.6, a.pause_s) if ep > 1 else 0.6
                t_end = time.perf_counter() + settle_s
                while time.perf_counter() < t_end and st["running"]:
                    pump_events()
                    cam_flat = None
                    if a.source == "camera":
                        f, _ = reader.latest()
                        if f is not None:
                            cam_flat = cam.flatten(f)
                    draw_hud(
                        win, src.screen,
                        [f"Episode {ep}/{a.episodes} — starting...", f"Source: {a.source} | Player: {a.player}"],
                        False, a.hide_game, cam_flat,
                    )
                    clock.tick(30)
                if not st["running"]:
                    break
                if cam is not None:
                    cam.reset()

            max_x = int(START_X)
            last_progress_step = 0
            step = 0
            ep_cues = 0
            ep_trace = []
            ep_clean_cues, ep_cam_cues, ep_corrs = [], [], []
            ep_onset_rts, ep_release_rts = [], []
            pending_onset_t = None
            pending_release_t = None
            last_cue_on_t = -1e9
            ep_followed = 0
            ep_spurious = 0
            outcome = "aborted"
            flag_get = False

            while st["running"]:
                # 1. Pick observation for the active policy
                cam_flat = None
                obs_corr = None
                if a.source == "camera":
                    f, _ = reader.latest()
                    if f is None:
                        pump_events()
                        time.sleep(0.005)
                        continue
                    cam_flat = cam.flatten(f)
                    cam_obs = cam.observe(cam_flat, denoise=a.denoise)
                    active_obs = cam_obs
                    a_vec = obs[0, -1].ravel()
                    b_vec = cam_obs[0, -1].ravel()
                    if np.std(a_vec) > 1e-5 and np.std(b_vec) > 1e-5:
                        obs_corr = float(np.corrcoef(a_vec, b_vec)[0, 1])
                        ep_corrs.append(obs_corr)
                        all_obs_corrs.append(obs_corr)
                else:
                    active_obs = obs

                # 2. Step active jump policy (+ shadow clean policy in camera mode)
                t_step = time.perf_counter()
                out = policy.step(active_obs)
                shadow_out = shadow.step(obs) if shadow is not None else None

                if out["cue_started"]:
                    ep_cues += 1
                    total_cues_seen += 1
                    pending_onset_t = t_step
                    last_cue_on_t = t_step
                if out["cue_released"]:
                    pending_release_t = t_step

                # 3. Bot control: hold RIGHT always, press A while cue is active (delayed by delay_steps)
                if a.player == "bot":
                    cmd = RIGHT_A_BYTE if out["cue"] else RIGHT_BYTE
                    delay_q.append(cmd)
                    st["bot_byte"] = delay_q.popleft() if len(delay_q) > a.delay_steps else RIGHT_BYTE

                # Update HUD state before stepping 4 emulator frames
                prog_pct = min(100.0, max(0.0, (max_x - START_X) / (FLAG_X - START_X) * 100.0))
                st["cue"] = out["cue"]
                st["cam_flat"] = cam_flat
                st["hud_lines"] = [
                    f"Episode {ep}/{a.episodes}  ·  {a.source} / {a.player}",
                    f"x_pos: {max_x} px  ({prog_pct:.1f}% of 1-1)",
                    f"Step: {step} ({step * STEP_S:.1f} s)   Cues: {ep_cues}",
                    f"Model: {out['buttons']}",
                ]
                if obs_corr is not None:
                    st["hud_lines"].append(f"Cam-vs-Emu corr: r = {obs_corr:.2f}")

                # 4. Advance emulator 1 agent step (= 4 frames = 66.7 ms)
                obs, done, info = src.step()
                step += 1
                x_pos = int(info.get("x_pos", 0))
                if x_pos > max_x + 1:
                    max_x = x_pos
                    last_progress_step = step

                # Process 60 Hz human A-button transitions for accurate reaction timing
                if a.player == "human":
                    for ev_t, pressed in st["human_a_events"]:
                        if pressed:
                            if pending_onset_t is not None:
                                dt_ms = (ev_t - pending_onset_t) * 1000.0
                                if 60.0 <= dt_ms <= 900.0:
                                    ep_onset_rts.append(dt_ms)
                                    all_onset_rts.append(dt_ms)
                                    ep_followed += 1
                                    total_cues_followed += 1
                                    pending_onset_t = None
                            elif (ev_t - last_cue_on_t) > 0.8 and not out["cue"]:
                                ep_spurious += 1
                                total_spurious_jumps += 1
                        else:
                            if pending_release_t is not None:
                                dt_ms = (ev_t - pending_release_t) * 1000.0
                                if 40.0 <= dt_ms <= 900.0:
                                    ep_release_rts.append(dt_ms)
                                    all_release_rts.append(dt_ms)
                                    pending_release_t = None
                    st["human_a_events"].clear()

                row = {
                    "episode": ep,
                    "step": step,
                    "x_pos": x_pos,
                    "cue": int(out["cue"]),
                    "jump": int(out["jump"]),
                    "human_a": int(st["human_a_now"]),
                    "done": int(bool(done)),
                    "flag": int(bool(info.get("flag_get", False))),
                }
                if shadow_out is not None:
                    row["shadow_cue"] = int(shadow_out["cue"])
                    row["obs_corr"] = round(obs_corr, 4) if obs_corr is not None else ""
                    ep_clean_cues.append(shadow_out["cue"])
                    ep_cam_cues.append(out["cue"])
                    all_clean_cues.append(shadow_out["cue"])
                    all_cam_cues.append(out["cue"])
                ep_trace.append(row)

                if csv_file is not None:
                    if csv_writer is None:
                        csv_writer = csv.DictWriter(csv_file, fieldnames=list(row.keys()))
                        csv_writer.writeheader()
                    csv_writer.writerow(row)

                if done:
                    flag_get = bool(info.get("flag_get", False))
                    outcome = "clear" if flag_get else "death"
                    break
                if (step - last_progress_step) >= stuck_steps_limit:
                    outcome = "stuck"
                    break

            if cue is not None:
                cue.stop()
            if outcome == "aborted":
                break

            progress_pct = 100.0 if flag_get else min(100.0, max(0.0, (max_x - START_X) / (FLAG_X - START_X) * 100.0))
            ep_rec = {
                "episode": ep,
                "outcome": outcome,
                "flag_get": flag_get,
                "max_x": max_x,
                "progress_pct": round(progress_pct, 2),
                "steps": step,
                "duration_s": round(step * STEP_S, 2),
                "num_cues": ep_cues,
                "death_x": None if flag_get else max_x,
            }
            if shadow is not None:
                ep_rec["camera_vs_clean"] = {
                    **aligned_cue_metrics(ep_clean_cues, ep_cam_cues),
                    "obs_corr_mean": round(float(np.mean(ep_corrs)), 4) if ep_corrs else None,
                }
            if not flag_get:
                ep_rec["failure_cause"] = classify_failure(ep_trace, a.source == "camera", a.player == "human")
            if a.player == "human":
                ep_rec["human_onset_rt_p50_ms"] = stats_summary(ep_onset_rts)["p50"]
                ep_rec["human_release_rt_p50_ms"] = stats_summary(ep_release_rts)["p50"]
                ep_rec["cues_followed"] = ep_followed
                ep_rec["spurious_jumps"] = ep_spurious

            episodes_data.append(ep_rec)
            extra = ""
            if "failure_cause" in ep_rec:
                extra += f"  cause={ep_rec['failure_cause']}"
            if "camera_vs_clean" in ep_rec and ep_rec["camera_vs_clean"]["f1_aligned"] is not None:
                cc = ep_rec["camera_vs_clean"]
                extra += f"  cueF1={cc['f1_lag0']:.2f}->{cc['f1_aligned']:.2f}@{cc['best_lag_steps']}st"
            print(f"[Ep {ep:2d}/{a.episodes}] {outcome:<5}  max_x={max_x:4d} ({progress_pct:5.1f}%)  "
                  f"dur={step * STEP_S:5.1f}s  cues={ep_cues:2d}{extra}")
    finally:
        if cue is not None:
            cue.close()
        if reader is not None:
            reader.stop()
        if cam is not None:
            cam.close()
        if csv_file is not None:
            csv_file.close()
        src.close()
        pygame.quit()

    if not episodes_data:
        print("No completed episodes to save.")
        return

    clears = sum(1 for e in episodes_data if e["outcome"] == "clear")
    deaths = sum(1 for e in episodes_data if e["outcome"] == "death")
    stuck = sum(1 for e in episodes_data if e["outcome"] == "stuck")
    causes = {}
    for e in episodes_data:
        c = e.get("failure_cause")
        if c:
            causes[c] = causes.get(c, 0) + 1

    summary = {
        "episodes": len(episodes_data),
        "clears": clears,
        "deaths": deaths,
        "stuck": stuck,
        "clear_rate_pct": round(100.0 * clears / len(episodes_data), 2),
        "max_x": stats_summary([e["max_x"] for e in episodes_data]),
        "progress_pct": stats_summary([e["progress_pct"] for e in episodes_data]),
        "death_positions_x": [e["death_x"] for e in episodes_data if e["death_x"] is not None],
        "failure_causes": causes,
    }
    if all_clean_cues:
        summary["camera_vs_clean"] = {
            **aligned_cue_metrics(all_clean_cues, all_cam_cues),
            "obs_corr_mean": round(float(np.mean(all_obs_corrs)), 4) if all_obs_corrs else None,
        }
    if a.player == "human":
        summary["human_reaction"] = {
            "onset_ms": stats_summary(all_onset_rts),
            "release_ms": stats_summary(all_release_rts),
            "cues_seen": total_cues_seen,
            "cues_followed": total_cues_followed,
            "cue_followed_pct": round(100.0 * total_cues_followed / max(total_cues_seen, 1), 2),
            "spurious_jumps": total_spurious_jumps,
        }

    results = {
        "meta": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "source": a.source,
            "player": a.player,
            "model": str(model_path),
            "delay_steps": a.delay_steps if a.player == "bot" else None,
            "denoise": bool(a.denoise),
            "camera_index": a.camera if a.source == "camera" else None,
            "camera_name": camera_name(a.camera) if a.source == "camera" else None,
            "cue_style": a.cue_style,
            "stuck_s": a.stuck_s,
        },
        "summary": summary,
        "episodes": episodes_data,
    }

    print_summary(results)
    if a.out:
        out_p = Path(a.out)
        out_path = BENCHMARK_LOGS_DIR / out_p if out_p.parent == Path(".") else out_p
    else:
        out_path = BENCHMARK_LOGS_DIR / f"gameplay_{a.source}_{a.player}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved results to {out_path}")


if __name__ == "__main__":
    main()
