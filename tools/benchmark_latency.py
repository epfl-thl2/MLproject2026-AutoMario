"""
End-to-end latency & frame-budget benchmark for AutoMario's core sound-cue pipeline
(camera -> perspective flatten -> preprocess -> jump model -> sound cue -> human keypress).

Ground detection, obstacle detection, and the narrator are intentionally excluded so this
measures the core audio-guidance delay against the jump model's 267 ms (--delay 4) budget:

    End-to-End Delay = Glass-to-Frame (flash test)
                     + 15 Hz scheduling wait (avg 33.3 ms, range 0..66.7 ms)
                     + Post-frame compute (observe + jump model + cue trigger)
                     + Cue-to-Keypress (audio buffer + OS audio + human reaction + keyboard)

Usage:
    python tools/benchmark_latency.py
    python tools/benchmark_latency.py --camera 2 --denoise --out latency_cam2.json
    python tools/benchmark_latency.py --skip-human        # camera + compute only
    python tools/benchmark_latency.py --skip-flash --skip-compute  # human reaction only
"""
import argparse
import json
import os
import random
import sys
import time
from datetime import datetime
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pygame  # noqa: E402

from app.audio import GuideCue, init_mixer  # noqa: E402

DRIVER, AUDIO_ERR = init_mixer()  # before torch / cv2 (Linux audio quirk)

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from app.sources import CALIB_PATH, NES_H, NES_W, CameraSource, camera_name  # noqa: E402
from camera.model_loader import load_policy  # noqa: E402

SETTINGS_PATH = ROOT / "settings.json"
BENCHMARK_LOGS_DIR = ROOT / "tools" / "benchmark_logs"
DEFAULT_MODEL = ROOT / "trained_models" / "lat_red_act_noise_cam_jump_model" / "SuperMarioBros-v0.dat"
STEP_S = 4.0 / 60.0        # 66.67 ms (15 Hz decision clock)
STEP_MS = STEP_S * 1000.0
BUDGET_MS = 4.0 * STEP_MS  # 266.67 ms (--delay 4 training budget)
WIN_W, WIN_H = 1180, 720
GAME_RECT = pygame.Rect(20, 66, 760, 580)


def load_saved_settings():
    try:
        return json.loads(SETTINGS_PATH.read_text())
    except (OSError, ValueError):
        return {}


def stats(arr):
    a = np.asarray(arr, dtype=np.float64)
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


def extract_nes(cam, frame, use_calib):
    """Flatten with M.npy if available & enabled; otherwise resize center crop to 256x240."""
    if use_calib and cam.M is not None:
        return cam.flatten(frame)
    h, w = frame.shape[:2]
    y0, y1 = h // 4, (3 * h) // 4
    x0, x1 = w // 4, (3 * w) // 4
    return cv2.resize(frame[y0:y1, x0:x1], (NES_W, NES_H), interpolation=cv2.INTER_AREA)


def draw_centered_lines(win, lines, bg=(20, 22, 28), fg=(240, 240, 245)):
    win.fill(bg)
    font_big = pygame.font.SysFont("sans", 32, bold=True)
    font_sm = pygame.font.SysFont("sans", 20)
    y = WIN_H // 2 - len(lines) * 24
    for i, text in enumerate(lines):
        surf = (font_big if i == 0 else font_sm).render(text, True, fg if i == 0 else (180, 185, 195))
        win.blit(surf, surf.get_rect(center=(WIN_W // 2, y)))
        y += 48 if i == 0 else 34
    pygame.display.flip()


def wait_for_space_with_preview(win, cam, use_calib, full_flash):
    """Let the user verify the camera sees the flash area before starting Stage 1."""
    font_big = pygame.font.SysFont("sans", 26, bold=True)
    font_sm = pygame.font.SysFont("sans", 18)
    clock = pygame.time.Clock()
    while True:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return False
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_RETURN):
                return True

        frame = cam.read()
        win.fill((25, 28, 36))
        flash_rect = pygame.Rect(0, 0, WIN_W, WIN_H) if full_flash else GAME_RECT
        pygame.draw.rect(win, (245, 245, 245), flash_rect)

        msg_bg = pygame.Rect(795, 20, 365, 680)
        pygame.draw.rect(win, (25, 28, 36), msg_bg, border_radius=10)
        win.blit(font_big.render("Stage 1: Flash Test", True, (245, 245, 245)), (815, 36))
        hints = [
            "Point the camera at the white area.",
            f"Region: {'M.npy (calibrated)' if (use_calib and cam.M is not None) else 'center 50% crop'}",
            "Verify the preview below is white,",
            "then press SPACE to start.",
            "Press ESC to quit.",
        ]
        y = 82
        for h_txt in hints:
            win.blit(font_sm.render(h_txt, True, (195, 200, 210)), (815, y))
            y += 28

        if frame is not None:
            nes = extract_nes(cam, frame, use_calib)
            mean_b = float(nes.mean())
            surf = pygame.surfarray.make_surface(np.transpose(nes, (1, 0, 2)))
            surf = pygame.transform.smoothscale(surf, (320, 300))
            win.blit(surf, (818, 250))
            win.blit(font_sm.render(f"Monitored brightness: {mean_b:5.1f} / 255", True, (120, 230, 140)), (818, 565))

        pygame.display.flip()
        clock.tick(30)


def measure_glass_to_frame(win, cam, trials=30, use_calib=True, full_flash=False, interactive=True):
    """Measure physical screen-flip -> OpenCV cam.read() + flatten() latency in ms."""
    if interactive:
        if not wait_for_space_with_preview(win, cam, use_calib, full_flash):
            return None

    flash_rect = pygame.Rect(0, 0, WIN_W, WIN_H) if full_flash else GAME_RECT

    def show(is_white):
        color = (255, 255, 255) if is_white else (0, 0, 0)
        win.fill((0, 0, 0))
        pygame.draw.rect(win, color, flash_rect)
        pygame.display.flip()

    def sample_brightness():
        frame = cam.read()
        if frame is None:
            return None
        return float(extract_nes(cam, frame, use_calib).mean())

    # Calibrate dark and bright reference levels
    show(False)
    t_end = time.perf_counter() + 0.6
    dark_vals = []
    while time.perf_counter() < t_end:
        pygame.event.pump()
        b = sample_brightness()
        if b is not None:
            dark_vals.append(b)

    show(True)
    t_end = time.perf_counter() + 0.6
    light_vals = []
    while time.perf_counter() < t_end:
        pygame.event.pump()
        b = sample_brightness()
        if b is not None:
            light_vals.append(b)

    b_dark = float(np.median(dark_vals[-5:])) if dark_vals else 0.0
    b_light = float(np.median(light_vals[-5:])) if light_vals else 0.0
    contrast = b_light - b_dark
    print(f"[Flash] dark={b_dark:.1f}, light={b_light:.1f}, contrast={contrast:.1f}")
    if contrast < 15.0:
        raise RuntimeError(
            f"Flash contrast too low ({contrast:.1f}). Make sure the camera sees the flashing window "
            f"(or try --full-flash / --no-calib)."
        )
    thr = 0.5 * (b_dark + b_light)

    latencies_ms = []
    timeouts = 0
    is_white = True

    for i in range(trials):
        # Drain frames during a wait, then add <1 frame-period jitter so t0 doesn't
        # phase-lock to the exact end of cam.read() (which would quantize results to N * 33.3 ms).
        wait_until = time.perf_counter() + random.uniform(0.35, 0.65)
        while time.perf_counter() < wait_until:
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    return None
            cam.read()
        time.sleep(random.uniform(0.0, 0.032))

        is_white = not is_white
        show(is_white)
        t0 = time.perf_counter()

        while True:
            b = sample_brightness()
            if b is None:
                continue
            crossed = (b > thr) if is_white else (b < thr)
            if crossed:
                dt_ms = (time.perf_counter() - t0) * 1000.0
                latencies_ms.append(dt_ms)
                print(f"  flash {i + 1:2d}/{trials} ({'B->W' if is_white else 'W->B'}): {dt_ms:6.1f} ms")
                break
            if time.perf_counter() - t0 > 2.0:
                timeouts += 1
                print(f"  flash {i + 1:2d}/{trials}: TIMEOUT (>2000 ms)")
                break

    return {
        "dark_brightness": round(b_dark, 2),
        "light_brightness": round(b_light, 2),
        "threshold": round(thr, 2),
        "timeouts": timeouts,
        "samples_ms": [round(x, 2) for x in latencies_ms],
        "summary": stats(latencies_ms),
    }


def measure_compute(win, cam, model_path, denoise=False, cue_style="tone", n_steps=300, use_calib=True):
    """Time the core sound-cue compute pipeline: read, flatten, observe, jump model, cue trigger."""
    draw_centered_lines(win, [
        "Stage 2: Measuring Jump-Cue Compute",
        f"Running {n_steps} camera steps (denoise={denoise}, no ground/obstacle/narrator)...",
    ])

    model, actions, hidden_size = load_policy(model_path)
    hx = torch.zeros(1, hidden_size)
    cx = torch.zeros(1, hidden_size)
    # Silent cue exercises the exact pygame.mixer trigger path without noisy beeps during timing
    cue = GuideCue(style=cue_style, volume=0.0, ear="left")
    cue_active = False
    cam.reset()

    try:
        # Warm-up (PyTorch first iterations allocate buffers)
        for _ in range(15):
            pygame.event.pump()
            frame = cam.read()
            if frame is None:
                continue
            nes = extract_nes(cam, frame, use_calib)
            obs = cam.observe(nes, denoise=denoise)
            with torch.no_grad():
                _, _, hx, cx = model(torch.from_numpy(obs), hx, cx)

        hx.zero_()
        cx.zero_()
        logs = {k: [] for k in ("read", "flatten", "observe", "jump_model", "cue_trigger", "post_frame", "cpu_step")}

        for _ in range(n_steps):
            for ev in pygame.event.get():
                if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                    return None

            t0 = time.perf_counter()
            frame = cam.read()
            if frame is None:
                continue
            t1 = time.perf_counter()
            nes = extract_nes(cam, frame, use_calib)
            t2 = time.perf_counter()
            obs = cam.observe(nes, denoise=denoise)
            t3 = time.perf_counter()

            with torch.no_grad():
                _, logit, hx, cx = model(torch.from_numpy(obs), hx, cx)
                action = int(logit.argmax(1).item())
                jump = "A" in actions[action]
            t4 = time.perf_counter()

            if jump and not cue_active:
                cue.start()
                cue_active = True
            elif not jump and cue_active:
                cue.release()
                cue_active = False
            t5 = time.perf_counter()

            logs["read"].append((t1 - t0) * 1000.0)
            logs["flatten"].append((t2 - t1) * 1000.0)
            logs["observe"].append((t3 - t2) * 1000.0)
            logs["jump_model"].append((t4 - t3) * 1000.0)
            logs["cue_trigger"].append((t5 - t4) * 1000.0)
            # Post-frame latency (added on top of flash test, which already includes read + flatten)
            logs["post_frame"].append((t5 - t2) * 1000.0)
            # Full per-step CPU work (compared against 66.7 ms 15 Hz frame budget)
            logs["cpu_step"].append((t5 - t1) * 1000.0)
    finally:
        cue.close()

    cpu_step = np.asarray(logs["cpu_step"], dtype=np.float64)
    read_arr = np.asarray(logs["read"], dtype=np.float64)
    loop_dt = read_arr + cpu_step
    within_budget = float(np.mean(cpu_step <= STEP_MS) * 100.0) if cpu_step.size else 0.0
    est_cam_fps = round(1000.0 / float(np.median(loop_dt)), 1) if loop_dt.size and np.median(loop_dt) > 0 else None

    return {
        "n_steps": int(cpu_step.size),
        "denoise": bool(denoise),
        "within_15hz_budget_pct": round(within_budget, 2),
        "est_camera_fps": est_cam_fps,
        "stages_ms": {k: stats(v) for k, v in logs.items()},
    }


def measure_human_reaction(win, cue_style="tone", volume=0.15, ear="left", trials=20):
    """Measure cue.start() -> SPACE keydown latency (includes audio buffer + OS audio + human + keyboard)."""
    if DRIVER is None:
        raise RuntimeError(f"Cannot run human audio reaction test: no audio driver ({AUDIO_ERR})")

    draw_centered_lines(win, [
        "Stage 3: Audio + Human Reaction Test",
        "Put on headphones and close your eyes (audio only).",
        "Press SPACE (or Z) as fast as you can when you hear the jump tone.",
        f"({trials} trials)  —  Press SPACE when ready, ESC to skip.",
    ])

    waiting = True
    while waiting:
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                return None
            if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_RETURN):
                waiting = False
        time.sleep(0.01)
    time.sleep(0.3)
    pygame.event.clear()

    cue = GuideCue(style=cue_style, volume=volume, ear=ear)
    rts_ms = []
    false_starts = 0

    try:
        trial = 0
        while trial < trials:
            draw_centered_lines(win, [
                f"Trial {trial + 1} / {trials}",
                "Wait for the jump tone, then press SPACE immediately...",
            ])

            # Random delay before cue; reject early presses
            wait_until = time.perf_counter() + random.uniform(1.2, 2.8)
            early = False
            pygame.event.clear()
            while time.perf_counter() < wait_until:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                        return None
                    if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_z):
                        early = True
                        break
                if early:
                    break
                time.sleep(0.002)

            if early:
                false_starts += 1
                draw_centered_lines(win, ["Too early!", "Wait until you hear the tone..."], bg=(60, 22, 22))
                time.sleep(0.7)
                continue

            pygame.event.clear()
            cue.start()
            t0 = time.perf_counter()

            responded = False
            while True:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT or (ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE):
                        cue.stop()
                        return None
                    if ev.type == pygame.KEYDOWN and ev.key in (pygame.K_SPACE, pygame.K_z):
                        rt_ms = (time.perf_counter() - t0) * 1000.0
                        cue.release()
                        if rt_ms < 80.0:
                            false_starts += 1
                            draw_centered_lines(win, ["Too early (<80 ms)!", "Retrying trial..."], bg=(60, 22, 22))
                            time.sleep(0.6)
                        else:
                            rts_ms.append(rt_ms)
                            trial += 1
                            print(f"  reaction {trial:2d}/{trials}: {rt_ms:6.1f} ms")
                            draw_centered_lines(win, [f"{rt_ms:.0f} ms", f"Completed {trial} / {trials}"], bg=(20, 48, 30))
                            time.sleep(0.45)
                        responded = True
                        break
                if responded:
                    break
                if time.perf_counter() - t0 > 2.0:
                    cue.release()
                    draw_centered_lines(win, ["Missed (>2000 ms)!", "Retrying trial..."], bg=(60, 22, 22))
                    time.sleep(0.7)
                    break
                time.sleep(0.001)
    finally:
        cue.close()

    return {
        "cue_style": cue_style,
        "volume": volume,
        "ear": ear,
        "false_starts": false_starts,
        "samples_ms": [round(x, 2) for x in rts_ms],
        "summary": stats(rts_ms),
    }


def print_report(results):
    print("\n" + "=" * 72)
    print("AUTOMARIO SOUND-CUE END-TO-END LATENCY BENCHMARK")
    print("=" * 72)
    meta = results["meta"]
    print(f"Camera      : {meta['camera_index']} ({meta['camera_name']})")
    print(f"Model       : {meta['model']}")
    print(f"Denoise     : {meta['denoise']}   |   Calibration M.npy: {meta['used_calibration']}")
    print(f"Audio driver: {meta['audio_driver']} (mixer: {meta['mixer_init']})")
    print("-" * 72)
    print(f"{'Stage':<36} {'p50 (ms)':>10} {'p95 (ms)':>10} {'mean ± std':>14}")
    print("-" * 72)

    def row(label, s):
        if s is None or s["p50"] is None:
            print(f"{label:<36} {'-':>10} {'-':>10} {'-':>14}")
        else:
            print(f"{label:<36} {s['p50']:>10.2f} {s['p95']:>10.2f} {s['mean']:>6.1f} ± {s['std']:<5.1f}")

    flash = results.get("flash")
    comp = results.get("compute")
    human = results.get("human")

    if flash:
        row("1. Glass-to-frame (camera+flatten)", flash["summary"])
    if comp:
        st = comp["stages_ms"]
        row("   - cam.read() interval", st["read"])
        row("   - cam.flatten()", st["flatten"])
        row("   - cam.observe()", st["observe"])
        row("   - jump model forward", st["jump_model"])
        row("   - cue.start()/release()", st["cue_trigger"])
        row("2. Post-frame compute (obs+mdl+cue)", st["post_frame"])
        row("   Frame-budget CPU (flat+obs+mdl)", st["cpu_step"])
    if human:
        row("3. Cue-to-keypress (audio+human)", human["summary"])

    print("-" * 72)
    if comp:
        print(
            f"Frame budget (<= {STEP_MS:.1f} ms for 15 Hz): "
            f"{comp['within_15hz_budget_pct']:.1f}% of steps within budget  "
            f"(est. camera FPS: {comp['est_camera_fps']})"
        )

    sched_avg = STEP_MS / 2.0
    flash_p50 = flash["summary"]["p50"] if flash else None
    comp_p50 = comp["stages_ms"]["post_frame"]["p50"] if comp else None
    human_p50 = human["summary"]["p50"] if human else None

    if flash_p50 is not None and comp_p50 is not None and human_p50 is not None:
        parts = [
            ("glass_to_frame", flash_p50),
            ("15hz_wait_avg", sched_avg),
            ("post_frame_compute", comp_p50),
            ("audio_plus_human", human_p50),
        ]
        total_p50 = sum(v for _, v in parts)
        delta = total_p50 - BUDGET_MS
        print(f"Estimated End-to-End Delay (median) : {total_p50:.1f} ms")
        print(f"Jump Model Training Budget (--delay 4): {BUDGET_MS:.1f} ms")
        print(f"Offset vs. Budget                   : {delta:+.1f} ms ({delta / STEP_MS:+.2f} steps)")
        results["end_to_end_summary"] = {
            "components_p50_ms": {k: round(v, 2) for k, v in parts},
            "total_p50_ms": round(total_p50, 2),
            "model_budget_ms": round(BUDGET_MS, 2),
            "offset_vs_budget_ms": round(delta, 2),
            "offset_vs_budget_steps": round(delta / STEP_MS, 2),
        }
    elif flash_p50 is not None and comp_p50 is not None:
        sys_p50 = flash_p50 + sched_avg + comp_p50
        remaining = BUDGET_MS - sys_p50
        print(f"System-Only Delay (glass -> cue)    : {sys_p50:.1f} ms (incl. {sched_avg:.1f} ms avg 15 Hz wait)")
        print(f"Remaining Budget for Audio + Human  : {remaining:.1f} ms (out of {BUDGET_MS:.1f} ms)")
        results["end_to_end_summary"] = {
            "system_only_p50_ms": round(sys_p50, 2),
            "remaining_for_human_ms": round(remaining, 2),
            "model_budget_ms": round(BUDGET_MS, 2),
        }
    print("=" * 72 + "\n")


def main():
    saved = load_saved_settings()
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--camera", type=int, default=saved.get("camera", 0), help="camera index (default from settings.json)")
    p.add_argument("--model", default=str(DEFAULT_MODEL), help="jump model .dat path")
    p.add_argument("--denoise", action="store_true", default=bool(saved.get("denoise", False)),
                   help="enable bilateral filter in cam.observe()")
    p.add_argument("--no-denoise", dest="denoise", action="store_false", help="disable bilateral filter")
    p.add_argument("--cue-style", choices=["tone", "glide"], default="tone", help="sound cue style for human test")
    p.add_argument("--volume", type=float, default=0.15, help="cue volume for human test (0..0.3, default 0.15)")
    p.add_argument("--ear", choices=["left", "right", "both"],
                   default="right" if saved.get("swap_ears") else "left", help="ear for jump cue")
    p.add_argument("--flash-trials", type=int, default=30, help="number of black<->white flashes (default 30)")
    p.add_argument("--compute-steps", type=int, default=300, help="number of camera inference steps (default 300)")
    p.add_argument("--human-trials", type=int, default=20, help="number of audio reaction trials (default 20)")
    p.add_argument("--full-flash", action="store_true", help="flash the whole window instead of only the GAME rectangle")
    p.add_argument("--no-calib", action="store_true", help="ignore M.npy and use center 50%% camera crop")
    p.add_argument("--skip-flash", action="store_true", help="skip Stage 1 (glass-to-frame flash test)")
    p.add_argument("--skip-compute", action="store_true", help="skip Stage 2 (jump-cue compute benchmark)")
    p.add_argument("--skip-human", action="store_true", help="skip Stage 3 (audio + human reaction test)")
    p.add_argument("--out", default=None,
                   help="save JSON results to tools/benchmark_logs/<name> (default latency_<timestamp>.json)")
    a = p.parse_args()

    pygame.init()
    win = pygame.display.set_mode((WIN_W, WIN_H))
    pygame.display.set_caption("AutoMario — Sound-Cue Latency Benchmark")

    use_calib = (not a.no_calib) and CALIB_PATH.exists()
    need_cam = (not a.skip_flash) or (not a.skip_compute)
    cam = CameraSource(a.camera) if need_cam else None

    results = {
        "meta": {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "camera_index": a.camera,
            "camera_name": camera_name(a.camera) if need_cam else None,
            "model": str(a.model),
            "denoise": bool(a.denoise),
            "used_calibration": bool(use_calib and cam is not None and cam.M is not None),
            "audio_driver": DRIVER,
            "mixer_init": list(pygame.mixer.get_init()) if pygame.mixer.get_init() else None,
        },
        "flash": None,
        "compute": None,
        "human": None,
    }

    try:
        if not a.skip_flash:
            results["flash"] = measure_glass_to_frame(
                win, cam, trials=a.flash_trials, use_calib=use_calib, full_flash=a.full_flash
            )
            if results["flash"] is None:
                print("Cancelled during Stage 1.")
                return

        if not a.skip_compute:
            results["compute"] = measure_compute(
                win, cam, model_path=a.model, denoise=a.denoise,
                cue_style=a.cue_style, n_steps=a.compute_steps, use_calib=use_calib
            )
            if results["compute"] is None:
                print("Cancelled during Stage 2.")
                return

        if not a.skip_human:
            results["human"] = measure_human_reaction(
                win, cue_style=a.cue_style, volume=a.volume, ear=a.ear, trials=a.human_trials
            )
            if results["human"] is None:
                print("Skipped/cancelled Stage 3.")
    finally:
        if cam is not None:
            cam.close()
        pygame.quit()

    print_report(results)

    if a.out:
        out_p = Path(a.out)
        out_path = BENCHMARK_LOGS_DIR / out_p if out_p.parent == Path(".") else out_p
    else:
        out_path = BENCHMARK_LOGS_DIR / f"latency_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2))
    print(f"Saved detailed results to {out_path}")


if __name__ == "__main__":
    main()
