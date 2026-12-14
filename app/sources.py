"""
Where the frames come from.

EmulatorSource : gym-super-mario-bros level 1-1. The buttons are injected once per EMULATOR
                 frame (from the keyboard, or from the model when it plays), so a held key
                 lasts exactly as long as it is held.
CameraSource   : a camera filming the player's own screen, flattened to a 256x240 NES picture
                 with the perspective matrix from the calibration, then preprocessed exactly
                 like in training (crop, 80x80 grayscale, 4-frame stack, obs_rms).
"""
from collections import deque
from contextlib import contextmanager
from pathlib import Path
import sys
from types import SimpleNamespace

import cv2
import numpy as np
from nes_py.wrappers import JoypadSpace

from jump_model.environment import NoopResetEnv, NormalizedEnv, load_obs_rms, mario_env, process_frame

ROOT = Path(__file__).resolve().parents[1]
RMS_PATH = ROOT / "test_env_data" / "obs_rms.pkl"
CALIB_PATH = ROOT / "M.npy"
NES_W, NES_H = 256, 240
RAM_FLOAT_STATE = 0x001D  # 0 = on the ground


def buttons_to_byte(buttons):
    byte = 0
    for b in buttons:
        if b != "NOOP":
            byte |= JoypadSpace._button_map[b]
    return byte


def _find_wrapper(env, cls):
    while env is not None:
        if isinstance(env, cls):
            return env
        env = getattr(env, "env", None)
    return None


class EmulatorSource:
    def __init__(self, frame_hook, level="1-1"):
        """frame_hook() is called once per emulator frame and returns the joypad byte to press.
        level=None plays the whole game, from 1-1 on."""
        args = SimpleNamespace(time_per_stage=400, skip_rate=4, max_episode_length=100000,
                               action_set="full", delay=None)
        self.env = mario_env(f"SuperMarioBros-{level}-v0" if level else "SuperMarioBros-v0", args)
        self.base = self.env.unwrapped
        noop = _find_wrapper(self.env, NoopResetEnv)
        if noop is not None:
            noop.override_num_noops = 0  # start right away, no random idle steps
        norm = _find_wrapper(self.env, NormalizedEnv)
        norm.obs_rms = load_obs_rms(RMS_PATH)
        norm.set_training_off()
        raw_step = self.base.step

        def per_frame(_action):
            return raw_step(frame_hook())

        self.base.step = per_frame

    @property
    def screen(self):
        return self.base.screen

    def level(self):
        """Current level as 'world-stage', from the game's memory."""
        return f"{int(self.base.ram[0x075F]) + 1}-{int(self.base.ram[0x075C]) + 1}"

    def ram_on_ground(self):
        return int(self.base.ram[RAM_FLOAT_STATE]) == 0

    def reset(self):
        return self.env.reset()

    def step(self):
        """One agent step (4 emulator frames). Returns obs, done, info."""
        obs, _, done, info = self.env.step(0)
        return obs, done, info

    def close(self):
        self.env.close()


@contextmanager
def _silent_cv2():
    """Temporarily silence OpenCV stderr warnings while probing non-capture video nodes."""
    prev = None
    setter = None
    if hasattr(cv2, "getLogLevel") and hasattr(cv2, "setLogLevel"):
        try:
            prev = cv2.getLogLevel()
            cv2.setLogLevel(0)
            setter = cv2.setLogLevel
        except Exception:
            prev = None
    else:
        log = getattr(getattr(cv2, "utils", None), "logging", None)
        if log is not None and hasattr(log, "getLogLevel") and hasattr(log, "setLogLevel"):
            try:
                prev = log.getLogLevel()
                log.setLogLevel(log.LOG_LEVEL_SILENT)
                setter = log.setLogLevel
            except Exception:
                prev = None
    try:
        yield
    finally:
        if prev is not None and setter is not None:
            try:
                setter(prev)
            except Exception:
                pass


def _candidate_camera_indices(max_index=10):
    """On Linux, probe only existing /dev/video* devices (also finds indices > max_index)."""
    if sys.platform.startswith("linux"):
        devs = sorted(
            int(p.name[5:])
            for p in Path("/dev").glob("video*")
            if p.name[5:].isdigit()
        )
        if devs:
            return devs
    return list(range(max_index + 1))


def _open_capture(index):
    """Open a camera index or video file path, preferring V4L2 for Linux camera indices."""
    if isinstance(index, int) and sys.platform.startswith("linux"):
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if cap.isOpened():
            return cap
        cap.release()
    return cv2.VideoCapture(index)


def camera_name(index):
    """Human-readable device name for a camera index, falling back to 'Camera N'."""
    if isinstance(index, int) and sys.platform.startswith("linux"):
        sys_name = Path(f"/sys/class/video4linux/video{index}/name")
        try:
            raw = sys_name.read_text(encoding="utf-8", errors="ignore").strip()
            if raw:
                parts = [p.strip() for p in raw.split(":")]
                if len(parts) == 2 and parts[0] == parts[1]:
                    raw = parts[0]
                return raw
        except OSError:
            pass
    return f"Camera {index}"


def probe_cameras(max_index=10):
    """Indices of cameras that open and deliver a frame (handles DroidCam/v4l2loopback too)."""
    found = []
    with _silent_cv2():
        for i in _candidate_camera_indices(max_index):
            cap = _open_capture(i)
            ok = False
            if cap.isOpened():
                for _ in range(3):
                    if cap.read()[0]:
                        ok = True
                        break
            cap.release()
            if ok:
                found.append(i)
    return found


class CameraSource:
    def __init__(self, index):
        self.cap = _open_capture(index)
        self.cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open camera {index}")
        self.M = np.load(CALIB_PATH) if CALIB_PATH.exists() else None
        self.rms = load_obs_rms(RMS_PATH)
        self.stack = deque(maxlen=4)
        self.raw = None

    def read(self):
        """Latest camera frame as RGB (or None)."""
        ok, frame = self.cap.read()
        if not ok:
            return None
        self.raw = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self.raw

    def flatten(self, rgb):
        """Camera frame -> 256x240 NES picture (needs a calibration)."""
        return cv2.warpPerspective(rgb, self.M, (NES_W, NES_H), flags=cv2.INTER_AREA)

    def observe(self, nes_rgb, denoise=False):
        """NES picture -> (1, 4, 80, 80) model input, like the training environment."""
        if denoise:
            nes_rgb = cv2.bilateralFilter(nes_rgb, d=5, sigmaColor=35, sigmaSpace=35)
        gray = process_frame(nes_rgb)
        if not self.stack:
            self.stack.extend([gray] * 4)
        else:
            self.stack.append(gray)
        obs = np.stack(self.stack).reshape(1, 4, 80, 80).astype(np.float32)
        return np.clip((obs - self.rms.mean) / np.sqrt(self.rms.var + 1e-8), -10, 10).astype(np.float32)

    def reset(self):
        self.stack.clear()

    def close(self):
        self.cap.release()


def compute_calibration(corners_xy):
    """4 clicked corners (TL, TR, BR, BL, in camera pixels) -> perspective matrix, saved to M.npy."""
    src = np.array(corners_xy, dtype=np.float32)
    dst = np.array([[0, 0], [NES_W - 1, 0], [NES_W - 1, NES_H - 1], [0, NES_H - 1]], dtype=np.float32)
    M = cv2.getPerspectiveTransform(src, dst)
    np.save(CALIB_PATH, M)
    return M
