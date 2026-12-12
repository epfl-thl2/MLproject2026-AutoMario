"""
Per-step signals for the narrator, computed ONLY from things available with a camera:
the 256x240 NES frame and the model's outputs (critic value + actor logits). No RAM.

    value        critic V(s): the model's estimate of future reward (progress, -30 on death)
    v_avg        slow moving average of value
    danger       how far value sits below that average (>= 0). NOTE: phase-1 logs showed V
                 mostly falls steadily over a level, so this is NOT a death warning.
    p_jump       P(any action containing "A") from softmax(logits / temperature)
    p_jump_s     exponentially smoothed p_jump
    brightness   mean grey level of the frame, 0-255
    motion       mean absolute pixel change since the previous step, 0-255
    scroll       horizontal background shift since the previous step, in NES pixels
                 (> 0 = screen scrolled right = Mario made progress), via phase correlation
    scroll_conf  phase-correlation peak response, 0-1 (low = unreliable scroll estimate)
    start_diff   difference between this frame's EDGES and the level start frame's edges
                 (small image). ~0 right after a death / level clear -> used to detect resets.
                 Edges, not brightness: a camera filming a screen adds moiré (wavy stripes)
                 that shifts brightness everywhere but barely creates sharp edges.
    bg_dark      median grey level of the sky band under the HUD: ~140 outside (blue sky),
                 ~0 underground / castle
    score_change % of HUD score-digit pixels that flipped between white and background
                 since the previous step (robust to camera noise; bumped bricks are ignored)
"""
import cv2
import numpy as np
import torch

HUD_ROWS = 32  # top of the NES screen: score / coins / world / time, never scrolls
SCORE_BOX = (22, 32, 22, 72)  # (y0, y1, x0, x1): score digits (every coin also adds to the score)
HUD_WHITE = 180  # HUD text is white; only changes involving bright pixels count (bumped bricks are not)
HUD_FLIP = 50    # ...and only if the pixel changed by more than this (camera noise is smaller)
EDGE_THR = 80    # gradient strength kept for the start-frame comparison (moiré stays below it)
SKY_BAND = (40, 120)  # rows used for the background-darkness estimate
REF_SIZE = (64, 52)   # start-frame comparison is done on a small blurred image (w, h)


class SignalTracker:
    def __init__(self, actions, temperature=1.0, p_smooth=0.4, v_avg_rate=0.02, hud_rows=HUD_ROWS):
        self.jump_idx = [i for i, a in enumerate(actions) if "A" in a]
        self.temperature = float(temperature)
        self.p_smooth = float(p_smooth)      # weight of the NEW sample in the p_jump EMA
        self.v_avg_rate = float(v_avg_rate)  # weight of the NEW sample in the value average
        self.hud_rows = int(hud_rows)
        self.ref_small = None
        self.reset()

    def reset(self):
        """Forget frame history and averages (NOT the start-frame reference)."""
        self.prev_gray = None
        self.prev_play = None
        self.window = None
        self.v_avg = None
        self.p_jump_s = 0.0

    # --------------------------------------------------------------- reference
    def _small(self, gray):
        play = gray[self.hud_rows:].astype(np.float32)
        edges = np.hypot(cv2.Sobel(play, cv2.CV_32F, 1, 0), cv2.Sobel(play, cv2.CV_32F, 0, 1))
        return cv2.resize(np.clip(edges - EDGE_THR, 0, 255), REF_SIZE, interpolation=cv2.INTER_AREA)

    def set_reference(self, nes_rgb):
        """Remember this frame as the level's start frame (call while the level is at its start)."""
        self.ref_small = self._small(cv2.cvtColor(nes_rgb, cv2.COLOR_RGB2GRAY))

    # ------------------------------------------------------------------ model
    def _model_signals(self, value, logit):
        v = float(value.reshape(-1)[0].item()) if torch.is_tensor(value) else float(value)
        logit = logit.detach().reshape(-1).float().cpu() if torch.is_tensor(logit) else torch.as_tensor(logit).reshape(-1).float()
        probs = torch.softmax(logit / self.temperature, 0)
        p_jump = float(probs[self.jump_idx].sum().item()) if self.jump_idx else 0.0
        self.p_jump_s = self.p_smooth * p_jump + (1.0 - self.p_smooth) * self.p_jump_s
        self.v_avg = v if self.v_avg is None else self.v_avg_rate * v + (1.0 - self.v_avg_rate) * self.v_avg
        return {
            "value": v,
            "v_avg": self.v_avg,
            "danger": max(self.v_avg - v, 0.0),
            "p_jump": p_jump,
            "p_jump_s": self.p_jump_s,
            "logits": logit.tolist(),
        }

    # ------------------------------------------------------------------ image
    def _image_signals(self, nes_rgb):
        gray = cv2.cvtColor(nes_rgb, cv2.COLOR_RGB2GRAY)
        play = gray[self.hud_rows:].astype(np.float32)
        out = {
            "brightness": float(gray.mean()),
            "motion": 0.0,
            "scroll": 0.0,
            "scroll_conf": 0.0,
            "bg_dark": float(np.median(gray[SKY_BAND[0]:SKY_BAND[1]])),
            "score_change": 0.0,
        }

        if self.ref_small is None:
            self.ref_small = self._small(gray)  # first frame seen = level start
        out["start_diff"] = float(np.abs(self._small(gray) - self.ref_small).mean())

        if self.prev_gray is not None and self.prev_gray.shape == gray.shape:
            out["motion"] = float(cv2.absdiff(gray, self.prev_gray).mean())
            y0, y1, x0, x1 = SCORE_BOX
            a, b = gray[y0:y1, x0:x1], self.prev_gray[y0:y1, x0:x1]
            flip = (cv2.absdiff(a, b) > HUD_FLIP) & ((a > HUD_WHITE) | (b > HUD_WHITE))
            out["score_change"] = 100.0 * float(flip.mean())
            # Phase correlation needs texture: skip on (near) flat frames such as black screens.
            if play.std() > 2.0 and self.prev_play.std() > 2.0:
                if self.window is None or self.window.shape != play.shape:
                    self.window = cv2.createHanningWindow(play.shape[::-1], cv2.CV_32F)
                (dx, _dy), resp = cv2.phaseCorrelate(self.prev_play, play, self.window)
                # Background moves LEFT on screen when the camera scrolls RIGHT -> negate.
                out["scroll"] = float(-dx)
                out["scroll_conf"] = float(resp)

        self.prev_gray = gray
        self.prev_play = play
        return out

    def update(self, nes_rgb, value, logit):
        """nes_rgb: HxWx3 uint8 RGB NES frame (256x240 warped camera frame or emulator screen)."""
        sig = self._model_signals(value, logit)
        sig.update(self._image_signals(nes_rgb))
        return sig
