"""
The AutoMario app: one window for everything.

  Menu  ->  "I play (with guidance)"        -> Emulator | Camera (pick camera -> calibrate) -> play
            "The model plays like a human"  -> emulator, reduced 3-action model + reaction delay
            "The model plays by itself"     -> emulator, the original full model, no delay
  While playing, the panel on the right changes the guidance live; settings are saved to settings.json.
"""
import json
import time
from collections import deque
from pathlib import Path

import numpy as np
import pygame

from . import ui
from .assistant import Assistant, voice_options
from .sources import (
    CALIB_PATH, CameraSource, EmulatorSource, buttons_to_byte, camera_name, compute_calibration, probe_cameras,
)

ROOT = Path(__file__).resolve().parents[1]
SETTINGS_PATH = ROOT / "settings.json"
W, H = 1180, 720
GAME = pygame.Rect(20, 66, 760, 580)
BAR_Y = 662  # buttons under the game
VIEW = pygame.Rect(20, 115, 760, 585)  # camera picture on the setup screens
PANEL = pygame.Rect(800, 20, 360, 680)
STEP_S = 4 / 60  # one decision every 4 emulator frames, like in training
# "The model plays like a human": every model action is executed this many decisions late,
# the same delay the 3-action models were trained with (--delay 4).
HUMAN_DELAY_STEPS = 4
HUMAN_DELAY_MS = round(HUMAN_DELAY_STEPS * STEP_S * 1000)  # 267 ms
LEVELS = [f"{w}-{s}" for w in range(1, 9) for s in range(1, 5)]

MODELS = {
    # mode -> (default model, description)
    "human": "trained_models/latency_red_action/SuperMarioBros-v0.dat",
    "camera": "trained_models/lat_red_act_noise_cam_jump_model/SuperMarioBros-v0.dat",
    "model_human": "trained_models/latency_red_action/SuperMarioBros-v0.dat",
    "model_self": "trained_models/original_jump_model/SuperMarioBros-v0.dat",
}
MODEL_LABELS = {
    "latency_red_action": "Delay, 1-1",
    "lat_red_act_noise_cam_jump_model": "Delay + camera noise",
    "latency_red_action_29": "Delay, 29 levels",
    "original_jump_model": "Original, 10 actions",
}

DEFAULTS = {
    "mode": "narrator", "cues": True, "beep_volume": 0.10,
    "narrator": True, "voice": "mix", "chatty": "normal", "voice_volume": 0.9,
    "callouts": True, "obs_conf": 0.75, "obs_volume": 1.0,
    "ground": "ram", "swap_ears": False,
    "level": "1-1", "denoise": False, "camera": 0, "models": {},
}


def load_settings():
    s = dict(DEFAULTS)
    try:
        s.update(json.loads(SETTINGS_PATH.read_text()))
    except (OSError, ValueError):
        pass
    return s


def jump_models():
    return sorted(str(p.relative_to(ROOT)) for p in (ROOT / "trained_models").glob("*/SuperMarioBros-v0.dat"))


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


class App:
    def __init__(self, test=None):
        pygame.display.set_caption("AutoMario")
        self.win = pygame.display.set_mode((W, H))
        self.clock = pygame.time.Clock()
        self.s = load_settings()
        self.test = test or {}
        self.running = True
        self.screen = "menu"
        self.who = None          # human | model_human | model_self
        self.source = None       # emulator | camera

    # ----------------------------------------------------------------- helpers
    def save_settings(self):
        try:
            SETTINGS_PATH.write_text(json.dumps(self.s, indent=1))
        except OSError:
            pass

    def model_key(self):
        return "camera" if self.source == "camera" else self.who

    def model_path(self):
        key = self.model_key()
        if key == "model_self":  # always the original model: it is the only one that plays every level
            return MODELS[key]
        return self.s["models"].get(key) or MODELS[key]

    def title(self, text, sub=None):
        self.win.fill(ui.BG)
        t = ui.font(34, bold=True).render(text, True, ui.FG)
        self.win.blit(t, (40, 34))
        if sub:
            self.win.blit(ui.font(17).render(sub, True, ui.MUTED), (42, 82))

    def events(self, widgets):
        for ev in pygame.event.get():
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                return "back"
            else:
                for w in widgets:
                    if w.handle(ev):
                        break
        return None

    def go(self, screen):
        self.next_screen = screen

    def snap(self, name):
        if self.test.get("shots"):
            Path(self.test["shots"]).mkdir(parents=True, exist_ok=True)
            pygame.image.save(self.win, str(Path(self.test["shots"]) / f"{name}.png"))

    def screen_quit(self):
        self.running = False

    def run(self):
        if self.test.get("start"):
            self.who, self.source = self.test["start"]
            self.screen = "play"
        while self.running:
            self.next_screen = None
            getattr(self, f"screen_{self.screen}")()
            if self.next_screen:
                self.screen = self.next_screen
        self.save_settings()

    # ------------------------------------------------------------------- menus
    def _menu(self, title, sub, entries, back=None, back_label="Back"):
        btns = []
        y = 150
        for label, desc, fn in entries:
            b = ui.Button(label, fn, h=78, sub=desc)
            b.rect = pygame.Rect(W // 2 - 330, y, 660, 78)
            btns.append(b)
            y += 96
        if back:
            b = ui.Button(back_label, back, h=40, color=ui.OFF)
            b.rect = pygame.Rect(W // 2 - 330, y + 10, 160, 40)
            btns.append(b)
        while self.running and not self.next_screen:
            if self.events(btns) == "back" and back:
                back()
            self.title(title, sub)
            for b in btns:
                b.draw(self.win)
            pygame.display.flip()
            self.snap(self.screen)
            self.clock.tick(30)
            if self.test.get("menus_only"):
                self.next_screen = {"menu": "source", "source": "quit"}.get(self.screen, "quit")

    def screen_menu(self):
        def pick(who):
            def f():
                self.who = who
                self.source = None if who == "human" else "emulator"
                self.go("source" if who == "human" else "play")
            return f
        self._menu("AutoMario", "Super Mario Bros 1-1 with audio guidance for blind players", [
            ("I play, with guidance", "Hold RIGHT all the time, JUMP only while the tone plays", pick("human")),
            ("The model plays like a human", f"Reduced 3-action model, every press {HUMAN_DELAY_MS} ms late like a human",
             pick("model_human")),
            ("The model plays by itself", "The original full model plays the whole game, all levels, no delay",
             pick("model_self")),
        ], back=lambda: setattr(self, "running", False), back_label="Quit")

    def screen_source(self):
        def pick(src):
            def f():
                self.source = src
                self.go("play" if src == "emulator" else "camera")
            return f
        self._menu("Where do you play?", None, [
            ("On this computer", "The game runs here in the emulator; play with the keyboard", pick("emulator")),
            ("On my own screen, through a camera", "Point a camera at the screen where you play Mario",
             pick("camera")),
        ], back=lambda: self.go("menu"))

    # ------------------------------------------------------------------ camera
    def screen_camera(self):
        cam = None
        cams = []
        status = "Point it at the screen where Mario runs."
        widgets = []

        def short_cam_label(idx):
            name = camera_name(idx)
            if name == f"Camera {idx}":
                return name
            if len(name) > 24:
                name = name[:23] + "…"
            return f"{idx} · {name}"

        def open_selected():
            nonlocal cam, status
            if cam is not None:
                cam.close()
                cam = None
            if not cams:
                status = "No camera found. Connect one or start DroidCam, then click Rescan."
                return
            if self.s["camera"] not in cams:
                self.s["camera"] = cams[0]
            try:
                cam = CameraSource(self.s["camera"])
                status = f"Showing: {camera_name(self.s['camera'])} (index {self.s['camera']})"
            except RuntimeError as e:
                status = f"{e}. Pick another camera or click Rescan."

        def switch(v):
            self.s["camera"] = v
            self.save_settings()
            open_selected()
            rebuild()

        def rescan():
            nonlocal cams, cam
            if cam is not None:
                cam.close()
                cam = None
            self.title("Pick your camera", "Searching for cameras...")
            pygame.display.flip()
            cams = probe_cameras()
            open_selected()
            rebuild()

        def rebuild():
            nonlocal widgets
            w = []
            y = 115
            hdr = ui.Header(f"Cameras ({len(cams)} found)")
            hdr.rect = pygame.Rect(820, y, 330, hdr.h)
            w.append(hdr)
            y += hdr.h + 6
            if 0 < len(cams) <= 4:
                for c in cams:
                    active = c == self.s["camera"]
                    btn = ui.Button(
                        short_cam_label(c),
                        (lambda idx=c: switch(idx)),
                        h=38,
                        color=ui.OK if active else ui.OFF,
                    )
                    btn.rect = pygame.Rect(820, y, 330, btn.h)
                    w.append(btn)
                    y += btn.h + 8
            elif len(cams) > 4:
                ch = ui.Choice("Camera", [(c, short_cam_label(c)) for c in cams], lambda: self.s["camera"], switch)
                ch.rect = pygame.Rect(820, y, 330, 34)
                w.append(ch)
                y += 42
            b_scan = ui.Button("Rescan cameras", rescan, h=36, color=ui.OFF)
            b_scan.rect = pygame.Rect(820, y + 4, 330, b_scan.h)
            w.append(b_scan)
            y = max(y + b_scan.h + 26, 460)
            b_use = ui.Button("Use saved calibration", lambda: self.go("play"),
                              enabled=lambda: cam is not None and CALIB_PATH.exists())
            b_cal = ui.Button("Calibrate", lambda: self.go("calibrate"), color=ui.ACCENT2,
                              enabled=lambda: cam is not None)
            b_back = ui.Button("Back", lambda: self.go("source"), h=40, color=ui.OFF)
            for b in (b_use, b_cal, b_back):
                b.rect = pygame.Rect(820, y, 330, b.h)
                w.append(b)
                y += b.h + 14
            widgets = w

        rescan()
        try:
            while self.running and not self.next_screen:
                if self.events(widgets) == "back":
                    self.go("source")
                self.title("Pick your camera", status)
                if cam is not None:
                    frame = cam.read()
                    if frame is not None:
                        ui.blit_frame(self.win, frame, VIEW)
                for w in widgets:
                    w.draw(self.win)
                pygame.display.flip()
                self.clock.tick(30)
        finally:
            if cam is not None:
                cam.close()

    def screen_calibrate(self):
        try:
            cam = CameraSource(self.s["camera"])
        except RuntimeError as e:
            print(e)
            self.go("camera")
            return
        frozen, points, drawn = None, [], None
        state = {"done": False}

        def capture():
            nonlocal frozen
            frozen = cam.raw.copy() if cam.raw is not None else None
            points.clear()

        def redo():
            nonlocal frozen
            frozen = None
            points.clear()

        def save():
            compute_calibration(points)
            state["done"] = True
            self.go("play")

        b_cap = ui.Button("Capture  (Space)", capture, enabled=lambda: frozen is None)
        b_redo = ui.Button("Start over", redo, color=ui.OFF, enabled=lambda: frozen is not None)
        b_save = ui.Button("Save and play", save, color=ui.OK, enabled=lambda: len(points) == 4)
        b_back = ui.Button("Back", lambda: self.go("camera"), h=40, color=ui.OFF)
        for i, b in enumerate((b_cap, b_redo, b_save, b_back)):
            b.rect = pygame.Rect(820, 330 + i * 60, 330, b.h)
        btns = [b_cap, b_redo, b_save, b_back]
        corners = ["top-left", "top-right", "bottom-right", "bottom-left"]
        try:
            while self.running and not self.next_screen:
                for ev in pygame.event.get():
                    if ev.type == pygame.QUIT:
                        self.running = False
                    elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                        self.go("camera")
                    elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_SPACE and frozen is None:
                        capture()
                    elif ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and frozen is not None \
                            and drawn is not None and drawn.collidepoint(ev.pos) and len(points) < 4:
                        fh, fw = frozen.shape[:2]
                        points.append(((ev.pos[0] - drawn.x) * fw / drawn.w, (ev.pos[1] - drawn.y) * fh / drawn.h))
                    else:
                        for b in btns:
                            if b.handle(ev):
                                break
                if frozen is None:
                    cam.read()
                    hint = "Show level 1-1 on your screen, then press Capture."
                elif len(points) < 4:
                    hint = f"Click the {corners[len(points)]} corner of the GAME picture (not the monitor edge)."
                else:
                    hint = "Check the flattened picture on the right, then Save and play."
                self.title("Calibrate the camera", hint)
                img = frozen if frozen is not None else cam.raw
                if img is not None:
                    drawn = ui.blit_frame(self.win, img, VIEW)
                    for i, (x, y) in enumerate(points):
                        p = (drawn.x + x * drawn.w / img.shape[1], drawn.y + y * drawn.h / img.shape[0])
                        pygame.draw.circle(self.win, ui.ACCENT, p, 7)
                        self.win.blit(ui.font(16, True).render(str(i + 1), True, ui.FG), (p[0] + 9, p[1] - 22))
                    if len(points) > 1:
                        pts = [(drawn.x + x * drawn.w / img.shape[1], drawn.y + y * drawn.h / img.shape[0])
                               for x, y in points]
                        pygame.draw.lines(self.win, (250, 210, 60), len(points) == 4, pts, 2)
                if len(points) == 4 and frozen is not None:
                    import cv2
                    src = np.array(points, np.float32)
                    dst = np.array([[0, 0], [255, 0], [255, 239], [0, 239]], np.float32)
                    flat = cv2.warpPerspective(frozen, cv2.getPerspectiveTransform(src, dst), (256, 240))
                    ui.blit_frame(self.win, flat, pygame.Rect(820, 100, 330, 220))
                for b in btns:
                    b.draw(self.win)
                pygame.display.flip()
                self.clock.tick(30)
        finally:
            cam.close()

    # -------------------------------------------------------------------- play
    def build_panel(self):
        s = self.s
        cam = self.source == "camera"
        model_play = self.who in ("model_human", "model_self")

        def setter(key):
            def f(v):
                s[key] = v
                self.dirty = True
            return f

        def getter(key):
            return lambda: s[key]

        def level_set(v):
            s["level"] = v
            self.change_level = True

        def model_set(v):
            s["models"][self.model_key()] = v
            self.reload_model = True

        narr = lambda: s["mode"] == "narrator"  # noqa: E731
        obst = lambda: s["mode"] == "obstacle"  # noqa: E731
        ground_opts = [("detector", "Ground detector"), ("off", "No check")] if cam else \
            [("ram", "Game memory"), ("detector", "Ground detector"), ("off", "No check")]
        if cam and s["ground"] == "ram":
            s["ground"] = "detector"
        models = [(m, MODEL_LABELS.get(Path(m).parent.name, Path(m).parent.name)) for m in jump_models()]

        w = [
            ui.Header("Guidance"),
            ui.Choice("Style", [("narrator", "Beep + narrator"), ("obstacle", "Glide + obstacles")],
                      getter("mode"), setter("mode")).with_tip(
                "Choose your guidance style! Narrator or obstacle warnings"),
            ui.Toggle("Jump cues", getter("cues"), setter("cues")).with_tip(
                "The jump tone. Off = no guidance, only the commentary."),
            ui.Slider("Cue volume", 0.0, 0.3, getter("beep_volume"), setter("beep_volume")).with_tip(
                "Loudness of the jump tone."),
            ui.Choice("Ground check", ground_opts, getter("ground"), setter("ground")).with_tip(
                "Choose how we detect if Mario is on the ground or not (avoid unnecessary beeping, either <Game memory> or <Ground detector> classifier model)"),
            ui.Toggle("Swap ears (cue right)", getter("swap_ears"), setter("swap_ears")).with_tip(
                "Jump tone in the right ear, voice in the left."),
            ui.Header("Narrator"),
            ui.Toggle("Narrator", getter("narrator"), setter("narrator")).with_tip(
                "The commentator reacting to your run: deaths, new bests, halfway, and so on."),
            ui.Choice("Voice", voice_options, getter("voice"), setter("voice")).with_tip(
                "Who speaks. Mix: the voices take turns."),
            ui.Choice("Talks", [("quiet", "Quiet"), ("normal", "Normal"), ("chatty", "Chatty")],
                      getter("chatty"), setter("chatty")).with_tip("How often the commentator speaks."),
            ui.Slider("Voice volume", 0.0, 1.0, getter("voice_volume"), setter("voice_volume")).with_tip(
                "Loudness of the commentator. It gets quieter while the jump tone plays."),
            ui.Header("Obstacle callouts"),
            ui.Toggle("Callouts", getter("callouts"), setter("callouts")).with_tip(
                "Spoken warnings when a goomba, pipe or hole is coming."),
            ui.Slider("Min confidence", 0.3, 0.99, getter("obs_conf"), setter("obs_conf")).with_tip(
                "How sure the obstacle detector must be to speak. Higher = fewer false alarms, but some warnings "
                "come late or not at all."),
            ui.Slider("Callout volume", 0.0, 1.0, getter("obs_volume"), setter("obs_volume")).with_tip(
                "Loudness of the obstacle warnings."),
            ui.Header("Model"),
            ui.Choice("Jump model", models, self.model_path, model_set).with_tip(
                "Which trained model gives the cues (or plays)."),
            ui.Label("Jump model: original, 10 actions (fixed)").with_tip(
                "The original model is the only one that plays every level."),
            ui.Label(f"Reaction delay: {HUMAN_DELAY_STEPS} steps = {HUMAN_DELAY_MS} ms (fixed)").with_tip(
                "Every press of the model happens this late, like a human reacting to the tone."),
            ui.Choice("Level", [(lv, lv) for lv in LEVELS], getter("level"), level_set).with_tip(
                "Which level the model plays. Changing it restarts there."),
            ui.Toggle("Denoise camera", getter("denoise"), setter("denoise")).with_tip(
                "Smooths the camera picture a little before the model sees it. Can help with a grainy image."),
        ]
        w[7].visible = w[8].visible = w[9].visible = w[10].visible = w[6].visible = narr
        w[11].visible = w[12].visible = w[13].visible = w[14].visible = obst
        w[16].visible = lambda: self.who != "model_self"
        w[17].visible = lambda: self.who == "model_self"
        w[18].visible = w[19].visible = lambda: self.who == "model_human"
        w[20].visible = lambda: cam
        return ui.Panel(pygame.Rect(PANEL.x + 16, PANEL.y + 142, PANEL.w - 32, PANEL.h - 150), w, gap=3)

    def play_buttons(self):
        cam = self.source == "camera"
        self.paused = False

        def pause():
            self.paused = not self.paused
            if pygame.mixer.get_init():
                pygame.mixer.pause() if self.paused else pygame.mixer.unpause()

        def restart():
            self.restart = True

        b = [ui.Button(lambda: "Resume" if self.paused else "Pause", pause, h=36, color=ui.ACCENT2).with_tip(
                 "Freeze the game and the sound (P)."),
             ui.Button("Restart", restart, h=36, color=ui.OFF).with_tip(
                 "Emulator: start the level again. Camera: clear the model's memory of the last frames." if cam
                 else "Start the level again.")]
        if cam:
            b += [ui.Button("Set level start", lambda: setattr(self, "mark_start", True), h=36, color=ui.OFF)
                  .with_tip("Press while the start of 1-1 is on screen, so the narrator recognises restarts."),
                  ui.Button("Recalibrate", lambda: self.go("calibrate"), h=36, color=ui.OFF)
                  .with_tip("Click the corners of the game picture again, if the camera moved.")]
        b += [ui.Button("Menu", lambda: self.go("menu"), h=36, color=ui.ACCENT).with_tip("Back to the main menu (Esc).")]
        x = GAME.x
        for btn in b:
            wdt = 150 if isinstance(btn.label, str) and len(btn.label) > 9 else 110
            btn.rect = pygame.Rect(x, BAR_Y, wdt, 36)
            x += wdt + 8
        return b

    def draw_play(self, frame, hud, panel, buttons, model_view=None):
        win = self.win
        win.fill(ui.BG)
        names = {"human": "You play", "model_human": "Model plays like a human", "model_self": "Model plays alone"}
        where = "camera" if self.source == "camera" else "emulator"
        win.blit(ui.font(26, True).render(f"{names[self.who]}  ·  {where}  ·  level {self.level}", True, ui.FG),
                 (20, 22))
        if frame is not None:
            ui.blit_frame(win, frame, GAME)
        if self.paused:
            t = ui.font(48, True).render("PAUSED", True, ui.FG)
            win.blit(t, t.get_rect(center=GAME.center))
        pygame.draw.rect(win, ui.PANEL, PANEL, border_radius=12)
        # status
        y = PANEL.y + 14
        cue = hud.get("cue")
        pygame.draw.rect(win, ui.OK if cue else ui.OFF, (PANEL.x + 16, y, PANEL.w - 32, 38), border_radius=8)
        t = ui.font(20, True).render("JUMP - HOLD A" if cue else "run", True, ui.FG)
        win.blit(t, t.get_rect(center=(PANEL.centerx, y + 19)))
        f = ui.font(15)
        lines = [f"Model: {hud.get('buttons', '-')}     Mario: {hud.get('mario', '-')}"]
        if hud.get("obs") is not None:
            lines.append(f"Obstacle: {hud['obs']}")
        if self.last_said:
            words, cur, out = self.last_said.split(), "", []
            for wd in words:
                if cur and len(cur) + len(wd) > 42:
                    out.append(cur)
                    cur = ""
                cur = f"{cur} {wd}".strip()
            out = (out + [cur])[:2]
            out[0], out[-1] = "“" + out[0], out[-1] + "”"
            lines += out
        for i, line in enumerate(lines):
            win.blit(f.render(line, True, ui.MUTED if i else ui.FG), (PANEL.x + 18, y + 48 + i * 20))
        if model_view is not None:
            mv = np.clip(model_view, 0, 255).astype(np.uint8)
            ui.blit_frame(win, np.repeat(mv[:, :, None], 3, axis=2), pygame.Rect(GAME.right - 128, GAME.bottom - 128, 120, 120))
        panel.draw(win)
        for b in buttons:
            b.draw(win)
        if self.who == "human" and self.source == "emulator":
            # the player must ONLY hold right and jump on the tone: that is all the model's cues assume
            l1 = ui.font(15, True).render("Hold RIGHT always · SPACE only while the tone plays", True, ui.FG)
            l2 = ui.font(13).render("No other keys - the cues assume right + jump only  ·  P pause  ·  Esc menu",
                                    True, ui.MUTED)
            win.blit(l1, l1.get_rect(topright=(GAME.right, BAR_Y)))
            win.blit(l2, l2.get_rect(topright=(GAME.right, BAR_Y + 20)))
        # while a tip is shown, every frame is a full redraw (the fast path would paint over it)
        self.tip_showing = ui.draw_tooltip(win, panel.widgets + buttons)
        pygame.display.flip()

    def play_events(self, panel, buttons):
        """Handle input. Returns True if anything happened (the whole window then needs a redraw)."""
        evs = pygame.event.get()
        for ev in evs:
            if ev.type == pygame.QUIT:
                self.running = False
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_ESCAPE:
                self.go("menu")
            elif ev.type == pygame.KEYDOWN and ev.key == pygame.K_p:
                buttons[0].on_click()
            elif not panel.handle(ev):
                for b in buttons:
                    if b.handle(ev):
                        break
        return any(ev.type in (pygame.MOUSEBUTTONDOWN, pygame.MOUSEBUTTONUP, pygame.MOUSEMOTION, pygame.KEYDOWN)
                   for ev in evs)

    def draw_game_only(self, frame):
        """Fast path for the frames between two decisions: only the game picture changes."""
        pygame.draw.rect(self.win, ui.BG, GAME)
        ui.blit_frame(self.win, frame, GAME)
        pygame.display.update(GAME)

    def screen_play(self):
        self.level = "1-1"
        self.dirty = self.reload_model = self.restart = self.mark_start = self.change_level = False
        self.last_said = ""
        panel, buttons = self.build_panel(), self.play_buttons()
        try:
            assistant = Assistant(self.model_path(), self.s)
        except Exception as e:  # noqa: BLE001 - show the problem instead of crashing
            print(f"Cannot load the model: {e}")
            self.go("menu")
            return
        try:
            if self.source == "camera":
                self.play_camera(assistant, panel, buttons)
            else:
                self.play_emulator(assistant, panel, buttons)
        finally:
            assistant.close()
            if pygame.mixer.get_init():
                pygame.mixer.stop()
                pygame.mixer.unpause()
            self.save_settings()

    def _apply_changes(self, assistant):
        if self.reload_model:
            assistant.close()
            assistant = Assistant(self.model_path(), self.s)
            self.reload_model = False
            self.restart = True
        if self.dirty:
            assistant.configure(self.s)
            self.dirty = False
        return assistant

    def play_emulator(self, assistant, panel, buttons):
        st = {"byte": 0, "hud": {}}
        model_plays = self.who != "human"
        delay = deque()

        def frame_hook():
            # The emulator runs at 60 frames/s, the model decides every 4th frame. Redrawing the whole
            # window (panel, text) every frame is too slow, so between decisions only the game is redrawn.
            busy = self.play_events(panel, buttons)
            while self.paused and self.running and not self.next_screen:
                self.draw_play(src.screen, st["hud"], panel, buttons)
                self.clock.tick(30)
                self.play_events(panel, buttons)
            byte = st["byte"] if model_plays else keyboard_byte()
            st["frame"] = st.get("frame", 0) + 1
            if busy or st["frame"] % 4 == 1 or getattr(self, "tip_showing", False):
                self.draw_play(src.screen, st["hud"], panel, buttons)
            else:
                self.draw_game_only(src.screen)
            if not self.test.get("fast"):
                self.clock.tick(60)
            return byte

        # the original model plays the whole game; "like a human" plays the level picked in the panel;
        # guided play is level 1-1
        whole_game = self.who == "model_self"
        self.level = self.s["level"] if self.who == "model_human" else "1-1"
        src = EmulatorSource(frame_hook, level=None if whole_game else self.level)
        obs = src.reset()
        if self.level != "1-1":
            assistant.new_level(self.level, src.screen)
        log = None
        if self.test.get("log_csv"):
            from camera.narrator.logger import SignalLogger
            log = SignalLogger(self.test["log_csv"])
        steps, max_steps = 0, self.test.get("max_steps", 0)
        stats = self.test.setdefault("stats", {"cues": 0, "said": 0, "clears": 0, "deaths": 0})
        try:
            while self.running and not self.next_screen:
                assistant = self._apply_changes(assistant)
                if self.change_level:  # another level was picked in the panel
                    src.close()
                    self.level = self.s["level"]
                    src = EmulatorSource(frame_hook, level=self.level)
                    obs = src.reset()
                    assistant.reset()
                    assistant.new_level(self.level, src.screen)
                    delay.clear()
                    self.change_level = False
                if self.restart:
                    obs = src.reset()
                    assistant.reset()
                    delay.clear()
                    self.restart = False
                was = assistant.cue_active
                hud = assistant.step(src.screen, obs, src.ram_on_ground())
                stats["cues"] += hud["cue"] and not was
                if hud["said"]:
                    self.last_said = hud["said"]
                    stats["said"] += 1
                st["hud"] = hud
                if model_plays:
                    d = HUMAN_DELAY_STEPS if self.who == "model_human" else 0
                    delay.append(buttons_to_byte(assistant.actions[hud["action"]]))
                    st["byte"] = delay.popleft() if len(delay) > d else 0
                obs, done, info = src.step()
                steps += 1

                if log is not None:
                    log.write({"step": steps, "action": hud["action"], "advise_jump": hud["jump"],
                               "cue_active": hud["cue"], **assistant.log_row(),
                               # ground truth from the emulator's memory - NOT available with a camera
                               "truth_on_ground": src.ram_on_ground(), "truth_x": int(info.get("x_pos", 0)),
                               "truth_done": bool(done), "truth_flag": bool(info.get("flag_get", False)),
                               "truth_dead": bool(done and not info.get("flag_get", False))})
                if done:
                    stats["clears" if info.get("flag_get") else "deaths"] += 1
                    obs = src.reset()
                    assistant.reset()
                    delay.clear()
                if steps == 40:
                    self.snap("play")
                if whole_game and src.level() != self.level:  # next level, or back to 1-1 after a game over
                    self.level = src.level()
                    assistant.new_level(self.level, src.screen)
                if max_steps and steps >= max_steps:
                    self.running = False
        finally:
            if log is not None:
                log.close()
            src.close()

    def play_camera(self, assistant, panel, buttons):
        try:
            cam = CameraSource(self.test.get("camera_video") or self.s["camera"])
        except RuntimeError as e:
            print(e)
            self.go("camera")
            return
        if cam.M is None:
            cam.close()
            self.go("calibrate")
            return
        hud, nes, gray = {}, None, None
        next_t = None
        try:
            while self.running and not self.next_screen:
                self.play_events(panel, buttons)
                assistant = self._apply_changes(assistant)
                if self.restart:
                    cam.reset()
                    assistant.reset()
                    self.restart = False
                frame = cam.read()
                if frame is None:
                    continue
                nes = cam.flatten(frame)
                if self.mark_start:
                    assistant.set_level_start(nes)
                    self.mark_start = False
                now = time.monotonic()
                if not self.paused and (next_t is None or now >= next_t):
                    next_t = now + STEP_S if next_t is None or now - next_t > STEP_S else next_t + STEP_S
                    obs = cam.observe(nes, self.s["denoise"])
                    gray = cam.stack[-1]
                    hud = assistant.step(nes, obs, None)
                    if hud["said"]:
                        self.last_said = hud["said"]
                self.draw_play(nes, hud, panel, buttons, model_view=gray)
                self.cam_steps = getattr(self, "cam_steps", 0) + 1
                if self.cam_steps == 60:
                    self.snap("play_camera")
                if self.test.get("max_steps") and self.cam_steps >= self.test["max_steps"]:
                    self.running = False
        finally:
            cam.close()
