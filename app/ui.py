"""Small pygame widgets: Button, Toggle, Choice (click to cycle), Slider, and a vertical Panel."""
import functools

import pygame

BG = (24, 26, 32)
PANEL = (34, 37, 46)
FG = (235, 235, 240)
MUTED = (150, 155, 170)
ACCENT = (230, 70, 60)      # Mario red
ACCENT2 = (70, 160, 240)
OK = (70, 190, 110)
OFF = (80, 84, 96)


@functools.lru_cache(maxsize=None)
def font(size, bold=False):
    """Fonts are cached: creating one takes ~1 ms, which made every frame slow."""
    return pygame.font.SysFont("arial,helvetica,dejavusans", size, bold=bold)


class Widget:
    h = 30

    def __init__(self):
        self.rect = pygame.Rect(0, 0, 0, self.h)
        self.visible = lambda: True
        self.tip = None  # short explanation shown when the mouse hovers over the widget

    def with_tip(self, text):
        self.tip = text
        return self

    def handle(self, ev):
        return False

    def draw(self, surf):
        pass


class Button(Widget):
    def __init__(self, label, on_click, h=44, color=ACCENT, enabled=lambda: True, sub=None):
        super().__init__()
        self.label, self.on_click, self.color, self.enabled, self.sub = label, on_click, color, enabled, sub
        self.h = h
        self.rect.h = h

    def handle(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos) and self.enabled():
            self.on_click()
            return True
        return False

    def draw(self, surf):
        hover = self.rect.collidepoint(pygame.mouse.get_pos()) and self.enabled()
        col = self.color if self.enabled() else OFF
        if hover:
            col = tuple(min(255, c + 25) for c in col)
        pygame.draw.rect(surf, col, self.rect, border_radius=8)
        big = font(20 if self.h >= 44 else 16, bold=True)
        lab = self.label() if callable(self.label) else self.label
        if self.sub:
            t = big.render(lab, True, FG)
            s = font(14).render(self.sub, True, (235, 225, 225))
            surf.blit(t, t.get_rect(midleft=(self.rect.x + 18, self.rect.centery - 11)))
            surf.blit(s, s.get_rect(midleft=(self.rect.x + 18, self.rect.centery + 13)))
        else:
            t = big.render(lab, True, FG)
            surf.blit(t, t.get_rect(center=self.rect.center))


class Toggle(Widget):
    def __init__(self, label, get, set_):
        super().__init__()
        self.label, self.get, self.set = label, get, set_

    def handle(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.set(not self.get())
            return True
        return False

    def draw(self, surf):
        f = font(16)
        surf.blit(f.render(self.label, True, FG), (self.rect.x, self.rect.y + 5))
        on = self.get()
        sw = pygame.Rect(self.rect.right - 50, self.rect.y + 4, 46, 22)
        pygame.draw.rect(surf, OK if on else OFF, sw, border_radius=11)
        pygame.draw.circle(surf, FG, (sw.right - 11 if on else sw.x + 11, sw.centery), 9)


class Choice(Widget):
    """Click (or click the arrows) to cycle through [(value, label), ...]."""

    def __init__(self, label, options, get, set_):
        super().__init__()
        self.label, self.options, self.get, self.set = label, options, get, set_

    def _opts(self):
        return self.options() if callable(self.options) else self.options

    def handle(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button in (1, 3) and self.rect.collidepoint(ev.pos):
            opts = self._opts()
            vals = [v for v, _ in opts]
            i = vals.index(self.get()) if self.get() in vals else 0
            box = self._box()
            back = ev.button == 3 or (ev.pos[0] < box.x + 22)
            self.set(vals[(i + (-1 if back else 1)) % len(vals)])
            return True
        return False

    def _box(self):
        return pygame.Rect(self.rect.x + self.rect.w * 0.42, self.rect.y + 2, self.rect.w * 0.58, 26)

    def draw(self, surf):
        f = font(16)
        surf.blit(f.render(self.label, True, FG), (self.rect.x, self.rect.y + 5))
        box = self._box()
        pygame.draw.rect(surf, (52, 56, 68), box, border_radius=6)
        cur = dict(self._opts()).get(self.get(), str(self.get()))
        t = font(15).render(cur, True, FG)
        surf.blit(t, t.get_rect(center=box.center))
        a = font(15, bold=True)
        surf.blit(a.render("<", True, MUTED), (box.x + 7, box.y + 3))
        surf.blit(a.render(">", True, MUTED), (box.right - 15, box.y + 3))


class Slider(Widget):
    h = 40

    def __init__(self, label, lo, hi, get, set_, step=0.01, fmt="{:.2f}"):
        super().__init__()
        self.rect.h = self.h
        self.label, self.lo, self.hi, self.get, self.set, self.step, self.fmt = label, lo, hi, get, set_, step, fmt
        self.drag = False

    def _track(self):
        return pygame.Rect(self.rect.x + 8, self.rect.y + 29, self.rect.w - 16, 4)

    def _set_from_x(self, x):
        tr = self._track()
        f = min(1.0, max(0.0, (x - tr.x) / max(1, tr.w)))
        v = self.lo + f * (self.hi - self.lo)
        v = round(round(v / self.step) * self.step, 6)
        if v != self.get():
            self.set(v)
            return True
        return False

    def handle(self, ev):
        if ev.type == pygame.MOUSEBUTTONDOWN and ev.button == 1 and self.rect.collidepoint(ev.pos):
            self.drag = True
            self._set_from_x(ev.pos[0])
            return True
        if ev.type == pygame.MOUSEBUTTONUP and ev.button == 1:
            was, self.drag = self.drag, False
            return was
        if ev.type == pygame.MOUSEMOTION and self.drag:
            return self._set_from_x(ev.pos[0])
        return False

    def draw(self, surf):
        f = font(16)
        surf.blit(f.render(self.label, True, FG), (self.rect.x, self.rect.y + 4))
        val = font(15).render(self.fmt.format(self.get()), True, MUTED)
        surf.blit(val, val.get_rect(topright=(self.rect.right, self.rect.y + 5)))
        tr = self._track()
        pygame.draw.rect(surf, OFF, tr, border_radius=2)
        f_ = (self.get() - self.lo) / ((self.hi - self.lo) or 1)
        x = tr.x + int(f_ * tr.w)
        pygame.draw.rect(surf, ACCENT2, (tr.x, tr.y, x - tr.x, tr.h), border_radius=2)
        pygame.draw.circle(surf, FG, (x, tr.centery), 8)


class Label(Widget):
    """A line of (possibly changing) information text."""
    h = 26

    def __init__(self, text):
        super().__init__()
        self.text = text
        self.rect.h = self.h

    def draw(self, surf):
        t = self.text() if callable(self.text) else self.text
        surf.blit(font(15).render(t, True, MUTED), (self.rect.x, self.rect.y + 5))


class Header(Widget):
    h = 26

    def __init__(self, text):
        super().__init__()
        self.text = text
        self.rect.h = self.h

    def draw(self, surf):
        t = font(13, bold=True).render(self.text.upper(), True, ACCENT)
        surf.blit(t, (self.rect.x, self.rect.y + 9))


class Panel:
    """Lays out widgets top to bottom in a rect; hidden widgets take no space."""

    def __init__(self, rect, widgets, gap=4):
        self.rect, self.widgets, self.gap = pygame.Rect(rect), widgets, gap

    def layout(self):
        y = self.rect.y
        for w in self.widgets:
            if not w.visible():
                w.rect.w = 0
                continue
            w.rect.x, w.rect.y, w.rect.w = self.rect.x, y, self.rect.w
            y += w.rect.h + self.gap
        return y

    def handle(self, ev):
        self.layout()
        return any(w.handle(ev) for w in self.widgets if w.visible())

    def draw(self, surf):
        self.layout()
        for w in self.widgets:
            if w.visible():
                w.draw(surf)


def draw_tooltip(surf, widgets, max_w=300):
    """If the mouse is over a visible widget that has a tip, draw the tip in a box next to the mouse."""
    pos = pygame.mouse.get_pos()
    w = next((w for w in widgets if w.tip and w.visible() and w.rect.w and w.rect.collidepoint(pos)), None)
    if w is None:
        return False
    f = font(14)
    lines, cur = [], ""
    for word in w.tip.split():
        if cur and f.size(f"{cur} {word}")[0] > max_w:
            lines.append(cur)
            cur = word
        else:
            cur = f"{cur} {word}".strip()
    lines.append(cur)
    lh = f.get_linesize()
    box = pygame.Rect(0, 0, max(f.size(t)[0] for t in lines) + 20, lh * len(lines) + 14)
    box.topright = (pos[0] - 12, pos[1] + 14)          # left of the mouse: the panel is on the right
    if box.bottom > surf.get_height() - 4:              # near the bottom: show it above the mouse
        box.bottom = pos[1] - 10
    if box.x < 4:                                       # near the left edge: show it right of the mouse
        box.x = pos[0] + 16
    box.clamp_ip(surf.get_rect())
    pygame.draw.rect(surf, (12, 13, 17), box, border_radius=6)
    pygame.draw.rect(surf, ACCENT2, box, 1, border_radius=6)
    for i, t in enumerate(lines):
        surf.blit(f.render(t, True, FG), (box.x + 10, box.y + 7 + i * lh))
    return True


def blit_frame(surf, rgb, rect):
    """Draw an HxWx3 RGB array into rect, keeping its aspect ratio. Returns the drawn rect."""
    h, w = rgb.shape[:2]
    scale = min(rect.w / w, rect.h / h)
    size = (int(w * scale), int(h * scale))
    img = pygame.surfarray.make_surface(rgb.swapaxes(0, 1).copy())
    img = pygame.transform.scale(img, size)
    dst = img.get_rect(center=rect.center)
    surf.blit(img, dst)
    return dst
