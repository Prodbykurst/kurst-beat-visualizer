"""
styles.py - vizualų stiliai.

pycairo      - glotnios linijos ir formos
numba        - greitas dalelių judėjimas
opensimplex  - natūralus "vėjas", kuris neša daleles

Naujas stilius: klasė su draw(ctx, i, t) + įrašas STYLES žodyne.
"""
import math

import cairo
import numpy as np
import opensimplex
from numba import njit

from analysis import BANDS, FPS, SR, Track

WINDOW = 6.0  # kiek sekundžių matosi slenkančiuose stiliuose


def rounded(ctx, x, y, w, h, r):
    r = min(r, w / 2, h / 2)
    ctx.new_sub_path()
    ctx.arc(x + w - r, y + r, r, -math.pi / 2, 0)
    ctx.arc(x + w - r, y + h - r, r, 0, math.pi / 2)
    ctx.arc(x + r, y + h - r, r, math.pi / 2, math.pi)
    ctx.arc(x + r, y + r, r, math.pi, 3 * math.pi / 2)
    ctx.close_path()


def level_out(peaks, floor=0.04):
    """Pakelia tylias vietas, kad banga neatrodytų kaip siūlas šalia garsios dalies."""
    return np.clip(np.clip(peaks, 0, 1) ** 0.4, floor, 1)


def bands(spec_row, n):
    """64 dažnių juostos -> n stulpelių."""
    return np.interp(np.linspace(0, BANDS - 1, n), np.arange(BANDS), spec_row)


class Style:
    name = ""
    height = 460          # vizualo aukštis 9:16 formate
    needs_notes = False
    needs_stems = False
    glow = 0.75
    credits = {}
    ink = (1, 1, 1)       # teksto ir linijų spalva (šviesioje temoje - tamsi)

    def __init__(self, track, box, color, cover=None):
        self.track = track
        self.x, self.y, self.w, self.h = box
        self.color = color
        self.cover = cover

    def paint(self, ctx, alpha=1.0):
        ctx.set_source_rgba(*self.color, alpha)


class Waveform(Style):
    name = "Waveform"
    height = 300

    def __init__(self, *args):
        super().__init__(*args)
        self.n = int(self.w // 8)
        self.peaks = level_out(Track.peaks(self.track.mono, self.n))

    def draw(self, ctx, i, t):
        played = t / self.track.L
        step = self.w / self.n
        mid = self.y + self.h / 2
        for k, p in enumerate(self.peaks):
            done = (k + 0.5) / self.n <= played
            height = p * self.h * 0.92
            self.paint(ctx, 1.0 if done else 0.25)
            rounded(ctx, self.x + k * step, mid - height / 2, step * 0.62, height, 3)
            ctx.fill()
        self.paint(ctx)
        ctx.rectangle(self.x + self.w * played - 2, self.y - 30, 4, self.h + 60)
        ctx.fill()


class Bars(Style):
    name = "Stulpeliai"

    def __init__(self, *args):
        super().__init__(*args)
        self.n = 36
        self.caps = np.zeros(self.n)

    def draw(self, ctx, i, t):
        values = bands(self.track.spec[i], self.n)
        self.caps = np.maximum(self.caps - 0.012, values)  # krentančios "kepurėlės"
        step = self.w / self.n
        for k in range(self.n):
            height = max(8, values[k] * self.h * 0.95)
            x = self.x + k * step + step * 0.18
            self.paint(ctx)
            rounded(ctx, x, self.y + self.h - height, step * 0.64, height, 8)
            ctx.fill()
            self.paint(ctx, 0.55)
            ctx.rectangle(x, self.y + self.h - max(8, self.caps[k] * self.h * 0.95) - 12, step * 0.64, 5)
            ctx.fill()


class Mirror(Style):
    name = "Veidrodis"
    height = 440

    def draw(self, ctx, i, t):
        n = 40
        values = bands(self.track.spec[i], n // 2)
        values = np.concatenate([values[::-1], values])  # bosas viduryje
        step = self.w / n
        mid = self.y + self.h / 2
        for k, v in enumerate(values):
            height = max(10, v * self.h * 0.95)
            self.paint(ctx)
            rounded(ctx, self.x + k * step + step * 0.22, mid - height / 2, step * 0.56, height, 10)
            ctx.fill()


class Led(Style):
    name = "LED kvadratėliai"
    height = 480

    def draw(self, ctx, i, t):
        cols, rows = 16, 16
        values = bands(self.track.spec[i], cols)
        cw, ch = self.w / cols, self.h / rows
        for c in range(cols):
            lit = int(round(values[c] * rows))
            for r in range(rows):
                self.paint(ctx, 1.0 if r < lit else 0.07)
                rounded(ctx, self.x + c * cw + 4, self.y + self.h - (r + 1) * ch + 4, cw - 8, ch - 8, 4)
                ctx.fill()


class Spectrum(Style):
    name = "Spektras"
    height = 440

    def draw(self, ctx, i, t):
        values = self.track.spec[i]
        for layer, (delay, alpha) in enumerate(((6, 0.15), (3, 0.3), (0, 1.0))):  # uodega
            row = self.track.spec[max(0, i - delay)]
            xs = self.x + np.linspace(0, self.w, len(row))
            ys = self.y + self.h - row * self.h * 0.95
            ctx.move_to(xs[0], ys[0])
            for k in range(1, len(row)):
                mx = (xs[k - 1] + xs[k]) / 2
                ctx.curve_to(mx, ys[k - 1], mx, ys[k], xs[k], ys[k])
            self.paint(ctx, alpha)
            ctx.set_line_width(5)
            if delay:
                ctx.stroke()
            else:
                ctx.stroke_preserve()
                ctx.line_to(self.x + self.w, self.y + self.h)
                ctx.line_to(self.x, self.y + self.h)
                ctx.close_path()
                fill = cairo.LinearGradient(0, self.y, 0, self.y + self.h)
                fill.add_color_stop_rgba(0, *self.color, 0.55)
                fill.add_color_stop_rgba(1, *self.color, 0.0)
                ctx.set_source(fill)
                ctx.fill()


class Scrolling(Style):
    """Bendra bazė slenkantiems waveform takeliams (dabartis - viduryje)."""

    def columns(self, audio, per_second):
        return np.clip(Track.peaks(audio, int(self.track.L * per_second)), 0, 1)

    def lane(self, ctx, cols, per_second, t, y, h, alpha=1.0):
        pps = self.w / WINDOW
        step = pps / per_second
        mid = y + h / 2
        first = max(0, int((t - WINDOW / 2) * per_second))
        last = min(len(cols), int((t + WINDOW / 2) * per_second) + 1)
        for k in range(first, last):
            x = self.x + self.w / 2 + (k / per_second - t) * pps
            if x < self.x or x > self.x + self.w - step * 0.6:
                continue
            height = max(4, cols[k] * h * 0.95)
            self.paint(ctx, alpha * (1.0 if k / per_second <= t else 0.3))
            rounded(ctx, x, mid - height / 2, step * 0.6, height, 4)
            ctx.fill()


class Live(Scrolling):
    name = "Gyva banga"
    height = 300

    def __init__(self, *args):
        super().__init__(*args)
        self.rate = (self.w // 14) / WINDOW
        self.cols = level_out(self.columns(self.track.mono, self.rate))

    def draw(self, ctx, i, t):
        self.lane(ctx, self.cols, self.rate, t, self.y, self.h)


class Stems(Scrolling):
    name = "Instrumentai (Demucs)"
    needs_stems = True
    height = 640
    labels = (("drums", "Būgnai"), ("bass", "Bosas"), ("other", "Melodija"), ("vocals", "Vokalas"))

    def __init__(self, *args):
        super().__init__(*args)
        self.rate = (self.w // 12) / WINDOW
        loudest = max(np.abs(self.track.stems[k]).max() for k, _ in self.labels)
        self.lanes = []
        for key, label in self.labels:
            audio = self.track.stems[key]
            quiet = np.sqrt(np.mean(audio ** 2)) < 0.006 * max(loudest, 0.1)  # takelio beveik nėra
            cols = np.zeros(int(self.track.L * self.rate)) if quiet else self.columns(audio, self.rate)
            self.lanes.append((key, label, cols))

    def draw(self, ctx, i, t):
        lane_h = self.h / len(self.lanes)
        ctx.select_font_face("Helvetica", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(min(30, lane_h * 0.22))
        for n, (key, label, cols) in enumerate(self.lanes):
            y = self.y + n * lane_h
            power = float(self.track.env[key][i]) if cols.any() else 0.0
            self.paint(ctx, 0.05 + 0.08 * power)
            rounded(ctx, self.x - 20, y + 6, self.w + 40, lane_h - 12, 18)
            ctx.fill()
            self.paint(ctx, 0.35 + 0.65 * power)
            ctx.move_to(self.x, y + lane_h * 0.3)
            ctx.show_text(label)
            self.lane(ctx, cols, self.rate, t, y + lane_h * 0.34, lane_h * 0.56)
        self.paint(ctx, 0.9)
        ctx.rectangle(self.x + self.w / 2 - 2, self.y, 4, self.h)
        ctx.fill()


class PianoRoll(Style):
    name = "Natos (MIDI)"
    height = 640
    needs_notes = True
    drum_rows = (("Kick", (35, 36)), ("Snare", (37, 38, 39, 40)), ("Hat", (42, 44, 46)))

    def __init__(self, *args):
        super().__init__(*args)
        notes = [(n, inst.is_drum) for inst in self.track.midi.instruments for n in inst.notes]
        self.drums = [n for n, is_drum in notes if is_drum]
        self.tones = [n for n, is_drum in notes if not is_drum]
        pitches = [n.pitch for n in self.tones] or [36, 48]
        self.low, self.high = min(pitches) - 1, max(max(pitches) + 1, min(pitches) + 12)
        beat = 60 / (self.track.bpm or 120)
        self.beat, self.window = beat, beat * 8  # ekrane - 2 taktai

    def draw(self, ctx, i, t):
        pps = self.w / self.window
        head = self.x + self.w * 0.3
        split = self.y + self.h * 0.34
        row_h = (split - self.y) / 3

        self.paint(ctx, 0.06)
        for rect in ((self.y, split - self.y - 10), (split + 10, self.y + self.h - split - 10)):
            rounded(ctx, self.x - 20, rect[0], self.w + 40, rect[1], 18)
            ctx.fill()
        k = math.floor((t - self.window * 0.3) / self.beat)
        while (x := head + (k * self.beat - t) * pps) < self.x + self.w:
            if x > self.x:
                self.paint(ctx, 0.22 if k % 4 == 0 else 0.09)
                ctx.rectangle(x, self.y, 2, self.h)
                ctx.fill()
            k += 1

        def block(note, y, height):
            x = head + (note.start - t) * pps
            width = max(10, (note.end - note.start) * pps - 3)
            left, right = max(x, self.x), min(x + width, self.x + self.w)
            if right - left < 4:
                return
            active = note.start <= t <= note.end + 0.05
            self.paint(ctx, 1.0 if active else 0.75 if note.start > t else 0.3)
            grow = 4 if active else 0
            rounded(ctx, left, y - grow, right - left, height + 2 * grow, 7)
            ctx.fill()

        ctx.select_font_face("Helvetica", cairo.FONT_SLANT_NORMAL, cairo.FONT_WEIGHT_BOLD)
        ctx.set_font_size(26)
        for r, (label, pitches) in enumerate(self.drum_rows):
            self.paint(ctx, 0.55)
            ctx.move_to(self.x, self.y + r * row_h + row_h * 0.62)
            ctx.show_text(label)
            for note in self.drums:
                if note.pitch in pitches:
                    block(note, self.y + r * row_h + row_h * 0.25, row_h * 0.5)
        area = self.y + self.h - split - 40
        key_h = area / (self.high - self.low + 1)
        for note in self.tones:
            block(note, split + 25 + (self.high - note.pitch) * key_h, max(10, key_h * 0.85))

        self.paint(ctx, 0.9)
        ctx.rectangle(head - 2, self.y, 4, self.h)
        ctx.fill()


class Circle(Style):
    name = "Ratas"
    height = 800

    def draw(self, ctx, i, t):
        cx, cy = self.x + self.w / 2, self.y + self.h / 2
        size = min(self.w, self.h) / 2
        inner = size * 0.55 * (1 + 0.07 * float(self.track.kick[i]))
        n = 60
        values = bands(self.track.spec[i], n)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        ctx.set_line_width(max(3, inner * math.pi / n * 0.55))
        self.paint(ctx)
        for side in (-1, 1):
            for k, v in enumerate(values):
                angle = -math.pi / 2 + side * math.pi * (k + 0.5) / n
                reach = inner + 10 + v * (size - inner - 14)
                ctx.move_to(cx + math.cos(angle) * (inner + 10), cy + math.sin(angle) * (inner + 10))
                ctx.line_to(cx + math.cos(angle) * reach, cy + math.sin(angle) * reach)
        ctx.stroke()
        if self.cover is not None:  # tavo nuotrauka rato viduryje
            ctx.save()
            ctx.arc(cx, cy, inner - 6, 0, 2 * math.pi)
            ctx.clip()
            scale = 2 * (inner - 6) / self.cover.get_width()
            ctx.translate(cx - inner + 6, cy - inner + 6)
            ctx.scale(scale, scale)
            ctx.set_source_surface(self.cover, 0, 0)
            ctx.paint()
            ctx.restore()
        self.paint(ctx)
        ctx.set_line_width(5)
        ctx.arc(cx, cy, inner, 0, 2 * math.pi)
        ctx.stroke()


@njit(cache=False)
def move_particles(pos, vel, flow_x, flow_y, speed, burst, cx, cy, x0, y0, w, h):
    rows, cols = flow_x.shape
    for p in range(pos.shape[0]):
        gx = min(cols - 1, max(0, int((pos[p, 0] - x0) / w * cols)))
        gy = min(rows - 1, max(0, int((pos[p, 1] - y0) / h * rows)))
        dx, dy = pos[p, 0] - cx, pos[p, 1] - cy
        dist = (dx * dx + dy * dy) ** 0.5 + 1.0
        vel[p, 0] = vel[p, 0] * 0.9 + flow_x[gy, gx] * speed + dx / dist * burst
        vel[p, 1] = vel[p, 1] * 0.9 + flow_y[gy, gx] * speed + dy / dist * burst
        pos[p, 0] += vel[p, 0]
        pos[p, 1] += vel[p, 1]
        if not (x0 <= pos[p, 0] < x0 + w and y0 <= pos[p, 1] < y0 + h):
            pos[p, 0] = cx + (np.random.random() - 0.5) * w * 0.5
            pos[p, 1] = cy + (np.random.random() - 0.5) * h * 0.5
            vel[p, 0] = vel[p, 1] = 0.0


class Particles(Style):
    name = "Dalelės"
    height = 900

    def __init__(self, *args):
        super().__init__(*args)
        opensimplex.seed(7)
        rng = np.random.default_rng(7)
        self.count = 700
        self.pos = rng.random((self.count, 2)) * (self.w, self.h) + (self.x, self.y)
        self.vel = np.zeros((self.count, 2))
        self.size = rng.uniform(1.5, 5.0, self.count)
        self.gx = np.linspace(0, 2.5, 24)
        self.gy = np.linspace(0, 2.5 * self.h / self.w, 24)

    def draw(self, ctx, i, t):
        noise = opensimplex.noise3array(self.gx, self.gy, np.array([t * 0.15]))[0]
        angle = noise * math.pi * 2.5
        kick = float(self.track.kick[i])
        level = float(self.track.level[i])
        move_particles(self.pos, self.vel, np.cos(angle), np.sin(angle), 0.25 + 0.8 * level, 2.6 * kick ** 3,
                       self.x + self.w / 2, self.y + self.h / 2, self.x, self.y, self.w, self.h)
        ctx.set_line_cap(cairo.LINE_CAP_ROUND)
        for p in range(self.count):
            x, y = self.pos[p]
            edge = min(x - self.x, self.x + self.w - x, y - self.y, self.y + self.h - y)
            self.paint(ctx, min(1.0, max(0.0, edge / 90)) * (0.35 + 0.65 * level))
            ctx.set_line_width(self.size[p] * (1 + 0.8 * kick))
            ctx.move_to(x - self.vel[p, 0] * 3, y - self.vel[p, 1] * 3)
            ctx.line_to(x + 0.1, y)
            ctx.stroke()


class Orbit(Style):
    """KURST orbitos: beatas kaip plokštelė - trys žiedai, kurie įsijungia po vieną."""
    name = "KURST orbitos"
    height = 1000
    needs_stems = True
    glow = 0.35
    fmt = "9x16"
    layers = (("melody", "MELODY", ("other", "vocals"), 0.56), ("bass", "808", ("bass",), 0.76),
              ("drums", "DRUMS", ("drums",), 0.965))   # paskutinis skaičius - žiedo spindulys
    TICKS = 180

    def __init__(self, *args):
        super().__init__(*args)
        self.rings = {}
        for key, _, parts, _ in self.layers:
            audio = sum(self.track.full_stems[p] for p in parts)
            self.rings[key] = level_out(Track.peaks(audio, self.TICKS), 0.03)
            if np.abs(audio).max() < 0.02:
                self.rings[key] = np.full(self.TICKS, 0.03)

    def text(self, ctx, value, x, y, size, alpha=1.0, color=None, bold=False, align="m"):
        ctx.select_font_face("Helvetica Neue", cairo.FONT_SLANT_NORMAL,
                             cairo.FONT_WEIGHT_BOLD if bold else cairo.FONT_WEIGHT_NORMAL)
        ctx.set_font_size(size)
        width = ctx.text_extents(value).x_advance
        ctx.set_source_rgba(*(color or self.ink), alpha)
        ctx.move_to(x - (width / 2 if align == "m" else width if align == "r" else 0), y)
        ctx.show_text(value)

    def draw(self, ctx, i, t):
        tr = self.track
        cx, cy = self.x + self.w / 2, self.y + self.h / 2
        if self.fmt == "16x9":
            cx = self.x + self.w * 0.64
        R = min(self.w + 60, self.h) / 2
        now = t / tr.L                       # kiek rato jau apsisukta
        top = -math.pi / 2

        for key, _, parts, radius in self.layers:
            r = R * radius
            entry = tr.entries[key]
            on = t >= entry
            power = max(float(tr.env[p][i]) for p in parts) if on else 0.0
            ctx.set_line_width(1.2)
            ctx.set_source_rgba(*self.ink, 0.10)
            ctx.arc(cx, cy, r, 0, 2 * math.pi)
            ctx.stroke()
            values = self.rings[key]
            ctx.set_line_cap(cairo.LINE_CAP_ROUND)
            width = 2 * math.pi * r / self.TICKS
            ctx.set_line_width(width * {"melody": 0.42, "bass": 0.7, "drums": 0.3}[key])
            for k in range(self.TICKS):
                part = (k + 0.5) / self.TICKS
                angle = top + 2 * math.pi * part
                near = max(0.0, 1 - abs(part - now) * 40)          # ties adata - šokteli
                length = R * 0.150 * values[k] * (1 + 0.35 * near * power)
                if part * tr.L < entry:
                    length = 2                                      # čia šis sluoksnis tyli
                    ctx.set_source_rgba(*self.ink, 0.22)
                elif part <= now:
                    ctx.set_source_rgba(*self.color, 0.8 + 0.2 * near)
                else:
                    ctx.set_source_rgba(*self.ink, 0.20 if on else 0.09)
                c, s = math.cos(angle), math.sin(angle)
                ctx.move_to(cx + c * (r - length / 2), cy + s * (r - length / 2))
                ctx.line_to(cx + c * (r + length / 2), cy + s * (r + length / 2))
                ctx.stroke()
            # naujai įsijungus per žiedą nueina banga
            since = t - entry
            if entry > 0 and 0 <= since < 0.8:
                ctx.set_line_width(5 * (1 - since / 0.8) + 0.5)
                ctx.set_source_rgba(*self.color, 1 - since / 0.8)
                ctx.arc(cx, cy, r + R * 0.12 * since, 0, 2 * math.pi)
                ctx.stroke()

        # adata
        angle = top + 2 * math.pi * now
        c, s = math.cos(angle), math.sin(angle)
        ctx.set_line_width(3)
        ctx.set_source_rgba(*self.ink, 0.9)
        ctx.move_to(cx + c * R * 0.44, cy + s * R * 0.44)
        ctx.line_to(cx + c * R * 1.05, cy + s * R * 1.05)
        ctx.stroke()
        ctx.arc(cx + c * R * 1.05, cy + s * R * 1.05, 8, 0, 2 * math.pi)
        ctx.set_source_rgba(*self.color, 1)
        ctx.fill()

        # vidurys: atgalinis skaičiavimas iki dropo, paskui BPM
        kick = float(tr.kick[i])
        coming = [(tr.entries[k], label) for k, label, _, _ in self.layers if tr.entries[k] > t]
        if coming:
            at, label = min(coming)
            beats = int(math.ceil((at - t) / (60 / (tr.bpm or 120))))
            self.text(ctx, "DROP IN" if at == tr.drop else f"{label} IN", cx, cy - R * 0.17, R * 0.07, 0.6)
            self.text(ctx, str(beats), cx, cy + R * 0.12, R * 0.34, 1, self.color, True)
        else:
            self.text(ctx, f"{tr.bpm:g}", cx, cy + R * 0.05, R * 0.23 * (1 + 0.06 * kick), 1, None, True)
            self.text(ctx, "BPM", cx, cy + R * 0.16, R * 0.065, 0.5)
            self.text(ctx, tr.key, cx, cy + R * 0.27, R * 0.065, 1, self.color, True)

        # legenda su samplų pavadinimais
        height = ctx.get_target().get_height()
        left = self.x - 30
        row = {"9x16": 1480, "16x9": height - 190, "1x1": height - 170}[self.fmt]
        for n, (key, label, _, _) in enumerate(reversed(self.layers)):
            y = row + n * 50
            on = t >= tr.entries[key]
            ctx.new_path()  # kad nuo teksto nenusidriektų linija
            ctx.arc(left + 11, y - 9, 9, 0, 2 * math.pi)
            ctx.set_line_width(2)
            ctx.set_source_rgba(*(self.color if on else self.ink), 1 if on else 0.3)
            if on:
                ctx.fill()
            else:
                ctx.stroke()
            self.text(ctx, label, left + 36, y, 28, 1 if on else 0.35, None, True, "l")
            credit = (self.credits.get(key) or "").strip()
            if credit:
                self.text(ctx, credit[:34], left + 180, y, 28, 0.6 if on else 0.25, None, False, "l")


STYLES = {
    "orbit": Orbit, "waveform": Waveform, "bars": Bars, "live": Live, "spectrum": Spectrum, "circle": Circle,
    "mirror": Mirror, "led": Led, "particles": Particles, "stems": Stems, "pianoroll": PianoRoll,
}
