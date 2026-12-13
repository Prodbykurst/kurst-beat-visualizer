#!/usr/bin/env python3
"""
engine.py - sudeda kadrą (fonas + vizualas + švytėjimas + tekstai) ir užkoduoja MP4.

Galima naudoti ir iš terminalo:
  .venv/bin/python engine.py track.mp3 --style stems --out output/beat.mp4
"""
import argparse, os, shutil, subprocess, tempfile

import cairo
import cv2
import numpy as np
from numba import njit, prange
from PIL import Image, ImageDraw, ImageFont, ImageOps
from tqdm import tqdm

from analysis import BASE_DIR, FPS, RenderError, Track
from backgrounds import BACKGROUNDS, load_picture, make_background
from styles import STYLES

FONT = os.path.join(BASE_DIR, "SpaceGrotesk-Medium.ttf")
FORMATS = {"9x16": (1080, 1920), "16x9": (1920, 1080), "1x1": (1080, 1080)}
MARGIN = 80


def rgb(color):
    c = (color or "").lstrip("#")
    if len(c) != 6 or any(ch not in "0123456789abcdefABCDEF" for ch in c):
        raise RenderError(f"Bloga spalva: {color}")
    return tuple(int(c[i:i + 2], 16) / 255 for i in (0, 2, 4))


@njit(parallel=True, cache=False)
def compose(bg, layer, glow, vignette, grain, strength, out):
    """layer - cairo BGRA (jau padaugintas iš alpha), glow - sulietas jo variantas."""
    for y in prange(out.shape[0]):
        for x in range(out.shape[1]):
            keep = 255 - int(layer[y, x, 3])
            shade = int(vignette[y, x])
            noise = int(grain[y, x])
            for c in range(3):
                src = 2 - c  # BGR -> RGB
                v = (int(bg[y, x, c]) * shade >> 8) * keep // 255 + int(layer[y, x, src])
                v += (int(glow[y, x, src]) * keep // 255) * strength >> 8  # švyti tik aplink formas
                v += noise
                out[y, x, c] = min(255, max(0, v))


def text_layer(W, H, items, color=(255, 255, 255), shadow=True):
    """items: (tekstas, x, y, dydis, lygiavimas 'l'|'r'|'m') -> permatomas sluoksnis (Pillow)."""
    image = Image.new("RGBA", (W, H), (0, 0, 0, 0))
    draw = ImageDraw.Draw(image)
    for value, x, y, size, align in items:
        font = ImageFont.truetype(FONT, size)
        width = draw.textlength(value, font=font)
        left = x if align == "l" else x - width if align == "r" else x - width / 2
        if shadow:
            draw.text((left + 2, y + 2), value, font=font, fill=(0, 0, 0, 150))
        draw.text((left, y), value, font=font, fill=color + (255,))
    box = image.getbbox()
    if not box:
        return None
    return np.asarray(image.crop(box)).astype(np.float32), box


def stamp(frame, layer, opacity=1.0):
    if layer is None or opacity <= 0:
        return
    pixels, (x0, y0, x1, y1) = layer
    alpha = pixels[..., 3:] / 255 * opacity
    region = frame[y0:y1, x0:x1]
    region[:] = (region * (1 - alpha) + pixels[..., :3] * alpha).astype(np.uint8)


def round_cover(path, size=800):
    """Nuotrauka -> cairo paviršius rato viduriui."""
    picture = ImageOps.fit(load_picture(path), (size, size), Image.LANCZOS).convert("RGBA")
    data = np.array(picture)[..., [2, 1, 0, 3]].copy()
    return cairo.ImageSurface.create_for_data(memoryview(data), cairo.FORMAT_ARGB32, size, size)


class Scene:
    """Viskas, ko reikia bet kuriam kadrui nupiešti. Naudoja ir renderis, ir gyva peržiūra."""

    def __init__(self, track, style="waveform", fmt="9x16", background="nebula", image=None,
                 title="", code="", hook="", accent="#FFFFFF", bg="#0B0B0B", pulse=True, grain=6,
                 credits=None, look="light"):
        if style not in STYLES:
            raise RenderError(f"Nežinomas stilius: {style}")
        if fmt not in FORMATS:
            raise RenderError(f"Nežinomas formatas: {fmt}")
        if background == "image" and not image:
            raise RenderError("Pasirinkai fono nuotrauką, bet jos neįkėlei.")
        self.track, self.pulse = track, pulse
        self.W, self.H = W, H = FORMATS[fmt]
        color, base = rgb(accent), rgb(bg)
        # "light" ir "dark" - švari išvaizda: lygus fonas, be grūdėtumo, švytėjimo ir trinksėjimo
        self.clean = look != "fx"
        photo = background == "image" and bool(image)
        bright = self.clean and not photo and (0.299 * base[0] + 0.587 * base[1] + 0.114 * base[2]) > 0.5
        ink = (0.09, 0.08, 0.12) if bright else (1.0, 1.0, 1.0)
        if bright and min(color) > 0.85:  # balta ant balto nesimatytų
            color = ink
        self.text_style = {"color": tuple(int(c * 255) for c in ink), "shadow": not self.clean}
        if self.clean:
            grain = 0

        lines = [s.strip() for s in hook.split("|") if s.strip()]
        height = STYLES[style].height
        if fmt != "9x16":
            height = min(height, 520)
        width = W - 2 * MARGIN
        top = (H - height) // 2
        if fmt != "9x16" and lines:
            top += 90
        if style == "orbit":
            height, top = {"9x16": (1000, 400), "16x9": (940, 70), "1x1": (680, 160)}[fmt]

        try:
            cover = round_cover(image) if image and style == "circle" else None
            if self.clean and not photo:
                background = "flat"
            elif background not in BACKGROUNDS:
                background = "solid"
            self.background = make_background(background, W, H, base, color, image)
        except (OSError, ValueError):
            raise RenderError("Nepavyko atidaryti nuotraukos.")
        self.visual = STYLES[style](track, (MARGIN, top, width, height), color, cover)
        self.visual.credits = credits or {}
        self.visual.ink = ink
        self.visual.fmt = fmt
        if self.clean:
            self.visual.glow = 0.0

        self.layer = np.zeros((H, W, 4), dtype=np.uint8)
        self.surface = cairo.ImageSurface.create_for_data(memoryview(self.layer), cairo.FORMAT_ARGB32, W, H)

        info = " / ".join(x for x in (f"{track.bpm:g} BPM" if track.bpm else "", track.key) if x)
        if style == "orbit":  # viršuje vardas ir kodas, legendą piešia pats stilius
            y_top = {"9x16": 250, "16x9": 60, "1x1": 50}[fmt]
            left, right = MARGIN - 30, W - MARGIN + 30
            self.static = text_layer(W, H, [(title.lstrip("/ ").strip(), left, y_top, 72, "l"),
                                            (code, right, y_top + 26, 34, "r")], **self.text_style)
            self.clock = (right, {"9x16": 1550, "16x9": H - 90, "1x1": H - 80}[fmt], 34, "r")
        else:
            y_top, y_bot = max(30, top - 110), min(H - 60, top + height + 55)
            self.static = text_layer(W, H, [(title, MARGIN, y_top, 40, "l"), (code, W - MARGIN, y_top, 40, "r"),
                                            (info, W - MARGIN, y_bot, 40, "r")], **self.text_style)
            self.clock = (MARGIN, y_bot, 40, "l")
        self.hook = None
        self.hide_title = bool(lines) and style == "orbit" and fmt == "1x1"
        if lines:
            size = min(84, int(width / (max(map(len, lines)) * 0.6)))
            step = int(size * 1.25)
            first = max(30, y_top - 70 - step * len(lines))
            x, align = W / 2, "m"
            if style == "orbit":
                size = min(64, size)
                step = int(size * 1.25)
                first = 60 if fmt != "16x9" else H // 2 - step * len(lines) // 2
                if fmt == "1x1":
                    first = 20
                if fmt == "16x9":
                    x, align = MARGIN - 30, "l"
            self.hook = text_layer(W, H, [(s, x, first + n * step, size, align) for n, s in enumerate(lines)],
                                   **self.text_style)
        self.timers = {}

        y, x = np.mgrid[0:H, 0:W].astype(np.float32)
        r = ((x - W / 2) / (W * 0.75)) ** 2 + ((y - H / 2) / (H * 0.7)) ** 2
        self.vignette = np.clip(256 * (1 - (0 if self.clean else 0.6) * r), 60, 256).astype(np.uint16)
        rng = np.random.default_rng(1)
        self.grain = [rng.integers(-grain, grain + 1, (H, W), dtype=np.int8) for _ in range(6)] \
            if grain else [np.zeros((H, W), dtype=np.int8)]

    def frame(self, i):
        i = min(i, self.track.frames - 1)
        t = i / FPS
        kick = float(self.track.kick[i]) if self.pulse and not self.clean else 0.0
        background = self.background.frame(t, float(self.track.level[i]), kick)

        self.layer[:] = 0
        self.surface.mark_dirty()
        ctx = cairo.Context(self.surface)
        self.visual.draw(ctx, i, t)
        self.surface.flush()

        small = cv2.resize(self.layer, (self.W // 4, self.H // 4), interpolation=cv2.INTER_AREA)
        glow = cv2.GaussianBlur(small, (0, 0), 7)
        glow = cv2.resize(glow, (self.W, self.H), interpolation=cv2.INTER_LINEAR)

        out = np.empty((self.H, self.W, 3), dtype=np.uint8)
        compose(background, self.layer, glow, self.vignette, self.grain[i % len(self.grain)],
                int(256 * self.visual.glow), out)

        # dropas: blyksnis ir stiprus smūgis į priekį
        drop = self.track.drop
        impact = float(np.exp(-(t - drop) * 7)) if drop is not None and t >= drop - 0.5 / FPS else 0.0
        if impact > 0.03:
            flash = (0.18 if self.clean else 0.55) * impact
            tint = np.empty_like(out)
            tint[:] = (np.array(self.visual.color) * 255).astype(np.uint8) if self.clean else 255
            out = cv2.addWeighted(out, 1 - flash, tint, flash, 0)

        if kick > 0.05 or (impact > 0.03 and not self.clean):  # visas vizualas trupučiuką "trenkia" į priekį
            matrix = cv2.getRotationMatrix2D((self.W / 2, self.H / 2), 0, 1 + 0.012 * kick + 0.06 * impact)
            out = cv2.warpAffine(out, matrix, (self.W, self.H), borderMode=cv2.BORDER_REFLECT)

        if not (self.hide_title and t < 3.3):
            stamp(out, self.static)
        second = int(t)
        if second not in self.timers:
            clock = f"{second // 60:02d}:{second % 60:02d} / {self.track.L // 60:02d}:{self.track.L % 60:02d}"
            self.timers[second] = text_layer(self.W, self.H, [(clock, *self.clock)], **self.text_style)
        stamp(out, self.timers[second])
        stamp(out, self.hook, min(1, t / 0.3) if t < 3 else 1 - (t - 3) / 0.3)
        return out

    def close(self):
        self.background.close()


def render(audio, out, style="orbit", fmt="9x16", background="nebula", image=None, midi=None,
           title="", code="", bpm="", key="", hook="", start=None, length=30, accent="#FFFFFF",
           bg="#0B0B0B", pulse=True, grain=6, use_stems=True, normalize=False, buildup=0,
           credit_melody="", credit_bass="", credit_drums="", look="light",
           on_progress=lambda percent: None, on_start=lambda seconds: None):
    if not shutil.which("ffmpeg"):
        raise RenderError("Nerastas ffmpeg. Įdiek: brew install ffmpeg-full")
    if style not in STYLES:
        raise RenderError(f"Nežinomas stilius: {style}")
    track = Track(audio, start=start, length=length, bpm=bpm, key=key,
                  use_stems=use_stems or STYLES[style].needs_stems, normalize=normalize, midi_path=midi,
                  buildup=buildup,
                  need_notes=STYLES[style].needs_notes, on_progress=on_progress)
    on_start(track.start)
    scene = Scene(track, style=style, fmt=fmt, background=background, image=image, title=title,
                  code=code, hook=hook, accent=accent, bg=bg, pulse=pulse, grain=grain,
                  credits={"melody": credit_melody, "bass": credit_bass, "drums": credit_drums}, look=look)
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    try:
        with tempfile.TemporaryDirectory(prefix="viz_") as tmp, tempfile.TemporaryFile() as errors:
            wav = os.path.join(tmp, "audio.wav")
            track.write_wav(wav)
            encoder = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
                 "-s", f"{scene.W}x{scene.H}", "-r", str(FPS), "-i", "-", "-i", wav,
                 "-c:v", "libx264", "-crf", "18", "-maxrate", "12M", "-bufsize", "24M",
                 "-preset", "medium", "-pix_fmt", "yuv420p", "-c:a", "aac", "-b:a", "256k",
                 "-movflags", "+faststart", "-t", str(track.L), out],
                stdin=subprocess.PIPE, stderr=errors)
            try:
                for i in tqdm(range(track.frames), desc=STYLES[style].name, unit="kadr"):
                    encoder.stdin.write(scene.frame(i).tobytes())
                    on_progress(18 + int(81 * (i + 1) / track.frames))
                encoder.stdin.close()
            except BrokenPipeError:
                pass
            except BaseException:
                encoder.kill()
                raise
            if encoder.wait() != 0:
                errors.seek(0)
                raise RenderError("\n".join(errors.read().decode("utf-8", "replace").splitlines()[-8:]))
    finally:
        scene.close()
    if STYLES[style].needs_notes and not midi:
        track.midi.write(os.path.splitext(out)[0] + ".mid")  # natos, kurias programa "išgirdo"
    on_progress(100)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="Beat visualizer")
    ap.add_argument("audio")
    ap.add_argument("--out", default="output/video.mp4")
    ap.add_argument("--style", default="waveform", choices=STYLES)
    ap.add_argument("--fmt", default="9x16", choices=FORMATS)
    ap.add_argument("--background", default="nebula", choices=BACKGROUNDS)
    ap.add_argument("--image")
    ap.add_argument("--midi")
    ap.add_argument("--title", default="")
    ap.add_argument("--code", default="")
    ap.add_argument("--hook", default="")
    ap.add_argument("--start", type=float, help="nenurodžius - parenkama automatiškai")
    ap.add_argument("--length", type=int, default=30)
    ap.add_argument("--accent", default="#FF4B2B")
    ap.add_argument("--bg", default="#000000")
    ap.add_argument("--look", default="dark", choices=["light", "dark", "fx"])
    ap.add_argument("--buildup", type=int, default=0, help="taktai tarp įsijungimų (0 = išjungta)")
    a = vars(ap.parse_args())
    print("Paruošta:", render(a.pop("audio"), a.pop("out"), **a))
