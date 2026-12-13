#!/usr/bin/env python3
"""
preview.py - gyva peržiūra su garsu (pygame), kad nereikėtų laukti viso renderio.

  .venv/bin/python preview.py track.mp3

Klavišai:  ← →  keisti stilių   |  B  keisti foną  |  tarpas  pauzė  |  Esc  uždaryti
"""
import argparse, os, tempfile

os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
import pygame

from analysis import Track, transcribe
from engine import FORMATS, Scene
from styles import STYLES


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("audio")
    ap.add_argument("--style", default="waveform", choices=STYLES)
    ap.add_argument("--fmt", default="9x16", choices=FORMATS)
    ap.add_argument("--background", default="nebula")
    ap.add_argument("--image")
    ap.add_argument("--midi")
    ap.add_argument("--title", default="")
    ap.add_argument("--code", default="")
    ap.add_argument("--hook", default="")
    ap.add_argument("--bpm", default="")
    ap.add_argument("--key", default="")
    ap.add_argument("--start", type=float)
    ap.add_argument("--length", type=int, default=30)
    ap.add_argument("--accent", default="#FFFFFF")
    ap.add_argument("--bg", default="#0B0B0B")
    ap.add_argument("--buildup", type=int, default=0)
    ap.add_argument("--credit_melody", default="")
    ap.add_argument("--credit_bass", default="")
    ap.add_argument("--credit_drums", default="")
    ap.add_argument("--look", default="light")
    a = ap.parse_args()

    print("Ruošiama peržiūra...")
    track = Track(a.audio, start=a.start, length=a.length, bpm=a.bpm, key=a.key, midi_path=a.midi,
                  buildup=a.buildup)
    names = list(STYLES)
    backgrounds = ["nebula", "solid"] + (["image"] if a.image else [])
    style = names.index(a.style)
    background = backgrounds.index(a.background) if a.background in backgrounds else 0

    def build():
        if STYLES[names[style]].needs_notes and track.midi is None:
            track.midi = transcribe(track.stems, track.bpm)
        return Scene(track, style=names[style], fmt=a.fmt, background=backgrounds[background],
                     image=a.image, title=a.title, code=a.code, hook=a.hook, accent=a.accent, bg=a.bg,
                     credits={"melody": a.credit_melody, "bass": a.credit_bass, "drums": a.credit_drums}, look=a.look)

    W, H = FORMATS[a.fmt]
    scale = min(850 / H, 1300 / W)
    size = (int(W * scale), int(H * scale))

    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "audio.wav")
        track.write_wav(wav)
        pygame.mixer.init(frequency=44100)
        pygame.display.init()
        screen = pygame.display.set_mode(size)
        scene = build()
        pygame.mixer.music.load(wav)
        pygame.mixer.music.play(-1)
        clock = pygame.time.Clock()
        paused, running = False, True
        while running:
            change = False
            for event in pygame.event.get():
                if event.type == pygame.QUIT or (event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE):
                    running = False
                elif event.type == pygame.KEYDOWN:
                    if event.key in (pygame.K_LEFT, pygame.K_RIGHT):
                        style = (style + (1 if event.key == pygame.K_RIGHT else -1)) % len(names)
                        change = True
                    elif event.key == pygame.K_b:
                        background = (background + 1) % len(backgrounds)
                        change = True
                    elif event.key == pygame.K_SPACE:
                        paused = not paused
                        (pygame.mixer.music.pause if paused else pygame.mixer.music.unpause)()
            if change:
                scene.close()
                scene = build()
            seconds = (max(0, pygame.mixer.music.get_pos()) / 1000) % track.L
            frame = scene.frame(int(seconds * 30))
            surface = pygame.image.frombuffer(frame.tobytes(), (W, H), "RGB")
            screen.blit(pygame.transform.smoothscale(surface, size), (0, 0))
            pygame.display.set_caption(f"{STYLES[names[style]].name}   (← → stilius, B fonas, tarpas pauzė)")
            pygame.display.flip()
            clock.tick(30)
        scene.close()
        pygame.quit()


if __name__ == "__main__":
    main()
