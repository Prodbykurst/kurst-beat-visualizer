# KURST Beat Visualizer

Įkeli beatą, pasirenki stilių ir gauni video, paruoštą Instagram Reels, TikTok ar YouTube.
Parašyta su Python.

## Ką moka

- **KURST orbitos**: trys žiedai (melodija, 808, būgnai), kurie įsijungia po vieną
- dar 10 stilių: waveform, stulpeliai, gyva banga, spektras, ratas, veidrodis, LED, dalelės, instrumentai, natos (MIDI)
- formatai 9:16, 16:9 ir 1:1
- pati nustato BPM, tonaciją ir randa, kur groja visas beatas
- gyva peržiūra su garsu

## Paleidimas (macOS)

Reikia [Homebrew](https://brew.sh) ir Python 3.9 ar naujesnio.

```bash
git clone https://github.com/kristupasjaponas/kurst-beat-visualizer.git
```

```bash
cd kurst-beat-visualizer
```

```bash
./Paleisti.command
```

Pirmą kartą bibliotekos diegiamos kelias minutes (užima apie 800 MB), o instrumentų atskyrimo modelis (apie 80 MB) parsisiunčia per pirmą renderį. Tada naršyklėje atsidaro `http://127.0.0.1:8765`. Programa veikia tik tavo kompiuteryje.

## Šriftas

[Space Grotesk](https://github.com/floriankarsten/space-grotesk) (SIL Open Font License 1.1).
