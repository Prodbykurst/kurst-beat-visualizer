"""
analysis.py - viskas, ką programa "išgirsta" beate.

librosa     - BPM, tonacija, dūžiai, natos
pyloudnorm  - garsumo suvienodinimas
soundfile   - garso skaitymas ir rašymas
scipy       - filtrai ir dažnių spektras
numba       - greitas glodinimas
demucs      - instrumentų atskyrimas
pretty_midi - natos (MIDI) skaitymas ir rašymas
mido        - tempas iš tavo MIDI failo
"""
import hashlib, os, subprocess, tempfile

import librosa
import mido
import numpy as np
import pretty_midi
import pyloudnorm
import soundfile as sf
from numba import njit
from scipy import signal

SR = 44100
FPS = 30
HOP = SR // FPS
BANDS = 64
STEMS = ("drums", "bass", "other", "vocals")
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
CACHE = os.path.join(BASE_DIR, ".cache", "stems")
NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]


class RenderError(Exception):
    pass


def decode(path):
    """Bet koks garso/video failas -> (n, 2) float32, 44.1 kHz."""
    with tempfile.TemporaryDirectory() as tmp:
        wav = os.path.join(tmp, "a.wav")
        r = subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", path, "-vn",
                            "-ar", str(SR), "-ac", "2", "-c:a", "pcm_f32le", wav],
                           stderr=subprocess.PIPE)
        if r.returncode != 0:
            raise RenderError("Nepavyko perskaityti garso failo. Ar tai tikrai mp3/wav?")
        audio, _ = sf.read(wav, dtype="float32", always_2d=True)
    return audio


def detect_bpm(mono):
    tempo = float(np.atleast_1d(librosa.beat.beat_track(y=mono, sr=SR)[0])[0])
    if tempo <= 0:
        return 0.0
    while tempo < 90:
        tempo *= 2
    while tempo > 180:
        tempo /= 2
    return float(round(tempo)) if abs(tempo - round(tempo)) < 0.7 else round(tempo, 1)


def detect_key(mono):
    """Tonacija pagal Krumhansl profilius. Tai spėjimas - patikrink ausimi."""
    chroma = librosa.feature.chroma_cqt(y=librosa.effects.harmonic(mono), sr=SR).mean(axis=1)
    major = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
    minor = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])
    scores = [(np.corrcoef(chroma, np.roll(profile, i))[0, 1], f"{NOTE_NAMES[i]} {mode}")
              for mode, profile in (("MAJ", major), ("MIN", minor)) for i in range(12)]
    return max(scores)[1]


def quick_info(path):
    """BPM ir tonacija formos laukams užpildyti."""
    mono = decode(path)[: SR * 90].mean(axis=1)
    return {"bpm": detect_bpm(mono), "key": detect_key(mono)}


@njit(cache=False)
def smooth(values, attack, release):
    """Greitai kyla, lėtai krenta - taip judesys atrodo natūraliai. values: (kadrai, juostos)."""
    out = np.empty_like(values)
    out[0] = values[0]
    for i in range(1, values.shape[0]):
        for j in range(values.shape[1]):
            k = attack if values[i, j] > out[i - 1, j] else release
            out[i, j] = out[i - 1, j] + k * (values[i, j] - out[i - 1, j])
    return out


def band_filter(x, low=None, high=None):
    if low and high:
        sos = signal.butter(4, [low, high], "bandpass", fs=SR, output="sos")
    elif low:
        sos = signal.butter(4, low, "highpass", fs=SR, output="sos")
    else:
        sos = signal.butter(4, high, "lowpass", fs=SR, output="sos")
    return signal.sosfilt(sos, x).astype(np.float32)


def envelope(x, frames):
    """Garsumas kiekvienam video kadrui, 0..1."""
    padded = np.zeros(frames * HOP, dtype=np.float32)
    padded[: min(len(x), len(padded))] = x[: len(padded)]
    rms = np.sqrt((padded.reshape(frames, HOP) ** 2).mean(axis=1))
    top = max(np.percentile(rms, 98), 0.02)
    return smooth(np.clip(rms / top, 0, 1)[:, None], 0.8, 0.25)[:, 0]


def spectrum(mono, frames):
    nfft = 4096
    _, _, z = signal.stft(mono, fs=SR, nperseg=nfft, noverlap=nfft - HOP)
    mag = np.abs(z).T  # (kadrai, dažniai)
    freqs = np.linspace(0, SR / 2, mag.shape[1])
    edges = np.geomspace(35, 14000, BANDS + 1)
    out = np.zeros((len(mag), BANDS), dtype=np.float64)
    for b in range(BANDS):
        inside = (freqs >= edges[b]) & (freqs < edges[b + 1])
        if inside.any():
            out[:, b] = mag[:, inside].max(axis=1)
        else:
            centre = np.sqrt(edges[b] * edges[b + 1])
            lo = int(centre / (SR / nfft))
            part = centre / (SR / nfft) - lo
            out[:, b] = mag[:, lo] * (1 - part) + mag[:, lo + 1] * part
    db = 20 * np.log10(out + 1e-9)
    db += 3.0 * np.log2(np.sqrt(edges[:-1] * edges[1:]) / 1000)  # pakeliam aukštus dažnius
    level = np.clip((db - np.percentile(db, 99.5) + 42) / 42, 0, 1) ** 1.4
    level = smooth(level, 0.75, 0.22)
    if len(level) < frames:
        level = np.pad(level, ((0, frames - len(level)), (0, 0)))
    return level[:frames].astype(np.float32)


def separate(clip, on_progress):
    """Demucs: būgnai, bosas, melodija, vokalas. Rezultatas įsimenamas."""
    os.makedirs(CACHE, exist_ok=True)
    cached = os.path.join(CACHE, hashlib.sha1(b"stereo" + clip.tobytes()).hexdigest() + ".npz")
    if os.path.isfile(cached):
        data = np.load(cached)
        return {name: data[name].astype(np.float32) for name in STEMS}

    import torch  # importuojama tik kai reikia, nes užtrunka
    from demucs.apply import apply_model
    from demucs.pretrained import get_model

    on_progress(5)
    model = get_model("htdemucs")
    x = torch.from_numpy(clip.T.copy())
    ref = x.mean(0)
    mean, std = ref.mean(), ref.std() + 1e-8
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    with torch.no_grad():
        out = apply_model(model, ((x - mean) / std)[None], device=device, progress=False)[0]
    out = (out * std + mean).cpu().numpy()
    stems = {name: out[model.sources.index(name)].T.astype(np.float32) for name in STEMS}  # (n, 2)
    np.savez(cached, **{k: v.astype(np.float16) for k, v in stems.items()})
    return stems


def fake_stems(mono):
    """Kai Demucs išjungtas - apytikslis suskirstymas filtrais."""
    return {"drums": librosa.effects.percussive(mono), "bass": band_filter(mono, high=160),
            "other": band_filter(mono, 160, 5000), "vocals": band_filter(mono, 300, 3400)}


def onsets(x):
    if np.abs(x).max() < 0.01:
        return np.array([])
    return librosa.onset.onset_detect(y=x, sr=SR, units="time", backtrack=False, delta=0.12)


def transcribe(stems, bpm):
    """Apytikslės natos iš atskirtų takelių: kick, snare, hat ir bosas."""
    midi = pretty_midi.PrettyMIDI(initial_tempo=bpm or 120)
    drums = pretty_midi.Instrument(program=0, is_drum=True, name="Drums")
    parts = ((36, band_filter(stems["drums"], high=150)),
             (38, band_filter(stems["drums"], 200, 2500)),
             (42, band_filter(stems["drums"], low=6000)))
    for pitch, audio in parts:
        loud = max(np.abs(audio).max(), 1e-6)
        for t in onsets(audio):
            i = int(t * SR)
            hit = np.abs(audio[i: i + SR // 20]).max() if i < len(audio) else 0
            if hit > 0.2 * loud:
                drums.notes.append(pretty_midi.Note(100, pitch, float(t), float(t) + 0.08))

    bass = pretty_midi.Instrument(program=38, name="Bass")
    low = librosa.resample(stems["bass"], orig_sr=SR, target_sr=11025)
    f0, voiced, _ = librosa.pyin(low, fmin=30, fmax=300, sr=11025, frame_length=2048, hop_length=256)
    rms = librosa.feature.rms(y=low, frame_length=2048, hop_length=256)[0]
    step = 256 / 11025
    current, begin = None, 0
    for i in range(len(f0) + 1):
        note = None
        if i < len(f0) and voiced[i] and rms[i] > 0.15 * rms.max():
            note = int(round(librosa.hz_to_midi(f0[i])))
        if note != current:
            if current is not None and (i - begin) * step > 0.09:
                bass.notes.append(pretty_midi.Note(90, current, begin * step, i * step))
            current, begin = note, i
    midi.instruments += [drums, bass]
    return midi


def load_midi(path, start, length):
    """Tavo MIDI failas: natos per pretty_midi, tempas per mido."""
    try:
        midi = pretty_midi.PrettyMIDI(path)
        tempo = next((mido.tempo2bpm(m.tempo) for track in mido.MidiFile(path).tracks
                      for m in track if m.type == "set_tempo"), 0)
    except Exception:
        raise RenderError("Nepavyko perskaityti MIDI failo.")
    for inst in midi.instruments:
        kept = []
        for n in inst.notes:
            if n.end > start and n.start < start + length:
                kept.append(pretty_midi.Note(n.velocity, n.pitch, max(0, n.start - start), n.end - start))
        inst.notes = kept
    return midi, tempo


# trys sluoksniai, kurie įsijungia po vieną
GROUPS = (("melody", ("other", "vocals")), ("bass", ("bass",)), ("drums", ("drums",)))


def ramp(n, at):
    """0 iki momento `at` (s), tada per 15 ms pakyla iki 1."""
    return np.clip((np.arange(n) / SR - at) / 0.015, 0, 1).astype(np.float32)[:, None]


def find_full_start(full, bpm, length, on_progress):
    """Pirma vieta (ties dūžiu), nuo kurios groja ir būgnai, ir 808."""
    audio = full[: SR * 240]
    stems = separate(audio, on_progress)
    drums, bass = (stems[name].mean(axis=1) for name in ("drums", "bass"))
    beats = librosa.beat.beat_track(y=drums, sr=SR, bpm=bpm or None, units="time", trim=False)[1]
    beats = beats[beats <= len(audio) / SR - length]  # kad tilptų visas gabalas
    if len(beats) == 0:
        return 0.0
    beat = 60 / (bpm or 120)

    def loudness(x, t):
        part = x[int(t * SR): int((t + beat) * SR)]
        return float(np.sqrt(np.mean(part ** 2))) if len(part) else 0.0

    grid = beats[0] + beat * np.arange(int((len(audio) / SR - beats[0]) / beat))
    playing = np.ones(len(grid), dtype=bool)
    for stem in (drums, bass):
        level = np.array([loudness(stem, t) for t in grid])
        playing &= level > 0.3 * np.percentile(level, 80)

    # kiek iš artimiausių 4 taktų groja viskas
    score = np.array([playing[k: k + 16].mean() if k < len(playing) else 0 for k in range(len(beats))])
    good = [k for k in range(len(beats)) if playing[k] and score[k] >= 0.7]
    best = good[0] if good else int(np.argmax(score))
    return max(0.0, float(grid[best]) - 0.02)


def build_up(clip, stems, bpm, bars, length, aligned=False):
    """„Beatas susirenka“: pirma melodija, tada 808, tada būgnai. Po dropo - originalas."""
    layers = {name: sum(stems[s] for s in parts) for name, parts in GROUPS}
    loud = {name: float(np.sqrt(np.mean(x ** 2))) for name, x in layers.items()}
    present = [name for name, _ in GROUPS if loud[name] > 0.08 * max(loud.values())]
    if len(present) < 2:
        raise RenderError("Šiame gabale girdėti tik vienas sluoksnis - nėra ko surinkti. "
                          "Pasirink kitą pradžią arba išjunk „Beatas susirenka“.")
    bar = 4 * 60 / (bpm or 120)
    step = bars * bar
    while step * (len(present) - 1) > 0.65 * length and step > bar * 1.5:
        step /= 2
    if step * (len(present) - 1) > 0.8 * length:
        raise RenderError("Per trumpas gabalas „susirinkimui“ - padidink ilgį (bent 15 s).")

    beats = librosa.beat.beat_track(y=stems["drums"].mean(axis=1), sr=SR, bpm=bpm or 120, units="time")[1]
    offset = float(beats[0]) if not aligned and len(beats) and beats[0] < bar else 0.0
    entries = {name: 0.0 for name, _ in GROUPS}
    for k, name in enumerate(present[1:], 1):
        entries[name] = offset + k * step
    drop = entries[present[-1]]

    mix = sum(layers[name] * (ramp(len(clip), entries[name]) if entries[name] else 1.0) for name in present)
    full = ramp(len(clip), drop)
    audio = (mix * (1 - full) + clip * full).astype(np.float32)
    gated = {s: stems[s] * (ramp(len(clip), entries[name]) if entries[name] else 1.0)
             for name, parts in GROUPS for s in parts}
    return audio, gated, entries, drop


class Track:
    """Paruoštas beato gabalas su visais duomenimis kiekvienam kadrui."""

    def __init__(self, path, start=None, length=30, bpm="", key="", use_stems=True,
                 normalize=False, midi_path=None, need_notes=False, buildup=0,
                 on_progress=lambda p: None):
        full = decode(path)
        whole = full[: SR * 90].mean(axis=1)
        midi_tempo = load_midi(midi_path, 0, 10 ** 6)[1] if midi_path else 0
        try:
            self.bpm = float(bpm) if str(bpm).strip() else 0.0
        except ValueError:
            raise RenderError("BPM turi būti skaičius.")
        if not self.bpm:
            self.bpm = round(midi_tempo, 1) if midi_tempo else detect_bpm(whole)

        # start=None - programa pati randa, kur groja visas beatas
        auto = start is None
        if auto:
            wanted = int(length) if length > 0 else 0
            fits = wanted and len(full) / SR > wanted + 1
            auto = bool(fits and (use_stems or buildup))
            start = find_full_start(full, self.bpm, wanted, on_progress) if auto else 0.0
        self.start = float(start)

        total = len(full) / SR - start
        self.L = int(total) if length <= 0 else min(int(length), int(total))
        if self.L < 1:
            raise RenderError("Pradžia yra už garso pabaigos (arba garsas trumpesnis nei 1 s).")
        first = int(start * SR)
        clip = full[first: first + self.L * SR].copy()
        self.frames = self.L * FPS
        on_progress(2)

        if normalize:  # -14 LUFS: toks garsumas, kokį naudoja YouTube
            loudness = pyloudnorm.Meter(SR).integrated_loudness(clip) if self.L >= 1 else -14
            if np.isfinite(loudness):
                gain = 10 ** ((-14 - loudness) / 20)
                gain = min(gain, 0.89 / max(np.abs(clip).max(), 1e-6))  # be iškraipymų
                clip *= gain
        fade = min(int(0.5 * SR), len(clip) // 4)
        clip[-fade:] *= np.linspace(1, 0, fade, dtype=np.float32)[:, None]
        midi = load_midi(midi_path, start, self.L)[0] if midi_path else None
        self.key = key.strip() or detect_key(whole)
        on_progress(4)

        self.entries, self.drop = {name: 0.0 for name, _ in GROUPS}, None
        if use_stems or buildup:
            stereo = separate(clip, on_progress)
            self.full_stems = {k: v.mean(axis=1) for k, v in stereo.items()}
            if buildup:
                clip, stereo, self.entries, self.drop = build_up(clip, stereo, self.bpm, buildup, self.L, auto)
            self.stems = {k: v.mean(axis=1).astype(np.float32) for k, v in stereo.items()}
        else:
            self.stems = self.full_stems = fake_stems(clip.mean(axis=1))
        self.audio = clip
        self.mono = clip.mean(axis=1)
        on_progress(14)

        self.spec = spectrum(self.mono, self.frames)
        self.level = envelope(self.mono, self.frames)
        self.env = {name: envelope(self.stems[name], self.frames) for name in STEMS}

        # "smūgis": staigus šuoliukas ties kiekvienu kick'u, paskui gęsta
        hits = onsets(band_filter(self.stems["drums"], high=150))
        if len(hits) < 2 and self.bpm:
            hits = np.arange(0, self.L, 60 / self.bpm)
        times = np.arange(self.frames) / FPS
        self.kick = np.zeros(self.frames, dtype=np.float32)
        for t in hits:
            after = times >= t - 0.5 / FPS
            self.kick[after] = np.maximum(self.kick[after], np.exp(-np.maximum(times[after] - t, 0) * 9))

        self.midi = midi
        if self.midi is None and need_notes:
            self.midi = transcribe(self.stems, self.bpm)
        on_progress(18)

    def write_wav(self, path):
        sf.write(path, self.audio, SR, subtype="PCM_24")

    @staticmethod
    def peaks(x, bins):
        """Waveform viršūnės, suskirstytos į `bins` stulpelių, 0..1."""
        edges = np.linspace(0, len(x), bins + 1).astype(int)
        a = np.abs(x)
        out = np.array([a[lo:hi].max() if hi > lo else 0 for lo, hi in zip(edges[:-1], edges[1:])])
        return out / max(np.percentile(out, 99), 0.02)
