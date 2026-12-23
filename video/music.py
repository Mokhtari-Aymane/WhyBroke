"""Compose an original background track for the video and mix it under the voice.

Everything is synthesized here, so no samples or licences are involved.
Reads frames/voice.wav and frames/timing.json; writes frames/music.wav and frames/mix.wav.
"""

from __future__ import annotations

import json
import re
import subprocess

import numpy as np
from scipy.io import wavfile
from scipy.signal import butter, fftconvolve, sosfilt

from build import FRAMES, LEAD

RATE, BEAT = 48000, 0.6  # 100 beats per minute
BAR = 4 * BEAT
MUSIC_LEVEL = -23  # LUFS before ducking; the voice sits at about -14
# Two bars each: Am9, Fmaj9, C, G
CHORDS = ((45, (57, 60, 64, 71)), (41, (57, 60, 64, 67)), (48, (55, 60, 64, 67)), (43, (55, 59, 62, 69)))
RNG = np.random.default_rng(7)


def pitch(note: float) -> float:
    return 440.0 * 2 ** ((note - 69) / 12)


def lowpass(signal: np.ndarray, cutoff: float, order: int = 2) -> np.ndarray:
    return sosfilt(butter(order, cutoff, fs=RATE, output="sos"), signal, axis=0)


def add(track: np.ndarray, sound: np.ndarray, start: float, gain: float, pan: float = 0.0) -> None:
    first = int(start * RATE)
    length = min(len(sound), len(track) - first)
    if length > 0 and first >= 0:
        angle = (pan + 1) * np.pi / 4
        track[first : first + length, 0] += sound[:length] * gain * np.cos(angle)
        track[first : first + length, 1] += sound[:length] * gain * np.sin(angle)


def pad(note: int, seconds: float, bright: float) -> np.ndarray:
    t = np.arange(int((seconds + 1.6) * RATE)) / RATE
    tone = np.zeros_like(t)
    for detune in (-0.07, 0.0, 0.08):
        phase = RNG.random() * 2 * np.pi
        for harmonic in range(1, 7):
            tone += np.sin(2 * np.pi * pitch(note + detune) * harmonic * t + phase * harmonic) / harmonic**1.6
    envelope = np.clip(t / 0.9, 0, 1) * np.clip((seconds + 1.6 - t) / 1.6, 0, 1)
    return lowpass(tone * envelope**1.5, bright)


def pluck(note: int) -> np.ndarray:
    t = np.arange(int(1.3 * RATE)) / RATE
    f = pitch(note)
    tone = np.sin(2 * np.pi * f * t) * np.exp(-4.2 * t)
    tone += 0.35 * np.sin(4 * np.pi * f * t) * np.exp(-8 * t)
    tone += 0.12 * np.sin(8 * np.pi * f * t) * np.exp(-16 * t)
    return tone * np.clip(t / 0.006, 0, 1)


def bass(note: int, seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    f = pitch(note)
    tone = np.sin(2 * np.pi * f * t) + 0.35 * np.sin(4 * np.pi * f * t) + 0.12 * np.sin(6 * np.pi * f * t)
    return tone * np.clip(t / 0.02, 0, 1) * np.clip((seconds - t) / 0.12, 0, 1) * np.exp(-0.7 * t)


def kick() -> np.ndarray:
    t = np.arange(int(0.35 * RATE)) / RATE
    return np.sin(2 * np.pi * (46 * t + 60 * (1 - np.exp(-28 * t)) / 28)) * np.exp(-11 * t)


def tick() -> np.ndarray:
    t = np.arange(int(0.07 * RATE)) / RATE
    noise = RNG.standard_normal(len(t))
    return (noise - lowpass(noise, 5000)) * np.exp(-70 * t)


def riser(seconds: float) -> np.ndarray:
    t = np.arange(int(seconds * RATE)) / RATE
    return lowpass(RNG.standard_normal(len(t)), 1800) * (t / seconds) ** 3 * np.clip((seconds - t) / 0.05, 0, 1)


def compose(starts: list[float], title: float, ending: float, total: float) -> np.ndarray:
    dry, wet = (np.zeros((int(total * RATE), 2)) for _ in range(2))
    offset = title % BAR - BAR  # A bar line falls exactly on the title.
    drum, hat = kick(), tick()
    bars = int((ending - offset) / BAR + 0.5)
    for index in range(bars):
        start = offset + index * BAR
        root, notes = CHORDS[index // 2 % 4]
        tense = start < title - 0.1 or starts[2] - 0.6 <= start < starts[4] - 0.6
        full = starts[6] - 0.6 <= start < starts[7] - 0.6 or start >= starts[8] - 0.6
        groove = full or starts[4] - 0.6 <= start < starts[6]
        if tense:
            root, notes = 45, (57, 60, 64) if index % 4 < 2 else (57, 60, 65)
        for position, note in enumerate(notes):
            add(wet, pad(note, BAR + min(0.0, start), 1100 if tense else 2300 if full else 1700),
                max(0.0, start),
                0.055, (position - 1.5) * 0.4)
        if tense:
            for beat in range(8):  # A quiet heartbeat under the problem.
                add(dry, bass(root - 12, 0.24), start + beat * BEAT / 2, 0.16 if beat % 2 == 0 else 0.09)
        else:
            add(dry, bass(root - 12 if root > 45 else root, BAR * 0.95), start, 0.17)
            pattern = (0, 2, 1, 3, 2, 1, 3, 2)
            for step in range(8):
                note = notes[pattern[step]] + 12
                add(wet, pluck(note), start + step * BEAT / 2,
                    (0.17 if full else 0.13) * (1.0 if step % 4 == 0 else 0.7),
                    0.5 if step % 2 else -0.5)
        if groove:
            for beat in range(4):
                if beat % 2 == 0 or full:
                    add(dry, drum, start + beat * BEAT, 0.24 if beat % 2 == 0 else 0.13)
                add(dry, hat, start + (beat + 0.5) * BEAT, 0.05, 0.25)
    for moment, length in ((title, 2.2), (starts[6], 2.0), (starts[8], 2.0)):
        add(wet, riser(length), moment - length, 0.10)
    for position, note in enumerate((48, 55, 60, 64, 67, 74)):  # Resolve on the tagline.
        add(wet, pad(note, 1.6, 1500), ending, 0.075, (position - 2.5) * 0.3)
        add(wet, pluck(note + 12), ending + position * 0.05, 0.11, (position - 2.5) * 0.3)
    add(dry, bass(36, 2.5), ending, 0.2)
    add(dry, drum, ending, 0.25)

    t = np.arange(int(2.2 * RATE)) / RATE
    room = lowpass(RNG.standard_normal((len(t), 2)), 4200) * np.exp(-2.8 * t)[:, None]
    room /= np.sqrt((room**2).sum(axis=0))
    reverb = np.stack([fftconvolve(wet[:, c], room[:, c])[: len(wet)] for c in (0, 1)], axis=1)
    music = dry + wet * 0.75 + reverb * 0.55
    clock = np.arange(len(music)) / RATE
    fade = np.clip(clock / 0.8, 0, 1) * np.clip((total - 0.05 - clock) / 1.4, 0, 1)
    music *= fade[:, None]
    return music / np.abs(music).max() * 0.7


def loudness() -> float:
    report = subprocess.run(
        ["ffmpeg", "-hide_banner", "-i", str(FRAMES / "music.wav"), "-af", "ebur128", "-f", "null", "-"],
        capture_output=True, check=True).stderr.decode(errors="replace")
    return float(re.findall(r"I:\s+(-?[\d.]+) LUFS", report)[-1])


def main() -> None:
    timing = json.loads((FRAMES / "timing.json").read_text())
    words, total = timing["words"], timing["total"]
    starts = [0.0, *(scene[0][0] - LEAD for scene in words[1:])]
    title = words[0][-7][0]  # "WhyBroke helps find what actually started it."
    ending = words[-1][-1][0]  # "broke."
    music = compose(starts, title, ending, total)
    wavfile.write(FRAMES / "music.wav", RATE, (music * 32767).astype(np.int16))
    # Match the level, leave room for speech clarity, and duck the music under the voice.
    graph = (
        f"[1:a]volume={MUSIC_LEVEL - loudness():.2f}dB,equalizer=f=2800:t=q:w=0.8:g=-5[music];"
        "[0:a]pan=stereo|c0=0.79*c0|c1=0.79*c0,asplit[voice][key];"
        "[music][key]sidechaincompress=threshold=0.02:ratio=2:attack=60:release=650[ducked];[ducked]asplit[under][solo];"
        "[voice][under]amix=inputs=2:normalize=0,alimiter=limit=0.84:level=0[out]"
    )
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-i", str(FRAMES / "voice.wav"),
         "-i", str(FRAMES / "music.wav"), "-filter_complex", graph,
         "-map", "[out]", "-ar", str(RATE), str(FRAMES / "mix.wav"),
         "-map", "[solo]", "-ar", str(RATE), str(FRAMES / "ducked.wav")], check=True)
    print(f"title {title:.2f}s, resolve {ending:.2f}s, total {total:.2f}s")


if __name__ == "__main__":
    main()
