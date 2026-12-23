"""Edit the voiceover and time every script word to it.

Reads video/Video_VoiceOver.wav and video/voice_words.json (speech-recognition word
times), then writes frames/voice.wav and frames/timing.json for build.py.
The original recording is never modified.
"""

from __future__ import annotations

from difflib import SequenceMatcher
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from build import FRAMES, narration

SOURCE = Path(__file__).with_name("Video_VoiceOver.wav")
RATE, LEAD, MAX_GAP, END_CARD = 48000, 0.6, 1.25, 2.2
SLIP = "next"  # The "Next:" on-screen label was read aloud before this phrase:
SLIP_BEFORE = ("through", "the", "dependency")
NUMBERS = {"eight": "8", "ninety-six": "96", "fifty": "50", "ninety-five": "95",
           "twenty-eight": "28", "percent": "%"}

# What the recognizer wrote for some phrases -> the script words actually spoken.
MISHEARD = {
    ("ybroke",): ("whybroke",), ("weibroke",): ("whybroke",), ("why", "block"): ("whybroke",),
    ("this", "is", "an", "alarm"): ("raises", "an", "alarm"),
    ("loud", "asymmetric"): ("loudest", "metric"),
    ("loudest", "metric", "at"): ("loudest-metric", "and"),
    ("line", "showed"): ("lines", "show"),
}


def correct(heard: list[tuple[str, float, float]]) -> list[tuple[str, float, float]]:
    fixed, index = [], 0
    while index < len(heard):
        for wrong, right in MISHEARD.items():
            part = heard[index : index + len(wrong)]
            if tuple(word[0] for word in part) == wrong:
                begin, finish = part[0][1], part[-1][2]
                total, clock = sum(map(len, right)), begin
                for word in right:
                    width = (finish - begin) * len(word) / total
                    fixed.append((word, clock, clock + width))
                    clock += width
                index += len(wrong)
                break
        else:
            fixed.append(heard[index])
            index += 1
    return fixed


def token(word: str) -> str:
    word = re.sub(r"[^a-z0-9%\-]", "", word.lower())
    return NUMBERS.get(word, word)


def load_audio() -> np.ndarray:
    raw = subprocess.run(
        ["ffmpeg", "-v", "error", "-i", str(SOURCE), "-ac", "1", "-ar", str(RATE),
         "-f", "f32le", "-"], capture_output=True, check=True).stdout
    return np.frombuffer(raw, dtype=np.float32).copy()


def level(audio: np.ndarray, step: float = 0.01) -> np.ndarray:
    size = int(RATE * step)
    blocks = audio[: len(audio) // size * size].reshape(-1, size)
    return 20 * np.log10(np.sqrt((blocks**2).mean(axis=1)) + 1e-9)


def main() -> None:
    audio = load_audio()
    loud = level(audio)
    heard = []
    for word, start, end, _ in json.loads(Path(__file__).with_name("voice_words.json").read_text()):
        if word == "500":
            middle = (start + end) / 2
            heard += [("five", start, middle), ("hundred", middle, end)]
        else:
            heard.append((token(word), start, end))

    heard = correct(heard)

    slip = next(i for i, w in enumerate(heard)
                if w[0] == SLIP and tuple(x[0] for x in heard[i + 1 : i + 4]) == SLIP_BEFORE)
    # Cut at the quietest instant between the stray word and the one after it.
    near = int((heard[slip][2] - 0.06) * 100)
    slip_end = (near + int(np.argmin(loud[near : near + 18]))) / 100
    slip_start = heard[slip - 1][2] + 0.16
    print(f"removed stray word: {slip_start:.2f}-{slip_end:.2f}")
    heard.pop(slip)

    # Match the script to what was heard; estimate the few unmatched words.
    scenes = [text.split() for text in narration()]
    script = [word for words in scenes for word in words]
    times: list[list[float] | None] = [None] * len(script)
    matcher = SequenceMatcher(None, [token(w) for w in script], [w[0] for w in heard], autojunk=False)
    for a, b, size in matcher.get_matching_blocks():
        for k in range(size):
            times[a + k] = [heard[b + k][1], heard[b + k][2]]
    missing = [i for i, value in enumerate(times) if value is None]
    print("estimated words:", [script[i] for i in missing])
    index = 0
    while index < len(script):
        if times[index] is not None:
            index += 1
            continue
        last = index
        while last < len(script) and times[last] is None:
            last += 1
        begin = times[index - 1][1] if index else 0.0
        finish = times[last][0] if last < len(script) else begin + 0.4 * (last - index)
        spoken = np.flatnonzero(loud[int(begin * 100) : int(finish * 100)] > -45)
        if len(spoken) and finish - begin > 0.4:
            begin, finish = begin + spoken[0] / 100, begin + (spoken[-1] + 1) / 100
        for k in range(index, last):
            width = (finish - begin) / (last - index)
            times[k] = [begin + width * (k - index), begin + width * (k - index + 1)]
        index = last
    for value in times:  # Recognizers often start a word inside the preceding silence.
        window = loud[int(value[0] * 100) : int(value[1] * 100)]
        voiced = np.flatnonzero(window > -45)
        if len(voiced) and voiced[0] > 8:
            value[0] += (voiced[0] - 3) / 100

    # The opening silence hides the first onset, so find the first sustained speech.
    voiced = loud > -44
    first = next(i for i in range(len(voiced) - 10) if voiced[i : i + 10].mean() > 0.8) / 100
    if times[0][0] < first < times[1][1]:
        times[0] = [first, max(first + 0.12, times[0][1])]
        times[1][0] = max(times[1][0], times[0][1])

    # Keep natural pauses, but shorten long ones.
    cuts = [(0.0, times[0][0] - LEAD), (slip_start, slip_end)]
    for before, after in zip(times, times[1:]):
        gap = after[0] - before[1]
        if gap > MAX_GAP and not before[1] <= slip_start <= after[0]:
            cuts.append((before[1] + 0.55, after[0] - (MAX_GAP - 0.55)))
    cuts.append((times[-1][1] + 0.5, len(audio) / RATE))
    cuts.sort()

    pieces, cursor, fade = [], 0.0, int(RATE * 0.012)
    for start, end in [*cuts, (len(audio) / RATE, len(audio) / RATE)]:
        piece = audio[int(cursor * RATE) : int(start * RATE)].copy()
        if len(piece) > 2 * fade:
            ramp = np.linspace(0, 1, fade, dtype=np.float32)
            piece[:fade] *= ramp
            piece[-fade:] *= ramp[::-1]
            pieces.append(piece)
        cursor = end
    pieces.append(np.zeros(int(RATE * END_CARD), dtype=np.float32))
    edited = np.concatenate(pieces)

    def moved(value: float) -> float:
        return value - sum(min(value, end) - start for start, end in cuts if start < value)

    final = [[round(moved(a), 3), round(moved(b), 3)] for a, b in times]
    grouped, position = [], 0
    for words in scenes:
        grouped.append(final[position : position + len(words)])
        position += len(words)
    total = len(edited) / RATE
    (FRAMES / "timing.json").write_text(json.dumps({"words": grouped, "total": total}))

    # The microphone is quiet and clean but muffled: boomy, weak near 3 kHz, and with
    # nothing above 9 kHz. Rebalance it, soften "s" sounds, and add light harmonics on top.
    clean = ",".join((
        "volume=12dB",
        "highpass=f=80",
        "equalizer=f=140:t=q:w=1.0:g=-3",
        "equalizer=f=520:t=q:w=1.1:g=-4",
        "equalizer=f=1500:t=q:w=1.0:g=2",
        "equalizer=f=2900:t=q:w=0.9:g=6",
        "equalizer=f=4600:t=q:w=1.2:g=2.5",
        "deesser=i=0.12:m=0.4:f=0.5",
        "equalizer=f=8800:t=q:w=1.5:g=3",
        "aexciter=amount=1.2:drive=4:blend=0:freq=6000:ceil=12000",
        "lowpass=f=13000",
        "lowpass=f=14000",
        "acompressor=threshold=-26dB:ratio=2.2:attack=12:release=180:knee=6",
        "acompressor=threshold=-16dB:ratio=3:attack=4:release=90:knee=4",
    ))
    def run(filters: str, *output: str) -> str:
        return subprocess.run(
            ["ffmpeg", "-y", "-hide_banner", "-f", "f32le", "-ar", str(RATE), "-ac", "1", "-i", "-",
             "-af", filters, *output], input=edited.tobytes(), capture_output=True, check=True
        ).stderr.decode(errors="replace")

    target = "loudnorm=I=-15:TP=-1.5:LRA=11"
    report = run(f"{clean},{target}:print_format=json", "-f", "null", "-")
    found = json.loads(report[report.rindex("{") : report.rindex("}") + 1])
    run(f"{clean},{target}:measured_I={found['input_i']}:measured_TP={found['input_tp']}:"
        f"measured_LRA={found['input_lra']}:measured_thresh={found['input_thresh']}:"
        f"offset={found['target_offset']}", "-ar", str(RATE), str(FRAMES / "voice.wav"))
    print(f"original {len(audio) / RATE:.1f}s, edited {total:.1f}s")


if __name__ == "__main__":
    main()
