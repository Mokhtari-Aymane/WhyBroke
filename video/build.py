"""Render the animated demo video from the captured stills.

Usage: python video/build.py OUTPUT.mp4 [--guide] [--durations d1,...,d9]
       python video/build.py OUTPUT.mp4 --voice     (after voice.py and music.py)
       python video/build.py --still SECONDS OUTPUT.png

--guide also shows the upcoming line and a clock, for recording the voiceover.
Without durations, scene lengths are estimated from the words in DEMO_SCRIPT.md.
"""

from __future__ import annotations

import argparse
from bisect import bisect_right
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import json
import math
from pathlib import Path
import re
import subprocess
import sys

from PIL import Image, ImageDraw, ImageFilter, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "video" / "frames"
FPS, SIZE, SOURCE_SCALE, WORKERS = 30, (1920, 1080), 2, 8
WX, WY, WW, WH = 160, 30, 1600, 900
WORDS_PER_SECOND, LEAD, TAIL = 140 / 60, 0.6, 1.2
BG, PAPER, INK = (20, 27, 33), (244, 241, 234), (27, 27, 26)
AMBER, RED, BLUE, MUTED = (242, 184, 75), (214, 64, 43), (127, 176, 207), (140, 150, 158)

# (phrase that starts the shot, still, camera centre x, centre y, width in page pixels)
SHOTS = {
    2: [("", "healthy", 720, 420, 1440), ("eight", "healthy", 870, 755, 1040)],
    3: [("", "incident", 870, 755, 1040), ("hard to tell", "incident", 1075, 790, 720)],
    4: [("", "detect", 870, 610, 1040), ("raises", "detect", 870, 500, 1040),
        ("estimates", "detect", 930, 945, 880)],
    5: [("", "cause", 870, 510, 1040), ("shows how", "cause", 860, 1505, 1000),
        ("We chose", "cause", 870, 510, 1040)],
    6: [("", "replay", 870, 755, 1040), ("gateway had", "replay", 1090, 728, 640),
        ("In this", "replay", 870, 755, 1040)],
    7: [("", "accuracy", 870, 440, 1040), ("When a", "accuracy", 860, 440, 1000)],
    8: [("", "detection", 870, 440, 1040)],
    9: [("", "upload", 870, 625, 1040), ("download", "result", 870, 1190, 1040)],
}
# (start phrase, end phrase or "", x, y, width, height in page pixels)
MARKS = {
    3: [("move together", "", 916, 632, 432, 356)],
    4: [("raises", "estimates", 372, 394, 996, 57), ("estimates", "", 900, 700, 130, 430)],
    5: [("The loudest", "WhyBroke", 364, 394, 490, 103),
        ("WhyBroke", "shows how", 870, 394, 490, 103),
        ("We chose", "", 372, 513, 996, 57)],
    6: [("gateway had", "In this", 916, 630, 432, 46)],
    7: [("nine types", "When a", 396, 311, 263, 306),
        ("When a", "ninety-six", 396, 515, 811, 34),
        ("the simple upstream", "", 396, 583, 811, 34)],
    8: [("ninety-five", "but only", 396, 447, 948, 34),
        ("twenty-eight", "And these", 396, 549, 948, 34)],
}
# Left-to-right chart reveals: (start phrase, seconds, x, y, width, height)
REVEALS = {2: ("", 4.0, 450, 552, 900, 440), 3: ("", 3.2, 450, 552, 900, 440)}
NODES = {"gateway": (633, 1506), "auth": (799, 1446), "api": (799, 1564),
         "cache": (965, 1505), "queue": (965, 1623), "worker": (1132, 1623), "db": (1132, 1505)}
SPREAD = [("gateway", "auth", 0), ("gateway", "api", 0), ("auth", "db", 1),
          ("api", "cache", 1), ("api", "queue", 1), ("cache", "db", 2), ("queue", "worker", 2)]


def narration() -> list[str]:
    text = (ROOT / "DEMO_SCRIPT.md").read_text(encoding="utf-8")
    return re.findall(r"^> (.+)$", text, flags=re.MULTILINE)


def split_lines(words: list[str], limit: int = 48) -> list[tuple[int, int]]:
    """Break at punctuation, then halve any clause that is too long for one line."""
    clauses, first = [], 0
    for index, word in enumerate(words):
        length = len(" ".join(words[first : index + 1]))
        if index == len(words) - 1 or word[-1] in ".?!:" or (word[-1] == "," and length > 18):
            clauses.append((first, index + 1))
            first = index + 1
    lines: list[tuple[int, int]] = []
    while clauses:
        first, last = clauses.pop(0)
        if len(" ".join(words[first:last])) <= limit:
            lines.append((first, last))
            continue
        middle = min(range(first + 1, last), key=lambda i: abs(
            len(" ".join(words[first:i])) - len(" ".join(words[i:last]))))
        clauses[:0] = [(first, middle), (middle, last)]
    return lines


class Timeline:
    """Scene starts, estimated word times, and subtitle lines."""

    def __init__(self, durations: list[float] | None, voice: bool = False) -> None:
        self.texts = [text.split() for text in narration()]
        spoken_words = None
        if voice:
            timing = json.loads((FRAMES / "timing.json").read_text())
            spoken_words = timing["words"]
            if [len(w) for w in spoken_words] != [len(w) for w in self.texts]:
                raise ValueError("The script changed; run video/voice.py again.")
            edges = [0.0, *(words[0][0] - LEAD for words in spoken_words[1:]), timing["total"]]
            durations = [b - a for a, b in zip(edges, edges[1:])]
        self.durations = durations or [
            len(words) / WORDS_PER_SECOND + LEAD + TAIL for words in self.texts
        ]
        if len(self.durations) != len(self.texts):
            raise ValueError(f"Expected {len(self.texts)} durations.")
        self.starts = [sum(self.durations[:i]) for i in range(len(self.durations))]
        self.total = sum(self.durations)
        self.words: list[list[tuple[float, float]]] = []
        self.lines: list[tuple[float, float, list[str], list[tuple[float, float]]]] = []
        for scene, words in enumerate(self.texts):
            pauses = [9 if w[-1] in ".?!:" else 4 if w[-1] == "," else 0 for w in words]
            weights = [len(w) + 3 + p for w, p in zip(words, pauses)]
            weights[-1] -= pauses[-1]
            unit = (self.durations[scene] - LEAD - TAIL) / sum(weights)
            clock, times = LEAD, []
            for word, weight in zip(words, weights):
                times.append((clock, clock + (len(word) + 3) * unit))
                clock += weight * unit
            if spoken_words:
                times = [(a - self.starts[scene], b - self.starts[scene])
                         for a, b in spoken_words[scene]]
            self.words.append(times)
            for first, last in split_lines(words):
                offset = self.starts[scene]
                spoken = [(a + offset, b + offset) for a, b in times[first:last]]
                self.lines.append((spoken[0][0], spoken[-1][1], words[first:last], spoken))

    def at(self, scene: int, phrase: str) -> float:
        """Seconds into the scene at which the phrase is spoken."""
        if not phrase:
            return 0.0
        words, target = self.texts[scene - 1], phrase.split()
        for index in range(len(words)):
            found = [w.strip(".,?!:") for w in words[index : index + len(target)]]
            if found == target:
                return self.words[scene - 1][index][0]
        raise ValueError(f"Scene {scene} does not contain {phrase!r}.")


def ease(value: float) -> float:
    value = max(0.0, min(1.0, value))
    return value * value * (3 - 2 * value)


def mix(a: tuple, b: tuple, amount: float) -> tuple:
    return tuple(round(x + (y - x) * amount) for x, y in zip(a, b))


@lru_cache(None)
def font(name: str, size: int) -> ImageFont.FreeTypeFont:
    return ImageFont.truetype(f"C:/Windows/Fonts/{name}.ttf", size)


@lru_cache(None)
def still(name: str) -> Image.Image:
    return Image.open(FRAMES / f"{name}.png").convert("RGB")


@lru_cache(None)
def backdrop() -> Image.Image:
    image = Image.new("RGB", SIZE, BG)
    shadow = Image.new("L", SIZE, 0)
    ImageDraw.Draw(shadow).rounded_rectangle((WX, WY + 10, WX + WW, WY + WH + 12), 22, fill=190)
    image.paste((6, 9, 12), mask=shadow.filter(ImageFilter.GaussianBlur(16)))
    return image


@lru_cache(None)
def corners() -> Image.Image:
    mask = Image.new("L", (WW * 2, WH * 2), 0)
    ImageDraw.Draw(mask).rounded_rectangle((0, 0, WW * 2 - 1, WH * 2 - 1), 36, fill=255)
    return mask.resize((WW, WH))


@lru_cache(None)
def telemetry() -> dict[str, list[float]]:
    return json.loads((FRAMES / "intro.json").read_text())


def write_telemetry() -> None:
    """Save the guided demo's real simulated incident for the opening tiles."""
    sys.path.insert(0, str(ROOT))
    from src.simulator import Fault, make_scenario

    _, incident, _ = make_scenario(2016, fault=Fault("gateway", "shift", 2.511331171081082, 316))
    before = incident.iloc[:300]
    values = {
        node: ((incident[node] - before[node].mean()) / before[node].std())
        .iloc[230:430].round(3).tolist()
        for node in ("traffic", *NODES)
    }
    (FRAMES / "intro.json").write_text(json.dumps(values))


class Renderer:
    def __init__(self, timeline: Timeline, guide: bool) -> None:
        self.time, self.guide = timeline, guide

    # ---- app window ----
    def camera(self, scene: int, t: float) -> list[tuple[str, tuple[float, float, float], float]]:
        """Stills to draw, each with its camera and opacity."""
        shots = [(self.time.at(scene, s[0]), *s[1:]) for s in SHOTS[scene]]

        def pose(shot: tuple) -> tuple[float, float, float]:
            zoom = 1 - min(0.02, 0.004 * max(0.0, t - shot[0]))
            return shot[2], shot[3], shot[4] * zoom

        index = max(i for i, shot in enumerate(shots) if shot[0] <= t)
        current = shots[index]
        if index == 0:
            return [(current[1], pose(current), 1.0)]
        previous, progress = shots[index - 1], t - current[0]
        if previous[1] != current[1]:
            return [(previous[1], pose(previous), 1.0), (current[1], pose(current), ease(progress / 0.4))]
        amount = ease(progress / 1.1)
        blended = tuple(a + (b - a) * amount for a, b in zip(pose(previous), pose(current)))
        return [(current[1], blended, 1.0)]

    def window(self, scene: int, t: float) -> Image.Image:
        view = None
        for name, (cx, cy, width), opacity in self.camera(scene, t):
            source, height = still(name), width * WH / WW
            left = max(0.0, min(source.width / SOURCE_SCALE - width, cx - width / 2))
            top = max(0.0, min(source.height / SOURCE_SCALE - height, cy - height / 2))
            box = [v * SOURCE_SCALE for v in (left, top, left + width, top + height)]
            layer = source.resize((WW, WH), Image.Resampling.BICUBIC, box=box)
            view = layer if view is None else Image.blend(view, layer, opacity)
        assert view is not None
        scale = WW / width

        def place(x: float, y: float) -> tuple[float, float]:
            return (x - left) * scale, (y - top) * scale

        if scene in REVEALS:
            phrase, seconds, x, y, w, h = REVEALS[scene]
            progress = ease((t - self.time.at(scene, phrase) - 0.4) / seconds)
            if progress < 1:
                x0, y0 = place(x + w * progress, y)
                x1, y1 = place(x + w, y + h)
                draw = ImageDraw.Draw(view)
                draw.rectangle((x0, y0, x1, y1), fill=PAPER)
                draw.line((x0, y0, x0, y1), fill=AMBER, width=4)
        for start, end, x, y, w, h in MARKS.get(scene, []):
            begin = self.time.at(scene, start)
            finish = self.time.at(scene, end) if end else self.time.durations[scene - 1]
            shown = ease((t - begin) / 0.35) * (1 - ease((t - finish + 0.3) / 0.3) if end else 1)
            if shown > 0:
                pad = 6 + 14 * (1 - ease((t - begin) / 0.35))
                (x0, y0), (x1, y1) = place(x, y), place(x + w, y + h)
                box = (max(4, round(x0 - pad)), max(4, round(y0 - pad)),
                       min(WW - 4, round(x1 + pad)), min(WH - 4, round(y1 + pad)))
                if box[2] - box[0] < 40 or box[3] - box[1] < 40:
                    continue  # The camera is still travelling to this target.
                focus = view.crop(box)
                view = Image.blend(view, Image.new("RGB", view.size, INK), 0.38 * shown)
                view.paste(focus, box[:2])
                ImageDraw.Draw(view).rounded_rectangle(
                    box, 10, outline=mix(PAPER, RED, shown), width=5)
        if scene == 5:
            self.spread(view, t, place, scale)
        if scene == 6:
            self.badge(view, t - self.time.at(6, "gateway really"), "Planted cause:  gateway")
        if scene == 7:
            self.bars(view, t)
        if scene == 8:
            self.badge(view, t - self.time.at(8, "simulations with"),
                       "Simulated data + known graph  =  hypotheses, not proof")
        if scene == 9:
            self.click(view, t, place)
        return view

    def spread(self, view: Image.Image, t: float, place, scale: float) -> None:
        elapsed = t - self.time.at(5, "shows how") - 1.0
        if elapsed < 0 or t > self.time.at(5, "We chose") + 0.2:
            return
        draw, cycle = ImageDraw.Draw(view), elapsed % 3.0
        for source, target, step in SPREAD:
            progress = (cycle - step * 0.75) / 0.75
            if 0 <= progress <= 1:
                (x0, y0), (x1, y1) = NODES[source], NODES[target]
                amount = ease(progress)
                for trail in range(5):
                    a = max(0.0, amount - trail * 0.05)
                    x, y = place(x0 + (x1 - x0) * a, y0 + (y1 - y0) * a)
                    r = (12 - 2 * trail) * scale / 1.8
                    draw.ellipse((x - r, y - r, x + r, y + r), fill=mix(RED, PAPER, trail * 0.17))
        x, y = place(*NODES["gateway"])
        pulse = (elapsed % 1.0)
        r = (24 + 22 * pulse) * scale
        draw.ellipse((x - r, y - r, x + r, y + r), outline=mix(RED, PAPER, pulse), width=5)

    def badge(self, view: Image.Image, elapsed: float, text: str) -> None:
        if elapsed <= 0:
            return
        face = font("seguisb", 38)
        width, rise = face.getlength(text) + 90, 130 * ease(elapsed / 0.45)
        x, y = (WW - width) / 2, WH + 20 - rise
        draw = ImageDraw.Draw(view)
        draw.rounded_rectangle((x, y, x + width, y + 84), 42, fill=BG)
        draw.text((WW / 2, y + 41), text, font=face, fill=AMBER, anchor="mm")

    def bars(self, view: Image.Image, t: float) -> None:
        begin, end = self.time.at(7, "WhyBroke"), self.time.at(7, "But")
        shown = ease((t - begin) / 0.4) * (1 - ease((t - end) / 0.4))
        if shown <= 0:
            return
        panel = Image.new("RGB", (WW, WH), BG)
        draw = ImageDraw.Draw(panel)
        draw.text((130, 130), "A relationship between services changes", font=font("georgia", 58), fill=PAPER)
        draw.text((130, 218), "How often the true cause is ranked first", font=font("segoeui", 34), fill=MUTED)
        for row, (label, value, colour, phrase) in enumerate((
            ("WhyBroke", 96.4, AMBER, "ninety-six"),
            ("Loudest metric", 50.0, BLUE, "fifty"),
            ("Most upstream", 50.0, BLUE, "fifty"),
        )):
            grow = ease((t - self.time.at(7, phrase) + 0.3) / 0.9)
            y = 330 + row * 140
            draw.text((130, y + 44), label, font=font("seguisb", 40), fill=PAPER, anchor="lm")
            draw.rounded_rectangle((470, y, 1330, y + 88), 14, fill=(36, 46, 54))
            if grow > 0.03:
                draw.rounded_rectangle((470, y, 470 + 8.6 * value * grow, y + 88), 14, fill=colour)
                draw.text((1360, y + 44), f"{value * grow:.0f}%", font=font("seguisb", 60), fill=colour, anchor="lm")
        draw.text((130, 790), "Counterfactual method, 500 simulated incidents, known graph",
                  font=font("segoeui", 28), fill=MUTED)
        view.paste(Image.blend(view, panel, shown))

    def click(self, view: Image.Image, t: float, place) -> None:
        switch = self.time.at(9, "download")
        press = switch - 0.35
        if t > switch + 0.2:
            return
        amount = ease((t - 0.8) / max(0.5, press - 1.2))
        x, y = place(1050 + (450 - 1050) * amount, 480 + (872 - 480) * amount)
        draw = ImageDraw.Draw(view)
        if t > press:
            r = 14 + 130 * (t - press)
            draw.ellipse((x - r, y - r, x + r, y + r), outline=RED, width=6)
        shape = [(0, 0), (0, 42), (11, 32), (19, 50), (27, 47), (19, 29), (34, 29)]
        draw.polygon([(x + a, y + b) for a, b in shape], fill=INK, outline=(255, 255, 255), width=3)

    # ---- full-screen graphics ----
    def intro(self, t: float) -> Image.Image:
        image = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(image)
        loud, symptom = self.time.at(1, "loudest"), self.time.at(1, "just a")
        title = self.time.at(1, "WhyBroke")
        progress = max(0.0, min(1.0, t / max(1.0, self.time.at(1, "The") + 0.2)))
        for index, (node, values) in enumerate(telemetry().items()):
            x, y = 110 + index % 4 * 430, 120 + index // 4 * 400
            count = max(2, int(len(values) * progress))
            recent = values[max(0, count - 14) : count]
            alarm = ease((abs(sum(recent) / len(recent)) - 0.35) / 0.8) if count > 90 else 0.0
            if t > loud:
                alarm *= 1 if node == "api" else 1 - 0.65 * ease((t - loud) / 0.5)
            grow = 10 * ease((t - loud) / 0.4) if node == "api" else 0
            draw.rounded_rectangle((x - grow, y - grow, x + 400 + grow, y + 350 + grow), 20,
                                   fill=mix((30, 40, 48), (112, 34, 26), alarm),
                                   outline=mix((52, 66, 76), RED, alarm), width=4)
            draw.text((x + 28, y + 22), node, font=font("seguisb", 36), fill=PAPER)
            draw.ellipse((x + 344, y + 34, x + 368, y + 58), fill=mix((88, 170, 120), RED, alarm))
            low, high = min(values), max(values)
            points = [(x + 26 + 348 * i / (len(values) - 1),
                       y + 310 - 200 * (v - low) / (high - low)) for i, v in enumerate(values[:count])]
            draw.line(points, fill=mix(BLUE, (255, 190, 175), alarm), width=4, joint="curve")
            if node == "api" and t > loud:
                label = "Just a symptom?" if t > symptom else "Loudest alert"
                half = font("seguisb", 32).getlength(label) / 2 + 26
                draw.rounded_rectangle((x + 200 - half, y - 34, x + 200 + half, y + 22), 28, fill=AMBER)
                draw.text((x + 200, y - 7), label, font=font("seguisb", 32), fill=INK, anchor="mm")
        if t > title - 0.3:
            card = self.logo(t - title + 0.3, ["Find what actually started it."],
                             [self.time.at(1, "find") - title + 0.3])
            image = Image.blend(image, card, ease((t - title + 0.3) / 0.45))
        return image

    def logo(self, t: float, lines: list[str], delays: list[float]) -> Image.Image:
        image = Image.new("RGB", SIZE, BG)
        draw = ImageDraw.Draw(image)
        draw.text((960, 390 + 30 * (1 - ease(t / 0.6))), "WhyBroke", font=font("georgia", 170), fill=PAPER, anchor="mm")
        half = 130 * ease((t - 0.2) / 0.7)
        draw.rectangle((960 - half, 520, 960 + half, 525), fill=AMBER)
        for row, (line, delay) in enumerate(zip(lines, delays)):
            shown = ease((t - delay) / 0.4)
            draw.text((960, 610 + row * 80 + 16 * (1 - shown)), line, font=font("georgia", 56),
                      fill=mix(BG, AMBER if row else PAPER, shown), anchor="mm")
        return image

    def content(self, scene: int, t: float) -> Image.Image:
        if scene == 1:
            return self.intro(t)
        image = backdrop().copy()
        image.paste(self.window(scene, t), (WX, WY), corners())
        if scene == 9:
            begin = self.time.at(9, "WhyBroke") - 0.3
            if t > begin:
                card = self.logo(t - begin, ["Don't just find what's loud.", "Find what broke."],
                                 [self.time.at(9, "don't") - begin, self.time.at(9, "Find") - begin])
                image = Image.blend(image, card, ease((t - begin) / 0.45))
        return image

    def frame(self, now: float) -> Image.Image:
        scene = min(len(self.time.starts), bisect_right(self.time.starts, now))
        t = now - self.time.starts[scene - 1]
        image = self.content(scene, t)
        if scene > 1 and t < 0.45:
            before = self.content(scene - 1, self.time.durations[scene - 2] + t)
            image = Image.blend(before, image, ease(t / 0.45))
        self.subtitles(image, now)
        return image

    def subtitles(self, image: Image.Image, now: float) -> None:
        draw, face = ImageDraw.Draw(image), font("seguisb", 46)
        draw.rectangle((0, 1074, SIZE[0] * now / self.time.total, 1080), fill=AMBER)
        starts = [line[0] - 0.35 for line in self.time.lines]
        index = bisect_right(starts, now) - 1
        base = 982 if self.guide else 1000
        if index >= 0 and now < self.time.lines[index][1] + 0.5:
            _, _, words, spoken = self.time.lines[index]
            x = 960 - face.getlength(" ".join(words)) / 2
            for word, (begin, end) in zip(words, spoken):
                active = begin <= now < end
                fill = AMBER if active else PAPER if now >= end else (176, 184, 190)
                draw.text((x, base), word, font=face, fill=fill, anchor="lm")
                x += face.getlength(word + " ")
        if self.guide:
            if index + 1 < len(self.time.lines):
                following = " ".join(self.time.lines[index + 1][2])
                draw.text((960, 1040), "Next:  " + following, font=font("segoeui", 28), fill=MUTED, anchor="mm")
            clock = f"{int(now // 60)}:{int(now % 60):02d}"
            draw.text((1880, 1040), clock, font=font("segoeui", 28), fill=MUTED, anchor="rm")


def render_part(part: int, first: int, last: int, durations: list[float] | None, guide: bool,
                voice: bool) -> str:
    renderer = Renderer(Timeline(durations, voice), guide)
    output = FRAMES / f"part_{part}.mp4"
    process = subprocess.Popen(
        ["ffmpeg", "-y", "-v", "error", "-f", "rawvideo", "-pix_fmt", "rgb24",
         "-s", "1920x1080", "-r", str(FPS), "-i", "-",
         "-vf", "scale=out_color_matrix=bt709:out_range=tv,format=yuv420p",
         "-c:v", "libx264", "-preset", "veryfast", "-crf", "17", "-threads", "2",
         "-colorspace", "bt709", "-color_primaries", "bt709", "-color_trc", "bt709", str(output)],
        stdin=subprocess.PIPE,
    )
    assert process.stdin is not None
    for index in range(first, last):
        process.stdin.write(renderer.frame(index / FPS).tobytes())
    process.stdin.close()
    if process.wait():
        raise RuntimeError(f"Encoding part {part} failed.")
    return output.name


def write_srt(timeline: Timeline, path: Path) -> None:
    def stamp(value: float) -> str:
        ms = round(value * 1000)
        return f"{ms // 3600000:02d}:{ms // 60000 % 60:02d}:{ms // 1000 % 60:02d},{ms % 1000:03d}"

    blocks = [
        f"{i}\n{stamp(line[0])} --> {stamp(line[1])}\n{' '.join(line[2])}\n"
        for i, line in enumerate(timeline.lines, 1)
    ]
    path.write_text("\n".join(blocks), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("output", type=Path)
    parser.add_argument("--guide", action="store_true")
    parser.add_argument("--durations")
    parser.add_argument("--voice", action="store_true")
    parser.add_argument("--still", type=float, nargs="+")
    options = parser.parse_args()
    durations = [float(v) for v in options.durations.split(",")] if options.durations else None
    timeline = Timeline(durations, options.voice)
    if not options.still or not (FRAMES / "intro.json").exists():
        write_telemetry()
    if options.still:
        renderer = Renderer(timeline, options.guide)
        sheet = Image.new("RGB", (960 * 3, 540 * math.ceil(len(options.still) / 3)))
        for i, second in enumerate(options.still):
            sheet.paste(renderer.frame(second).resize((960, 540)), (i % 3 * 960, i // 3 * 540))
        sheet.save(options.output)
        return
    frames = math.ceil(timeline.total * FPS)
    edges = [round(frames * i / WORKERS) for i in range(WORKERS + 1)]
    with ProcessPoolExecutor(WORKERS) as pool:
        jobs = [pool.submit(render_part, i, edges[i], edges[i + 1], durations, options.guide,
                            options.voice)
                for i in range(WORKERS)]
        names = [job.result() for job in jobs]
    listing = FRAMES / "parts.txt"
    listing.write_text("".join(f"file '{name}'\n" for name in names))
    subprocess.run(
        ["ffmpeg", "-y", "-v", "error", "-f", "concat", "-i", str(listing),
         *(["-i", str(FRAMES / "mix.wav"), "-map", "0:v", "-map", "1:a",
            "-c:a", "aac", "-b:a", "192k"] if options.voice else []),
         "-c:v", "copy", "-movflags", "+faststart", str(options.output)], check=True)
    write_srt(timeline, options.output.with_suffix(".srt"))
    print("scene starts", [round(s, 1) for s in timeline.starts], "total", round(timeline.total, 1))


if __name__ == "__main__":
    main()
