"""Capture tall, high-resolution stills of the app for the demo video.

Each state is saved as a PNG plus a JSON list of text and marker positions, which
build.py uses to aim the camera and highlights.

Usage: python video/capture.py
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[1]
FRAMES = ROOT / "video" / "frames"
SAMPLE = ROOT / "demo_data" / "1_online_shop"
WIDTH, HEIGHT, SCALE = 1440, 2100, 2
GROUPS = ("story", "benchmark", "upload")
POSITIONS = """() => {
  const out = [];
  const add = (kind, text, el) => {
    const b = el.getBoundingClientRect();
    if (b.width && b.height && b.top < innerHeight && b.bottom > 0)
      out.push({kind, text, box: [b.left, b.top, b.width, b.height]});
  };
  document.querySelectorAll('.js-plotly-plot').forEach(el =>
    add('chart', el.textContent.slice(0, 80), el));
  document.querySelectorAll('.js-plotly-plot .plot').forEach(el => add('plot', '', el));
  document.querySelectorAll('.js-plotly-plot path.point').forEach(el => add('point', '', el));
  document.querySelectorAll('g.column-cell').forEach(el => add('cell', el.textContent, el));
  document.querySelectorAll('svg text').forEach(el => add('svgtext', el.textContent, el));
  document.querySelectorAll('h1,h2,h3,p,button,label,td,th,[data-testid=stMetric],' +
    '[data-testid=stAlert],[data-testid=stFileUploader]').forEach(el =>
    add(el.dataset.testid || el.tagName, el.innerText.slice(0, 120), el));
  return out;
}"""


def _settle(page: Page, ready: str) -> None:
    page.get_by_text(ready).first.wait_for(timeout=90_000)
    page.wait_for_timeout(400)
    for test_id in ("stSpinner", "stStatusWidget"):
        page.locator(f'[data-testid="{test_id}"]').first.wait_for(
            state="detached", timeout=90_000
        )
    page.wait_for_timeout(1500)


def _save(page: Page, name: str, scroll_text: str | None = None) -> None:
    main = page.locator('[data-testid="stMain"]')
    main.evaluate("el => el.scrollTo(0, 0)")
    if scroll_text:
        chart = page.locator('[data-testid="stPlotlyChart"]').filter(has_text=scroll_text).first
        box = chart.bounding_box()
        assert box is not None
        main.evaluate("(el, y) => el.scrollTo(0, y)", box["y"] - 200)
    page.mouse.move(WIDTH - 2, 2)
    page.wait_for_timeout(900)
    page.screenshot(path=str(FRAMES / f"{name}.png"))
    (FRAMES / f"{name}.json").write_text(
        json.dumps(page.evaluate(POSITIONS), ensure_ascii=False, indent=0), encoding="utf-8"
    )


def _open(page: Page, title: str, ready: str) -> None:
    page.locator('[data-testid="stSidebar"] label').filter(
        has_text=re.compile(rf"^\s*{re.escape(title)}\s*$")
    ).click()
    _settle(page, ready)


def story(page: Page) -> None:
    _open(page, "Guided demo", "1. Healthy dashboard")
    _save(page, "healthy")
    for name, ready in (
        ("incident", "2. Incident appears"),
        ("detect", "alarm confirmed at"),
        ("cause", "Service dependency graph"),
        ("replay", "Counterfactual replay"),
    ):
        page.get_by_role("button", name="Next", exact=True).click()
        _settle(page, ready)
        _save(page, name)


def benchmark(page: Page) -> None:
    _open(page, "Benchmark", "Development change-point comparison")
    _save(page, "accuracy", "Held-out top-1 accuracy by scenario family")
    _save(page, "detection", "Timely detection rate by family")


def upload(page: Page) -> None:
    _open(page, "Your data", "Analyze uploaded data")
    for index, name in enumerate(("healthy.csv", "incident.csv", "edges.csv")):
        page.locator('input[type="file"]').nth(index).set_input_files(SAMPLE / name)
        _settle(page, name)
    _save(page, "upload")
    page.get_by_role("button", name="Analyze uploaded data").click()
    _settle(page, "Download Markdown incident report")
    _save(page, "result")


def capture(group: str, port: int) -> None:
    with sync_playwright() as playwright:
        browser = playwright.chromium.launch(headless=True, channel="chrome")
        page = browser.new_page(
            viewport={"width": WIDTH, "height": HEIGHT}, device_scale_factor=SCALE
        )
        page.goto(f"http://127.0.0.1:{port}", timeout=90_000)
        _settle(page, "When every dashboard is red")
        page.evaluate("() => document.fonts.ready")
        globals()[group](page)
        browser.close()


def main() -> None:
    if len(sys.argv) == 3:
        capture(sys.argv[1], int(sys.argv[2]))
        return
    FRAMES.mkdir(parents=True, exist_ok=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = {**os.environ, "STREAMLIT_BROWSER_GATHER_USAGE_STATS": "false"}
    server = subprocess.Popen(
        [sys.executable, "-m", "streamlit", "run", str(ROOT / "app" / "streamlit_app.py"),
         "--server.headless", "true", "--server.address", "127.0.0.1",
         "--server.port", str(port), "--client.toolbarMode", "minimal"],
        cwd=ROOT, env=environment, stdout=subprocess.DEVNULL, stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + 60
        while True:
            try:
                socket.create_connection(("127.0.0.1", port), timeout=1).close()
                break
            except OSError:
                if server.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Streamlit did not start.")
                time.sleep(0.2)
        workers = [
            subprocess.Popen([sys.executable, __file__, group, str(port)]) for group in GROUPS
        ]
        codes = [worker.wait() for worker in workers]
        print(dict(zip(GROUPS, codes)))
        if any(codes):
            raise SystemExit(1)
    finally:
        server.terminate()
        server.wait(timeout=10)


if __name__ == "__main__":
    main()
