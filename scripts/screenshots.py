"""Capture the seven WhyBroke pages at a 1920x1080 browser viewport."""

from __future__ import annotations

import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import time

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parents[1]
OUTPUT = ROOT / "screenshots"
PAGES = (
    "The problem",
    "Guided demo",
    "Investigate an incident",
    "Benchmark",
    "Detect from your data",
    "Your data",
    "About and limits",
)


def _chrome_path() -> str | None:
    candidates = (
        Path(os.environ.get("PROGRAMFILES", "C:/Program Files"))
        / "Google/Chrome/Application/chrome.exe",
        Path(os.environ.get("PROGRAMFILES(X86)", "C:/Program Files (x86)"))
        / "Microsoft/Edge/Application/msedge.exe",
    )
    return next((str(path) for path in candidates if path.exists()), None)


def _wait_for_server(process: subprocess.Popen[bytes], port: int) -> float:
    started = time.monotonic()
    deadline = started + 90
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(
                f"Streamlit exited before becoming ready (code {process.returncode})."
            )
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                return time.monotonic() - started
        except OSError:
            time.sleep(0.2)
    raise TimeoutError("Streamlit did not start within 90 seconds.")


def main() -> None:
    OUTPUT.mkdir(exist_ok=True)
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    environment = os.environ.copy()
    environment["STREAMLIT_BROWSER_GATHER_USAGE_STATS"] = "false"
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(ROOT / "app" / "streamlit_app.py"),
            "--server.headless",
            "true",
            "--server.address",
            "127.0.0.1",
            "--server.port",
            str(port),
        ],
        cwd=ROOT,
        env=environment,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.STDOUT,
    )
    try:
        startup_seconds = _wait_for_server(process, port)
        print(f"Streamlit ready in {startup_seconds:.2f}s")
        with sync_playwright() as playwright:
            chrome = _chrome_path()
            if chrome:
                browser = playwright.chromium.launch(
                    headless=True, executable_path=chrome
                )
            else:
                browser = playwright.chromium.launch(headless=True)
            page = browser.new_page(
                viewport={"width": 1920, "height": 1080},
                device_scale_factor=1,
            )
            page.goto(
                f"http://127.0.0.1:{port}",
                wait_until="domcontentloaded",
                timeout=90_000,
            )
            page.get_by_role(
                "heading", name="When every dashboard is red, which service started it?"
            ).wait_for(timeout=90_000)
            for index, title in enumerate(PAGES):
                if index:
                    page.locator('[data-testid="stSidebar"] label').filter(
                        has_text=re.compile(rf"^\s*{re.escape(title)}\s*$")
                    ).click()
                    page.get_by_role("heading", name=title).wait_for(timeout=90_000)
                page.locator('[data-testid="stSpinner"]').wait_for(
                    state="detached", timeout=90_000
                )
                page.wait_for_timeout(5000)
                page.locator('[data-testid="stMain"]').evaluate(
                    "el => el.scrollTo(0, 0)"
                )
                if title == "Investigate an incident":
                    page.wait_for_function(
                        "() => document.querySelectorAll('[data-testid=\"stPlotlyChart\"]').length >= 4",
                        timeout=90_000,
                    )
                filename = f"{index + 1:02d}-{title.lower().replace(' ', '-')}.png"
                page.screenshot(
                    path=str(OUTPUT / filename),
                    full_page=False,
                )
                if title == "Investigate an incident":
                    page.locator('[data-testid="stMain"]').evaluate(
                        "el => el.scrollTo(0, 1100)"
                    )
                    page.wait_for_timeout(1500)
                    page.mouse.move(1900, 10)
                    page.screenshot(
                        path=str(OUTPUT / "03-investigation-graph.png"),
                        full_page=False,
                    )
                    page.locator('[data-testid="stMain"]').evaluate(
                        "el => el.scrollTo(0, 0)"
                    )
            browser.close()
    finally:
        process.terminate()
        try:
            process.wait(timeout=10)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()


if __name__ == "__main__":
    main()
