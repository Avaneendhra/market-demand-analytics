"""Capture README screenshots of every dashboard tab with a headless Chromium browser (Edge or Chrome).

Usage:  python scripts/capture_screenshots.py        (run the pipeline first)
"""
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "docs" / "index.html"
OUT = ROOT / "docs" / "screenshots"
TABS = ["overview", "demand", "customers", "pricing", "experiment", "markets"]
BROWSERS = [r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
            r"C:\Program Files\Google\Chrome\Application\chrome.exe",
            "google-chrome", "chromium", "chromium-browser", "microsoft-edge", "msedge"]


def find_browser() -> str:
    for b in BROWSERS:
        path = shutil.which(b) or (b if Path(b).exists() else None)
        if path:
            return path
    sys.exit("No Chromium-based browser (Edge/Chrome) found.")


def main(width: int = 1360, height: int = 1060, scale: float = 1.5):
    if not DASHBOARD.exists():
        sys.exit("docs/index.html not found: run `python run_pipeline.py` first.")
    OUT.mkdir(parents=True, exist_ok=True)
    exe = find_browser()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        for tab in TABS:
            png = OUT / f"{tab}.png"
            subprocess.run([exe, "--headless=new", "--disable-gpu", "--no-first-run", "--hide-scrollbars",
                            f"--user-data-dir={profile}", f"--window-size={width},{height}",
                            f"--force-device-scale-factor={scale}", "--virtual-time-budget=12000",
                            f"--screenshot={png}", f"{DASHBOARD.as_uri()}#{tab}"],
                           check=True, capture_output=True, timeout=180)
            img = Image.open(png).convert("RGB")
            img.save(png, optimize=True)
            print(f"{png.relative_to(ROOT)}  {img.size[0]}x{img.size[1]}  {png.stat().st_size / 1024:.0f} KB")


if __name__ == "__main__":
    main()
