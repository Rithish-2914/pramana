"""Capture screenshots of the live site for the report (docs/images/).

    .venv/Scripts/python scripts/capture_screenshots.py [name ...]

Uses headless Edge or Chrome. Questions are asked through the page's ?q= link, so each shot
shows a real answer from the deployed server. Warm the server first (open the site once).
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from urllib.parse import quote

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "images"
SITE = "https://rithish-2914--pramana-web.us-east.modal.run/"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]
# name: (url, width, height, wait in ms)
SHOTS = {
    "home": (SITE, 1440, 790, 8000),
    "answer": (SITE + "?view=app&q=" + quote("Why should fish not be eaten with milk?"), 1440, 1430, 25000),
    "safety": (SITE + "?view=app&pregnant=1&q=" + quote("What is the treatment approach for Prameha?"), 1440, 1100, 25000),
    "hindi": (SITE + "?view=app&mode=study&q=" + quote("मछली को दूध के साथ क्यों नहीं खाना चाहिए?"), 1440, 1100, 60000),
    "samprapti": (SITE + "?view=graph", 1440, 600, 20000),
    "mobile": (SITE, 390, 844, 8000),
}


def main() -> int:
    browser = next((b for b in BROWSERS if Path(b).exists()), None) or shutil.which("msedge")
    if not browser:
        print("No Edge/Chrome found")
        return 1
    OUT.mkdir(parents=True, exist_ok=True)
    names = sys.argv[1:] or list(SHOTS)
    for name in names:
        url, w, h, wait = SHOTS[name]
        dst = OUT / f"site_{name}.png"
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([browser, "--headless=new", "--disable-gpu", "--hide-scrollbars", f"--window-size={w},{h}",
                            f"--virtual-time-budget={wait}", f"--user-data-dir={Path(tmp) / 'p'}",
                            f"--screenshot={dst}", url], check=True, capture_output=True, timeout=wait / 1000 + 120)
        print(f"{name}: {dst.name} ({dst.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
