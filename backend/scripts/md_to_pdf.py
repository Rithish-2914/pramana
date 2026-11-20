"""Render a Markdown document to an A4 PDF via headless Microsoft Edge (or Chrome).

    .venv/Scripts/python scripts/md_to_pdf.py ../docs/phase1_proposal.md ../docs/Pramana_Phase1_Proposal.pdf [--bw]

--bw renders black-and-white (no colour fills; colour emoji replaced by plain symbols).

Placeholders such as `<TEAM-ID>` are highlighted so nothing unfinished is submitted by mistake.
"""

from __future__ import annotations

import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

CSS = """
@page { size: A4; margin: 16mm 15mm 16mm 15mm; }
* { box-sizing: border-box; }
body { font-family: "Segoe UI", "Nirmala UI", Arial, sans-serif; font-size: 10.2pt; line-height: 1.45;
       color: #1d2621; margin: 0; }
h1 { font-size: 19pt; color: #1f4d3a; margin: 0 0 4pt; line-height: 1.2; }
h2 { font-size: 13pt; color: #1f4d3a; border-bottom: 1.5px solid #c9d8cf; padding-bottom: 2pt;
     margin: 15pt 0 6pt; page-break-after: avoid; }
h3 { font-size: 11pt; color: #2b5f48; margin: 11pt 0 4pt; page-break-after: avoid; }
p { margin: 4pt 0 6pt; }
ul, ol { margin: 3pt 0 6pt; padding-left: 18pt; }
li { margin: 1.5pt 0; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #eef5f0; border-left: 3px solid #2f6b4f; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 8pt; font-size: 9.2pt; }
tr { page-break-inside: avoid; } thead { display: table-header-group; }
th, td { border: 1px solid #cdd6d0; padding: 3.5pt 5pt; vertical-align: top; text-align: left; }
th { background: #e5efe8; }
code { font-family: Consolas, "Courier New", monospace; font-size: 8.8pt; background: #f1f3f1; padding: 0 2pt; }
pre { background: #f6f8f6; border: 1px solid #dfe5e1; padding: 6pt; overflow: hidden; page-break-inside: avoid; }
pre code { font-size: 7.4pt; line-height: 1.25; background: none; padding: 0; white-space: pre; }
hr { border: 0; border-top: 1px solid #cdd6d0; margin: 10pt 0; }
.placeholder { background: #ffe08a; color: #6b3d00; font-weight: 600; padding: 0 2pt; }
em { color: #2b3a33; }
"""


# Black-and-white print: black text and rules, no coloured fills, colour emoji replaced.
BW_CSS = """
body, em { color: #000; }
h1, h2, h3 { color: #000; }
h2 { border-bottom: 1.5px solid #000; }
blockquote { background: none; border-left: 3px solid #000; }
th { background: none; border-bottom: 1.5px solid #000; }
th, td { border-color: #777; }
code, pre { background: none; }
pre { border-color: #777; }
hr { border-top-color: #777; }
.placeholder { background: none; color: #000; border: 1px dashed #000; }
"""
BW_TEXT = {"✅": "✓", "🔨": "…", "❌": "✗"}


def render(md_text: str, title: str, bw: bool = False) -> str:
    if bw:
        for emoji, plain in BW_TEXT.items():
            md_text = md_text.replace(emoji, plain)
    body = markdown.markdown(md_text, extensions=["tables", "fenced_code", "sane_lists"])
    # Highlight unfinished placeholders like <TEAM-ID> or <NAME, BAMS/MD/PhD, Institution>
    # (only simple names, so real content like `<context>...<user>...<assistant>` is not flagged)
    body = re.sub(r"<code>(&lt;[A-Za-z][A-Za-z0-9 ,/\-]{0,58}&gt;)</code>", r'<span class="placeholder">\1</span>', body)
    css = CSS + (BW_CSS if bw else "")
    return (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>{html.escape(title)}</title>"
            f"<style>{css}</style></head><body>{body}</body></html>")


def main(src: str, dst: str, bw: bool = False) -> int:
    src_p, dst_p = Path(src).resolve(), Path(dst).resolve()
    text = src_p.read_text(encoding="utf-8")
    title = next((l.lstrip("# ").strip() for l in text.splitlines() if l.startswith("# ")), src_p.stem)
    browser = next((b for b in BROWSERS if Path(b).exists()), None) or shutil.which("msedge") or shutil.which("chrome")
    if not browser:
        print("No Edge/Chrome found")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        page = Path(tmp) / "doc.html"
        page.write_text(render(text, title, bw=bw), encoding="utf-8")
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--user-data-dir={Path(tmp) / 'profile'}", f"--print-to-pdf={dst_p}", page.as_uri()]
        subprocess.run(cmd, check=True, capture_output=True, timeout=120)
    left = re.findall(r"`(<[A-Za-z][A-Za-z0-9 ,/\-]{0,58}>)`", text)
    print(f"Wrote {dst_p} ({dst_p.stat().st_size // 1024} KB)")
    if left:
        print("Placeholders still to fill:", ", ".join(dict.fromkeys(left)))
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if a != "--bw"]
    if len(args) != 2:
        sys.exit(__doc__)
    sys.exit(main(args[0], args[1], bw="--bw" in sys.argv))
