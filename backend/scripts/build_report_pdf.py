"""Build the designed technical report PDF from docs/technical_report.md.

    .venv/Scripts/python scripts/build_report_pdf.py
    -> docs/Pramana_Technical_Report.pdf

The Markdown stays the single source (it also reads well on GitHub). This script adds the
cover page, section numerals, table and pipeline styling, and prints with headless Edge or
Chrome. Everything before the first `---` line is replaced by the cover.
"""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "docs" / "technical_report.md"
DST = ROOT / "docs" / "Pramana_Technical_Report.pdf"
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]

LIVE = "https://rithish-2914--pramana-web.us-east.modal.run"
REPO = "https://github.com/Rithish-2914/pramana"
STATS = [  # (number, label) shown on the cover; all from the report
    ("98%", "of unsupported AyurParam claims caught before anyone sees them"),
    ("0.97", "Recall@5 on the pilot gold set, with Hindi at 1.00"),
    ("1.00", "safety recall: every risky case flagged, nothing forbidden shown"),
    ("4,960", "passages from Sushruta and Charaka, each traceable to its verse"),
]
TEAM = [
    ("Bajjuri Rithish", "Team leader, B.Tech IT, VIT Vellore"),
    ("Pratibhajyot", "Ayurveda lead, BAMS, Govt. Ayurvedic College, Patiala"),
    ("Pavan Aadarsh", "B.Tech CSE, VIT Vellore"),
    ("Chirumerla Sri Likitha", "B.Tech Health Science, VIT Vellore"),
]

# A simple lotus in line art: petals rotated around one base point.
def lotus(size: int, stroke: str, opacity: float, width: float = 1.4) -> str:
    petal = "M100 150 C 72 112, 78 62, 100 28 C 122 62, 128 112, 100 150 Z"
    petals = "".join(f'<path d="{petal}" transform="rotate({a} 100 150)"/>' for a in (-64, -32, 0, 32, 64))
    inner = "".join(f'<path d="M100 150 C 86 124, 90 96, 100 78 C 110 96, 114 124, 100 150 Z" transform="rotate({a} 100 150)"/>'
                    for a in (-36, 0, 36))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 200 200" fill="none" stroke="{stroke}" '
            f'stroke-width="{width}" opacity="{opacity}" xmlns="http://www.w3.org/2000/svg">{petals}{inner}'
            f'<path d="M40 158 Q100 176 160 158"/><path d="M58 170 Q100 184 142 170"/></svg>')


def mandala(size: int, stroke: str, opacity: float) -> str:
    rings = "".join(f'<circle cx="100" cy="100" r="{r}"/>' for r in (30, 52, 74, 96))
    spokes = "".join(f'<path d="M100 100 L100 4" transform="rotate({a} 100 100)"/>' for a in range(0, 360, 15))
    dots = "".join(f'<circle cx="100" cy="26" r="3" transform="rotate({a} 100 100)"/>' for a in range(0, 360, 30))
    return (f'<svg width="{size}" height="{size}" viewBox="0 0 200 200" fill="none" stroke="{stroke}" '
            f'stroke-width="0.6" opacity="{opacity}" xmlns="http://www.w3.org/2000/svg">{rings}{spokes}{dots}</svg>')


CSS = """
@page { size: A4; margin: 20mm 17mm 18mm 17mm;
  @top-left { content: "PRAMANA"; font: 700 7.5pt "Segoe UI", sans-serif; letter-spacing: .22em; color: #b07d2a; }
  @top-right { content: "Technical and Clinical Report"; font: 7.5pt "Segoe UI", sans-serif; color: #7c8a82; }
  @bottom-right { content: counter(page); font: 700 8pt Georgia, serif; color: #1f4d3a; }
  @bottom-left { content: "AyushTech Innovate, Techfest IIT Bombay 2026-27"; font: 7.5pt "Segoe UI", sans-serif; color: #7c8a82; }
}
@page :first { margin: 0; @top-left { content: none; } @top-right { content: none; }
  @bottom-right { content: none; } @bottom-left { content: none; } }
* { box-sizing: border-box; -webkit-print-color-adjust: exact; print-color-adjust: exact; }
body { margin: 0; font: 9.8pt/1.55 "Segoe UI", "Nirmala UI", Arial, sans-serif; color: #24302a; }

/* ---------- cover ---------- */
.cover { width: 210mm; height: 297mm; position: relative; overflow: hidden; color: #f6efe0;
  background: radial-gradient(circle at 78% 18%, #2c6a4f 0%, #1a4433 38%, #0f2a20 100%);
  page-break-after: always; padding: 24mm 20mm 18mm; }
.cover .mandala { position: absolute; right: -60mm; top: -50mm; }
.cover .mandala2 { position: absolute; left: -70mm; bottom: -95mm; }
.cover .brand { font: 700 8.5pt "Segoe UI", sans-serif; letter-spacing: .32em; color: #e3b25c; }
.cover .lotus { margin: 22mm 0 4mm -4mm; }
.cover h1 { font: 400 54pt/1 Georgia, "Cambria", serif; margin: 0; letter-spacing: -.01em; color: #fbf4e4; }
.cover .deva { font: 20pt "Nirmala UI", sans-serif; color: #e3b25c; margin: 3mm 0 0; }
.cover .sub { font: italic 15pt/1.35 Georgia, serif; color: #e9dfc8; margin: 7mm 0 0; max-width: 140mm; }
.cover .kind { margin-top: 8mm; display: inline-block; border: 1px solid #e3b25c; color: #e3b25c; border-radius: 99px;
  padding: 1.6mm 4.5mm; font: 600 8.5pt "Segoe UI", sans-serif; letter-spacing: .12em; }
.cover .stats { position: absolute; left: 20mm; right: 20mm; bottom: 62mm; display: grid;
  grid-template-columns: repeat(4, 1fr); gap: 4mm; }
.cover .stat { border-top: 1.5px solid #e3b25c; padding-top: 3mm; }
.cover .stat b { display: block; font: 400 26pt/1 Georgia, serif; color: #fbf4e4; }
.cover .stat span { display: block; font-size: 7.8pt; line-height: 1.4; color: #cfc6b0; margin-top: 2mm; }
.cover .foot { position: absolute; left: 20mm; right: 20mm; bottom: 16mm; display: grid;
  grid-template-columns: 1.25fr 1fr; gap: 10mm; font-size: 8pt; color: #cfc6b0; }
.cover .foot h4 { margin: 0 0 2mm; font: 700 7pt "Segoe UI", sans-serif; letter-spacing: .2em; color: #e3b25c; }
.cover .foot .p { margin: 0 0 1.2mm; } .cover .foot .p b { color: #fbf4e4; font-weight: 600; }
.cover .foot a { color: #fbf4e4; text-decoration: none; border-bottom: 1px solid #e3b25c66; }
.cover .teamid { margin-top: 2.5mm; color: #e3b25c; }

/* ---------- body ---------- */
.lede { font: italic 10pt/1.5 Georgia, serif; color: #5b6a62; border-left: 2px solid #e3b25c;
  padding: 1mm 0 1mm 4mm; margin: 0 0 6mm; }
h2 { font: 400 19pt/1.15 Georgia, "Cambria", serif; color: #1a4433; margin: 11mm 0 4mm; page-break-after: avoid;
  display: flex; align-items: baseline; gap: 4mm; }
h2 .num { font: 400 30pt/1 Georgia, serif; color: #d29a3c; min-width: 15mm; }
h2.first { margin-top: 0; }
h3 { font: 700 10.5pt "Segoe UI", sans-serif; color: #2b5f48; margin: 6mm 0 2mm; page-break-after: avoid;
  text-transform: uppercase; letter-spacing: .06em; }
h3 .num { color: #d29a3c; margin-right: 2mm; }
p { margin: 1.5mm 0 2.8mm; }
strong { color: #1a4433; }
em { color: #3c4a43; }
a { color: #1f6b4c; }
ul, ol { margin: 1mm 0 3mm; padding-left: 5mm; }
li { margin: 1mm 0; }
li::marker { color: #d29a3c; }
hr { display: none; }
code { font: 8.4pt Consolas, "Courier New", monospace; background: #f3eee2; color: #6b3f12; padding: .2mm 1.2mm;
  border-radius: 1.2mm; }
pre { background: #10281f; border-radius: 3mm; padding: 4mm 5mm; page-break-inside: avoid; margin: 3mm 0; }
pre code { background: none; color: #e9dfc8; font-size: 8pt; line-height: 1.5; padding: 0; white-space: pre; }

table { width: 100%; border-collapse: separate; border-spacing: 0; margin: 3mm 0 5mm; font-size: 8.6pt;
  border: 1px solid #ddd5c3; border-radius: 2.5mm; overflow: hidden; page-break-inside: auto; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th { background: #1a4433; color: #f6efe0; font-weight: 600; text-align: left; padding: 2.2mm 2.6mm;
  font-size: 8.2pt; letter-spacing: .02em; }
td { padding: 2mm 2.6mm; vertical-align: top; border-top: 1px solid #ece5d6; }
tbody tr:nth-child(even) td { background: #faf6ec; }
tr.pick td { background: #fbefd5 !important; }
tr.pick td:first-child { box-shadow: inset 1mm 0 0 #d29a3c; }

/* pipeline steps */
ol.flow { list-style: none; counter-reset: s; padding: 0; margin: 3mm 0 6mm; position: relative; page-break-inside: avoid; }
ol.flow li { min-height: 10.5mm; }
td.n { white-space: nowrap; }
.end { text-align: center; margin-top: 12mm; }
ol.flow::before { content: ""; position: absolute; left: 4.1mm; top: 3mm; bottom: 3mm; width: 1.4px; background: #d8c9a4; }
ol.flow li { counter-increment: s; position: relative; padding: 1.4mm 0 1.4mm 13mm; margin: 0; }
ol.flow li::before { content: counter(s); position: absolute; left: 0; top: .8mm; width: 8.4mm; height: 8.4mm;
  border-radius: 50%; background: #1a4433; color: #f6efe0; font: 700 8.5pt/8.4mm Georgia, serif; text-align: center;
  border: 1.5px solid #e3b25c; }
ol.flow li:nth-child(5)::before, ol.flow li:nth-child(6)::before { background: #d29a3c; color: #1a4433; border-color: #1a4433; }
.flowcap { font-size: 8pt; color: #7c8a82; margin: -4mm 0 6mm 13mm; }

/* small section divider ornament */
.orn { text-align: center; margin: 8mm 0 2mm; }
"""


def cover() -> str:
    stats = "".join(f'<div class="stat"><b>{n}</b><span>{t}</span></div>' for n, t in STATS)
    team = "".join(f'<div class="p"><b>{n}</b>, {r}</div>' for n, r in TEAM)
    return f"""
<section class="cover">
  <div class="mandala">{mandala(420, "#e3b25c", .16)}</div>
  <div class="mandala2">{mandala(420, "#e3b25c", .10)}</div>
  <div class="brand">AYUSHTECH INNOVATE&nbsp;&nbsp;&nbsp;TECHFEST IIT BOMBAY 2026-27</div>
  <div class="lotus">{lotus(92, "#e3b25c", .95, 2)}</div>
  <h1>Pramana</h1>
  <div class="deva">प्रमाण, the means of valid knowledge</div>
  <div class="sub">A source-verified Ayurveda copilot built on AyurParam, where every sentence is checked against
  the Samhitas before anyone reads it.</div>
  <div class="kind">TECHNICAL AND CLINICAL REPORT&nbsp;&nbsp;/&nbsp;&nbsp;PHASE 2</div>
  <div class="stats">{stats}</div>
  <div class="foot">
    <div><h4>THE TEAM</h4>{team}<div class="teamid">Team ID TM-A600D0EF501</div></div>
    <div><h4>TRY IT</h4>
      <div class="p"><b>Live demo</b><br><a href="{LIVE}">{LIVE.replace("https://", "")}</a></div>
      <div class="p" style="margin-top:2.5mm"><b>Open source, MIT</b><br><a href="{REPO}">{REPO.replace("https://", "")}</a></div>
      <div class="p" style="margin-top:2.5mm">29 November 2026</div>
    </div>
  </div>
</section>"""


def body_html(md_text: str) -> str:
    # The cover replaces the title block (everything before the first horizontal rule).
    _, _, rest = md_text.partition("\n---\n")
    lede_m = re.search(r"^\*(Updated[^*]+)\*$", md_text, re.M)
    html = markdown.markdown(rest, extensions=["tables", "fenced_code", "sane_lists"])
    # Section numerals: <h2>1. Title</h2> -> big gold numeral.
    first = [True]

    def h2(m):
        cls = ' class="first"' if first[0] else ""
        first[0] = False
        return f'<h2{cls}><span class="num">{int(m.group(1)):02d}</span><span>{m.group(2)}</span></h2>'

    html = re.sub(r"<h2>(\d+)\.\s*(.+?)</h2>", h2, html)
    html = re.sub(r"<h3>(\d+\.\d+)\s*(.+?)</h3>", r'<h3><span class="num">\1</span>\2</h3>', html)
    # Rows whose first cell is bold are the configuration we chose: highlight them.
    html = re.sub(r"<tr>\s*<td><strong>", '<tr class="pick">\n<td><strong>', html)
    # The question pipeline as numbered steps.
    html = re.sub(r"<!-- flow -->\s*<ol>", '<ol class="flow">', html)
    html = html.replace('</ol>\n<table>', '</ol>\n<div class="flowcap">Steps 5 and 6, verification and safety, are what '
                        'keep unsupported or unsafe text from reaching the reader.</div>\n<table>', 1)
    html = re.sub(r"<td>((?:<strong>)?\d[\d.,%]* of \d+)", r'<td class="n">\1', html)
    lede = ""
    if lede_m:
        lede = '<div class="lede">' + markdown.markdown(lede_m.group(1))[3:-4] + "</div>"
    # The intro note is shown on its own above section 1, so drop its copy from the body.
    html = html.replace(markdown.markdown("*" + lede_m.group(1) + "*") if lede_m else "\0", "")
    end = f'<div class="end">{lotus(46, "#d29a3c", .9, 2.2)}</div>'
    return lede + html + end


def main() -> int:
    md_text = SRC.read_text(encoding="utf-8")
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Pramana: Technical and Clinical Report</title>"
            f"<style>{CSS}</style></head><body>{cover()}<main>{body_html(md_text)}</main></body></html>")
    browser = next((b for b in BROWSERS if Path(b).exists()), None) or shutil.which("msedge") or shutil.which("chrome")
    if not browser:
        print("No Edge/Chrome found")
        return 1
    with tempfile.TemporaryDirectory() as tmp:
        src = Path(tmp) / "report.html"
        src.write_text(page, encoding="utf-8")
        if "--html" in sys.argv:
            shutil.copy(src, DST.with_suffix(".html"))
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={Path(tmp) / 'profile'}", f"--print-to-pdf={DST}", src.as_uri()],
                       check=True, capture_output=True, timeout=180)
    print(f"Wrote {DST} ({DST.stat().st_size // 1024} KB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
