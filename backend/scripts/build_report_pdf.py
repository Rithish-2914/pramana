"""Build the technical report PDF from docs/technical_report.md.

    .venv/Scripts/python scripts/build_report_pdf.py
    -> docs/Pramana_Technical_Report.pdf

A formal, black-and-white layout that prints well: a title page, numbered sections, ruled
tables and page numbers. The Markdown stays the single source (it also reads well on GitHub);
everything before its first `---` line is replaced by the title page.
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
TEAM = [
    ("Bajjuri Rithish", "Team Leader", "B.Tech Information Technology, VIT Vellore"),
    ("Pratibhajyot", "Member", "BAMS, Govt. Ayurvedic College, Patiala, Punjab"),
    ("Pavan Aadarsh", "Member", "B.Tech Computer Science and Engineering, VIT Vellore"),
    ("Chirumerla Sri Likitha", "Member", "B.Tech Health Science, VIT Vellore"),
]
SUMMARY = [  # key results for the summary box on the title page; all from the report
    ("Claims removed by the verifier", "98% of AyurParam's unsupported claims"),
    ("Retrieval Recall@5 (pilot set)", "0.97 (Hindi 1.00)"),
    ("Safety recall", "1.00"),
    ("Shown sentences faithful to their source", "59 of 59"),
    ("Quotes that answer the question", "74% with the new quote picker (51% before)"),
    ("Classical passages indexed", "4,960 (Sushruta and Charaka Samhitas)"),
]

CSS = """
@page { size: A4; margin: 24mm 22mm 22mm 22mm;
  @top-left { content: "Pramana: Technical and Clinical Report"; font: italic 8.5pt "Times New Roman", serif; color: #000;
    border-bottom: .5pt solid #000; vertical-align: bottom; padding-bottom: 2mm; }
  @top-right { content: "Team TM-A600D0EF501"; font: italic 8.5pt "Times New Roman", serif; color: #000;
    border-bottom: .5pt solid #000; vertical-align: bottom; padding-bottom: 2mm; }
  @bottom-center { content: "Page " counter(page) " of " counter(pages); font: 9pt "Times New Roman", serif; color: #000; }
}
@page :first { @top-left { content: none; border: 0; } @top-right { content: none; border: 0; }
  @bottom-center { content: none; } }
* { box-sizing: border-box; }
body { margin: 0; font: 11pt/1.45 "Times New Roman", "Nirmala UI", serif; color: #000; text-align: justify;
  hyphens: auto; }

/* ---------- title page ---------- */
.title-page { height: 245mm; display: flex; flex-direction: column; text-align: center; page-break-after: always; }
.tp-org { font: 700 11pt "Times New Roman", serif; letter-spacing: .08em; text-transform: uppercase; }
.tp-org2 { font: 11pt "Times New Roman", serif; margin-top: 1.5mm; }
.tp-rule { border: 0; border-top: 1.5pt solid #000; margin: 9mm 30mm 0; }
.tp-rule.thin { border-top: .5pt solid #000; margin-top: 1mm; }
.tp-kind { margin-top: 22mm; font: 12pt "Times New Roman", serif; letter-spacing: .3em; text-transform: uppercase; }
.tp-title { font: 700 40pt/1.1 "Times New Roman", serif; margin: 6mm 0 0; letter-spacing: .02em; }
.tp-deva { font: 15pt "Nirmala UI", serif; margin-top: 2mm; }
.tp-sub { font: italic 13.5pt/1.4 "Times New Roman", serif; margin: 7mm 22mm 0; }
.tp-phase { margin-top: 8mm; font: 11pt "Times New Roman", serif; }
.tp-summary { margin: 14mm 12mm 0; border: .75pt solid #000; text-align: left; }
.tp-summary .h { font: 700 9.5pt "Times New Roman", serif; text-transform: uppercase; letter-spacing: .12em;
  border-bottom: .75pt solid #000; padding: 1.8mm 4mm; }
.tp-summary table { margin: 0; border: 0; font-size: 10pt; }
.tp-summary td { border: 0; border-bottom: .3pt solid #999; padding: 1.6mm 4mm; }
.tp-summary tr:last-child td { border-bottom: 0; }
.tp-summary td:last-child { font-weight: 700; }
.tp-bottom { margin-top: auto; }
.tp-team { width: 100%; border-collapse: collapse; font-size: 10pt; text-align: left; margin: 0 0 5mm; }
.tp-team th { font: 700 9pt "Times New Roman", serif; text-transform: uppercase; letter-spacing: .08em;
  border-top: 1pt solid #000; border-bottom: .5pt solid #000; padding: 1.5mm 2mm; background: none; }
.tp-team td { padding: 1.3mm 2mm; border: 0; }
.tp-team tr:last-child td { border-bottom: 1pt solid #000; }
.tp-meta { font-size: 10pt; line-height: 1.6; }
.tp-meta b { font-weight: 700; }

/* ---------- body ---------- */
.note { font: italic 10pt/1.45 "Times New Roman", serif; border-top: .5pt solid #000; border-bottom: .5pt solid #000;
  padding: 2mm 0; margin: 0 0 6mm; text-align: left; }
h2 { font: 700 14pt/1.2 "Times New Roman", serif; margin: 9mm 0 3mm; page-break-after: avoid; text-align: left; }
h2.first { margin-top: 0; }
h2 .num { display: inline-block; min-width: 9mm; }
h3 { font: 700 italic 11.5pt "Times New Roman", serif; margin: 6mm 0 2mm; page-break-after: avoid; text-align: left; }
h3 .num { font-style: normal; display: inline-block; min-width: 11mm; }
p { margin: 0 0 2.6mm; }
strong { font-weight: 700; }
a { color: #000; text-decoration: none; }
ul, ol { margin: 1mm 0 3mm; padding-left: 7mm; }
li { margin: .8mm 0; }
hr { display: none; }
code { font: 9pt "Courier New", monospace; }
pre { border: .5pt solid #000; padding: 3mm 4mm; page-break-inside: avoid; margin: 3mm 0; text-align: left; }
pre code { font-size: 8.6pt; line-height: 1.45; white-space: pre; }

/* booktabs-style tables */
table { width: 100%; border-collapse: collapse; margin: 3mm 0 2mm; font-size: 9.5pt; line-height: 1.35;
  border-top: 1.2pt solid #000; border-bottom: 1.2pt solid #000; text-align: left; page-break-inside: auto; }
thead { display: table-header-group; }
tr { page-break-inside: avoid; }
th { font-weight: 700; border-bottom: .6pt solid #000; padding: 1.6mm 2mm; vertical-align: bottom; }
td { padding: 1.3mm 2mm; vertical-align: top; border-bottom: .25pt solid #bbb; }
tbody tr:last-child td { border-bottom: 0; }
td.n { white-space: nowrap; }
.tcap { font: italic 9.5pt "Times New Roman", serif; margin: 0 0 4mm; text-align: left; }

/* screenshots */
figure { margin: 4mm 0 5mm; page-break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 205mm; border: .5pt solid #000; }
figcaption { font: italic 9.5pt/1.4 "Times New Roman", serif; margin-top: 2mm; text-align: left; }
figcaption::first-line { font-style: italic; }

/* the question pipeline */
.flowbox { border: .75pt solid #000; padding: 3mm 5mm 2mm; margin: 3mm 0 5mm; page-break-inside: avoid; }
.flowbox .h { font: 700 9.5pt "Times New Roman", serif; text-transform: uppercase; letter-spacing: .12em; margin-bottom: 1.5mm; }
.flowbox ol { margin: 0; padding-left: 6mm; }
.flowbox li { margin: .6mm 0; text-align: left; }
"""


def title_page() -> str:
    summary = "".join(f"<tr><td>{k}</td><td>{v}</td></tr>" for k, v in SUMMARY)
    team = "".join(f"<tr><td>{n}</td><td>{r}</td><td>{a}</td></tr>" for n, r, a in TEAM)
    return f"""
<section class="title-page">
  <div class="tp-org">AyushTech Innovate: National Open Ayurveda AI Challenge</div>
  <div class="tp-org2">Techfest 2026-27, Indian Institute of Technology Bombay<br>
    in association with the Ministry of Ayush and the All India Institute of Ayurveda</div>
  <hr class="tp-rule"><hr class="tp-rule thin">
  <div class="tp-kind">Technical and Clinical Report</div>
  <div class="tp-title">PRAMANA</div>
  <div class="tp-deva">à¤ªà¥à¤°à¤®à¤¾à¤£</div>
  <div class="tp-sub">A source-verified Ayurveda copilot built on AyurParam, in which every sentence is checked
    against the classical Samhitas before it is shown</div>
  <div class="tp-phase">Phase 2 Submission: Open Repository, Working Prototype and Live Demonstration</div>
  <div class="tp-summary"><div class="h">Summary of results (pilot gold set, 45 questions)</div>
    <table>{summary}</table></div>
  <div class="tp-bottom">
    <table class="tp-team"><thead><tr><th>Name</th><th>Role</th><th>Affiliation</th></tr></thead><tbody>{team}</tbody></table>
    <div class="tp-meta">
      <b>Team ID:</b> TM-A600D0EF501 &nbsp;&nbsp; <b>Date:</b> 6 December 2026<br>
      <b>Live demonstration:</b> {LIVE}<br>
      <b>Source code (MIT licence):</b> {REPO}
    </div>
  </div>
</section>"""


def body_html(md_text: str) -> str:
    # The title page replaces the Markdown's title block (everything before the first rule).
    _, _, rest = md_text.partition("\n---\n")
    note_m = re.search(r"^\*(Updated[^*]+)\*$", md_text, re.M)
    html = markdown.markdown(rest, extensions=["tables", "fenced_code", "sane_lists"])
    first = [True]

    def h2(m):
        cls = ' class="first"' if first[0] else ""
        first[0] = False
        return f'<h2{cls}><span class="num">{m.group(1)}.</span>{m.group(2)}</h2>'

    html = re.sub(r"<h2>(\d+)\.\s*(.+?)</h2>", h2, html)
    html = re.sub(r"<h3>(\d+\.\d+)\s*(.+?)</h3>", r'<h3><span class="num">\1</span>\2</h3>', html)
    html = re.sub(r"<td>((?:<strong>)?\d[\d.,%]* of \d+)", r'<td class="n">\1', html)
    # The question pipeline as a boxed, numbered procedure.
    html = re.sub(r"<p>The path a question takes:</p>\s*<!-- flow -->\s*<ol>(.*?)</ol>",
                  r'<div class="flowbox"><div class="h">Processing steps for each question</div><ol>\1</ol></div>',
                  html, flags=re.S)
    # Number the tables.
    count = [0]

    def table(m):
        count[0] += 1
        return f'{m.group(0)}<div class="tcap">Table {count[0]}</div>'

    html = re.sub(r"</table>", table, html)
    # Screenshots: Markdown images become numbered figures with the alt text as the caption.
    def figure(m: re.Match) -> str:
        alt, src = m.group(1), m.group(2)
        uri = (SRC.parent / src).resolve().as_uri()
        return f'<figure><img src="{uri}" alt=""><figcaption>{alt}</figcaption></figure>'

    html = re.sub(r'<p><img alt="([^"]*)" src="([^"]+)"\s*/?></p>', figure, html)
    note = '<div class="note">' + markdown.markdown(note_m.group(1))[3:-4] + "</div>" if note_m else ""
    return note + html


def main() -> int:
    md_text = SRC.read_text(encoding="utf-8")
    page = (f"<!doctype html><html lang='en'><head><meta charset='utf-8'><title>Pramana: Technical and Clinical Report</title>"
            f"<style>{CSS}</style></head><body>{title_page()}<main>{body_html(md_text)}</main></body></html>")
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
