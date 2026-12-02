"""Converts .md to .pdf (for documents we read and share with the group).

Run (from the Project folder):  python src/util_md_to_pdf.py report/plan_week_2026-11-26.md [...]
The PDF is written next to the .md. Requires: pip install markdown, Microsoft Edge.
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

EDGE = r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"

CSS = """
@page { size: A4; margin: 18mm 16mm; }
body { font-family: "Segoe UI", Arial, sans-serif; font-size: 10.5pt;
       line-height: 1.45; color: #1d1d1f; }
h1 { font-size: 20pt; border-bottom: 2px solid #2b5797; padding-bottom: 4px; color: #2b5797; }
h2 { font-size: 14pt; color: #2b5797; margin-top: 22px; page-break-after: avoid; }
h3 { font-size: 11.5pt; margin-top: 16px; page-break-after: avoid; }
table { border-collapse: collapse; width: 100%; margin: 8px 0; font-size: 9.5pt;
        page-break-inside: avoid; }
th, td { border: 1px solid #c8ccd2; padding: 4px 7px; text-align: left; vertical-align: top; }
th { background: #eef2f8; }
code { font-family: Consolas, monospace; background: #f2f3f5; padding: 0 3px;
       border-radius: 3px; font-size: 9.5pt; }
pre { background: #f2f3f5; padding: 8px 10px; border-radius: 4px; }
pre code { background: none; padding: 0; }
hr { border: none; border-top: 1px solid #d5d8dc; margin: 18px 0; }
li { margin: 2px 0; }
img { max-width: 100%; display: block; margin: 8px auto; }
"""


def convert(md_path: Path) -> Path:
    html_body = markdown.markdown(md_path.read_text(encoding="utf-8"),
                                  extensions=["tables", "fenced_code", "sane_lists"])
    base = md_path.parent.resolve().as_uri() + "/"   # images resolve relative to the .md file
    html = f"<!doctype html><html><head><meta charset='utf-8'><base href='{base}'>" \
           f"<style>{CSS}</style>" \
           f"</head><body>{html_body}</body></html>"
    pdf_path = md_path.with_suffix(".pdf")
    with tempfile.TemporaryDirectory() as tmp:
        html_path = Path(tmp) / "doc.html"
        html_path.write_text(html, encoding="utf-8")
        subprocess.run([EDGE, "--headless", "--disable-gpu", "--no-pdf-header-footer",
                        f"--user-data-dir={tmp}\\edge",
                        f"--print-to-pdf={pdf_path.resolve()}", html_path.as_uri()],
                       check=True, capture_output=True)
    return pdf_path


if __name__ == "__main__":
    for arg in sys.argv[1:]:
        print(convert(Path(arg)))
