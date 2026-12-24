"""
Regenerates the entire report with one line of code.

  1. Runs run_all.py          (data, figures, tables, model and predictions)
  2. Checks report.md         (missing figures, unfinished parts)
  3. pandoc                   report/report.md -> one HTML page with all figures
  4. Edge or Chrome           HTML page -> report/report.pdf

Run with:            python generate_report.py
Only redo the PDF:   python generate_report.py --pdf-only
Only check the text: python generate_report.py --check

Needs pandoc (https://pandoc.org) and Microsoft Edge or Google Chrome.
"""

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parent
REPORT_DIR = PROJECT_DIR / "report"
FIGURE_DIR = REPORT_DIR / "figures"
REPORT_MD = REPORT_DIR / "report.md"
REPORT_PDF = REPORT_DIR / "report.pdf"

# Text that shows a part of the report is not finished yet
UNFINISHED = ["[TODO", "[Name]", "[Insert", "[ ]"]

# Where Edge and Chrome are normally installed (Windows, Mac, Linux)
BROWSERS = [
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
    "/Applications/Microsoft Edge.app/Contents/MacOS/Microsoft Edge",
    "google-chrome",
    "chromium",
]

# Report format from the assignment: 12pt Times New Roman, 2.5cm margins
STYLE = """
<style>
@page { size: A4; margin: 2.5cm; @bottom-center { content: counter(page); font: 10pt "Times New Roman"; } }
html { font-size: 12pt; }
body { font: 12pt/1.25 "Times New Roman", Times, serif; color: #000; max-width: none; margin: 0; padding: 0; }
h1 { font-size: 16pt; margin: 14pt 0 6pt; }
h2 { font-size: 13pt; margin: 10pt 0 4pt; }
h1, h2 { break-after: avoid; }
p, ul, ol { margin: 0 0 6pt; }
table { width: 100%; border-collapse: collapse; margin: 4pt 0 8pt; font-size: 10pt; }
th, td { border: 0.5pt solid #999; padding: 2pt 5pt; text-align: left; overflow-wrap: anywhere; }
tr, figure { break-inside: avoid; }
figure { margin: 6pt 0; text-align: center; }
figcaption { font-size: 10pt; }
code { font: 9.5pt Consolas, monospace; overflow-wrap: anywhere; }
pre { background: #f5f5f5; padding: 5pt; margin: 4pt 0 8pt; white-space: pre-wrap; }
pre code { font-size: 9pt; }
a { color: #000; }
.page-break { break-before: page; }
</style>
"""


def stop(message):
    print("\nERROR:", message)
    sys.exit(1)


def find_browser():
    """Return the path of Edge or Chrome."""
    for browser in BROWSERS:
        path = shutil.which(browser)
        if path:
            return path
    stop("Microsoft Edge or Google Chrome was not found.")


def check_report():
    """Print a short check of report.md. Returns the list of missing figures."""
    text = REPORT_MD.read_text(encoding="utf-8")
    used = re.findall(r"!\[[^\]]*\]\(([^)\s]+)\)", text)
    missing = [path for path in used if not (REPORT_DIR / path).exists()]
    used_names = [Path(path).name for path in used]
    not_used = [file.name for file in sorted(FIGURE_DIR.glob("*.png"))
                if file.name not in used_names]
    unfinished = [str(number) for number, line in enumerate(text.splitlines(), start=1)
                  if any(mark in line for mark in UNFINISHED)]

    print("\n--- Report check ---")
    print("Figures in the report:", len(used))
    print("Missing figures:      ", ", ".join(missing) or "none")
    print("Figures not used:     ", ", ".join(not_used) or "none")
    print("Unfinished lines:     ", ", ".join(unfinished) or "none")
    return missing


def make_pdf(pandoc, browser):
    """Turn report.md into report.pdf."""
    # Remove the old PDF first, so an old file can never look like a new one
    try:
        REPORT_PDF.unlink(missing_ok=True)
    except PermissionError:
        stop("report.pdf is open in another program. Close it and run this again.")

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as temp:
        style_file = Path(temp) / "style.html"
        html_file = Path(temp) / "report.html"
        style_file.write_text(STYLE, encoding="utf-8")

        finished = subprocess.run([
            pandoc, str(REPORT_MD), "--from", "markdown", "--to", "html5",
            "--standalone", "--embed-resources", "--fail-if-warnings",
            "--resource-path", str(REPORT_DIR), "--include-in-header", str(style_file),
            "--metadata", "pagetitle=Team 3 report", "--metadata", "lang=en",
            "--output", str(html_file)])
        if finished.returncode != 0:
            stop("pandoc could not convert report.md (see the message above).")

        # A separate profile folder, so it also works while the browser is open
        subprocess.run([
            browser, "--headless", "--disable-gpu", "--no-pdf-header-footer",
            f"--user-data-dir={Path(temp) / 'profile'}",
            f"--print-to-pdf={REPORT_PDF}", html_file.as_uri()],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=120)

    if not REPORT_PDF.exists():
        stop("The browser did not create report.pdf.")


def main():
    parser = argparse.ArgumentParser(description="Regenerate the whole report.")
    parser.add_argument("--pdf-only", action="store_true",
                        help="skip run_all.py and only convert report.md to PDF")
    parser.add_argument("--check", action="store_true",
                        help="only check report.md, do not create anything")
    args = parser.parse_args()

    if not REPORT_MD.exists():
        stop("report/report.md was not found.")
    if args.check:
        check_report()
        return

    # Check the tools first, so we do not wait for the models and then fail
    pandoc = shutil.which("pandoc")
    if not pandoc:
        stop("pandoc was not found. Install it from https://pandoc.org and open a new terminal.")
    browser = find_browser()

    if not args.pdf_only:
        finished = subprocess.run([sys.executable, str(PROJECT_DIR / "run_all.py")],
                                  cwd=PROJECT_DIR)
        if finished.returncode != 0:
            stop("run_all.py failed, so the report was not created.")

    if check_report():
        stop("Some figures are missing, so the report was not created.")

    print("\nCreating report.pdf ...")
    make_pdf(pandoc, browser)
    print("Report saved to", REPORT_PDF.relative_to(PROJECT_DIR))


if __name__ == "__main__":
    main()
