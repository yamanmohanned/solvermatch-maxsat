#!/usr/bin/env python3
"""Convert ``REPORT.md`` to a Word document and a PDF.

    python scripts/build_report.py     # (re)generate REPORT.md from outputs/
    python scripts/export_report.py    # REPORT.md -> SolverMatch_Report.docx -> SolverMatch_Report.pdf

Needs ``pandoc`` and LibreOffice (``soffice``). The PDF is rendered from the DOCX so the two files show the same content.
The DOCX is post-processed only for layout (A4, narrower margins, smaller table text); no content is changed.
"""
from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = "SolverMatch_Report"
TITLE = "SolverMatch: Learning to Choose the Best MaxSAT Solver"
SECT = ('<w:sectPr><w:pgSz w:w="11906" w:h="16838"/>'
        '<w:pgMar w:top="1000" w:right="1000" w:bottom="1000" w:left="1000" w:header="500" w:footer="500" w:gutter="0"/></w:sectPr>')
TABLE_STYLE = ('<w:style w:type="paragraph" w:customStyle="1" w:styleId="TableText"><w:name w:val="Table Text"/>'
               '<w:basedOn w:val="Compact"/><w:qFormat/><w:pPr><w:spacing w:before="20" w:after="20"/></w:pPr>'
               '<w:rPr><w:sz w:val="17"/><w:szCs w:val="17"/></w:rPr></w:style>')


def relayout(docx: Path) -> None:
    """A4 page, 0.7-inch margins, 10.5 pt body text, 8.5 pt table text."""
    with zipfile.ZipFile(docx) as zf:
        parts = {n: zf.read(n) for n in zf.namelist()}
    doc = parts["word/document.xml"].decode("utf-8")
    doc = re.sub(r"<w:sectPr.*?</w:sectPr>", "", doc, flags=re.S)
    doc = doc.replace("</w:body>", SECT + "</w:body>")
    doc = re.sub(r"<w:tbl>.*?</w:tbl>", lambda m: m.group(0).replace('<w:pStyle w:val="Compact" />', '<w:pStyle w:val="TableText" />')
                 .replace('<w:pStyle w:val="Compact"/>', '<w:pStyle w:val="TableText"/>'), doc, flags=re.S)
    sty = parts["word/styles.xml"].decode("utf-8")
    sty = sty.replace('<w:sz w:val="24" />', '<w:sz w:val="21" />', 1).replace('<w:szCs w:val="24" />', '<w:szCs w:val="21" />', 1)
    sty = re.sub(r'<w:style [^>]*w:styleId="VerbatimChar".*?</w:style>',          # inline code: 9 pt instead of 11 pt
                 lambda m: m.group(0).replace('<w:sz w:val="22" />', '<w:sz w:val="18" /><w:szCs w:val="18" />'), sty, count=1, flags=re.S)
    sty = sty.replace("</w:styles>", TABLE_STYLE + "</w:styles>")
    parts["word/document.xml"], parts["word/styles.xml"] = doc.encode("utf-8"), sty.encode("utf-8")
    tmp = docx.with_suffix(".tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as zf:
        for n, b in parts.items():
            zf.writestr(n, b)
    tmp.replace(docx)


def main() -> int:
    pandoc, soffice = shutil.which("pandoc"), shutil.which("soffice")
    if not pandoc or not soffice:
        print("error: pandoc and LibreOffice (soffice) are required", file=sys.stderr)
        return 2
    docx, pdf = ROOT / f"{NAME}.docx", ROOT / f"{NAME}.pdf"
    text = (ROOT / "REPORT.md").read_text(encoding="utf-8")
    body = re.sub(r"\A# [^\n]*\n", "", text)             # the title comes from the metadata in the Word file
    subprocess.run([pandoc, "-f", "markdown-smart-citations", "-o", str(docx), "--resource-path", str(ROOT),
                    "--metadata", f"title={TITLE}", "--columns", "60"], input=body.encode("utf-8"), cwd=ROOT, check=True)
    relayout(docx)
    with tempfile.TemporaryDirectory() as tmp:       # private profile dir: no clash with another soffice instance
        subprocess.run([soffice, f"-env:UserInstallation=file://{tmp}/profile", "--headless", "--convert-to", "pdf",
                        "--outdir", tmp, str(docx)], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        shutil.copyfile(Path(tmp) / f"{NAME}.pdf", pdf)
    print(f"wrote {docx.name} ({docx.stat().st_size / 1024:.0f} KiB) and {pdf.name} ({pdf.stat().st_size / 1024:.0f} KiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
