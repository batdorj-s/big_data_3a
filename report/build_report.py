"""Build report.docx from report.md (pandoc), add table borders, then export PDF via Microsoft Word (macOS)."""
import subprocess
from pathlib import Path

from docx import Document
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Pt

HERE = Path(__file__).resolve().parent
md, docx_path, pdf_path = HERE / "report.md", HERE / "report.docx", HERE / "report.pdf"

subprocess.run(["pandoc", str(md), "-o", str(docx_path), "--reference-doc", str(HERE / "reference.docx"),
                "--resource-path", str(HERE)], check=True)

doc = Document(docx_path)
for t in doc.tables:
    borders = OxmlElement("w:tblBorders")
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        e = OxmlElement(f"w:{edge}")
        e.set(qn("w:val"), "single"); e.set(qn("w:sz"), "4"); e.set(qn("w:color"), "8C8C8C")
        borders.append(e)
    t._tbl.tblPr.append(borders)
    for i, row in enumerate(t.rows):
        for cell in row.cells:
            if i == 0:
                shd = OxmlElement("w:shd")
                shd.set(qn("w:val"), "clear"); shd.set(qn("w:fill"), "1F3864")
                cell._tc.get_or_add_tcPr().append(shd)
            for p in cell.paragraphs:
                p.paragraph_format.space_after = Pt(0)
                for r in p.runs:
                    r.font.size = Pt(9.5)
                    if i == 0:
                        r.font.bold = True
                        r.font.color.rgb = __import__("docx").shared.RGBColor(255, 255, 255)
doc.save(docx_path)
print("docx ->", docx_path)

html_path = HERE / "report.html"
subprocess.run(["pandoc", str(md), "-s", "--embed-resources", "--css", str(HERE / "report.css"),
                "--resource-path", str(HERE), "-o", str(html_path), "--metadata", "pagetitle=Тайлан"], check=True)
chrome = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
subprocess.run([chrome, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                f"--print-to-pdf={pdf_path}", html_path.as_uri()], check=True, capture_output=True)
print("pdf ->", pdf_path)
