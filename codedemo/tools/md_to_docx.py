"""Convert INTEGRATION.md -> INTEGRATION.docx."""
import sys
from pathlib import Path

import markdown
from htmldocx import HtmlToDocx
from docx import Document
from docx.shared import Pt

SRC = Path(r"d:\computex-rectangle\INTEGRATION.md")
DST = Path(r"d:\computex-rectangle\INTEGRATION.docx")

md_text = SRC.read_text(encoding="utf-8")
html = markdown.markdown(
    md_text,
    extensions=["tables", "fenced_code", "nl2br"],
)

doc = Document()
style = doc.styles["Normal"]
style.font.name = "Microsoft JhengHei"
style.font.size = Pt(11)

parser = HtmlToDocx()
parser.add_html_to_document(html, doc)

doc.save(DST)
print(f"saved: {DST} ({DST.stat().st_size // 1024} KB)")
