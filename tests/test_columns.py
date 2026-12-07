"""Two-column handling, the fix behind docs/real-document-evaluation.md."""

from pathlib import Path

from reportlab.lib.pagesizes import LETTER
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.platypus import BaseDocTemplate, Frame, FrameBreak, PageTemplate, Paragraph

from app.ingestion.pdf_extractor import extract_pdf

LEFT = (
    "Keep the coupling aligned within the tolerance on the nameplate, because a misaligned shaft "
    "will overload the bearings and shorten their service life considerably."
)
RIGHT = (
    "Record the inlet pressure at every shift change, since a gradual drop usually points to a "
    "partly blocked strainer long before the pump starts to cavitate audibly."
)


def _two_columns(path: Path, title: bool) -> str:
    width, height = LETTER
    margin, gap = 50, 30
    col = (width - 2 * margin - gap) / 2
    top = height - margin - (60 if title else 0)
    doc = BaseDocTemplate(str(path), pagesize=LETTER)
    frames = [
        Frame(margin, margin, col, top - margin),
        Frame(margin + col + gap, margin, col, top - margin),
    ]

    def draw_title(canvas, _doc):
        if title:
            canvas.setFont("Helvetica-Bold", 20)
            canvas.drawString(margin, height - margin - 20, "Maintenance Tip Sheet")

    doc.addPageTemplates([PageTemplate(frames=frames, onPage=draw_title)])
    body = ParagraphStyle("Body", parent=getSampleStyleSheet()["BodyText"], fontSize=10)
    doc.build(
        [Paragraph(f"{LEFT} {LEFT}", body), FrameBreak(), Paragraph(f"{RIGHT} {RIGHT}", body)]
    )
    return " ".join(b.text for b in extract_pdf(path).blocks)


def test_columns_are_read_one_after_the_other(tmp_path):
    text = _two_columns(tmp_path / "cols.pdf", title=False)
    assert LEFT in text and RIGHT in text  # not interleaved line by line
    assert text.index(LEFT) < text.index(RIGHT)


def test_full_width_title_stays_first(tmp_path):
    text = _two_columns(tmp_path / "title.pdf", title=True)
    assert text.index("Maintenance Tip Sheet") < text.index(LEFT) < text.index(RIGHT)
