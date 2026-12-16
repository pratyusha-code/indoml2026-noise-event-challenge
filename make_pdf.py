from pathlib import Path
import re

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    BaseDocTemplate, Frame, PageTemplate, Paragraph, Spacer, Table, TableStyle,
    PageBreak, KeepTogether,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "COMPETITION_GUIDE.md"
OUTPUT = ROOT / "INDO-ML-2026_Competition_Guide.pdf"


def inline(text):
    text = text.strip()
    text = re.sub(r"&", "&amp;", text)
    text = re.sub(r"<(?!(?:/?(?:b|i|font|br)\b))", "&lt;", text)
    text = re.sub(r"`([^`]+)`", r'<font name="Courier">\1</font>', text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"(?<!\*)\*([^*]+)\*(?!\*)", r"<i>\1</i>", text)
    text = re.sub(r"(https?://[^\s<]+)", r'<font color="#175A9C">\1</font>', text)
    return text


styles = getSampleStyleSheet()
styles.add(ParagraphStyle(
    name="CoverTitle", parent=styles["Title"], fontName="Helvetica-Bold",
    fontSize=25, leading=31, textColor=colors.HexColor("#12355B"),
    alignment=TA_CENTER, spaceAfter=14,
))
styles.add(ParagraphStyle(
    name="H1x", parent=styles["Heading1"], fontName="Helvetica-Bold",
    fontSize=18, leading=22, textColor=colors.HexColor("#12355B"),
    spaceBefore=12, spaceAfter=8,
))
styles.add(ParagraphStyle(
    name="H2x", parent=styles["Heading2"], fontName="Helvetica-Bold",
    fontSize=13.5, leading=17, textColor=colors.HexColor("#1B6B69"),
    spaceBefore=10, spaceAfter=6,
))
styles.add(ParagraphStyle(
    name="H3x", parent=styles["Heading3"], fontName="Helvetica-Bold",
    fontSize=11.5, leading=14, textColor=colors.HexColor("#333333"),
    spaceBefore=8, spaceAfter=4,
))
styles.add(ParagraphStyle(
    name="Bodyx", parent=styles["BodyText"], fontName="Helvetica",
    fontSize=9.2, leading=13.2, textColor=colors.HexColor("#222222"),
    spaceAfter=5,
))
styles.add(ParagraphStyle(
    name="Bulletx", parent=styles["Bodyx"], leftIndent=12, firstLineIndent=-7,
    bulletIndent=4, spaceAfter=3,
))
styles.add(ParagraphStyle(
    name="Codex", parent=styles["Code"], fontName="Courier", fontSize=7.7,
    leading=10, backColor=colors.HexColor("#F3F5F7"), borderPadding=6,
    spaceBefore=3, spaceAfter=7,
))
styles.add(ParagraphStyle(
    name="Smallx", parent=styles["Bodyx"], fontSize=8, leading=10,
    textColor=colors.HexColor("#555555"),
))


def footer(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor("#D6DEE5"))
    canvas.line(18 * mm, 14 * mm, 192 * mm, 14 * mm)
    canvas.setFont("Helvetica", 7.5)
    canvas.setFillColor(colors.HexColor("#607080"))
    canvas.drawString(18 * mm, 9.5 * mm, "Datathon@IndoML 2026 — Competition and Experiment Guide")
    canvas.drawRightString(192 * mm, 9.5 * mm, f"Page {doc.page}")
    canvas.restoreState()


def parse_table(lines):
    rows = [[cell.strip() for cell in line.strip().strip("|").split("|")] for line in lines]
    if len(rows) > 1 and all(re.fullmatch(r":?-{3,}:?", c) for c in rows[1]):
        rows.pop(1)
    data = [[Paragraph(inline(c), styles["Smallx"]) for c in row] for row in rows]
    count = max(len(row) for row in rows)
    widths = [174 * mm / count] * count
    table = Table(data, colWidths=widths, repeatRows=1, hAlign="LEFT")
    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#12355B")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("BACKGROUND", (0, 1), (-1, -1), colors.HexColor("#F7F9FA")),
        ("GRID", (0, 0), (-1, -1), 0.35, colors.HexColor("#BCC8D2")),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
    ]))
    return table


def build_story(markdown):
    lines = markdown.splitlines()
    story = []
    paragraph = []
    in_code = False
    code = []

    def flush_paragraph():
        if paragraph:
            story.append(Paragraph(inline(" ".join(paragraph)), styles["Bodyx"]))
            paragraph.clear()

    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith("```"):
            flush_paragraph()
            if in_code:
                escaped = "<br/>".join(
                    x.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace(" ", "&nbsp;")
                    for x in code
                )
                story.append(Paragraph(escaped, styles["Codex"]))
                code.clear()
            in_code = not in_code
            i += 1
            continue
        if in_code:
            code.append(line)
            i += 1
            continue
        if line.startswith("|") and i + 1 < len(lines) and lines[i + 1].startswith("|"):
            flush_paragraph()
            table_lines = []
            while i < len(lines) and lines[i].startswith("|"):
                table_lines.append(lines[i])
                i += 1
            story.extend([parse_table(table_lines), Spacer(1, 6)])
            continue
        heading = re.match(r"^(#{1,3})\s+(.+)$", line)
        if heading:
            flush_paragraph()
            level, title = len(heading.group(1)), heading.group(2)
            if level == 1 and not story:
                story.extend([
                    Spacer(1, 38 * mm),
                    Paragraph(inline(title), styles["CoverTitle"]),
                    Spacer(1, 6 * mm),
                    Paragraph("Task • Dataset • Evaluation • Experiment Roadmap", ParagraphStyle(
                        "Subtitle", parent=styles["Bodyx"], alignment=TA_CENTER,
                        fontSize=12, leading=16, textColor=colors.HexColor("#1B6B69"))),
                    Spacer(1, 12 * mm),
                    Paragraph("Prepared from the official IndoML competition page and Vaani dataset card", ParagraphStyle(
                        "CoverNote", parent=styles["Smallx"], alignment=TA_CENTER)),
                    PageBreak(),
                ])
            else:
                story.append(Paragraph(inline(title), styles[{1: "H1x", 2: "H2x", 3: "H3x"}[level]]))
            i += 1
            continue
        bullet = re.match(r"^[-*]\s+(.+)$", line)
        numbered = re.match(r"^(\d+)\.\s+(.+)$", line)
        if bullet or numbered:
            flush_paragraph()
            marker = "•" if bullet else numbered.group(1) + "."
            body = bullet.group(1) if bullet else numbered.group(2)
            story.append(Paragraph(f"{marker}&nbsp;&nbsp;{inline(body)}", styles["Bulletx"]))
            i += 1
            continue
        if not line.strip():
            flush_paragraph()
        else:
            paragraph.append(line.strip())
        i += 1
    flush_paragraph()
    return story


doc = BaseDocTemplate(
    str(OUTPUT), pagesize=A4,
    leftMargin=18 * mm, rightMargin=18 * mm,
    topMargin=17 * mm, bottomMargin=18 * mm,
    title="Datathon@IndoML 2026 — Competition and Experiment Guide",
    author="Competition research notes",
)
frame = Frame(doc.leftMargin, doc.bottomMargin, doc.width, doc.height, id="normal")
doc.addPageTemplates([PageTemplate(id="guide", frames=frame, onPage=footer)])
doc.build(build_story(SOURCE.read_text(encoding="utf-8")))
print(OUTPUT)
