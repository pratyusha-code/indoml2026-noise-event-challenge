#!/usr/bin/env python3
"""Render PRETRAINED_MODEL_SHORTLIST.md as a styled, linked PDF."""

import html
import re
from pathlib import Path

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (
    PageBreak, Paragraph, SimpleDocTemplate, Spacer,
)


ROOT = Path(__file__).resolve().parent
SOURCE = ROOT / "PRETRAINED_MODEL_SHORTLIST.md"
OUTPUT = ROOT / "PRETRAINED_MODEL_SHORTLIST.pdf"


def inline_markup(text):
    text = html.escape(text.strip())
    text = re.sub(r"&lt;(https?://[^&]+)&gt;", r'<link href="\1" color="#1769aa">\1</link>', text)
    text = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", text)
    text = re.sub(r"`(.+?)`", r'<font name="Courier">\1</font>', text)
    return text


def collect_blocks(lines):
    blocks = []
    paragraph = []
    for raw in lines:
        line = raw.rstrip()
        if not line:
            if paragraph:
                blocks.append(("p", " ".join(paragraph)))
                paragraph = []
            continue
        if line.startswith("# "):
            if paragraph:
                blocks.append(("p", " ".join(paragraph))); paragraph = []
            blocks.append(("h1", line[2:]))
        elif line.startswith("## "):
            if paragraph:
                blocks.append(("p", " ".join(paragraph))); paragraph = []
            blocks.append(("h2", line[3:]))
        elif re.match(r"^\d+\. ", line):
            if paragraph:
                blocks.append(("p", " ".join(paragraph))); paragraph = []
            blocks.append(("item", line))
        elif blocks and blocks[-1][0] == "item" and raw.startswith("   "):
            kind, value = blocks[-1]
            blocks[-1] = (kind, value + " " + line.strip())
        else:
            paragraph.append(line.strip())
    if paragraph:
        blocks.append(("p", " ".join(paragraph)))
    return blocks


def footer(canvas, document):
    canvas.saveState()
    width, _ = A4
    canvas.setStrokeColor(colors.HexColor("#d8dee6"))
    canvas.line(18 * mm, 14 * mm, width - 18 * mm, 14 * mm)
    canvas.setFont("Helvetica", 8)
    canvas.setFillColor(colors.HexColor("#667085"))
    canvas.drawString(18 * mm, 9 * mm, "IndoML 2026 — Vaani Track 1")
    canvas.drawRightString(width - 18 * mm, 9 * mm, f"Page {document.page}")
    canvas.restoreState()


def main():
    styles = getSampleStyleSheet()
    title = ParagraphStyle(
        "TitleCustom", parent=styles["Title"], fontName="Helvetica-Bold",
        fontSize=22, leading=27, textColor=colors.HexColor("#12355b"),
        alignment=TA_CENTER, spaceAfter=12,
    )
    h2 = ParagraphStyle(
        "HeadingCustom", parent=styles["Heading2"], fontName="Helvetica-Bold",
        fontSize=15, leading=19, textColor=colors.HexColor("#1769aa"),
        spaceBefore=11, spaceAfter=7,
    )
    body = ParagraphStyle(
        "BodyCustom", parent=styles["BodyText"], fontName="Helvetica",
        fontSize=10.2, leading=15, textColor=colors.HexColor("#263238"),
        spaceAfter=8,
    )
    item = ParagraphStyle(
        "ItemCustom", parent=body, leftIndent=7 * mm, firstLineIndent=-5 * mm,
        spaceBefore=3, spaceAfter=8,
    )

    document = SimpleDocTemplate(
        str(OUTPUT), pagesize=A4, rightMargin=18 * mm, leftMargin=18 * mm,
        topMargin=18 * mm, bottomMargin=20 * mm,
        title="Pretrained-model shortlist for Vaani Track 1",
        author="IndoML 2026 experiment workspace",
    )
    story = []
    for kind, value in collect_blocks(SOURCE.read_text().splitlines()):
        if kind == "h1":
            story.append(Spacer(1, 8 * mm))
            story.append(Paragraph(inline_markup(value), title))
            story.append(Paragraph(
                "A hardware-aware roadmap for pretrained sound-event detection",
                ParagraphStyle("Subtitle", parent=body, alignment=TA_CENTER,
                               textColor=colors.HexColor("#667085"), spaceAfter=14),
            ))
        elif kind == "h2":
            story.append(Paragraph(inline_markup(value), h2))
        elif kind == "item":
            match = re.match(r"^(\d+)\.\s+(.*)$", value)
            story.append(Paragraph(
                f"<b>{match.group(1)}.</b>&nbsp;&nbsp;{inline_markup(match.group(2))}", item
            ))
        else:
            story.append(Paragraph(inline_markup(value), body))
    document.build(story, onFirstPage=footer, onLaterPages=footer)
    print(OUTPUT)


if __name__ == "__main__":
    main()
