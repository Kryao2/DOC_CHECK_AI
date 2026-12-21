"""Create a downloadable PDF from one architecture-shaped review result."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from datetime import date, datetime
from html import escape
from io import BytesIO
from pathlib import Path
from typing import Any

from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer


_OUTCOMES = {"Pass", "Review", "Fail", "Not comparable"}
_LIMITATION = (
    "This report is a document-consistency aid, not an official verification. "
    "It does not determine authenticity, admission decisions, or eligibility. "
    "OCR and supported layouts may be incomplete; review the source documents."
)


def generate_pdf_report(
    review_result: Mapping[str, Any],
    *,
    review_date: date | datetime | str | None = None,
) -> bytes:
    """Return a PDF report as bytes without retaining a report file on disk."""
    if not isinstance(review_result, Mapping):
        raise TypeError("review_result must be a mapping")

    report_date = _review_date(review_date or review_result.get("review_date"))
    regular_font, bold_font = _register_unicode_fonts()
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle(
        "DocCheckTitle", parent=styles["Title"], fontName=bold_font,
        fontSize=18, leading=22, alignment=TA_CENTER, textColor=colors.HexColor("#17324d"),
        spaceAfter=8,
    )
    heading_style = ParagraphStyle(
        "DocCheckHeading", parent=styles["Heading2"], fontName=bold_font,
        fontSize=12, leading=15, textColor=colors.HexColor("#17324d"),
        spaceBefore=10, spaceAfter=5, keepWithNext=True,
    )
    subheading_style = ParagraphStyle(
        "DocCheckSubheading", parent=styles["Heading3"], fontName=bold_font,
        fontSize=10, leading=13, spaceBefore=6, spaceAfter=3, keepWithNext=True,
    )
    body_style = ParagraphStyle(
        "DocCheckBody", parent=styles["BodyText"], fontName=regular_font,
        fontSize=9, leading=12, spaceAfter=3, splitLongWords=True,
    )
    note_style = ParagraphStyle(
        "DocCheckNote", parent=body_style, fontSize=8, leading=10,
        textColor=colors.HexColor("#555555"),
    )

    story: list[Any] = [Paragraph("DocCheck AI Review", title_style)]
    story.append(_paragraph("Review date", report_date, body_style))
    story.append(Spacer(1, 8))

    documents = review_result.get("documents")
    if not isinstance(documents, (list, tuple)) or not documents:
        story.append(Paragraph("No document results were supplied.", body_style))
    else:
        story.append(Paragraph("Document summaries", heading_style))
        for index, document in enumerate(documents, start=1):
            if index > 1:
                story.append(Spacer(1, 5))
            _append_document(story, document, index, heading_style, subheading_style, body_style, note_style)

    _append_identity_comparisons(story, review_result.get("identity_comparisons"), heading_style, body_style)
    _append_warnings(story, review_result, documents, heading_style, body_style)
    story.extend([
        Paragraph("Limitations", heading_style),
        Paragraph(_escaped(_LIMITATION), note_style),
    ])

    output = BytesIO()
    document = SimpleDocTemplate(
        output, pagesize=letter, rightMargin=48, leftMargin=48,
        topMargin=54, bottomMargin=48, title="DocCheck AI Review",
        author="DocCheck AI",
    )
    document.build(
        story,
        onFirstPage=lambda canvas, doc: _page_chrome(canvas, doc, report_date, regular_font),
        onLaterPages=lambda canvas, doc: _page_chrome(canvas, doc, report_date, regular_font),
    )
    return output.getvalue()


def _append_document(story, document, index, heading_style, subheading_style, body_style, note_style):
    if not isinstance(document, Mapping):
        story.append(Paragraph(f"Document {index}: invalid document result.", body_style))
        return

    document_id = _text(document.get("document_id") or f"doc_{index}")
    story.append(Paragraph(f"{_escaped(document_id)} — {_escaped(_text(document.get('source_name') or 'Unnamed document'))}", heading_style))
    story.append(_paragraph("Confirmed type", _document_type(document.get("document_type")), body_style))

    type_source = document.get("type_source")
    if isinstance(type_source, Mapping):
        source = _text(type_source.get("source"))
        explanation = _text(type_source.get("explanation"))
        story.append(_paragraph("Type source", source or "Not provided", body_style))
        if explanation:
            story.append(_paragraph("Classification evidence", explanation, note_style))

    fields = document.get("fields")
    story.append(Paragraph("Extracted fields", subheading_style))
    if not isinstance(fields, Mapping) or not fields:
        story.append(Paragraph("No extracted fields were supplied.", note_style))
    else:
        for field_name, field in fields.items():
            story.append(Paragraph(_escaped(_text(field_name)), subheading_style))
            if not isinstance(field, Mapping):
                story.append(_paragraph("Value", "Not provided", body_style))
                continue
            value = field.get("value")
            original = field.get("original_value", value)
            story.append(_paragraph("Value", _display_value(value), body_style))
            story.append(_paragraph("Original value", _display_value(original), body_style))
            normalized = field.get("normalized_value")
            if normalized is not None:
                story.append(_paragraph("Normalized value", _text(normalized), body_style))
            status = _status(field.get("status"))
            story.append(_paragraph("Status", status, body_style))
            if field.get("reason"):
                story.append(_paragraph("Reason", _text(field.get("reason")), body_style))
            interpretations = field.get("date_interpretations")
            if isinstance(interpretations, (list, tuple)) and interpretations:
                story.append(_paragraph("Date interpretations", "; ".join(map(_text, interpretations)), body_style))
            _append_evidence(story, field.get("evidence"), body_style, note_style)

    validations = document.get("validations")
    story.append(Paragraph("Validation outcomes", subheading_style))
    if not isinstance(validations, (list, tuple)) or not validations:
        story.append(Paragraph("No validation results were supplied.", note_style))
    else:
        for validation in validations:
            if not isinstance(validation, Mapping):
                continue
            label = _text(validation.get("label") or validation.get("check_id") or "Validation")
            story.append(Paragraph(_escaped(label), subheading_style))
            if validation.get("performed") is False:
                story.append(_paragraph("Execution", "Not performed", body_style))
            story.append(_paragraph("Outcome", _status(validation.get("status")), body_style))
            if validation.get("reason"):
                story.append(_paragraph("Reason", _text(validation.get("reason")), body_style))
            _append_evidence(story, validation.get("evidence"), body_style, note_style)


def _append_evidence(story, evidence, body_style, note_style):
    if not isinstance(evidence, (list, tuple)) or not evidence:
        return
    story.append(Paragraph("Evidence", body_style))
    for item in evidence:
        if isinstance(item, Mapping):
            nested_blocks = item.get("blocks")
            if isinstance(nested_blocks, (list, tuple)):
                source_id = _text(item.get("document_id") or "Document")
                original = _display_value(item.get("original_value"))
                story.append(Paragraph("• " + _escaped(f"{source_id}: {original}"), note_style))
                _append_evidence(story, nested_blocks, body_style, note_style)
                continue
            block_id = _text(item.get("block_id") or item.get("id") or "Unreferenced")
            text = _text(item.get("text"))
            rendered = f"{block_id}: {text}" if text else block_id
        else:
            rendered = _text(item)
        story.append(Paragraph("• " + _escaped(rendered), note_style))


def _append_identity_comparisons(story, comparisons, heading_style, body_style):
    story.append(Paragraph("Name and date-of-birth comparisons", heading_style))
    if not isinstance(comparisons, (list, tuple)) or not comparisons:
        story.append(Paragraph("No identity comparisons were supplied.", body_style))
        return
    for comparison in comparisons:
        if not isinstance(comparison, Mapping) or comparison.get("field") not in {"name", "dob"}:
            continue
        field_label = "Date of birth" if comparison.get("field") == "dob" else "Name"
        story.append(Paragraph(_escaped(field_label), body_style))
        story.append(_paragraph("Documents", f"{_text(comparison.get('document_id_1') or 'Unknown')} and {_text(comparison.get('document_id_2') or 'Unknown')}", body_style))
        story.append(_paragraph("Original values", f"{_display_value(comparison.get('original_value_1'))} / {_display_value(comparison.get('original_value_2'))}", body_style))
        story.append(_paragraph("Outcome", _status(comparison.get("status")), body_style))
        if comparison.get("reason"):
            story.append(_paragraph("Reason", _text(comparison.get("reason")), body_style))
        _append_evidence(story, comparison.get("evidence"), body_style, body_style)


def _append_warnings(story, review_result, documents, heading_style, body_style):
    story.append(Paragraph("Warnings", heading_style))
    warnings = []
    global_warnings = review_result.get("warnings")
    if isinstance(global_warnings, (list, tuple)):
        warnings.extend(_text(warning) for warning in global_warnings if warning is not None)
    if isinstance(documents, (list, tuple)):
        for document in documents:
            if isinstance(document, Mapping) and isinstance(document.get("warnings"), (list, tuple)):
                warnings.extend(_text(warning) for warning in document["warnings"] if warning is not None)
    if not warnings:
        story.append(Paragraph("No warnings were supplied.", body_style))
    else:
        for warning in warnings:
            story.append(Paragraph("• " + _escaped(warning), body_style))


def _paragraph(label, value, style):
    return Paragraph(f"<b>{_escaped(label)}:</b> {_escaped(_text(value))}", style)


def _escaped(value: str) -> str:
    # Remove PDF/XML-hostile control characters while preserving line breaks.
    safe = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", value)
    return escape(safe, quote=True).replace("\r\n", "<br/>").replace("\n", "<br/>").replace("\r", "<br/>")


def _text(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, (str, int, float, bool)):
        return str(value)
    return str(value)


def _display_value(value: Any) -> str:
    text = _text(value)
    return text if text.strip() else "Not provided"


def _status(value: Any) -> str:
    text = _text(value)
    return text if text in _OUTCOMES else "Not provided"


def _document_type(value: Any) -> str:
    labels = {
        "class10_marksheet": "Class 10 marksheet",
        "class12_marksheet": "Class 12 marksheet",
        "college_admission_form": "College admission form",
        "unknown": "Unknown",
    }
    text = _text(value)
    return labels.get(text, text or "Unknown")


def _review_date(value: Any) -> str:
    if isinstance(value, datetime):
        return value.date().isoformat()
    if isinstance(value, date):
        return value.isoformat()
    if isinstance(value, str) and value.strip():
        return value.strip()
    return date.today().isoformat()


def _register_unicode_fonts() -> tuple[str, str]:
    """Prefer an installed Unicode TTF; use ReportLab's bundled Vera otherwise."""
    regular_name, bold_name = "DocCheckUnicode", "DocCheckUnicodeBold"
    registered = set(pdfmetrics.getRegisteredFontNames())
    if regular_name in registered and bold_name in registered:
        return regular_name, bold_name

    # Use ReportLab's bundled Vera as a portable fallback, but prefer the
    # broader Windows Arial Unicode coverage when it is available.
    candidates = [
        (Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arial.ttf",
         Path(os.environ.get("WINDIR", r"C:\Windows")) / "Fonts" / "arialbd.ttf"),
        (Path(__import__("reportlab").__file__).parent / "fonts" / "Vera.ttf",
         Path(__import__("reportlab").__file__).parent / "fonts" / "VeraBd.ttf"),
    ]
    for regular_path, bold_path in candidates:
        if regular_path.is_file():
            try:
                pdfmetrics.registerFont(TTFont(regular_name, str(regular_path)))
                pdfmetrics.registerFont(TTFont(bold_name, str(bold_path if bold_path.is_file() else regular_path)))
                return regular_name, bold_name
            except (OSError, ValueError):
                continue
    return "Helvetica", "Helvetica-Bold"


def _page_chrome(canvas, document, report_date, font_name):
    canvas.saveState()
    canvas.setFont(font_name, 8)
    canvas.setFillColor(colors.HexColor("#555555"))
    canvas.drawString(document.leftMargin, letter[1] - 32, "DocCheck AI — confidential review copy")
    canvas.drawRightString(letter[0] - document.rightMargin, 25, f"{report_date}  •  Page {document.page}")
    canvas.restoreState()
