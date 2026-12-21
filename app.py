"""Minimal Streamlit UI for the local DocCheck AI review pipeline."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from html import escape
from typing import Any

import streamlit as st

from document_classifier import (
    CLASS10_MARKSHEET,
    CLASS12_MARKSHEET,
    COLLEGE_ADMISSION_FORM,
    UNKNOWN,
)
from document_io import SUPPORTED_EXTENSIONS
from pipeline import process_documents
from report import generate_pdf_report


_TYPE_LABELS = {
    CLASS10_MARKSHEET: "Class 10 marksheet",
    CLASS12_MARKSHEET: "Class 12 marksheet",
    COLLEGE_ADMISSION_FORM: "College admission form",
    UNKNOWN: "Unknown",
}
_TYPE_OPTIONS = (None, CLASS10_MARKSHEET, CLASS12_MARKSHEET, COLLEGE_ADMISSION_FORM, UNKNOWN)


def process_uploaded_documents(
    uploaded_files: Sequence[Any],
    document_types: Sequence[str | None],
) -> dict[str, Any]:
    """Pass Streamlit uploads to the existing pipeline without saving them in the app."""
    if not uploaded_files:
        raise ValueError("Upload at least one document before processing.")
    if len(uploaded_files) != len(document_types):
        raise ValueError("Each uploaded document must have one selected document type.")

    documents = []
    for uploaded_file, document_type in zip(uploaded_files, document_types):
        item = {
            "source": uploaded_file.getvalue(),
            "file_name": uploaded_file.name,
        }
        if document_type is not None:
            item["document_type"] = document_type
        documents.append(item)
    return process_documents(documents)


def _clear_review() -> None:
    st.session_state.pop("review_result", None)


def _show_status_box(label: str, background: str, foreground: str) -> None:
    st.markdown(
        f'<div style="display:inline-block; padding:.45rem .75rem; border-radius:8px; '
        f'background-color:{background}; color:{foreground}; font-weight:650; line-height:1.35;">'
        f"{escape(label)}</div>",
        unsafe_allow_html=True,
    )


def _show_status(status: Any, *, reason: Any = None) -> None:
    label = status if isinstance(status, str) and status else "Not comparable"
    if label == "Pass":
        _show_status_box(label, "#36FC00", "#101010")
    elif label == "Fail":
        st.error(label)
    elif label == "Review":
        st.warning(label)
    elif label == "Not comparable":
        _show_status_box(label, "#FC0100", "#101010")
    else:
        st.info(label)
    if reason:
        st.text(str(reason))


def _show_evidence(evidence: Any) -> None:
    if not isinstance(evidence, (list, tuple)) or not evidence:
        return
    st.caption("Evidence")
    for entry in evidence:
        if not isinstance(entry, Mapping):
            st.text(str(entry))
            continue
        blocks = entry.get("blocks")
        if isinstance(blocks, (list, tuple)):
            document_id = entry.get("document_id") or "Document"
            original = entry.get("original_value")
            st.caption(f"{document_id} · original value: {original or 'Not provided'}")
            _show_evidence(blocks)
            continue
        block_id = entry.get("block_id") or entry.get("id") or "OCR block"
        text = entry.get("text")
        st.text(f"{block_id}: {text}" if text else str(block_id))


def _render_document(document: Mapping[str, Any], index: int) -> None:
    source_name = document.get("source_name") or f"Document {index}"
    document_type = document.get("document_type", UNKNOWN)
    type_label = _TYPE_LABELS.get(document_type, str(document_type))
    with st.container(border=True):
        st.subheader(f"Document {index}")
        st.text(str(source_name))
        st.markdown(f"**Document type:** {type_label}")
        type_source = document.get("type_source")
        if isinstance(type_source, Mapping) and type_source.get("explanation"):
            st.caption(str(type_source["explanation"]))

        fields = document.get("fields")
        st.markdown("**Extracted information**")
        if not isinstance(fields, Mapping) or not fields:
            st.caption("No fields were extracted for this document.")
        else:
            for field_name, field in fields.items():
                with st.expander(str(field_name).replace("_", " ").title(), expanded=True):
                    if not isinstance(field, Mapping):
                        st.info("Not provided")
                        continue
                    value = field.get("value")
                    st.text(str(value) if value not in (None, "") else "Not provided")
                    _show_status(field.get("status"), reason=field.get("reason"))
                    if field.get("normalized_value") is not None:
                        st.text(f"Normalized value: {field['normalized_value']}")
                    _show_evidence(field.get("evidence"))

        validations = document.get("validations")
        st.markdown("**Document checks**")
        if not isinstance(validations, (list, tuple)) or not validations:
            _show_status_box("Not Performed", "#C25D00", "#FFFFFF")
            st.caption("No document checks were supplied.")
        else:
            for validation in validations:
                if not isinstance(validation, Mapping):
                    continue
                label = validation.get("label") or validation.get("check_id") or "Document check"
                st.text(str(label))
                reason = validation.get("reason")
                if validation.get("performed") is False:
                    _show_status_box("Not Performed", "#C25D00", "#FFFFFF")
                    if reason:
                        st.text(str(reason))
                else:
                    _show_status(validation.get("status"), reason=reason)
                _show_evidence(validation.get("evidence"))

        warnings = document.get("warnings")
        if isinstance(warnings, (list, tuple)) and warnings:
            st.markdown("**Warnings**")
            for warning in warnings:
                st.warning("Warning")
                st.text(str(warning))


def _render_review(review: Mapping[str, Any]) -> None:
    st.header("Review results")
    global_warnings = review.get("warnings")
    if isinstance(global_warnings, (list, tuple)):
        for warning in global_warnings:
            st.warning("Warning")
            st.text(str(warning))

    documents = review.get("documents")
    if isinstance(documents, (list, tuple)):
        for index, document in enumerate(documents, start=1):
            if isinstance(document, Mapping):
                _render_document(document, index)

    st.subheader("Identity comparisons")
    comparisons = review.get("identity_comparisons")
    if not isinstance(comparisons, (list, tuple)) or not comparisons:
        st.info("No pairwise identity comparisons were available.")
    else:
        for comparison in comparisons:
            if not isinstance(comparison, Mapping):
                continue
            field_name = str(comparison.get("field", "Identity")).upper()
            left = comparison.get("original_value_1") or "Not provided"
            right = comparison.get("original_value_2") or "Not provided"
            st.text(
                f"{field_name}: {left}  ↔  {right}  "
                f"({comparison.get('outcome', 'Not comparable')})"
            )
            _show_status(comparison.get("status"), reason=comparison.get("reason"))
            _show_evidence(comparison.get("evidence"))

    try:
        report_bytes = generate_pdf_report(review)
    except Exception as error:
        st.error(f"PDF report could not be generated ({type(error).__name__}).")
    else:
        st.download_button(
            "Download PDF report",
            data=report_bytes,
            file_name="doccheck_report.pdf",
            mime="application/pdf",
            type="primary",
        )


def main() -> None:
    st.set_page_config(page_title="DocCheck AI", page_icon="📄", layout="wide")
    st.markdown(
        """
        <style>
        :root {
            color-scheme: dark;
            --dc-bg: #424242;
            --dc-panel: #353535;
            --dc-text: #FFFFFF;
            --dc-muted: #E0E0E0;
            --dc-accent: #C25D00;
            --dc-border: #858585;
        }
        .stApp {
            color: var(--dc-text);
            background-color: var(--dc-bg);
            background-image:
                linear-gradient(rgba(255, 255, 255, .04) 1px, transparent 1px),
                linear-gradient(90deg, rgba(255, 255, 255, .04) 1px, transparent 1px);
            background-size: 24px 24px;
        }
        header[data-testid="stHeader"], [data-testid="stToolbar"] {
            display: none !important;
        }
        .stApp, .stApp p, .stApp label, .stApp li, .stApp span,
        .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stHelp"] {
            color: var(--dc-text);
        }
        .block-container {
            max-width: 1120px;
            padding: 0 clamp(1rem, 4vw, 2rem) 3.5rem;
        }
        [data-testid="stMainBlockContainer"] { padding-top: 0 !important; }
        h1, h2, h3, h4, h5, h6 { color: var(--dc-text) !important; }
        [data-testid="stCaptionContainer"] { color: var(--dc-muted) !important; }

        .dc-topbar {
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: .75rem;
            box-sizing: border-box;
            width: 100%;
            min-height: 3.25rem;
            padding: 0;
            border-bottom: 1px solid rgba(255, 255, 255, .18);
        }
        .dc-brand {
            display: flex;
            align-items: center;
            gap: .6rem;
            flex: 0 0 auto;
            color: var(--dc-text);
            font-size: 1.08rem;
            font-weight: 650;
            letter-spacing: -.025em;
            line-height: 1.2;
            white-space: nowrap;
        }
        .dc-brand-mark {
            width: .72rem;
            height: .72rem;
            display: inline-block;
            flex: 0 0 auto;
            background: var(--dc-accent);
            border-radius: 50%;
            box-shadow: 0 0 0 4px rgba(194, 93, 0, .16);
        }
        .dc-project-label {
            flex: 0 1 auto;
            color: var(--dc-muted);
            font-size: .68rem;
            font-weight: 600;
            letter-spacing: .16em;
            line-height: 1.2;
            text-align: right;
            white-space: nowrap;
        }
        .dc-hero {
            max-width: 850px;
            margin: 4rem auto 3.3rem;
            text-align: center;
        }
        .dc-hero h1 {
            margin: 0;
            color: var(--dc-text);
            font-family: Georgia, 'Times New Roman', serif;
            font-size: clamp(2.7rem, 6.5vw, 5.3rem);
            font-weight: 400;
            letter-spacing: -.055em;
            line-height: 1.04;
        }
        .dc-hero h1, .dc-hero h1 span {
            color: #FFFFFF !important;
        }
        .dc-hero p {
            max-width: 650px;
            margin: 1.35rem auto 0;
            color: var(--dc-muted);
            font-size: clamp(1rem, 1.8vw, 1.18rem);
            line-height: 1.7;
        }
        .dc-workspace-label {
            margin: 0 0 .65rem;
            color: var(--dc-muted);
            font-size: .7rem;
            font-weight: 650;
            letter-spacing: .17em;
        }
        @media (max-width: 600px) {
            .block-container { padding-top: 0; }
            .dc-topbar { min-height: 2.9rem; gap: .5rem; }
            .dc-brand { font-size: 1rem; }
            .dc-project-label { font-size: .55rem; letter-spacing: .08em; }
            .dc-hero { margin: 3.2rem auto 2.5rem; }
        }

        /* Keep document results in the original simple vertical flow. */
        [data-testid="stVerticalBlockBorderWrapper"] {
            background: transparent;
            border: 0;
            border-radius: 0;
        }
        [data-testid="stExpander"], [data-testid="stFileUploader"],
        [data-testid="stFileUploaderDropzone"] {
            color: var(--dc-text);
            background-color: var(--dc-panel);
            border: 1px solid var(--dc-border);
            border-radius: 6px;
        }
        [data-testid="stFileUploader"] {
            padding: clamp(.65rem, 2vw, .85rem);
        }
        [data-testid="stFileUploader"] [data-testid="stWidgetLabel"] {
            margin: 0 0 .55rem;
            padding: 0 .15rem;
        }
        [data-testid="stExpander"] details,
        [data-testid="stExpander"] summary {
            color: var(--dc-text);
            background-color: var(--dc-panel);
        }
        [data-testid="stFileUploader"] small,
        [data-testid="stFileUploader"] section,
        [data-testid="stFileUploader"] span { color: var(--dc-text) !important; }

        .stTextInput input, .stTextArea textarea, .stNumberInput input,
        .stDateInput input, .stTimeInput input, .stSelectbox [data-baseweb="select"] > div {
            color: var(--dc-text) !important;
            background-color: var(--dc-panel) !important;
            border-color: var(--dc-border) !important;
        }
        [data-baseweb="popover"], [data-baseweb="menu"],
        [data-baseweb="select"] [role="listbox"] {
            color: var(--dc-text) !important;
            background-color: var(--dc-panel) !important;
        }
        input::placeholder, textarea::placeholder { color: var(--dc-muted) !important; }
        input:focus, textarea:focus,
        [data-baseweb="select"] > div:focus-within,
        [data-testid="stFileUploaderDropzone"]:focus-within {
            border-color: var(--dc-accent) !important;
            box-shadow: 0 0 0 2px var(--dc-accent) !important;
        }
        :focus-visible {
            outline: 2px solid var(--dc-accent) !important;
            outline-offset: 2px;
        }

        .stButton > button, .stDownloadButton > button,
        [data-testid="stFileUploader"] button {
            color: var(--dc-text) !important;
            background-color: var(--dc-accent) !important;
            border: 1px solid var(--dc-accent) !important;
        }
        .stButton > button:hover, .stDownloadButton > button:hover,
        [data-testid="stFileUploader"] button:hover {
            background-color: #A95000 !important;
            border-color: #E07818 !important;
        }

        [data-testid="stAlert"] {
            color: var(--dc-text);
            background-color: var(--dc-panel);
            border: 1px solid var(--dc-border);
        }
        [data-testid="stAlert"]:has([data-testid="stIconInfo"]),
        [data-testid="stAlert"]:has([data-testid="stIconInfo"]) > div,
        [data-testid="stAlert"]:has([data-testid="stIconInfo"]) [role="alert"],
        [data-testid="stAlertContentInfo"] {
            background-color: #353535 !important;
            color: #FFFFFF !important;
            border-radius: 8px !important;
        }
        [data-testid="stAlert"]:has([data-testid="stIconInfo"]) {
            border: 1px solid #C25D00 !important;
        }
        [data-testid="stAlert"]:has([data-testid="stIconInfo"]) [data-testid="stMarkdownContainer"],
        [data-testid="stAlertContentInfo"] [data-testid="stMarkdownContainer"] {
            color: #FFFFFF !important;
        }
        [data-testid="stAlert"] p,
        [data-testid="stAlert"] [data-testid="stMarkdownContainer"] {
            color: var(--dc-text) !important;
        }
        [data-testid="stAlert"] [data-testid="stIconSuccess"] { color: #62D98B !important; }
        [data-testid="stAlert"] [data-testid="stIconWarning"] { color: #FFD166 !important; }
        [data-testid="stAlert"] [data-testid="stIconError"] { color: #FF7777 !important; }
        [data-testid="stAlert"] [data-testid="stIconInfo"] { color: var(--dc-accent) !important; }
        </style>
        """,
        unsafe_allow_html=True,
    )
    st.markdown(
        """
        <header class="dc-topbar">
            <div class="dc-brand"><span class="dc-brand-mark"></span>DocCheck AI</div>
            <div class="dc-project-label">DOCUMENT INTELLIGENCE</div>
        </header>
        <section class="dc-hero">
            <h1>Every document.<br />A clearer <span>picture.</span></h1>
            <p>Extract, compare, and review important information from your documents with clarity and confidence.</p>
        </section>
        <div class="dc-workspace-label">DOCUMENT WORKSPACE</div>
        """,
        unsafe_allow_html=True,
    )
    extensions = sorted(extension.lstrip(".") for extension in SUPPORTED_EXTENSIONS)
    uploaded_files = st.file_uploader(
        "Upload PDFs or images",
        type=extensions,
        accept_multiple_files=True,
        on_change=_clear_review,
        help="Each file is processed locally and temporary processing files are cleaned up by the backend.",
    )
    st.caption(
        "DocCheck AI assists with document consistency checks. It does not verify document authenticity or determine eligibility."
    )

    selected_types: list[str | None] = []
    if uploaded_files:
        st.subheader("Confirm document types")
        for index, uploaded_file in enumerate(uploaded_files, start=1):
            digest = hashlib.sha256(uploaded_file.getvalue()).hexdigest()[:12]
            st.selectbox(
                f"{index}. {uploaded_file.name}",
                options=_TYPE_OPTIONS,
                format_func=lambda value: "Automatic rules suggestion" if value is None else _TYPE_LABELS[value],
                key=f"document_type_{index}_{digest}",
                on_change=_clear_review,
            )
            selected_types.append(st.session_state[f"document_type_{index}_{digest}"])

        if st.button("Process documents", type="primary"):
            try:
                with st.spinner("Processing documents locally…"):
                    st.session_state["review_result"] = process_uploaded_documents(
                        uploaded_files, selected_types
                    )
            except Exception as error:
                st.session_state.pop("review_result", None)
                st.error(f"Processing could not be completed ({type(error).__name__}).")
    else:
        st.caption("Choose one or more documents to begin.")

    review = st.session_state.get("review_result")
    if isinstance(review, Mapping):
        _render_review(review)


if __name__ == "__main__":
    main()
