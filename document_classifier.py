"""Deterministic document classification from normalized OCR text.

This module deliberately knows nothing about PaddleOCR.  It accepts plain OCR
text or the ``ocr_blocks`` list produced by ``ocr_engine.py`` and returns only
the classification portion of the architecture result.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from typing import Any


CLASS10_MARKSHEET = "class10_marksheet"
CLASS12_MARKSHEET = "class12_marksheet"
COLLEGE_ADMISSION_FORM = "college_admission_form"
UNKNOWN = "unknown"

_ACADEMIC_RECORD_TERMS = (
    ("marksheet", r"\bmark\s*sheet\b"),
    ("statement of marks", r"\bstatement\s+of\s+marks\b"),
    ("marks obtained", r"\bmarks?\s+(?:obtained|secured)\b"),
    ("subject", r"\bsubjects?\b"),
    ("total marks", r"\btotal\s+marks\b"),
    ("percentage", r"\bpercentage\b"),
)

_CLASS10_TERMS = (
    ("class 10", r"\bclass\s*(?:10|x)\b"),
    ("10th", r"\b10(?:th)?\s*(?:standard|grade)?\b"),
    ("secondary examination", r"(?<!senior )\bsecondary\s+(?:school\s+)?(?:examination|exam)\b"),
    ("secondary school certificate", r"\bsecondary\s+school\s+certificate\b"),
    ("matriculation", r"\bmatric(?:ulation)?\b"),
    ("SSC", r"\bssc\b"),
)

_CLASS12_TERMS = (
    ("class 12", r"\bclass\s*(?:12|xii)\b"),
    ("12th", r"\b12(?:th)?\s*(?:standard|grade)?\b"),
    ("senior secondary examination", r"\bsenior\s+secondary\s+(?:examination|exam)\b"),
    ("higher secondary", r"\bhigher\s+secondary\b"),
    ("senior school certificate", r"\bsenior\s+(?:school\s+)?certificate\b"),
    ("intermediate", r"\bintermediate\b"),
    ("HSC", r"\bhsc\b"),
)

_ADMISSION_TERMS = (
    ("admission", r"\badmission\b"),
    ("application form", r"\bapplication\s+form\b"),
    ("apply for admission", r"\bapply(?:ing)?\s+for\s+admission\b"),
    ("course", r"\bcourses?\b"),
    ("programme", r"\bprogrammes?\b|\bprograms?\b"),
    ("college", r"\bcolleges?\b"),
    ("university", r"\buniversit(?:y|ies)\b"),
    ("applicant", r"\bapplicant\b"),
    ("academic session", r"\bacademic\s+session\b"),
)


def classify_document(ocr_text: Any) -> dict[str, Any]:
    """Classify OCR text and return an architecture-compatible result.

    The returned ``type_source.evidence`` contains every matched rule, making
    the decision traceable without exposing or modifying OCR internals.
    Non-text and empty OCR input is treated as insufficient evidence.
    """
    text = _coerce_ocr_text(ocr_text)
    if not text:
        return _result(UNKNOWN, "OCR text is empty or insufficient for classification.", [])

    evidence = {
        CLASS10_MARKSHEET: _matches(text, _CLASS10_TERMS),
        CLASS12_MARKSHEET: _matches(text, _CLASS12_TERMS),
        COLLEGE_ADMISSION_FORM: _matches(text, _ADMISSION_TERMS),
    }
    academic_evidence = _matches(text, _ACADEMIC_RECORD_TERMS)

    # A marksheet classification requires both level-specific evidence and
    # evidence that the page is an academic record.
    class10_evidence = evidence[CLASS10_MARKSHEET] + academic_evidence
    class12_evidence = evidence[CLASS12_MARKSHEET] + academic_evidence
    marksheet_candidates = []
    if evidence[CLASS10_MARKSHEET] and academic_evidence:
        marksheet_candidates.append((CLASS10_MARKSHEET, class10_evidence))
    if evidence[CLASS12_MARKSHEET] and academic_evidence:
        marksheet_candidates.append((CLASS12_MARKSHEET, class12_evidence))

    admission_evidence = evidence[COLLEGE_ADMISSION_FORM]
    # Admission alone is not enough: require an application/admission term and
    # at least one context term that identifies the form's college setting.
    has_admission_anchor = any(item["rule"] in {"admission", "application form", "apply for admission"} for item in admission_evidence)
    has_admission_context = any(
        item["rule"] in {"course", "programme", "college", "university", "applicant", "academic session"}
        for item in admission_evidence
    )
    if has_admission_anchor and has_admission_context:
        admission_candidate = (COLLEGE_ADMISSION_FORM, admission_evidence)
    else:
        admission_candidate = None

    candidates = marksheet_candidates + ([admission_candidate] if admission_candidate else [])
    if len(candidates) != 1:
        all_evidence = _deduplicate_evidence(
            item for candidate in candidates for item in candidate[1]
        )
        if len(candidates) > 1:
            reason = "Conflicting classification evidence matches multiple document categories."
        elif evidence[CLASS10_MARKSHEET] and evidence[CLASS12_MARKSHEET]:
            all_evidence = _deduplicate_evidence(
                evidence[CLASS10_MARKSHEET] + evidence[CLASS12_MARKSHEET] + academic_evidence + admission_evidence
            )
            reason = "Conflicting Class 10 and Class 12 evidence was found."
        else:
            all_evidence = _deduplicate_evidence(
                evidence[CLASS10_MARKSHEET] + evidence[CLASS12_MARKSHEET] + admission_evidence + academic_evidence
            )
            reason = "Evidence is insufficient to identify one supported document category."
        return _result(UNKNOWN, reason, all_evidence)

    document_type, matched_evidence = candidates[0]
    return _result(document_type, "Unique rule match for the supported document category.", matched_evidence)


def _coerce_ocr_text(ocr_text: Any) -> str:
    if isinstance(ocr_text, str):
        return ocr_text.strip()
    if isinstance(ocr_text, Mapping):
        return _coerce_ocr_text(ocr_text.get("ocr_blocks", []))
    if isinstance(ocr_text, Iterable) and not isinstance(ocr_text, (bytes, bytearray)):
        parts = []
        for item in ocr_text:
            if isinstance(item, Mapping):
                value = item.get("text")
            else:
                value = item
            if isinstance(value, str) and value.strip():
                parts.append(value.strip())
        return "\n".join(parts)
    return ""


def _matches(text: str, rules: tuple[tuple[str, str], ...]) -> list[dict[str, str]]:
    matches = []
    for rule, pattern in rules:
        found = re.search(pattern, text, flags=re.IGNORECASE)
        if found:
            matches.append({"rule": rule, "matched_text": found.group(0)})
    return matches


def _deduplicate_evidence(items: Iterable[dict[str, str]]) -> list[dict[str, str]]:
    result = []
    seen = set()
    for item in items:
        key = (item["rule"], item["matched_text"].casefold())
        if key not in seen:
            result.append(item)
            seen.add(key)
    return result


def _result(document_type: str, explanation: str, evidence: list[dict[str, str]]) -> dict[str, Any]:
    return {
        "document_type": document_type,
        "type_source": {
            "source": "rules",
            "explanation": explanation,
            "evidence": evidence,
        },
    }
