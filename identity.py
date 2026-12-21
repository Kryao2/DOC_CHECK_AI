"""Conservative, deterministic name and date-of-birth comparison."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from datetime import date
from typing import Any


_OUTCOME_TO_STATUS = {
    "Match": "Pass",
    "Mismatch": "Fail",
    "Review": "Review",
    "Not comparable": "Not comparable",
}


def normalize_name(value: str) -> str:
    """Normalize only outer/repeated whitespace and letter casing."""
    if not isinstance(value, str):
        return ""
    return " ".join(value.split()).casefold()


def compare_identities(documents: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Compare name and DOB for every document pair in the current review.

    Only the ``name`` and ``dob`` canonical fields are read. Missing or
    uncertain values cannot create a mismatch. Results retain each source's
    original value and OCR evidence.
    """
    review_documents = [doc for doc in documents if isinstance(doc, Mapping)]
    comparisons = []
    for first_index in range(len(review_documents)):
        for second_index in range(first_index + 1, len(review_documents)):
            first = review_documents[first_index]
            second = review_documents[second_index]
            comparisons.append(_compare_field(first, second, "name"))
            comparisons.append(_compare_field(first, second, "dob"))
    return comparisons


def _compare_field(
    first_document: Mapping[str, Any],
    second_document: Mapping[str, Any],
    field_name: str,
) -> dict[str, Any]:
    first_field = _field(first_document, field_name)
    second_field = _field(second_document, field_name)
    first_value = _original_value(first_field, field_name)
    second_value = _original_value(second_field, field_name)

    if _needs_review(first_field) or _needs_review(second_field):
        outcome = "Review"
        reason = _review_reason(first_document, first_field, second_document, second_field, field_name)
    elif not _has_usable_value(first_field, first_value) or not _has_usable_value(second_field, second_value):
        outcome = "Not comparable"
        reason = f"A reliable {field_name} value is missing or unusable in one or both documents."
    elif field_name == "name":
        first_normalized = normalize_name(first_value)
        second_normalized = normalize_name(second_value)
        if first_normalized == second_normalized:
            outcome = "Match"
            reason = "Names match after trimming, collapsing whitespace, and case-folding."
        else:
            outcome = "Mismatch"
            reason = "Names differ after the permitted whitespace and case normalization."
    else:
        first_normalized = _safe_normalized_date(first_field)
        second_normalized = _safe_normalized_date(second_field)
        if first_normalized is None or second_normalized is None:
            outcome = "Review"
            reason = "A date is present but does not have one safe, valid normalized value."
        elif first_normalized == second_normalized:
            outcome = "Match"
            reason = "Dates of birth have the same unambiguous normalized value."
        else:
            outcome = "Mismatch"
            reason = "Dates of birth differ after safe date normalization."

    first_id = first_document.get("document_id")
    second_id = second_document.get("document_id")
    return {
        "field": field_name,
        "document_id_1": first_id,
        "document_id_2": second_id,
        "original_value_1": first_value,
        "original_value_2": second_value,
        "status": _OUTCOME_TO_STATUS[outcome],
        "outcome": outcome,
        "reason": reason,
        "evidence": [
            _source_evidence(first_id, first_field, first_value),
            _source_evidence(second_id, second_field, second_value),
        ],
    }


def _field(document: Mapping[str, Any], field_name: str) -> Mapping[str, Any]:
    fields = document.get("fields")
    if not isinstance(fields, Mapping):
        return {}
    field = fields.get(field_name)
    return field if isinstance(field, Mapping) else {}


def _original_value(field: Mapping[str, Any], field_name: str) -> Any:
    if field_name == "dob" and "original_value" in field:
        return field.get("original_value")
    return field.get("value")


def _has_usable_value(field: Mapping[str, Any], value: Any) -> bool:
    # Only an explicit Pass means extraction evidence is reliable enough to
    # compare. Unknown, absent, and malformed statuses cannot create a match
    # or mismatch.
    if field.get("status") != "Pass" or not isinstance(value, str) or not value.strip():
        return False
    return True


def _needs_review(field: Mapping[str, Any]) -> bool:
    status = field.get("status")
    return (isinstance(status, str) and status in {"Review", "Fail"}) or bool(
        field.get("date_interpretations")
    )


def _review_reason(
    first_document: Mapping[str, Any],
    first_field: Mapping[str, Any],
    second_document: Mapping[str, Any],
    second_field: Mapping[str, Any],
    field_name: str,
) -> str:
    reasons = []
    for document, field in ((first_document, first_field), (second_document, second_field)):
        if _needs_review(field):
            detail = field.get("reason")
            label = document.get("document_id", "document")
            reasons.append(f"{label}: {detail}" if detail else f"{label} has uncertain {field_name} evidence")
    if reasons:
        return "Identity evidence requires review. " + "; ".join(reasons)
    return f"{field_name} evidence is not reliable enough for comparison."


def _safe_normalized_date(field: Mapping[str, Any]) -> str | None:
    value = field.get("normalized_value")
    if not isinstance(value, str) or not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        return date.fromisoformat(value).isoformat()
    except ValueError:
        return None


def _source_evidence(document_id: Any, field: Mapping[str, Any], original_value: Any) -> dict[str, Any]:
    evidence = field.get("evidence")
    return {
        "document_id": document_id,
        "original_value": original_value,
        "normalized_value": field.get("normalized_value"),
        "field_status": field.get("status"),
        "blocks": list(evidence) if isinstance(evidence, (list, tuple)) else [],
        "reason": field.get("reason"),
    }
