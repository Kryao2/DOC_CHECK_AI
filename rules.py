"""Small, deterministic OCR field rules for the three supported documents."""

from __future__ import annotations

import math
import re
from collections.abc import Iterable, Mapping
from datetime import date
from decimal import Decimal, InvalidOperation
from typing import Any


CLASS10_MARKSHEET = "class10_marksheet"
CLASS12_MARKSHEET = "class12_marksheet"
COLLEGE_ADMISSION_FORM = "college_admission_form"
UNKNOWN = "unknown"

# Profiles intentionally contain only fields with a straightforward label/value
# relationship. Aliases are narrow so unrelated text is not treated as a field.
DOCUMENT_PROFILES: dict[str, dict[str, tuple[str, ...]]] = {
    CLASS10_MARKSHEET: {
        "name": ("student name", "candidate name", "name of candidate", "name of student", "name"),
        "dob": ("date of birth", "birth date", "dob"),
        "school_name": ("school name", "name of school"),
        "total_marks": ("total marks", "marks obtained", "marks secured"),
        "percentage": ("percentage", "overall percentage"),
    },
    CLASS12_MARKSHEET: {
        "name": ("student name", "candidate name", "name of candidate", "name of student", "name"),
        "dob": ("date of birth", "birth date", "dob"),
        "school_name": ("school name", "name of school", "institution name"),
        "total_marks": ("total marks", "marks obtained", "marks secured"),
        "percentage": ("percentage", "overall percentage"),
    },
    COLLEGE_ADMISSION_FORM: {
        "name": ("applicant name", "student name", "name of applicant", "name"),
        "dob": ("date of birth", "birth date", "dob"),
        "course": ("course applied for", "course", "programme", "program"),
        "academic_session": ("academic session", "admission session", "session", "admission year"),
    },
}

REQUIRED_FIELDS: dict[str, tuple[str, ...]] = {
    CLASS10_MARKSHEET: ("name", "dob"),
    CLASS12_MARKSHEET: ("name", "dob"),
    COLLEGE_ADMISSION_FORM: ("name", "dob", "course"),
}

# These labels are not extraction targets, but their values must not be
# mistaken for a nearby name, date, score, or percentage.
_NON_VALUE_LABELS = (
    "roll number", "roll no", "registration number", "registration no",
    "application id", "board", "examination year", "exam year",
    "admission type",
    "result", "overall result", "subject", "subject-wise performance",
    "maximum marks",
    "class", "grade", "section",
    "specialisation", "specialization",
    "academic details", "admission details", "course details",
    "programme details", "program details", "personal details", "details",
    "educational details",
)

# Spatial limits are expressed relative to OCR line height, so they work across
# page resolutions without requiring a layout engine.
_SAME_LINE_HEIGHT_FACTOR = 0.8
_RIGHT_GAP_HEIGHT_FACTOR = 8.0
_NEXT_LINE_GAP_HEIGHT_FACTOR = 3.0
_NEXT_LINE_ALIGN_HEIGHT_FACTOR = 8.0
_LOW_CONFIDENCE_LIMIT = 0.5


def validate_required_fields(
    fields: Mapping[str, Any], document_type: str
) -> list[dict[str, Any]]:
    """Check configured required fields without treating extraction gaps as failures.

    Each configured field produces one validation result. A field passes only
    when it has a usable value and the extractor marked it ``Pass``. Missing,
    empty, ambiguous, or otherwise uncertain fields remain ``Review`` and
    retain any evidence supplied by the extractor.
    """
    required_fields = REQUIRED_FIELDS.get(document_type)
    if required_fields is None:
        return [
            {
                "check_id": "required_fields",
                "label": "Required field validation",
                "status": "Not comparable",
                "performed": False,
                "reason": f"Required fields are not configured for document type {document_type!r}.",
                "evidence": [],
            }
        ]

    results = []
    for field_name in required_fields:
        field = fields.get(field_name) if isinstance(fields, Mapping) else None
        if not isinstance(field, Mapping):
            results.append(_required_field_review(field_name, "The field was not returned by extraction.", []))
            continue

        evidence = field.get("evidence") if isinstance(field.get("evidence"), list) else []
        value = field.get("value")
        if value is None or (isinstance(value, str) and not value.strip()):
            results.append(
                _required_field_review(
                    field_name,
                    "The required field has no usable extracted value.",
                    evidence,
                )
            )
            continue

        if field.get("status") != "Pass":
            results.append(
                _required_field_review(
                    field_name,
                    "The required field has a value, but its extraction status is uncertain and needs review.",
                    evidence,
                )
            )
            continue

        results.append(
            {
                "check_id": f"required_field_{field_name}",
                "label": f"Required field: {field_name}",
                "status": "Pass",
                "performed": True,
                "reason": "A usable extracted value is available for this required field.",
                "evidence": evidence,
            }
        )
    return results


def validate_marks(
    fields: Mapping[str, Any], document_type: str
) -> list[dict[str, Any]]:
    """Validate aggregate marks fields for a supported marksheet profile."""
    if document_type not in {CLASS10_MARKSHEET, CLASS12_MARKSHEET}:
        return []

    results = []
    for field_name in ("total_marks", "percentage"):
        field = fields.get(field_name) if isinstance(fields, Mapping) else None
        evidence = field.get("evidence") if isinstance(field, Mapping) else []
        if not isinstance(evidence, list):
            evidence = []
        value = field.get("value") if isinstance(field, Mapping) else None
        original_value = field.get("original_value", value) if isinstance(field, Mapping) else value

        status = "Review"
        reason = "The value is missing or could not be reliably extracted."
        if isinstance(field, Mapping) and value is not None and not (
            isinstance(value, str) and not value.strip()
        ):
            if field.get("status") != "Pass":
                reason = "The extracted value is uncertain and requires review."
            else:
                parsed = _parse_marks_value(
                    value, allow_percentage=field_name == "percentage"
                )
                if parsed is None:
                    reason = "The extracted value is malformed or could not be interpreted as a number."
                elif field_name == "percentage":
                    if parsed[0] != "single":
                        reason = "A percentage must be a single numeric value."
                    elif Decimal("0") <= parsed[1] <= Decimal("100"):
                        status = "Pass"
                        reason = "The extracted percentage is within the inclusive 0–100 range."
                    else:
                        status = "Fail"
                        reason = "The extracted percentage is outside the allowed 0–100 range."
                elif parsed[0] == "single":
                    if parsed[1] >= Decimal("0"):
                        status = "Pass"
                        reason = "The extracted total marks value is non-negative; no universal maximum was applied."
                    else:
                        status = "Fail"
                        reason = "The extracted total marks value is negative."
                else:
                    obtained, maximum = parsed[1], parsed[2]
                    if obtained < Decimal("0"):
                        status = "Fail"
                        reason = "Obtained marks in the slash-form total are negative."
                    elif maximum <= Decimal("0"):
                        status = "Fail"
                        reason = "Maximum marks in the slash-form total must be greater than zero."
                    elif obtained > maximum:
                        status = "Fail"
                        reason = "Obtained marks exceed the maximum marks in the slash-form total."
                    else:
                        status = "Pass"
                        reason = "The slash-form total marks value is within its stated maximum."

        results.append(
            {
                "check_id": f"marks_range_{field_name}",
                "label": f"Marks range: {field_name}",
                "status": status,
                "performed": True,
                "reason": reason,
                "value": original_value,
                "original_value": original_value,
                "evidence": evidence,
            }
        )
    return results


def _parse_marks_value(
    value: Any, *, allow_percentage: bool = False
) -> tuple[str, Decimal, Decimal | None] | None:
    if isinstance(value, bool):
        return None
    text = str(value).strip()
    if allow_percentage and text.endswith("%"):
        text = text[:-1].strip()
    numeric = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
    slash_match = re.fullmatch(rf"({numeric})\s*/\s*({numeric})", text)
    if slash_match:
        try:
            obtained = Decimal(slash_match.group(1))
            maximum = Decimal(slash_match.group(2))
        except InvalidOperation:
            return None
        if obtained.is_finite() and maximum.is_finite():
            return "slash", obtained, maximum
        return None
    if not re.fullmatch(numeric, text):
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    return ("single", number, None) if number.is_finite() else None


def validate_percentage_consistency(
    fields: Mapping[str, Any], document_type: str
) -> list[dict[str, Any]]:
    """Compare an extracted percentage with the percentage implied by total marks."""
    if document_type not in {CLASS10_MARKSHEET, CLASS12_MARKSHEET}:
        return []

    total_field = fields.get("total_marks") if isinstance(fields, Mapping) else None
    percentage_field = fields.get("percentage") if isinstance(fields, Mapping) else None

    total_value = total_field.get("value") if isinstance(total_field, Mapping) else None
    percentage_value = percentage_field.get("value") if isinstance(percentage_field, Mapping) else None
    original_total = (
        total_field.get("original_value", total_value)
        if isinstance(total_field, Mapping) else total_value
    )
    original_percentage = (
        percentage_field.get("original_value", percentage_value)
        if isinstance(percentage_field, Mapping) else percentage_value
    )
    evidence = []
    for field in (total_field, percentage_field):
        field_evidence = field.get("evidence") if isinstance(field, Mapping) else None
        if isinstance(field_evidence, list):
            evidence.extend(field_evidence)

    status = "Review"
    reason = "Total marks and percentage must both be available for comparison."
    performed = True
    total_present = isinstance(total_field, Mapping) and total_value is not None and not (
        isinstance(total_value, str) and not total_value.strip()
    )
    percentage_present = isinstance(percentage_field, Mapping) and percentage_value is not None and not (
        isinstance(percentage_value, str) and not percentage_value.strip()
    )

    if not total_present or not percentage_present:
        reason = "Total marks or percentage is missing and requires review."
    elif total_field.get("status") != "Pass" or percentage_field.get("status") != "Pass":
        reason = "Total marks or percentage extraction is uncertain and requires review."
    else:
        parsed_total = _parse_marks_value(total_value)
        parsed_percentage = _parse_marks_value(percentage_value, allow_percentage=True)
        if parsed_total is None or parsed_percentage is None or parsed_percentage[0] != "single":
            reason = "Total marks or percentage is malformed and cannot be compared."
        elif parsed_total[0] == "single":
            status = "Not comparable"
            performed = False
            reason = "Total marks has no stated maximum, so the percentage cannot be calculated."
        else:
            obtained, maximum = parsed_total[1], parsed_total[2]
            if obtained < Decimal("0") or maximum is None or maximum <= Decimal("0") or obtained > maximum:
                reason = "The obtained/maximum total is invalid and cannot be used for percentage comparison."
            else:
                calculated = obtained * Decimal("100") / maximum
                difference = abs(calculated - parsed_percentage[1])
                if difference <= Decimal("0.5"):
                    status = "Pass"
                    reason = (
                        f"Extracted percentage agrees with the calculated percentage "
                        f"({calculated}% from {obtained}/{maximum}) within 0.5 percentage points."
                    )
                else:
                    status = "Fail"
                    reason = (
                        f"Extracted percentage differs from the calculated percentage "
                        f"({calculated}% from {obtained}/{maximum}) by more than 0.5 percentage points."
                    )

    return [{
        "check_id": "percentage_consistency",
        "label": "Percentage consistency",
        "status": status,
        "performed": performed,
        "reason": reason,
        "value": {"total_marks": original_total, "percentage": original_percentage},
        "original_values": {"total_marks": original_total, "percentage": original_percentage},
        "evidence": evidence,
    }]


def validate_dob(
    fields: Mapping[str, Any], document_type: str
) -> list[dict[str, Any]]:
    """Validate an extracted DOB without changing identity comparison behavior."""
    profile = DOCUMENT_PROFILES.get(document_type)
    if profile is None or "dob" not in profile:
        return []

    field = fields.get("dob") if isinstance(fields, Mapping) else None
    value = field.get("value") if isinstance(field, Mapping) else None
    original_value = (
        field.get("original_value", value) if isinstance(field, Mapping) else value
    )
    evidence = field.get("evidence") if isinstance(field, Mapping) else []
    if not isinstance(evidence, list):
        evidence = []

    status = "Review"
    reason = "Date of birth is missing or could not be reliably extracted."
    if isinstance(value, str) and value.strip():
        normalized, interpretations, date_reason = _normalize_date(value)
        if date_reason == "Date is invalid and was preserved without normalization.":
            status = "Fail"
            reason = "Date of birth is not a valid calendar date."
        elif date_reason:
            reason = "Date of birth is malformed or uses an unsupported format."
        elif interpretations:
            reason = "Date of birth has ambiguous day/month interpretations and requires review."
        elif normalized is None:
            reason = "Date of birth could not be normalized and requires review."
        elif field.get("status") != "Pass":
            reason = "Date of birth extraction is uncertain and requires review."
        else:
            parsed_date = date.fromisoformat(normalized)
            if parsed_date > date.today():
                status = "Fail"
                reason = "Date of birth is in the future."
            else:
                status = "Pass"
                reason = "Date of birth is a valid calendar date and is not in the future."

    return [{
        "check_id": "dob_validity",
        "label": "Date of birth validity",
        "status": status,
        "performed": True,
        "reason": reason,
        "value": original_value,
        "original_value": original_value,
        "evidence": evidence,
    }]


def _required_field_review(
    field_name: str, reason: str, evidence: list[Any]
) -> dict[str, Any]:
    return {
        "check_id": f"required_field_{field_name}",
        "label": f"Required field: {field_name}",
        "status": "Review",
        "performed": True,
        "reason": reason,
        "evidence": evidence,
    }


def extract_fields(ocr_blocks: Iterable[Mapping[str, Any]], document_type: str) -> dict[str, dict[str, Any]]:
    """Extract the selected profile's fields from normalized OCR blocks.

    Blocks must use the architecture OCR shape. Inline label/value text can be
    read without geometry; separate blocks are associated only when both have
    valid page numbers and bounding boxes on the same page.
    """
    if document_type == UNKNOWN:
        return {}
    if document_type not in DOCUMENT_PROFILES:
        raise ValueError(f"Unsupported document type: {document_type!r}")

    blocks = [block for block in ocr_blocks if isinstance(block, Mapping)]
    all_aliases = tuple(alias for fields in DOCUMENT_PROFILES[document_type].values() for alias in fields)
    candidate_labels = all_aliases + _NON_VALUE_LABELS
    results: dict[str, dict[str, Any]] = {}

    for field_name, aliases in DOCUMENT_PROFILES[document_type].items():
        labels = []
        proposals = []
        uncertain_spatial_evidence = []

        for label_block in blocks:
            parsed = _parse_label(label_block.get("text"), aliases)
            if parsed is None:
                continue
            inline_value = parsed
            labels.append(label_block)
            if (
                inline_value
                and not _looks_like_label(inline_value, candidate_labels)
                and _is_plausible_value(field_name, inline_value)
            ):
                proposals.append((inline_value, [label_block], 0.0))

            for candidate in blocks:
                if candidate is label_block:
                    continue
                candidate_text = _clean_text(candidate.get("text"))
                if (
                    not candidate_text
                    or _looks_like_label(candidate_text, candidate_labels)
                    or not _is_plausible_value(field_name, candidate_text)
                ):
                    continue
                relation = _spatial_score(label_block, candidate)
                if relation is not None:
                    if _is_metadata_value(
                        candidate, blocks, field_name, aliases, relation
                    ):
                        continue
                    proposals.append((candidate_text, [label_block, candidate], relation))
                elif _possibly_adjacent_without_geometry(label_block, candidate):
                    uncertain_spatial_evidence.extend((label_block, candidate))

        results[field_name] = _field_result(
            field_name,
            labels,
            proposals,
            uncertain_spatial_evidence,
        )

    return results


def _field_result(
    field_name: str,
    labels: list[Mapping[str, Any]],
    proposals: list[tuple[str, list[Mapping[str, Any]], float]],
    uncertain_spatial_evidence: list[Mapping[str, Any]],
) -> dict[str, Any]:
    if not proposals:
        evidence_blocks = list(labels)
        if not labels and uncertain_spatial_evidence:
            evidence_blocks = uncertain_spatial_evidence
        evidence = _evidence(evidence_blocks)
        if uncertain_spatial_evidence:
            return _empty_field(
                "Review",
                "A nearby OCR block may contain the value, but page or bounding-box data is insufficient to associate it safely.",
                evidence,
            )
        reason = "No matching label was found." if not labels else "A label was found, but no value was safely located nearby on the same page."
        return _empty_field("Not comparable", reason, evidence)

    # Repeated copies of the same value are not ambiguous.
    by_value: dict[str, list[tuple[str, list[Mapping[str, Any]], float]]] = {}
    for proposal in proposals:
        key = " ".join(proposal[0].casefold().split())
        by_value.setdefault(key, []).append(proposal)

    if len(by_value) > 1:
        best_by_value = {
            key: min(value_proposals, key=lambda proposal: proposal[2])
            for key, value_proposals in by_value.items()
        }
        target_labels = {
            id(proposal[1][0])
            for proposal in best_by_value.values()
            if proposal[1]
        }
        ranked = sorted(best_by_value.values(), key=lambda proposal: proposal[2])
        clearly_ranked = (
            len(target_labels) == len(best_by_value)
            and len(ranked) >= 2
            and ranked[1][2] - ranked[0][2] >= 0.75
        )
        if clearly_ranked:
            proposals = [ranked[0]]
        else:
            evidence = _evidence(block for _, blocks, _ in proposals for block in blocks)
            raw_candidates = list(dict.fromkeys(value for value, _, _ in proposals))
            return {
                "value": None,
                "normalized_value": None,
                "status": "Review",
                "evidence": evidence,
                "reason": "Multiple different nearby values match this field: " + "; ".join(raw_candidates),
            }

    value, _, _ = min(proposals, key=lambda proposal: proposal[2])
    evidence_blocks = [block for _, proposal_blocks, _ in proposals for block in proposal_blocks]
    evidence = _evidence(evidence_blocks)
    used_blocks = [block for _, proposal_blocks, _ in proposals for block in proposal_blocks]
    confidences = [_valid_confidence(block.get("confidence")) for block in used_blocks]
    unreliable_confidence = any(
        confidence is None or confidence < _LOW_CONFIDENCE_LIMIT
        for confidence in confidences
    )

    if field_name == "dob":
        normalized, interpretations, date_reason = _normalize_date(value)
        if date_reason:
            result = {
                "value": value,
                "normalized_value": normalized,
                "status": "Review",
                "evidence": evidence,
                "reason": date_reason,
                "original_value": value,
            }
            if interpretations:
                result["date_interpretations"] = interpretations
            return result
        if unreliable_confidence:
            return {
                "value": value,
                "normalized_value": normalized,
                "status": "Review",
                "evidence": evidence,
                "reason": "OCR confidence is missing, invalid, or low for the label or selected value.",
                "original_value": value,
            }
        return {
            "value": value,
            "normalized_value": normalized,
            "status": "Pass",
            "evidence": evidence,
            "original_value": value,
        }

    if unreliable_confidence:
        return {
            "value": value,
            "normalized_value": None,
            "status": "Review",
            "evidence": evidence,
            "reason": "OCR confidence is missing, invalid, or low for the label or selected value.",
        }
    return {
        "value": value,
        "normalized_value": None,
        "status": "Pass",
        "evidence": evidence,
    }


def _empty_field(status: str, reason: str, evidence: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "value": None,
        "normalized_value": None,
        "status": status,
        "evidence": evidence,
        "reason": reason,
    }


def _parse_label(text: Any, aliases: tuple[str, ...]) -> str | None:
    cleaned = _clean_text(text)
    if not cleaned:
        return None
    for alias in sorted(aliases, key=len, reverse=True):
        match = re.match(
            rf"^\s*{re.escape(alias)}\b\s*(?::|[-–])?\s*(.*?)\s*$",
            cleaned,
            flags=re.IGNORECASE,
        )
        if match:
            return match.group(1).strip(" \t:.-–")
    return None


def _looks_like_label(text: str, aliases: tuple[str, ...]) -> bool:
    if _parse_label(text, aliases) is not None:
        return True
    # OCR often returns an unconfigured "Label: value" line as one block.
    # Do not use that whole line as the value of a nearby target label.
    return bool(re.match(r"^\s*[\w][\w /&().'-]{0,55}\s*[:：]\s*\S", text, flags=re.UNICODE))


def _is_plausible_value(field_name: str, value: str) -> bool:
    """Reject nearby text that cannot reasonably be the requested field."""
    candidate = value.strip()
    if not candidate:
        return False
    if field_name == "name":
        return any(character.isalpha() for character in candidate) and not any(character.isdigit() for character in candidate)
    if field_name == "dob":
        return bool(re.fullmatch(r"\d{1,4}\s*[/.-]\s*\d{1,2}\s*[/.-]\s*\d{2,4}", candidate))
    if field_name == "percentage":
        return bool(re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)\s*%?", candidate))
    if field_name == "total_marks":
        numeric = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)"
        return bool(re.fullmatch(rf"{numeric}(?:\s*/\s*{numeric})?", candidate))
    if field_name == "school_name":
        return any(character.isalpha() for character in candidate) and not bool(re.search(r"\d{5,}", candidate))
    return True


def _is_metadata_value(
    candidate: Mapping[str, Any],
    blocks: list[Mapping[str, Any]],
    field_name: str,
    aliases: tuple[str, ...],
    target_score: float,
) -> bool:
    """Reject a value that is spatially attached to a known metadata label."""
    if field_name not in {"school_name", "course", "academic_session"}:
        return False
    for label_block in blocks:
        if label_block is candidate:
            continue
        if _parse_label(label_block.get("text"), aliases) is not None:
            continue
        if _parse_label(label_block.get("text"), _NON_VALUE_LABELS) is None:
            continue
        metadata_score = _spatial_score(label_block, candidate)
        if metadata_score is not None and metadata_score < target_score:
            return True
    return False


def _spatial_score(label: Mapping[str, Any], candidate: Mapping[str, Any]) -> float | None:
    label_page = _page_number(label.get("page_number"))
    candidate_page = _page_number(candidate.get("page_number"))
    label_box = _valid_bbox(label.get("bbox"))
    candidate_box = _valid_bbox(candidate.get("bbox"))
    if label_page is None or label_page != candidate_page or label_box is None or candidate_box is None:
        return None

    lx1, ly1, lx2, ly2 = label_box
    cx1, cy1, cx2, cy2 = candidate_box
    label_height = ly2 - ly1
    candidate_height = cy2 - cy1
    reference_height = max(label_height, candidate_height, 1.0)
    vertical_centres = abs(((ly1 + ly2) / 2) - ((cy1 + cy2) / 2))
    horizontal_gap = cx1 - lx2

    # Same-line value to the right of its label.
    if (
        vertical_centres <= max(6.0, _SAME_LINE_HEIGHT_FACTOR * reference_height)
        and horizontal_gap >= -0.5 * reference_height
        and horizontal_gap <= max(40.0, _RIGHT_GAP_HEIGHT_FACTOR * reference_height)
    ):
        return vertical_centres / reference_height + max(0.0, horizontal_gap) / max(40.0, _RIGHT_GAP_HEIGHT_FACTOR * reference_height)

    # Value on the next line, close to the label's left edge or under its span.
    vertical_gap = cy1 - ly2
    horizontal_distance = max(lx1 - cx2, cx1 - lx2, 0.0)
    if (
        0 <= vertical_gap <= max(20.0, _NEXT_LINE_GAP_HEIGHT_FACTOR * reference_height)
        and (horizontal_distance == 0 or horizontal_distance <= max(40.0, _NEXT_LINE_ALIGN_HEIGHT_FACTOR * reference_height))
    ):
        return 2.0 + vertical_gap / max(20.0, _NEXT_LINE_GAP_HEIGHT_FACTOR * reference_height)
    return None


def _possibly_adjacent_without_geometry(label: Mapping[str, Any], candidate: Mapping[str, Any]) -> bool:
    if _valid_bbox(label.get("bbox")) is not None and _valid_bbox(candidate.get("bbox")) is not None:
        return False
    label_page = _page_number(label.get("page_number"))
    candidate_page = _page_number(candidate.get("page_number"))
    if label_page is None or label_page != candidate_page:
        return False
    label_order = _reading_order(label.get("reading_order"))
    candidate_order = _reading_order(candidate.get("reading_order"))
    return label_order is not None and candidate_order is not None and abs(label_order - candidate_order) <= 1


def _valid_bbox(value: Any) -> tuple[float, float, float, float] | None:
    if not isinstance(value, Mapping):
        return None
    try:
        box = tuple(float(value[key]) for key in ("x_min", "y_min", "x_max", "y_max"))
    except (KeyError, TypeError, ValueError):
        return None
    if not all(math.isfinite(number) for number in box):
        return None
    x_min, y_min, x_max, y_max = box
    if x_max <= x_min or y_max <= y_min:
        return None
    return box  # type: ignore[return-value]


def _page_number(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _reading_order(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        return None
    return value


def _valid_confidence(value: Any) -> float | None:
    if isinstance(value, bool):
        return None
    try:
        confidence = float(value)
    except (TypeError, ValueError):
        return None
    return confidence if math.isfinite(confidence) and 0 <= confidence <= 1 else None


def _evidence(blocks: Iterable[Mapping[str, Any]]) -> list[dict[str, Any]]:
    evidence = []
    seen = set()
    for block in blocks:
        block_id = block.get("block_id")
        text = _clean_text(block.get("text"))
        key = (block_id, text)
        if key in seen:
            continue
        seen.add(key)
        evidence.append({"block_id": block_id, "text": text})
    return evidence


def _clean_text(value: Any) -> str:
    return value.strip() if isinstance(value, str) else ""


def _normalize_date(value: str) -> tuple[str | None, list[str] | None, str | None]:
    """Normalize only valid ISO dates or unambiguous numeric day/month dates."""
    raw = value.strip()
    if re.fullmatch(r"\d{4}-\d{1,2}-\d{1,2}", raw):
        parts = [int(part) for part in raw.split("-")]
        try:
            return date(parts[0], parts[1], parts[2]).isoformat(), None, None
        except ValueError:
            return None, None, "Date is invalid and was preserved without normalization."

    match = re.fullmatch(r"(\d{1,2})[/.\-](\d{1,2})[/.\-](\d{4})", raw)
    if not match:
        return None, None, "Date format is incomplete or unsupported; review the original value."

    first, second, year = (int(part) for part in match.groups())
    if first > 12 and second <= 12:
        day, month = first, second
    elif second > 12 and first <= 12:
        month, day = first, second
    elif first == second and 1 <= first <= 12:
        day = month = first
    elif 1 <= first <= 12 and 1 <= second <= 12:
        possibilities = []
        for month, day in ((first, second), (second, first)):
            try:
                possibilities.append(date(year, month, day).isoformat())
            except ValueError:
                pass
        if len(possibilities) > 1:
            return None, possibilities, "Date has multiple valid day/month interpretations."
        if len(possibilities) == 1:
            return possibilities[0], None, None
        return None, None, "Date is invalid and was preserved without normalization."
    else:
        return None, None, "Date is invalid and was preserved without normalization."

    try:
        return date(year, month, day).isoformat(), None, None
    except ValueError:
        return None, None, "Date is invalid and was preserved without normalization."
