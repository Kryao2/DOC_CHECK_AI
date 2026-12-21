"""Orchestrate one local DocCheck review without owning OCR or rule logic."""

from __future__ import annotations

import os
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from document_classifier import (
    CLASS10_MARKSHEET,
    CLASS12_MARKSHEET,
    COLLEGE_ADMISSION_FORM,
    UNKNOWN,
    classify_document,
)
from document_io import DEFAULT_MAX_FILE_SIZE_BYTES, DEFAULT_MAX_PDF_PAGES, prepare_document_pages
from identity import compare_identities
from ocr_engine import recognize_image
from rules import (
    extract_fields,
    validate_marks,
    validate_dob,
    validate_percentage_consistency,
    validate_required_fields,
)


_SUPPORTED_TYPES = {
    CLASS10_MARKSHEET,
    CLASS12_MARKSHEET,
    COLLEGE_ADMISSION_FORM,
    UNKNOWN,
}


def process_documents(
    documents: Any,
    *,
    max_file_size_bytes: int = DEFAULT_MAX_FILE_SIZE_BYTES,
    max_pdf_pages: int = DEFAULT_MAX_PDF_PAGES,
) -> dict[str, Any]:
    """Process one source or a collection of sources into one review result.

    Each item may be a path/file-like object, or a mapping with ``source`` (or
    ``path``), optional ``file_name``, and optional user-confirmed
    ``document_type``. Without a confirmation, the classifier suggestion is
    used. Unsupported or unreadable items remain isolated document results.
    """
    review = {"documents": [], "identity_comparisons": [], "warnings": []}
    items = _document_items(documents)
    if not items:
        review["warnings"].append("No documents were supplied.")
        return review

    for index, item in enumerate(items, start=1):
        review["documents"].append(
            _process_one(
                item,
                document_id=f"doc_{index}",
                max_file_size_bytes=max_file_size_bytes,
                max_pdf_pages=max_pdf_pages,
            )
        )

    try:
        review["identity_comparisons"] = compare_identities(review["documents"])
    except Exception as error:
        review["warnings"].append(
            f"Identity comparison failed ({type(error).__name__}); document results are preserved."
        )
    return review


def _document_items(documents: Any) -> list[Any]:
    if documents is None:
        return []
    if isinstance(documents, (str, os.PathLike, bytes, bytearray, Mapping)) or hasattr(documents, "read"):
        return [documents]
    try:
        return list(documents)
    except TypeError:
        return [documents]


def _process_one(
    item: Any,
    *,
    document_id: str,
    max_file_size_bytes: int,
    max_pdf_pages: int,
) -> dict[str, Any]:
    source, file_name, confirmed_type, input_error = _unpack_item(item)
    source_name = _source_name(source, file_name)
    result = {
        "document_id": document_id,
        "source_name": source_name,
        "document_type": UNKNOWN,
        "type_source": {"source": "rules", "explanation": "Document type is pending classification."},
        "ocr_blocks": [],
        "fields": {},
        "validations": [_not_performed_validation()],
        "warnings": [],
    }

    if input_error:
        result["warnings"].append(input_error)
        return result

    try:
        with prepare_document_pages(
            source,
            file_name=file_name,
            max_file_size_bytes=max_file_size_bytes,
            max_pdf_pages=max_pdf_pages,
        ) as page_paths:
            for page_number, page_path in enumerate(page_paths, start=1):
                try:
                    page_result = recognize_image(
                        page_path,
                        document_id=f"{document_id}_p{page_number}",
                        page_number=page_number,
                    )
                    if not isinstance(page_result, Mapping):
                        raise TypeError("OCR returned an invalid result")
                    blocks = page_result.get("ocr_blocks", [])
                    if isinstance(blocks, list):
                        result["ocr_blocks"].extend(
                            block for block in blocks if isinstance(block, Mapping)
                        )
                        if len(blocks) != sum(isinstance(block, Mapping) for block in blocks):
                            result["warnings"].append(
                                f"OCR returned malformed blocks on page {page_number}; valid evidence was retained."
                            )
                    else:
                        result["warnings"].append(
                            f"OCR returned an invalid block collection on page {page_number}."
                        )
                    result["warnings"].extend(_warning_strings(page_result.get("warnings")))
                except Exception as error:
                    result["warnings"].append(
                        f"OCR failed on page {page_number} ({type(error).__name__}); processing continued."
                    )
    except Exception as error:
        result["warnings"].append(
            f"Document could not be prepared ({type(error).__name__}): {error}"
        )
        return result

    if not result["ocr_blocks"] and not result["warnings"]:
        result["warnings"].append("OCR completed but found no readable text.")

    try:
        classification = classify_document(result["ocr_blocks"])
        suggested_type = classification.get("document_type", UNKNOWN)
        rule_source = classification.get("type_source")
        if not isinstance(rule_source, Mapping):
            rule_source = {"source": "rules", "explanation": "Classification evidence was unavailable."}
    except Exception as error:
        suggested_type = UNKNOWN
        rule_source = {"source": "rules", "explanation": "Classification failed."}
        result["warnings"].append(
            f"Document classification failed ({type(error).__name__}); type is unknown."
        )

    if confirmed_type is not None:
        if confirmed_type in _SUPPORTED_TYPES:
            result["document_type"] = confirmed_type
            result["type_source"] = {
                "source": "user",
                "explanation": f"User-confirmed document type; rules suggested {suggested_type!r}.",
                "classification_evidence": rule_source.get("evidence", []),
            }
        else:
            result["warnings"].append("Unsupported confirmed document type; type is unknown.")
            result["document_type"] = UNKNOWN
            result["type_source"] = dict(rule_source)
    else:
        result["document_type"] = suggested_type if suggested_type in _SUPPORTED_TYPES else UNKNOWN
        result["type_source"] = dict(rule_source)

    if result["document_type"] == UNKNOWN:
        result["warnings"].append(
            "Document type is unknown; field extraction was skipped pending user confirmation."
        )
        return result

    try:
        result["fields"] = extract_fields(result["ocr_blocks"], result["document_type"])
        if not isinstance(result["fields"], Mapping):
            raise TypeError("Field extractor returned an invalid result")
        required_validations = validate_required_fields(
            result["fields"], result["document_type"]
        )
        marks_validations = validate_marks(
            result["fields"], result["document_type"]
        )
        percentage_consistency = validate_percentage_consistency(
            result["fields"], result["document_type"]
        )
        dob_validations = validate_dob(
            result["fields"], result["document_type"]
        )
        existing_validations = result.get("validations", [])
        if not isinstance(existing_validations, list):
            existing_validations = []
        result["validations"] = [
            validation
            for validation in existing_validations
            if not (
                isinstance(validation, Mapping)
                and validation.get("check_id") == "document_specific_validation"
            )
        ] + required_validations + marks_validations + percentage_consistency + dob_validations
    except Exception as error:
        result["fields"] = {}
        result["warnings"].append(
            f"Field extraction failed ({type(error).__name__}); OCR and classification evidence were preserved."
        )
    return result


def _unpack_item(item: Any) -> tuple[Any, str | None, str | None, str | None]:
    if isinstance(item, Mapping):
        source = item.get("source", item.get("path"))
        if source is None:
            return None, _optional_text(item.get("file_name")), None, "Document item is missing a source or path."
        return (
            source,
            _optional_text(item.get("file_name")),
            _optional_text(item.get("document_type")),
            None,
        )
    if isinstance(item, (str, os.PathLike, bytes, bytearray)) or hasattr(item, "read"):
        return item, None, None, None
    return None, None, None, "Document item must be a path, bytes, file-like object, or source mapping."


def _source_name(source: Any, file_name: str | None) -> str:
    if file_name:
        return Path(file_name).name
    if isinstance(source, (str, os.PathLike)):
        return Path(source).name
    name = getattr(source, "name", None)
    return Path(str(name)).name if name else "uploaded_document"


def _optional_text(value: Any) -> str | None:
    return value.strip() if isinstance(value, str) and value.strip() else None


def _warning_strings(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    return [warning for warning in value if isinstance(warning, str) and warning]


def _not_performed_validation() -> dict[str, Any]:
    """State explicitly that no policy-backed document check has run."""
    return {
        "check_id": "document_specific_validation",
        "label": "Document-specific validation",
        "status": "Not comparable",
        "performed": False,
        "reason": "No explicit supported document validation rules are configured; no check was performed.",
        "evidence": [],
    }
