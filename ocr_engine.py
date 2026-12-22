    """Local PaddleOCR inference and normalization for one image page."""
    
    from __future__ import annotations
    
    import math
    import logging
    import threading
    from pathlib import Path
    from typing import Any, Iterable
    
    from PIL import Image
    
    
    _SUPPORTED_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"}
    _ENGINE: Any | None = None
    _ENGINE_LOCK = threading.Lock()
    _INFERENCE_LOCK = threading.Lock()
    _LOGGER = logging.getLogger(__name__)
    
    
    def initialize_ocr() -> Any:
        """Initialize PaddleOCR on CPU once per process and return the shared engine."""
        global _ENGINE
    
        if _ENGINE is None:
            with _ENGINE_LOCK:
                if _ENGINE is None:
                    from paddleocr import PaddleOCR
    
                    _ENGINE = PaddleOCR(
                        device="cpu",
                        enable_mkldnn=False,
                        use_doc_orientation_classify=False,
                        use_doc_unwarping=False,
                        use_textline_orientation=False,
                    )
        return _ENGINE
    
    
    def normalize_ocr_output(
        raw_result: Any,
        *,
        page_number: int = 1,
        block_id_prefix: str = "block",
    ) -> list[dict[str, Any]]:
        """Convert PaddleOCR 3.x prediction output to ordered architecture OCR blocks.
    
        The function also accepts PaddleOCR's older nested line format to make the
        normalization boundary tolerant of minor upstream result-shape changes.
        """
        _validate_page_number(page_number)
    
        blocks: list[dict[str, Any]] = []
        for container in _as_result_items(raw_result):
            payload = _payload_dict(container)
            if payload is None:
                _append_legacy_lines(blocks, container, page_number, block_id_prefix)
                continue
    
            # PaddleOCR 3.x wraps page output in a "res" mapping.
            if isinstance(payload.get("res"), dict):
                payload = payload["res"]
    
            texts = _first_list(payload, "rec_texts", "texts")
            scores = _first_list(payload, "rec_scores", "text_scores", "scores")
            boxes = _first_list(payload, "rec_polys", "dt_polys", "text_det_polys", "rec_boxes", "boxes")
    
            if texts is None:
                continue
    
            for index, text in enumerate(texts):
                if text is None or str(text) == "":
                    continue
                box = _bbox(boxes[index]) if boxes is not None and index < len(boxes) else None
                score = _confidence(scores[index]) if scores is not None and index < len(scores) else None
                blocks.append(
                    {
                        "block_id": f"{block_id_prefix}_{len(blocks) + 1}",
                        "page_number": page_number,
                        "reading_order": len(blocks) + 1,
                        "text": str(text),
                        "confidence": score,
                        "bbox": box,
                    }
                )
    
        # Paddle's result arrays are already in its recognition order. Keep that
        # order rather than sorting by coordinates and potentially changing layout.
        return blocks
    
    
    def recognize_image(
        image_path: str | Path,
        *,
        document_id: str = "doc_1",
        page_number: int = 1,
    ) -> dict[str, Any]:
        """OCR an image locally and return one architecture-shaped document result.
    
        Invalid files and inference failures are represented in ``warnings`` with
        an empty ``ocr_blocks`` list, so callers can display a useful result without
        crashing the review pipeline.
        """
        path = Path(image_path)
        result = _empty_document_result(path, document_id)
    
        _validate_page_number(page_number)
        if path.suffix.lower() not in _SUPPORTED_IMAGE_SUFFIXES:
            result["warnings"].append("Unsupported image type. Use PNG, JPG, BMP, TIFF, or WEBP.")
            return result
        if not path.is_file():
            result["warnings"].append("Image path does not point to an existing file.")
            return result
    
        try:
            with Image.open(path) as image:
                image.verify()
        except Exception:
            _LOGGER.exception("Unable to read input image for OCR")
            result["warnings"].append("File is not a readable supported image.")
            return result
    
        try:
            engine = initialize_ocr()
            with _INFERENCE_LOCK:
                raw_result = engine.predict(input=str(path))
            result["ocr_blocks"] = normalize_ocr_output(
                raw_result,
                page_number=page_number,
                block_id_prefix=document_id,
            )
            if not result["ocr_blocks"]:
                result["warnings"].append("OCR completed but found no readable text.")
        except Exception as error:
            # Avoid exposing the source image or OCR text in UI error messages.
            _LOGGER.exception("PaddleOCR inference failed")
            result["warnings"].append(f"OCR failed ({type(error).__name__}). Check the local OCR setup and image.")
    
        return result
    
    
    def _validate_page_number(page_number: Any) -> None:
        """Reject booleans, non-integers, and non-positive page numbers."""
        if isinstance(page_number, bool) or not isinstance(page_number, int) or page_number < 1:
            raise ValueError("page_number must be a positive integer")
    
    
    def _empty_document_result(path: Path, document_id: str) -> dict[str, Any]:
        return {
            "document_id": document_id,
            "source_name": path.name,
            "document_type": "unknown",
            "type_source": {
                "source": "rules",
                "explanation": "Document type is pending; the OCR engine does not classify documents.",
            },
            "ocr_blocks": [],
            "fields": {},
            "validations": [],
            "warnings": [],
        }
    
    
    def _as_result_items(raw_result: Any) -> list[Any]:
        if raw_result is None:
            return []
        if isinstance(raw_result, (dict, str, bytes)) or hasattr(raw_result, "json"):
            return [raw_result]
        if isinstance(raw_result, Iterable):
            return list(raw_result)
        return [raw_result]
    
    
    def _payload_dict(item: Any) -> dict[str, Any] | None:
        payload = item if isinstance(item, dict) else getattr(item, "json", None)
        if callable(payload):
            payload = payload()
        if isinstance(payload, str):
            import json
    
            try:
                payload = json.loads(payload)
            except json.JSONDecodeError:
                return None
        return payload if isinstance(payload, dict) else None
    
    
    def _first_list(payload: dict[str, Any], *names: str) -> list[Any] | None:
        for name in names:
            value = payload.get(name)
            if isinstance(value, (list, tuple)):
                return list(value)
        return None
    
    
    def _bbox(value: Any) -> dict[str, float] | None:
        try:
            points = list(value)
            if len(points) == 4 and all(_is_number(part) for part in points):
                x_min, y_min, x_max, y_max = map(float, points)
            else:
                coordinates = [(float(point[0]), float(point[1])) for point in points]
                if not coordinates:
                    return None
                x_min = min(point[0] for point in coordinates)
                y_min = min(point[1] for point in coordinates)
                x_max = max(point[0] for point in coordinates)
                y_max = max(point[1] for point in coordinates)
            if not all(math.isfinite(value) for value in (x_min, y_min, x_max, y_max)):
                return None
            return {"x_min": x_min, "y_min": y_min, "x_max": x_max, "y_max": y_max}
        except (TypeError, ValueError, IndexError):
            return None
    
    
    def _confidence(value: Any) -> float | None:
        try:
            score = float(value)
        except (TypeError, ValueError):
            return None
        return score if math.isfinite(score) and 0 <= score <= 1 else None
    
    
    def _is_number(value: Any) -> bool:
        try:
            float(value)
            return True
        except (TypeError, ValueError):
            return False
    
    
    def _append_legacy_lines(
        blocks: list[dict[str, Any]],
        container: Any,
        page_number: int,
        block_id_prefix: str,
    ) -> None:
        """Normalize PaddleOCR 2.x-style ``[box, (text, score)]`` lines."""
        if not isinstance(container, (list, tuple)):
            return
        for line in container:
            if not isinstance(line, (list, tuple)) or len(line) < 2:
                continue
            box, recognized = line[0], line[1]
            if not isinstance(recognized, (list, tuple)) or not recognized:
                continue
            text = recognized[0]
            if text is None or str(text) == "":
                continue
            blocks.append(
                {
                    "block_id": f"{block_id_prefix}_{len(blocks) + 1}",
                    "page_number": page_number,
                    "reading_order": len(blocks) + 1,
                    "text": str(text),
                    "confidence": _confidence(recognized[1]) if len(recognized) > 1 else None,
                    "bbox": _bbox(box),
                }
            )
