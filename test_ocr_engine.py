import tempfile
import sys
import threading
import time
from types import ModuleType
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import Mock, patch

from PIL import Image

import ocr_engine


class NormalizeOcrOutputTests(unittest.TestCase):
    def test_normalizes_paddle_v3_result_with_spatial_metadata(self):
        raw = [
            {
                "res": {
                    "rec_texts": ["Student Name", "Asha Rao"],
                    "rec_scores": [0.98, 0.87],
                    "rec_polys": [
                        [[10, 20], [90, 20], [90, 40], [10, 40]],
                        [[100, 20], [170, 20], [170, 40], [100, 40]],
                    ],
                }
            }
        ]

        blocks = ocr_engine.normalize_ocr_output(raw, page_number=3, block_id_prefix="doc_2")

        self.assertEqual([block["text"] for block in blocks], ["Student Name", "Asha Rao"])
        self.assertEqual([block["reading_order"] for block in blocks], [1, 2])
        self.assertEqual([block["page_number"] for block in blocks], [3, 3])
        self.assertEqual(blocks[0]["block_id"], "doc_2_1")
        self.assertEqual(blocks[0]["confidence"], 0.98)
        self.assertEqual(blocks[0]["bbox"], {"x_min": 10.0, "y_min": 20.0, "x_max": 90.0, "y_max": 40.0})

    def test_missing_confidence_or_box_stays_null(self):
        blocks = ocr_engine.normalize_ocr_output(
            {"rec_texts": ["Unscored text"]}, page_number=1
        )

        self.assertIsNone(blocks[0]["confidence"])
        self.assertIsNone(blocks[0]["bbox"])

    def test_rejects_invalid_page_number(self):
        with self.assertRaises(ValueError):
            ocr_engine.normalize_ocr_output([], page_number=0)

    def test_page_number_must_be_a_positive_integer(self):
        for page_number in (0, -1, True, False, 1.0, 1.5, "1"):
            with self.subTest(page_number=page_number):
                with self.assertRaises(ValueError):
                    ocr_engine.normalize_ocr_output([], page_number=page_number)
                with self.assertRaises(ValueError):
                    ocr_engine.recognize_image("unused.png", page_number=page_number)


class OcrErrorHandlingTests(unittest.TestCase):
    def test_engine_initializes_once_and_uses_cpu(self):
        paddleocr_module = ModuleType("paddleocr")
        factory = Mock(return_value=object())
        paddleocr_module.PaddleOCR = factory
        original_engine = ocr_engine._ENGINE
        ocr_engine._ENGINE = None
        try:
            with patch.dict(sys.modules, {"paddleocr": paddleocr_module}):
                first = ocr_engine.initialize_ocr()
                second = ocr_engine.initialize_ocr()
        finally:
            ocr_engine._ENGINE = original_engine

        self.assertIs(first, second)
        factory.assert_called_once_with(
            device="cpu",
            use_doc_orientation_classify=False,
            use_doc_unwarping=False,
            use_textline_orientation=False,
        )

    def test_missing_path_returns_standard_document_result_warning(self):
        result = ocr_engine.recognize_image(Path(tempfile.gettempdir()) / "missing.png")

        self.assertEqual(result["document_type"], "unknown")
        self.assertEqual(result["fields"], {})
        self.assertEqual(result["ocr_blocks"], [])
        self.assertTrue(any("does not point" in warning for warning in result["warnings"]))

    def test_unsupported_extension_does_not_initialize_engine(self):
        with patch.object(ocr_engine, "initialize_ocr") as initialize:
            result = ocr_engine.recognize_image("report.pdf")

        initialize.assert_not_called()
        self.assertTrue(any("Unsupported image type" in warning for warning in result["warnings"]))

    def test_corrupt_image_returns_warning_without_initializing_engine(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "broken.png"
            image_path.write_bytes(b"not an image")
            with patch.object(ocr_engine, "initialize_ocr") as initialize:
                result = ocr_engine.recognize_image(image_path)

        initialize.assert_not_called()
        self.assertTrue(any("not a readable" in warning for warning in result["warnings"]))

    def test_inference_failure_returns_warning_and_standard_shape(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "valid.png"
            Image.new("RGB", (120, 50), "white").save(image_path)
            engine = type("BrokenEngine", (), {"predict": lambda self, **kwargs: (_ for _ in ()).throw(RuntimeError("failed"))})()
            with patch.object(ocr_engine, "initialize_ocr", return_value=engine):
                with self.assertLogs(ocr_engine.__name__, level="ERROR") as captured_logs:
                    result = ocr_engine.recognize_image(image_path, document_id="doc_9", page_number=2)

        self.assertEqual(result["document_id"], "doc_9")
        self.assertEqual(result["source_name"], "valid.png")
        self.assertEqual(result["document_type"], "unknown")
        self.assertEqual(result["ocr_blocks"], [])
        self.assertEqual(result["fields"], {})
        self.assertEqual(result["validations"], [])
        self.assertTrue(any("OCR failed (RuntimeError)" in warning for warning in result["warnings"]))
        self.assertEqual(
            result["warnings"],
            ["OCR failed (RuntimeError). Check the local OCR setup and image."],
        )
        self.assertIn("PaddleOCR inference failed", captured_logs.output[0])

    def test_simultaneous_inference_calls_are_serialized(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "valid.png"
            Image.new("RGB", (120, 50), "white").save(image_path)

            state_lock = threading.Lock()
            active_calls = 0
            maximum_active_calls = 0

            class TrackingEngine:
                def predict(self, **kwargs):
                    nonlocal active_calls, maximum_active_calls
                    with state_lock:
                        active_calls += 1
                        maximum_active_calls = max(maximum_active_calls, active_calls)
                    time.sleep(0.05)
                    with state_lock:
                        active_calls -= 1
                    return {"rec_texts": ["serialized"]}

            with patch.object(ocr_engine, "initialize_ocr", return_value=TrackingEngine()):
                with ThreadPoolExecutor(max_workers=2) as executor:
                    futures = [
                        executor.submit(
                            ocr_engine.recognize_image,
                            image_path,
                            document_id=f"doc_{index}",
                        )
                        for index in range(2)
                    ]
                    results = [future.result() for future in futures]

        self.assertEqual(maximum_active_calls, 1)
        self.assertTrue(all(result["ocr_blocks"][0]["text"] == "serialized" for result in results))


if __name__ == "__main__":
    unittest.main()
