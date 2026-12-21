import tempfile
import unittest
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from ocr_engine import recognize_image


class PaddleOcrIntegrationTests(unittest.TestCase):
    def test_real_paddleocr_recognizes_generated_test_image(self):
        with tempfile.TemporaryDirectory() as temporary_directory:
            image_path = Path(temporary_directory) / "ocr_fixture.png"
            image = Image.new("RGB", (900, 180), "white")
            draw = ImageDraw.Draw(image)
            draw.text((35, 55), "DOCCHECK OCR TEST", fill="black", font=ImageFont.load_default(size=52))
            image.save(image_path)

            # This invokes the installed PaddleOCR engine; no OCR output is mocked.
            result = recognize_image(image_path, document_id="integration_doc", page_number=1)

        self.assertEqual(result["warnings"], [], msg=result["warnings"])
        recognized_text = " ".join(block["text"] for block in result["ocr_blocks"]).upper()
        self.assertIn("DOCCHECK", recognized_text)
        self.assertIn("OCR", recognized_text)
        self.assertIn("TEST", recognized_text)
        for order, block in enumerate(result["ocr_blocks"], start=1):
            self.assertEqual(block["page_number"], 1)
            self.assertEqual(block["reading_order"], order)
            self.assertIsNotNone(block["bbox"])
            self.assertIsNotNone(block["confidence"])


if __name__ == "__main__":
    unittest.main()
