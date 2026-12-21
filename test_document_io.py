import io
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import fitz
from PIL import Image

from document_io import (
    DocumentIOError,
    FileSizeLimitError,
    PDFPageLimitError,
    UnsupportedFileTypeError,
    prepare_document_pages,
)


class DocumentIOTests(unittest.TestCase):
    def setUp(self):
        self.temp_context = tempfile.TemporaryDirectory()
        self.root = Path(self.temp_context.name)

    def tearDown(self):
        self.temp_context.cleanup()

    def _make_image(self, name="sample.png"):
        path = self.root / name
        Image.new("RGB", (24, 18), "white").save(path)
        return path

    def _make_pdf(self, name="sample.pdf", pages=1):
        path = self.root / name
        pdf = fitz.open()
        for index in range(pages):
            page = pdf.new_page()
            page.insert_text((72, 72), f"Synthetic page {index + 1}")
        pdf.save(path)
        pdf.close()
        return path

    def test_valid_image_is_returned_as_one_page(self):
        image_path = self._make_image()
        with prepare_document_pages(image_path) as pages:
            self.assertEqual(pages, [image_path])
            self.assertTrue(pages[0].is_file())

    def test_valid_pdf_is_rendered_in_page_order(self):
        pdf_path = self._make_pdf(pages=2)
        with prepare_document_pages(pdf_path, temp_root=self.root) as pages:
            self.assertEqual(len(pages), 2)
            self.assertEqual([path.name for path in pages], ["page_001.png", "page_002.png"])
            for page_path in pages:
                with Image.open(page_path) as image:
                    image.verify()
        self.assertEqual(list(self.root.glob("doccheck-*")), [])

    def test_supported_common_image_extensions(self):
        for extension in (".png", ".jpg", ".bmp", ".tiff"):
            with self.subTest(extension=extension):
                path = self._make_image(f"image{extension}")
                with prepare_document_pages(path) as pages:
                    self.assertEqual(pages, [path])

    def test_file_like_upload_is_copied_and_cleaned(self):
        image_buffer = io.BytesIO()
        Image.new("RGB", (20, 12), "white").save(image_buffer, format="PNG")
        upload = io.BytesIO(image_buffer.getvalue())
        upload.name = "upload.png"

        with prepare_document_pages(upload, temp_root=self.root) as pages:
            self.assertTrue(pages[0].is_file())
        self.assertEqual(list(self.root.glob("doccheck-*")), [])

    def test_unsupported_extension_is_rejected(self):
        path = self.root / "notes.txt"
        path.write_text("not a supported document", encoding="utf-8")
        with self.assertRaises(UnsupportedFileTypeError):
            with prepare_document_pages(path):
                pass

    def test_oversized_path_is_rejected(self):
        path = self._make_image()
        with self.assertRaises(FileSizeLimitError):
            with prepare_document_pages(path, max_file_size_bytes=10):
                pass

    def test_oversized_stream_is_rejected_and_cleaned(self):
        stream = io.BytesIO(b"x" * 32)
        stream.name = "upload.png"
        with self.assertRaises(FileSizeLimitError):
            with prepare_document_pages(stream, max_file_size_bytes=8, temp_root=self.root):
                pass
        self.assertEqual(list(self.root.glob("doccheck-*")), [])

    def test_pdf_page_limit_is_enforced_and_temp_files_are_cleaned(self):
        path = self._make_pdf(pages=2)
        with self.assertRaises(PDFPageLimitError):
            with prepare_document_pages(path, max_pdf_pages=1, temp_root=self.root):
                pass
        self.assertEqual(list(self.root.glob("doccheck-*")), [])

    def test_corrupted_pdf_is_reported_and_temp_files_are_cleaned(self):
        path = self.root / "corrupt.pdf"
        path.write_bytes(b"%PDF-1.7\nnot a valid pdf")
        with self.assertRaises(DocumentIOError):
            with prepare_document_pages(path, temp_root=self.root):
                pass
        self.assertEqual(list(self.root.glob("doccheck-*")), [])

    def test_invalid_image_is_reported(self):
        path = self.root / "invalid.png"
        path.write_bytes(b"not an image")
        with self.assertRaises(DocumentIOError):
            with prepare_document_pages(path):
                pass

    def test_empty_file_is_reported(self):
        path = self.root / "empty.pdf"
        path.write_bytes(b"")
        with self.assertRaises(DocumentIOError):
            with prepare_document_pages(path):
                pass

    def test_temp_files_are_removed_if_render_fails(self):
        path = self._make_pdf()
        with patch("document_io._render_pdf_pages", side_effect=DocumentIOError("render failed")):
            with self.assertRaises(DocumentIOError):
                with prepare_document_pages(path, temp_root=self.root):
                    pass
        self.assertEqual(list(self.root.glob("doccheck-*")), [])

    def test_temp_files_are_removed_if_caller_fails_after_render(self):
        path = self._make_pdf()
        with self.assertRaisesRegex(RuntimeError, "caller failed"):
            with prepare_document_pages(path, temp_root=self.root) as pages:
                self.assertTrue(pages[0].is_file())
                raise RuntimeError("caller failed")
        self.assertEqual(list(self.root.glob("doccheck-*")), [])


if __name__ == "__main__":
    unittest.main()
