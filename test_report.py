import unittest
from datetime import date
import re

from report import _append_document, _escaped, generate_pdf_report, getSampleStyleSheet


class PDFReportTests(unittest.TestCase):
    def test_non_ascii_name_is_supported(self):
        review = {
            "documents": [{
                "document_id": "doc_1",
                "source_name": "transcript.png",
                "document_type": "class12_marksheet",
                "fields": {"name": {"value": "José García", "original_value": "José García", "status": "Pass"}},
                "validations": [],
                "warnings": [],
            }],
            "identity_comparisons": [],
            "warnings": [],
        }
        pdf = generate_pdf_report(review, review_date=date(2026, 12, 18))
        self.assertTrue(pdf.startswith(b"%PDF-"))
        self.assertGreater(len(pdf), 1000)

    def test_missing_values_and_absent_sections_are_explicit(self):
        review = {
            "documents": [{"document_id": "doc_1", "document_type": "unknown", "fields": {"dob": {"value": None, "status": "Not comparable"}}}],
            "identity_comparisons": [],
            "warnings": [],
        }
        pdf = generate_pdf_report(review, review_date="2026-12-18")
        self.assertTrue(pdf.startswith(b"%PDF-"))

    def test_long_text_generates_multi_page_pdf(self):
        long_text = "Long OCR evidence " * 1400
        review = {
            "documents": [{
                "document_id": "doc_1",
                "source_name": "very-long-source-name.png",
                "document_type": "college_admission_form",
                "fields": {"name": {"value": long_text, "original_value": long_text, "status": "Review", "evidence": [{"block_id": "block_1", "text": long_text}]}},
                "validations": [],
                "warnings": [long_text],
            }],
            "identity_comparisons": [],
            "warnings": [],
        }
        pdf = generate_pdf_report(review, review_date="2026-12-18")
        self.assertTrue(pdf.startswith(b"%PDF-"))
        page_count = re.search(rb"/Count\s+(\d+)", pdf)
        self.assertIsNotNone(page_count)
        self.assertGreaterEqual(int(page_count.group(1)), 2)

    def test_evidence_and_validation_outcomes_are_rendered(self):
        from report import _append_document
        styles = getSampleStyleSheet()
        story = []
        _append_document(story, {
            "document_id": "doc_1",
            "document_type": "class10_marksheet",
            "fields": {"name": {"value": "Asha Rao", "original_value": "ASHA Rao", "status": "Pass", "evidence": [{"block_id": "b_1", "text": "Name: ASHA Rao"}]}},
            "validations": [{"check_id": "check_1", "label": "Name present", "status": "Review", "reason": "Needs review", "evidence": [{"block_id": "b_1", "text": "Name: ASHA Rao"}]}],
        }, 1, styles["Heading2"], styles["Heading3"], styles["BodyText"], styles["BodyText"])
        rendered = " ".join(getattr(item, "text", "") for item in story)
        self.assertIn("b_1", rendered)
        self.assertIn("Name: ASHA Rao", rendered)
        self.assertIn("Review", rendered)

    def test_validation_states_distinguish_performed_from_not_performed(self):
        from report import _append_document

        styles = getSampleStyleSheet()
        story = []
        _append_document(story, {
            "document_id": "doc_1",
            "document_type": "class12_marksheet",
            "fields": {},
            "validations": [
                {"check_id": "pass", "label": "Supported check passed", "status": "Pass", "performed": True},
                {"check_id": "fail", "label": "Supported check failed", "status": "Fail", "performed": True},
                {"check_id": "review", "label": "Supported check needs review", "status": "Review", "performed": True},
                {
                    "check_id": "not-run", "label": "Document-specific validation",
                    "status": "Not comparable", "performed": False,
                    "reason": "No explicit supported document validation rules are configured.",
                },
            ],
        }, 1, styles["Heading2"], styles["Heading3"], styles["BodyText"], styles["BodyText"])

        rendered = " ".join(getattr(item, "text", "") for item in story)
        for outcome in ("Pass", "Fail", "Review", "Not comparable", "Not performed"):
            with self.subTest(outcome=outcome):
                self.assertIn(outcome, rendered)

    def test_untrusted_text_is_html_escaped(self):
        self.assertEqual(_escaped("<script>alert('x')</script> &"), "&lt;script&gt;alert(&#x27;x&#x27;)&lt;/script&gt; &amp;")

    def test_non_mapping_input_is_rejected(self):
        with self.assertRaises(TypeError):
            generate_pdf_report(None)


if __name__ == "__main__":
    unittest.main()
