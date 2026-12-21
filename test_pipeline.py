import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch

import pipeline


def ocr_block(block_id, text, *, page=1, confidence=0.91):
    return {
        "block_id": block_id,
        "page_number": page,
        "reading_order": 1,
        "text": text,
        "confidence": confidence,
        "bbox": {"x_min": 1, "y_min": 2, "x_max": 30, "y_max": 12},
    }


class PipelineTests(unittest.TestCase):
    def setUp(self):
        self.exit_count = 0

        @contextmanager
        def prepared(source, **kwargs):
            yield [Path("page-1.png")]

        self.prepared = prepared

    def run_with(self, documents, *, ocr=None, classifier=None, extractor=None, identity=None):
        patches = [patch("pipeline.prepare_document_pages", self.prepared)]
        if ocr is not None:
            patches.append(patch("pipeline.recognize_image", side_effect=ocr))
        if classifier is not None:
            patches.append(patch("pipeline.classify_document", side_effect=classifier))
        if extractor is not None:
            patches.append(patch("pipeline.extract_fields", side_effect=extractor))
        if identity is not None:
            patches.append(patch("pipeline.compare_identities", side_effect=identity))
        with ExitStack() as stack:
            for mocked in patches:
                stack.enter_context(mocked)
            return pipeline.process_documents(documents)

    def test_single_document_processes_and_preserves_evidence(self):
        block = ocr_block("doc_1_p1_1", "Class 10 Marksheet")
        review = self.run_with(
            "one.png",
            ocr=lambda *args, **kwargs: {"ocr_blocks": [block], "warnings": []},
            classifier=lambda blocks: {
                "document_type": "class10_marksheet",
                "type_source": {"source": "rules", "explanation": "Class 10 clues", "evidence": [{"rule": "class 10"}]},
            },
            extractor=lambda blocks, doc_type: {"name": {"value": "Asha", "normalized_value": "Asha", "status": "Pass", "evidence": [{"block_id": block["block_id"], "text": block["text"]}], "reason": None}},
        )
        document = review["documents"][0]
        self.assertEqual(document["document_id"], "doc_1")
        self.assertEqual(document["document_type"], "class10_marksheet")
        self.assertEqual(document["ocr_blocks"][0]["confidence"], 0.91)
        self.assertEqual(document["fields"]["name"]["evidence"][0]["block_id"], block["block_id"])
        self.assertEqual(review["identity_comparisons"], [])

    def test_required_field_validation_for_class10_and_class12(self):
        for document_type in ("class10_marksheet", "class12_marksheet"):
            with self.subTest(document_type=document_type):
                document = self.run_with(
                    "marksheet.png",
                    ocr=lambda *args, **kwargs: {"ocr_blocks": [], "warnings": []},
                    classifier=lambda blocks, kind=document_type: {
                        "document_type": kind,
                        "type_source": {"source": "rules", "explanation": "test"},
                    },
                    extractor=lambda blocks, kind: {
                        "name": {
                            "value": "Asha",
                            "status": "Pass",
                            "evidence": [{"block_id": "name", "text": "Asha"}],
                        },
                        "dob": {
                            "value": "2005-04-03",
                            "status": "Pass",
                            "evidence": [{"block_id": "dob", "text": "2005-04-03"}],
                        },
                    },
                )["documents"][0]
                self.assertEqual(
                    [validation["check_id"] for validation in document["validations"]],
                    ["required_field_name", "required_field_dob", "marks_range_total_marks", "marks_range_percentage", "percentage_consistency", "dob_validity"],
                )
                self.assertTrue(all(validation["status"] == "Pass" for validation in document["validations"][:2]))
                self.assertTrue(all(validation["status"] == "Review" for validation in document["validations"][2:5]))
                self.assertEqual(document["validations"][-1]["status"], "Pass")

    def test_required_field_validation_for_college_admission_form(self):
        document = self.run_with(
            "admission.png",
            ocr=lambda *args, **kwargs: {"ocr_blocks": [], "warnings": []},
            classifier=lambda blocks: {
                "document_type": "college_admission_form",
                "type_source": {"source": "rules", "explanation": "test"},
            },
            extractor=lambda blocks, kind: {
                field_name: {"value": value, "status": "Pass", "evidence": []}
                for field_name, value in {
                    "name": "Asha",
                    "dob": "2005-04-03",
                    "course": "Bachelor of Science",
                }.items()
            },
        )["documents"][0]
        self.assertEqual(
            [validation["check_id"] for validation in document["validations"]],
            ["required_field_name", "required_field_dob", "required_field_course", "dob_validity"],
        )
        self.assertTrue(all(validation["status"] == "Pass" for validation in document["validations"]))
        self.assertFalse(any(validation["check_id"].startswith("marks_range_") for validation in document["validations"]))
        self.assertFalse(any(validation["check_id"] == "percentage_consistency" for validation in document["validations"]))

    def test_marks_validations_appear_for_class10_and_class12_and_keep_required_checks(self):
        for document_type in ("class10_marksheet", "class12_marksheet"):
            with self.subTest(document_type=document_type):
                document = self.run_with(
                    "marksheet.png",
                    ocr=lambda *args, **kwargs: {"ocr_blocks": [], "warnings": []},
                    classifier=lambda blocks, kind=document_type: {
                        "document_type": kind,
                        "type_source": {"source": "rules", "explanation": "test"},
                    },
                    extractor=lambda blocks, kind: {
                        "name": {"value": "Asha", "status": "Pass", "evidence": []},
                        "dob": {"value": "2005-04-03", "status": "Pass", "evidence": []},
                        "total_marks": {"value": "450/500", "status": "Pass", "evidence": []},
                        "percentage": {"value": "90%", "status": "Pass", "evidence": []},
                    },
                )["documents"][0]
                validations = document["validations"]
                self.assertEqual(
                    [item["check_id"] for item in validations],
                    ["required_field_name", "required_field_dob", "marks_range_total_marks", "marks_range_percentage", "percentage_consistency", "dob_validity"],
                )
                self.assertEqual([item["status"] for item in validations[-4:]], ["Pass", "Pass", "Pass", "Pass"])

    def test_dob_validity_is_added_without_affecting_identity_comparison(self):
        evidence = [{"block_id": "dob", "text": "DOB: 2005-04-03"}]
        review = self.run_with(
            ["one.png", "two.png"],
            ocr=lambda *args, **kwargs: {"ocr_blocks": [], "warnings": []},
            classifier=lambda blocks: {
                "document_type": "class12_marksheet",
                "type_source": {"source": "rules", "explanation": "test"},
            },
            extractor=lambda blocks, kind: {
                "name": {"value": "Asha", "status": "Pass", "evidence": []},
                "dob": {"value": "2005-04-03", "original_value": "03/04/2005", "status": "Pass", "evidence": evidence},
            },
            identity=lambda docs: [{"field": "dob", "status": "Pass", "reason": "same"}],
        )
        for document in review["documents"]:
            validity = next(item for item in document["validations"] if item["check_id"] == "dob_validity")
            self.assertEqual(validity["status"], "Pass")
            self.assertEqual(validity["original_value"], "03/04/2005")
            self.assertEqual(validity["evidence"], evidence)
        self.assertEqual(review["identity_comparisons"][0]["field"], "dob")

    def test_missing_and_review_required_fields_are_stored_without_failure(self):
        evidence = [{"block_id": "name", "text": "Student Name: Asha"}]
        document = self.run_with(
            "uncertain.png",
            ocr=lambda *args, **kwargs: {"ocr_blocks": [], "warnings": []},
            classifier=lambda blocks: {
                "document_type": "class10_marksheet",
                "type_source": {"source": "rules", "explanation": "test"},
            },
            extractor=lambda blocks, kind: {
                "name": {"value": "Asha", "status": "Review", "evidence": evidence},
                "dob": {"value": None, "status": "Not comparable", "evidence": []},
            },
        )["documents"][0]
        validations = {validation["check_id"]: validation for validation in document["validations"]}
        self.assertEqual(validations["required_field_name"]["status"], "Review")
        self.assertEqual(validations["required_field_name"]["evidence"], evidence)
        self.assertEqual(validations["required_field_dob"]["status"], "Review")
        self.assertTrue(all(validation["status"] != "Fail" for validation in document["validations"]))

    def test_multiple_documents_keep_data_and_ocr_ids_separate(self):
        def ocr(path, *, document_id, page_number):
            return {"ocr_blocks": [ocr_block(f"{document_id}_1", document_id)], "warnings": []}

        review = self.run_with(
            ["one.png", "two.png"],
            ocr=ocr,
            classifier=lambda blocks: {"document_type": "class10_marksheet", "type_source": {"source": "rules", "explanation": "test"}},
            extractor=lambda blocks, doc_type: {"name": {"value": blocks[0]["text"], "status": "Pass", "normalized_value": None, "evidence": []}},
            identity=lambda docs: [{"field": "name", "document_id_1": "doc_1", "document_id_2": "doc_2", "status": "Fail", "reason": "different"}],
        )
        self.assertEqual([doc["fields"]["name"]["value"] for doc in review["documents"]], ["doc_1_p1", "doc_2_p1"])
        self.assertNotEqual(review["documents"][0]["ocr_blocks"][0]["block_id"], review["documents"][1]["ocr_blocks"][0]["block_id"])
        self.assertEqual(review["identity_comparisons"][0]["status"], "Fail")

    def test_all_supported_profiles_and_user_confirmation(self):
        supported = ("class10_marksheet", "class12_marksheet", "college_admission_form")
        with patch("pipeline.prepare_document_pages", self.prepared), patch(
            "pipeline.recognize_image", return_value={"ocr_blocks": [ocr_block("b1", "text")], "warnings": []}
        ), patch("pipeline.classify_document", return_value={"document_type": "unknown", "type_source": {"source": "rules", "explanation": "uncertain"}}), patch(
            "pipeline.extract_fields", side_effect=lambda blocks, kind: {"used_profile": kind}
        ):
            review = pipeline.process_documents(
                [{"source": "10.png", "document_type": kind} for kind in supported]
            )
        self.assertEqual([doc["document_type"] for doc in review["documents"]], list(supported))
        self.assertEqual([doc["fields"]["used_profile"] for doc in review["documents"]], list(supported))
        self.assertTrue(all(doc["type_source"]["source"] == "user" for doc in review["documents"]))

    def test_unknown_type_skips_extraction(self):
        with patch("pipeline.prepare_document_pages", self.prepared), patch(
            "pipeline.recognize_image", return_value={"ocr_blocks": [ocr_block("b1", "unrelated text")], "warnings": []}
        ), patch("pipeline.classify_document", return_value={"document_type": "unknown", "type_source": {"source": "rules", "explanation": "insufficient"}}), patch(
            "pipeline.extract_fields"
        ) as extractor:
            result = pipeline.process_documents("unknown.png")
        extractor.assert_not_called()
        self.assertEqual(result["documents"][0]["fields"], {})
        self.assertEqual(result["documents"][0]["document_type"], "unknown")

    def test_empty_ocr_and_ocr_failure_are_safe(self):
        empty = self.run_with(
            "empty.png",
            ocr=lambda *args, **kwargs: {"ocr_blocks": [], "warnings": ["OCR completed but found no readable text."]},
            classifier=lambda blocks: {"document_type": "unknown", "type_source": {"source": "rules", "explanation": "empty"}},
        )["documents"][0]
        failed = self.run_with("failed.png", ocr=lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError()))["documents"][0]
        self.assertEqual(empty["ocr_blocks"], [])
        self.assertTrue(any("no readable text" in warning for warning in empty["warnings"]))
        self.assertTrue(any("OCR failed" in warning for warning in failed["warnings"]))
        self.assertEqual(failed["document_type"], "unknown")

    def test_extraction_failure_preserves_classification_and_ocr(self):
        document = self.run_with(
            "broken-extraction.png",
            ocr=lambda *args, **kwargs: {"ocr_blocks": [ocr_block("evidence", "visible")], "warnings": []},
            classifier=lambda blocks: {"document_type": "class12_marksheet", "type_source": {"source": "rules", "explanation": "Class XII"}},
            extractor=lambda *args: (_ for _ in ()).throw(ValueError("bad profile")),
        )["documents"][0]
        self.assertEqual(document["document_type"], "class12_marksheet")
        self.assertEqual(document["ocr_blocks"][0]["block_id"], "evidence")
        self.assertEqual(document["fields"], {})
        self.assertEqual(document["validations"][0]["check_id"], "document_specific_validation")
        self.assertIs(document["validations"][0]["performed"], False)
        self.assertTrue(any("Field extraction failed" in warning for warning in document["warnings"]))

    def test_invalid_inputs_and_document_io_errors_are_returned_safely(self):
        empty = pipeline.process_documents(None)
        malformed = pipeline.process_documents([{"file_name": "missing.png"}])
        with patch("pipeline.prepare_document_pages", side_effect=ValueError("empty file")):
            invalid_file = pipeline.process_documents("bad.png")
        self.assertTrue(empty["warnings"])
        self.assertIn("missing a source", malformed["documents"][0]["warnings"][0])
        self.assertIn("empty file", invalid_file["documents"][0]["warnings"][0])

    def test_document_validation_is_explicitly_not_performed(self):
        result = self.run_with(
            "document.png",
            ocr=lambda *args, **kwargs: {"ocr_blocks": [], "warnings": []},
            classifier=lambda blocks: {
                "document_type": "unknown",
                "type_source": {"source": "rules", "explanation": "No category evidence"},
            },
        )["documents"][0]

        self.assertEqual(len(result["validations"]), 1)
        validation = result["validations"][0]
        self.assertEqual(validation["status"], "Not comparable")
        self.assertIs(validation["performed"], False)
        self.assertIn("no check was performed", validation["reason"])
        self.assertEqual(validation["evidence"], [])

    def test_page_processing_context_closes_after_ocr_failure(self):
        events = []

        @contextmanager
        def tracked_pages(source, **kwargs):
            try:
                yield [Path("page.png")]
            finally:
                events.append("cleaned")

        with patch("pipeline.prepare_document_pages", tracked_pages), patch(
            "pipeline.recognize_image", side_effect=RuntimeError("ocr")
        ):
            pipeline.process_documents("cleanup.png")
        self.assertEqual(events, ["cleaned"])

    def test_identity_comparison_receives_extracted_document_results(self):
        received = []

        def compare(docs):
            received.extend(docs)
            return [{"field": "name", "status": "Pass", "reason": "same"}]

        with patch("pipeline.prepare_document_pages", self.prepared), patch(
            "pipeline.recognize_image", return_value={"ocr_blocks": [], "warnings": []}
        ), patch("pipeline.classify_document", return_value={"document_type": "class10_marksheet", "type_source": {"source": "rules", "explanation": "test"}}), patch(
            "pipeline.extract_fields", return_value={"name": {"value": "Asha", "status": "Pass"}}
        ), patch("pipeline.compare_identities", side_effect=compare):
            result = pipeline.process_documents("student.png")
        self.assertEqual(received[0]["fields"]["name"]["value"], "Asha")
        self.assertEqual(result["identity_comparisons"][0]["status"], "Pass")


if __name__ == "__main__":
    unittest.main()
