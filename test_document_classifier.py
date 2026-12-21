import unittest

from document_classifier import (
    CLASS10_MARKSHEET,
    CLASS12_MARKSHEET,
    COLLEGE_ADMISSION_FORM,
    UNKNOWN,
    classify_document,
)


class DocumentClassifierTests(unittest.TestCase):
    def test_classifies_class_10_marksheet(self):
        result = classify_document("Board Statement of Marks\nClass 10\nSubjects Total Marks Percentage")
        self.assertEqual(result["document_type"], CLASS10_MARKSHEET)

    def test_secondary_examination_is_class_10(self):
        result = classify_document("SECONDARY EXAMINATION\nMARK SHEET\nSUBJECTS AND TOTAL MARKS")
        self.assertEqual(result["document_type"], CLASS10_MARKSHEET)

    def test_secondary_school_examination_is_class_10_mixed_case(self):
        result = classify_document("sEcOnDaRy ScHoOl ExAmInAtIoN\nMark Sheet\nSubjects and Total Marks")
        self.assertEqual(result["document_type"], CLASS10_MARKSHEET)

    def test_classifies_class_12_marksheet(self):
        result = classify_document("Senior Secondary Examination\nClass XII Mark Sheet\nSubjects Total Marks")
        self.assertEqual(result["document_type"], CLASS12_MARKSHEET)

    def test_senior_secondary_examination_is_class_12_mixed_case(self):
        result = classify_document("sEnIoR sEcOnDaRy ExAmInAtIoN\nSUBJECTS AND TOTAL MARKS")
        self.assertEqual(result["document_type"], CLASS12_MARKSHEET)

    def test_class_xii_mark_sheet_is_class_12_mixed_case(self):
        result = classify_document("cLaSs Xii MaRk ShEeT\nSubjects and Total Marks")
        self.assertEqual(result["document_type"], CLASS12_MARKSHEET)

    def test_classifies_college_admission_form(self):
        result = classify_document("College Admission Application Form\nApplicant Name\nCourse and Academic Session")
        self.assertEqual(result["document_type"], COLLEGE_ADMISSION_FORM)

    def test_unknown_document(self):
        result = classify_document("Library membership card\nMember number 123")
        self.assertEqual(result["document_type"], UNKNOWN)

    def test_insufficient_text(self):
        result = classify_document("marksheet")
        self.assertEqual(result["document_type"], UNKNOWN)

    def test_ambiguous_text(self):
        result = classify_document("marksheet\nSubjects\nPercentage")
        self.assertEqual(result["document_type"], UNKNOWN)

    def test_conflicting_class_evidence(self):
        result = classify_document("Class 10 and Class 12 Marksheet\nSubjects Total Marks")
        self.assertEqual(result["document_type"], UNKNOWN)
        self.assertIn("Conflicting", result["type_source"]["explanation"])

    def test_conflicting_category_evidence(self):
        result = classify_document(
            "Class 10 Marksheet Subjects Total Marks\nCollege Admission Application Form Course"
        )
        self.assertEqual(result["document_type"], UNKNOWN)

    def test_matching_is_case_insensitive(self):
        result = classify_document("sEnIoR sEcOnDaRy ExAmInAtIoN\n12TH MARK SHEET\nSUBJECTS")
        self.assertEqual(result["document_type"], CLASS12_MARKSHEET)

    def test_empty_ocr_results(self):
        self.assertEqual(classify_document([])["document_type"], UNKNOWN)
        self.assertEqual(classify_document({"ocr_blocks": []})["document_type"], UNKNOWN)

    def test_preserves_classification_evidence(self):
        result = classify_document("Secondary School Certificate\nStatement of Marks\nClass X")
        evidence = result["type_source"]["evidence"]
        self.assertEqual(result["type_source"]["source"], "rules")
        self.assertTrue(any(item["rule"] == "class 10" for item in evidence))
        self.assertTrue(any(item["rule"] == "statement of marks" for item in evidence))

    def test_accepts_architecture_ocr_blocks(self):
        result = classify_document(
            {"ocr_blocks": [{"block_id": "b1", "text": "Class 12"}, {"text": "Marksheet Subjects"}]}
        )
        self.assertEqual(result["document_type"], CLASS12_MARKSHEET)


if __name__ == "__main__":
    unittest.main()
