import unittest

from identity import compare_identities
from rules import CLASS12_MARKSHEET, COLLEGE_ADMISSION_FORM, extract_fields


def ocr_block(block_id, text, order, x1, y1, x2, y2):
    return {
        "block_id": block_id,
        "page_number": 1,
        "reading_order": order,
        "text": text,
        "confidence": 0.98,
        "bbox": {"x_min": x1, "y_min": y1, "x_max": x2, "y_max": y2},
    }


class MarksheetExtractionRegressionTests(unittest.TestCase):
    def test_inline_marksheet_labels_do_not_capture_identifiers_or_results(self):
        blocks = [
            ocr_block("name", "Name of Candidate: Ananya Mehta", 1, 80, 100, 570, 130),
            ocr_block("dob", "Date of Birth: 17/08/2008", 2, 80, 135, 570, 165),
            ocr_block("roll", "Roll Number: 12645031", 3, 80, 170, 500, 200),
            ocr_block("registration", "Registration Number: CBSE-2026-88421", 4, 80, 205, 640, 235),
            ocr_block("board", "BOARD: Central Board of Secondary Education", 5, 80, 240, 780, 270),
            ocr_block("subject", "English: 92/100", 6, 80, 300, 370, 330),
            ocr_block("percentage", "Percentage: 92.6%", 7, 80, 500, 420, 530),
            ocr_block("result", "Overall Result: PASS", 8, 800, 500, 1180, 530),
        ]

        fields = extract_fields(blocks, CLASS12_MARKSHEET)

        self.assertEqual(fields["name"]["value"], "Ananya Mehta")
        self.assertEqual(fields["dob"]["value"], "17/08/2008")
        self.assertEqual(fields["dob"]["normalized_value"], "2008-08-17")
        self.assertEqual(fields["percentage"]["value"], "92.6%")
        self.assertEqual(fields["name"]["evidence"][0]["block_id"], "name")
        self.assertEqual(fields["dob"]["evidence"][0]["block_id"], "dob")
        self.assertEqual(fields["percentage"]["evidence"][0]["block_id"], "percentage")

    def test_spatial_values_reject_nearby_roll_and_registration_numbers(self):
        blocks = [
            ocr_block("name-label", "Name of Candidate", 1, 100, 100, 270, 120),
            ocr_block("name-value", "Ananya Mehta", 2, 300, 100, 460, 120),
            ocr_block("roll-label", "Roll Number", 3, 100, 128, 220, 148),
            ocr_block("roll-value", "12645031", 4, 300, 128, 410, 148),
            ocr_block("reg-label", "Registration Number", 5, 100, 156, 280, 176),
            ocr_block("reg-value", "CBSE-2026-88421", 6, 300, 156, 510, 176),
            ocr_block("dob-label", "Date of Birth", 7, 100, 184, 220, 204),
            ocr_block("dob-value", "17/08/2008", 8, 300, 184, 440, 204),
            ocr_block("percentage-label", "Percentage", 9, 100, 320, 230, 340),
            ocr_block("percentage-value", "92.6%", 10, 300, 320, 390, 340),
            ocr_block("overall-result", "Overall Result: PASS", 11, 450, 320, 650, 340),
        ]

        fields = extract_fields(blocks, CLASS12_MARKSHEET)

        self.assertEqual(fields["name"]["value"], "Ananya Mehta")
        self.assertEqual(fields["dob"]["value"], "17/08/2008")
        self.assertEqual(fields["percentage"]["value"], "92.6%")
        self.assertEqual(
            [item["block_id"] for item in fields["dob"]["evidence"]],
            ["dob-label", "dob-value"],
        )
        self.assertNotIn("roll-value", [item["block_id"] for item in fields["name"]["evidence"]])
        self.assertNotIn("reg-value", [item["block_id"] for item in fields["dob"]["evidence"]])
        self.assertNotIn("overall-result", [item["block_id"] for item in fields["percentage"]["evidence"]])

    def test_unshown_school_and_total_marks_remain_missing(self):
        blocks = [
            ocr_block("board", "BOARD: Central Board of Secondary Education", 1, 80, 20, 780, 50),
            ocr_block("english", "English: 92/100", 2, 80, 200, 370, 230),
            ocr_block("physics", "Physics: 89/100", 3, 80, 240, 370, 270),
        ]

        fields = extract_fields(blocks, CLASS12_MARKSHEET)

        for missing_field in ("school_name", "total_marks"):
            with self.subTest(field=missing_field):
                self.assertIsNone(fields[missing_field]["value"])
                self.assertEqual(fields[missing_field]["status"], "Not comparable")

    def test_corrected_marksheet_identity_matches_admission_form(self):
        marksheet_blocks = [
            ocr_block("m-name", "Name of Candidate: Ananya Mehta", 1, 80, 100, 570, 130),
            ocr_block("m-dob", "Date of Birth: 17/08/2008", 2, 80, 135, 570, 165),
            ocr_block("m-roll", "Roll Number: 12645031", 3, 80, 170, 500, 200),
        ]
        admission_blocks = [
            ocr_block("a-name", "Applicant Name: Ananya Mehta", 1, 80, 100, 570, 130),
            ocr_block("a-dob", "Date of Birth: 17/08/2008", 2, 80, 135, 570, 165),
        ]
        documents = [
            {"document_id": "marksheet", "fields": extract_fields(marksheet_blocks, CLASS12_MARKSHEET)},
            {"document_id": "admission", "fields": extract_fields(admission_blocks, COLLEGE_ADMISSION_FORM)},
        ]

        comparisons = compare_identities(documents)

        self.assertEqual([item["field"] for item in comparisons], ["name", "dob"])
        self.assertEqual([item["status"] for item in comparisons], ["Pass", "Pass"])
        self.assertEqual(comparisons[0]["original_value_1"], "Ananya Mehta")
        self.assertEqual(comparisons[1]["original_value_1"], "17/08/2008")

    def test_missing_confidence_does_not_allow_identity_pass(self):
        uncertain_blocks = [
            ocr_block("uncertain-name", "Name of Candidate: Ananya Mehta", 1, 80, 100, 570, 130),
            ocr_block("uncertain-dob", "Date of Birth: 17/08/2008", 2, 80, 135, 570, 165),
        ]
        for item in uncertain_blocks:
            item["confidence"] = None
        trusted_blocks = [
            ocr_block("trusted-name", "Applicant Name: Ananya Mehta", 1, 80, 100, 570, 130),
            ocr_block("trusted-dob", "Date of Birth: 17/08/2008", 2, 80, 135, 570, 165),
        ]
        documents = [
            {"document_id": "uncertain", "fields": extract_fields(uncertain_blocks, CLASS12_MARKSHEET)},
            {"document_id": "trusted", "fields": extract_fields(trusted_blocks, COLLEGE_ADMISSION_FORM)},
        ]

        comparisons = compare_identities(documents)

        self.assertEqual([item["outcome"] for item in comparisons], ["Review", "Review"])
        self.assertEqual(comparisons[0]["evidence"][0]["blocks"][0]["block_id"], "uncertain-name")


if __name__ == "__main__":
    unittest.main()
