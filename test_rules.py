import unittest
from datetime import date, timedelta

from rules import (
    CLASS10_MARKSHEET,
    CLASS12_MARKSHEET,
    COLLEGE_ADMISSION_FORM,
    UNKNOWN,
    validate_marks,
    validate_dob,
    validate_percentage_consistency,
    validate_required_fields,
)


def field(value, status="Pass", evidence=None):
    return {
        "value": value,
        "normalized_value": None,
        "status": status,
        "evidence": [] if evidence is None else evidence,
    }


class RequiredFieldValidationTests(unittest.TestCase):
    def test_all_required_fields_present(self):
        cases = {
            CLASS10_MARKSHEET: {"name": field("Asha"), "dob": field("2005-04-03")},
            CLASS12_MARKSHEET: {"name": field("Asha"), "dob": field("2005-04-03")},
            COLLEGE_ADMISSION_FORM: {
                "name": field("Asha"),
                "dob": field("2005-04-03"),
                "course": field("Bachelor of Science"),
            },
        }
        for document_type, fields in cases.items():
            with self.subTest(document_type=document_type):
                results = validate_required_fields(fields, document_type)
                self.assertTrue(results)
                self.assertTrue(all(result["status"] == "Pass" for result in results))
                self.assertTrue(all(result["reason"] for result in results))

    def test_each_required_field_missing_individually(self):
        required = {
            CLASS10_MARKSHEET: ("name", "dob"),
            CLASS12_MARKSHEET: ("name", "dob"),
            COLLEGE_ADMISSION_FORM: ("name", "dob", "course"),
        }
        for document_type, field_names in required.items():
            for missing_name in field_names:
                fields = {name: field("value") for name in field_names if name != missing_name}
                with self.subTest(document_type=document_type, field=missing_name):
                    results = validate_required_fields(fields, document_type)
                    missing = next(result for result in results if result["check_id"] == f"required_field_{missing_name}")
                    self.assertEqual(missing["status"], "Review")
                    self.assertNotEqual(missing["status"], "Fail")
                    self.assertTrue(missing["reason"])

    def test_none_empty_and_whitespace_values_are_review(self):
        for value in (None, "", "   \t"):
            with self.subTest(value=repr(value)):
                results = validate_required_fields(
                    {"name": field(value), "dob": field("2005-04-03")},
                    CLASS10_MARKSHEET,
                )
                self.assertEqual(results[0]["status"], "Review")
                self.assertIn("usable", results[0]["reason"])

    def test_existing_review_status_is_preserved_as_review(self):
        evidence = [{"block_id": "name", "text": "Student Name: Asha"}]
        results = validate_required_fields(
            {"name": field("Asha", status="Review", evidence=evidence), "dob": field("2005-04-03")},
            CLASS10_MARKSHEET,
        )
        self.assertEqual(results[0]["status"], "Review")
        self.assertEqual(results[0]["evidence"], evidence)
        self.assertIn("uncertain", results[0]["reason"])

    def test_unknown_document_type_is_not_comparable(self):
        results = validate_required_fields({}, UNKNOWN)
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["status"], "Not comparable")
        self.assertIs(results[0]["performed"], False)
        self.assertTrue(results[0]["reason"])

    def test_empty_field_dictionary_reviews_all_required_fields(self):
        results = validate_required_fields({}, COLLEGE_ADMISSION_FORM)
        self.assertEqual([result["status"] for result in results], ["Review", "Review", "Review"])
        self.assertTrue(all(result["reason"] for result in results))


class MarksRangeValidationTests(unittest.TestCase):
    def validate(self, field_name, value, *, status="Pass", evidence=None, original=None):
        extracted = {"value": value, "status": status, "evidence": evidence or []}
        if original is not None:
            extracted["original_value"] = original
        results = validate_marks({field_name: extracted}, CLASS10_MARKSHEET)
        return next(item for item in results if item["check_id"] == f"marks_range_{field_name}")

    def test_percentages_and_inclusive_boundaries_pass(self):
        for value in ("0", "100", "42.5", "42.5%"):
            with self.subTest(value=value):
                self.assertEqual(self.validate("percentage", value)["status"], "Pass")

    def test_negative_and_above_100_percentages_fail(self):
        for value in ("-0.1", "100.01"):
            with self.subTest(value=value):
                self.assertEqual(self.validate("percentage", value)["status"], "Fail")

    def test_valid_slash_form_total_passes(self):
        self.assertEqual(self.validate("total_marks", "450/500")["status"], "Pass")

    def test_obtained_marks_exceeding_maximum_fail(self):
        self.assertEqual(self.validate("total_marks", "501/500")["status"], "Fail")

    def test_negative_obtained_and_nonpositive_maximum_fail(self):
        for value in ("-1/100", "1/0", "1/-2"):
            with self.subTest(value=value):
                self.assertEqual(self.validate("total_marks", value)["status"], "Fail")

    def test_standalone_nonnegative_total_has_no_assumed_maximum(self):
        result = self.validate("total_marks", "1250")
        self.assertEqual(result["status"], "Pass")
        self.assertIn("no universal maximum", result["reason"])

    def test_missing_malformed_and_uncertain_values_review(self):
        for value, status in ((None, "Pass"), ("", "Pass"), ("not numeric", "Pass"), ("120", "Review")):
            with self.subTest(value=value, extraction_status=status):
                self.assertEqual(self.validate("percentage", value, status=status)["status"], "Review")

    def test_evidence_and_original_value_are_preserved(self):
        evidence = [{"block_id": "percentage", "text": "Percentage: 85%"}]
        result = self.validate("percentage", "85", evidence=evidence, original="85%")
        self.assertEqual(result["value"], "85%")
        self.assertEqual(result["original_value"], "85%")
        self.assertEqual(result["evidence"], evidence)

    def test_percent_sign_is_rejected_for_total_marks(self):
        self.assertEqual(self.validate("total_marks", "85%")["status"], "Review")


class PercentageConsistencyTests(unittest.TestCase):
    def validate(self, total, percentage, *, total_status="Pass", percentage_status="Pass",
                 total_original=None, percentage_original=None, total_evidence=None,
                 percentage_evidence=None, document_type=CLASS10_MARKSHEET):
        total_field = {"value": total, "status": total_status, "evidence": total_evidence or []}
        percentage_field = {
            "value": percentage,
            "status": percentage_status,
            "evidence": percentage_evidence or [],
        }
        if total_original is not None:
            total_field["original_value"] = total_original
        if percentage_original is not None:
            percentage_field["original_value"] = percentage_original
        results = validate_percentage_consistency(
            {"total_marks": total_field, "percentage": percentage_field}, document_type
        )
        return results[0] if results else None

    def test_matching_percentage_passes_and_tolerance_is_inclusive(self):
        self.assertEqual(self.validate("450/500", "90%")["status"], "Pass")
        self.assertEqual(self.validate("450/500", "90.5")["status"], "Pass")

    def test_difference_beyond_tolerance_fails(self):
        self.assertEqual(self.validate("450/500", "90.51")["status"], "Fail")

    def test_missing_malformed_or_uncertain_values_review(self):
        cases = (
            (None, "90", "Pass", "Pass"),
            ("450/500", None, "Pass", "Pass"),
            ("bad", "90", "Pass", "Pass"),
            ("450/500", "bad", "Pass", "Pass"),
            ("450/500", "90", "Review", "Pass"),
            ("450/500", "90", "Pass", "Review"),
        )
        for total, percentage, total_status, percentage_status in cases:
            with self.subTest(total=total, percentage=percentage):
                self.assertEqual(
                    self.validate(
                        total, percentage, total_status=total_status,
                        percentage_status=percentage_status,
                    )["status"],
                    "Review",
                )

    def test_standalone_total_is_not_comparable(self):
        result = self.validate("450", "90")
        self.assertEqual(result["status"], "Not comparable")
        self.assertIs(result["performed"], False)

    def test_original_values_and_evidence_are_preserved(self):
        total_evidence = [{"block_id": "total", "text": "450 / 500"}]
        percentage_evidence = [{"block_id": "pct", "text": "Percentage: 90%"}]
        result = self.validate(
            "450/500", "90", total_original="450 / 500",
            percentage_original="90%", total_evidence=total_evidence,
            percentage_evidence=percentage_evidence,
        )
        self.assertEqual(result["original_values"], {
            "total_marks": "450 / 500", "percentage": "90%"
        })
        self.assertEqual(result["evidence"], total_evidence + percentage_evidence)

    def test_non_marksheet_types_do_not_get_this_check(self):
        self.assertEqual(
            validate_percentage_consistency({}, COLLEGE_ADMISSION_FORM), []
        )


class DobValidityTests(unittest.TestCase):
    def validate(self, value, *, status="Pass", evidence=None, original=None,
                 document_type=CLASS10_MARKSHEET, interpretations=None):
        extracted = {"value": value, "status": status, "evidence": evidence or []}
        if original is not None:
            extracted["original_value"] = original
        if interpretations is not None:
            extracted["date_interpretations"] = interpretations
        results = validate_dob({"dob": extracted}, document_type)
        return results[0] if results else None

    def test_valid_supported_iso_and_numeric_dates_pass(self):
        for value in ("2008-02-29", "29/02/2008", "02-29-2008", "13.04.2008"):
            with self.subTest(value=value):
                self.assertEqual(self.validate(value)["status"], "Pass")

    def test_impossible_calendar_dates_fail(self):
        for value in ("31/02/2008", "29/02/2007", "2008-13-01"):
            with self.subTest(value=value):
                self.assertEqual(self.validate(value)["status"], "Fail")

    def test_future_date_fails(self):
        future = (date.today() + timedelta(days=1)).isoformat()
        self.assertEqual(self.validate(future)["status"], "Fail")

    def test_missing_malformed_ambiguous_and_uncertain_values_review(self):
        self.assertEqual(self.validate(None)["status"], "Review")
        self.assertEqual(self.validate("2008/02")["status"], "Review")
        self.assertEqual(
            self.validate("03/04/2008", status="Review", interpretations=["2008-03-04", "2008-04-03"])["status"],
            "Review",
        )
        self.assertEqual(self.validate("2008-03-04", status="Review")["status"], "Review")

    def test_original_value_and_evidence_are_preserved(self):
        evidence = [{"block_id": "dob", "text": "Date of Birth: 04/03/2008"}]
        result = self.validate("2008-03-04", evidence=evidence, original="04/03/2008")
        self.assertEqual(result["value"], "04/03/2008")
        self.assertEqual(result["original_value"], "04/03/2008")
        self.assertEqual(result["evidence"], evidence)

    def test_check_is_available_for_supported_dob_profiles_only(self):
        for document_type in (CLASS10_MARKSHEET, CLASS12_MARKSHEET, COLLEGE_ADMISSION_FORM):
            with self.subTest(document_type=document_type):
                self.assertEqual(self.validate("2008-03-04", document_type=document_type)["status"], "Pass")
        self.assertEqual(validate_dob({}, UNKNOWN), [])


if __name__ == "__main__":
    unittest.main()
