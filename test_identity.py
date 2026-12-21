import unittest

from identity import compare_identities, normalize_name


def document(document_id, name=None, dob=None, *, name_status="Pass", dob_status="Pass", name_reason=None, dob_reason=None, date_interpretations=None):
    fields = {
        "name": {
            "value": name,
            "normalized_value": None,
            "status": name_status,
            "evidence": [{"block_id": f"{document_id}_name", "text": name or "Name not found"}],
        },
        "dob": {
            "value": dob,
            "original_value": dob,
            "normalized_value": dob if dob and len(dob) == 10 and dob[4] == "-" else None,
            "status": dob_status,
            "evidence": [{"block_id": f"{document_id}_dob", "text": dob or "DOB not found"}],
        },
    }
    if name_reason:
        fields["name"]["reason"] = name_reason
    if dob_reason:
        fields["dob"]["reason"] = dob_reason
    if date_interpretations:
        fields["dob"]["date_interpretations"] = date_interpretations
    return {"document_id": document_id, "fields": fields}


class IdentityComparisonTests(unittest.TestCase):
    def test_exact_name_match(self):
        result = compare_identities([document("doc_1", "Asha Rao"), document("doc_2", "Asha Rao")])[0]
        self.assertEqual(result["field"], "name")
        self.assertEqual(result["outcome"], "Match")
        self.assertEqual(result["status"], "Pass")

    def test_case_and_whitespace_differences_match(self):
        self.assertEqual(normalize_name("  ASHA   Rao "), "asha rao")
        result = compare_identities([document("doc_1", "  ASHA  Rao "), document("doc_2", "Asha Rao")])[0]
        self.assertEqual(result["outcome"], "Match")

    def test_harmless_outer_formatting_difference_matches(self):
        result = compare_identities([document("doc_1", "Meera  Devi"), document("doc_2", "meera devi")])[0]
        self.assertEqual(result["outcome"], "Match")

    def test_different_names_are_mismatch(self):
        result = compare_identities([document("doc_1", "Asha Rao"), document("doc_2", "Asha Roy")])[0]
        self.assertEqual(result["outcome"], "Mismatch")
        self.assertEqual(result["status"], "Fail")

    def test_name_punctuation_is_not_removed(self):
        result = compare_identities([document("doc_1", "Asha-Rao"), document("doc_2", "Asha Rao")])[0]
        self.assertEqual(result["outcome"], "Mismatch")

    def test_matching_dob(self):
        results = compare_identities([document("doc_1", "Asha", "2004-05-06"), document("doc_2", "Asha", "2004-05-06")])
        dob = next(item for item in results if item["field"] == "dob")
        self.assertEqual(dob["outcome"], "Match")
        self.assertEqual(dob["status"], "Pass")

    def test_different_dob_is_mismatch(self):
        results = compare_identities([document("doc_1", "Asha", "2004-05-06"), document("doc_2", "Asha", "2004-05-07")])
        dob = next(item for item in results if item["field"] == "dob")
        self.assertEqual(dob["outcome"], "Mismatch")

    def test_ambiguous_dob_requires_review_not_mismatch(self):
        first = document("doc_1", "Asha", "03/04/2004", dob_status="Review", dob_reason="Ambiguous date", date_interpretations=["2004-03-04", "2004-04-03"])
        second = document("doc_2", "Asha", "2004-03-04")
        dob = next(item for item in compare_identities([first, second]) if item["field"] == "dob")
        self.assertEqual(dob["outcome"], "Review")
        self.assertEqual(dob["status"], "Review")

    def test_missing_name_or_dob_is_not_comparable(self):
        results = compare_identities([document("doc_1"), document("doc_2", "Asha Rao", "2004-05-06")])
        self.assertTrue(all(item["outcome"] == "Not comparable" for item in results))
        self.assertTrue(all(item["status"] == "Not comparable" for item in results))

    def test_conflicting_identity_evidence_is_review_and_preserved(self):
        first = document("doc_1", None, None, name_status="Review", name_reason="Multiple candidate names")
        second = document("doc_2", "Asha Rao", "2004-05-06")
        name = compare_identities([first, second])[0]
        self.assertEqual(name["outcome"], "Review")
        self.assertIn("Multiple candidate names", name["reason"])
        self.assertEqual(name["evidence"][0]["blocks"][0]["block_id"], "doc_1_name")

    def test_unknown_or_malformed_field_status_cannot_match_or_mismatch(self):
        for invalid_status in ("pass", "unexpected", None, [], {"status": "Pass"}):
            with self.subTest(status=invalid_status):
                first = document("doc_1", "Asha Rao", name_status=invalid_status)
                second = document("doc_2", "Different Name")
                comparison = compare_identities([first, second])[0]
                self.assertEqual(comparison["outcome"], "Not comparable")
                self.assertEqual(comparison["status"], "Not comparable")

    def test_failed_field_status_requires_review_before_identity_comparison(self):
        first = document("doc_1", "Asha Rao", name_status="Fail")
        second = document("doc_2", "Different Name")
        comparison = compare_identities([first, second])[0]

        self.assertEqual(comparison["outcome"], "Review")
        self.assertEqual(comparison["status"], "Review")

    def test_original_values_and_evidence_are_returned(self):
        results = compare_identities([document("doc_1", " Asha  Rao "), document("doc_2", "asha rao")])
        name = results[0]
        self.assertEqual(name["original_value_1"], " Asha  Rao ")
        self.assertEqual(name["original_value_2"], "asha rao")
        self.assertEqual(len(name["evidence"]), 2)

    def test_multiple_documents_are_compared_pairwise(self):
        docs = [
            document("doc_1", "Asha Rao", "2004-05-06"),
            document("doc_2", "Asha Rao", "2004-05-06"),
            document("doc_3", "Asha Roy", "2004-05-07"),
        ]
        results = compare_identities(docs)
        self.assertEqual(len(results), 6)  # Three pairs, name and DOB for each.
        self.assertEqual(
            [(item["document_id_1"], item["document_id_2"]) for item in results[::2]],
            [("doc_1", "doc_2"), ("doc_1", "doc_3"), ("doc_2", "doc_3")],
        )


if __name__ == "__main__":
    unittest.main()
