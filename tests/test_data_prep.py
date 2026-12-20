import csv
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from src import data_prep


class LendingClubLoaderTests(unittest.TestCase):
    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp_dir.cleanup)
        self.root = Path(self.temp_dir.name)
        self.results_dir = self.root / "results"
        self.results_dir.mkdir()

    def _write_csv(self, name, columns, rows):
        path = self.root / name
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
        return path

    def test_accepts_small_schema_without_fabricating_missing_fields(self):
        columns = [
            "loan_amnt", "term", "int_rate", "issue_d", "loan_status",
            "address", "grade", "sub_grade",
        ]
        rows = [
            {"loan_amnt": 5000, "term": " 36 months", "int_rate": "12.5%",
             "issue_d": "Jan-2016", "loan_status": "Fully Paid",
             "address": "private", "grade": "A", "sub_grade": "A1"},
            {"loan_amnt": 6000, "term": " 36 months", "int_rate": "14.0%",
             "issue_d": "Feb-2016", "loan_status": "Charged Off",
             "address": "private", "grade": "B", "sub_grade": "B2"},
        ]
        path = self._write_csv("small.csv", columns, rows)

        with patch.object(data_prep, "RESULTS_DIR", self.results_dir):
            loans, stats = data_prep.load_lendingclub_chunked(path, chunksize=1)

        self.assertEqual(len(loans), 2)
        self.assertNotIn("address", loans.columns)
        self.assertNotIn("grade", loans.columns)
        self.assertNotIn("sub_grade", loans.columns)
        self.assertTrue(loans["fico_avg"].isna().all())
        self.assertTrue(loans["home_ownership"].isna().all())
        self.assertTrue(loans["purpose"].isna().all())
        self.assertTrue(loans["verification_status"].isna().all())
        self.assertTrue(loans["addr_state"].eq("Unavailable").all())
        self.assertIn("fico_range_low", stats["unavailable_raw_columns"])
        self.assertEqual(loans["default"].tolist(), [0, 1])

    def test_removes_duplicate_loan_ids_when_the_source_has_ids(self):
        columns = ["id", "loan_amnt", "term", "int_rate", "issue_d", "loan_status"]
        rows = [
            {"id": 10, "loan_amnt": 5000, "term": " 36 months", "int_rate": "12.5%",
             "issue_d": "Jan-2016", "loan_status": "Fully Paid"},
            {"id": 10, "loan_amnt": 5000, "term": " 36 months", "int_rate": "12.5%",
             "issue_d": "Jan-2016", "loan_status": "Fully Paid"},
            {"id": 11, "loan_amnt": 6000, "term": " 36 months", "int_rate": "14.0%",
             "issue_d": "Feb-2016", "loan_status": "Charged Off"},
        ]
        path = self._write_csv("with_ids.csv", columns, rows)

        with patch.object(data_prep, "RESULTS_DIR", self.results_dir):
            loans, stats = data_prep.load_lendingclub_chunked(path, chunksize=2)

        self.assertEqual(len(loans), 2)
        self.assertEqual(stats["duplicate_ids_removed"], 1)
        self.assertNotIn("loan_id", loans.columns)


if __name__ == "__main__":
    unittest.main()

