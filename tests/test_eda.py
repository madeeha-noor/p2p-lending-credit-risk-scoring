import unittest

import pandas as pd

from src.eda import build_eda_summary, run_eda


class EdaTests(unittest.TestCase):
    def test_summary_excludes_identifier_and_prohibited_raw_columns(self):
        frame = pd.DataFrame(
            {
                "issue_d": pd.to_datetime(["2016-01-01", "2017-01-01"]),
                "default": [0, 1],
                "loan_amnt": [5000.0, 8000.0],
                "address": ["private-a", "private-b"],
                "grade": ["A", "B"],
                "sub_grade": ["A1", "B2"],
            }
        )
        summary = build_eda_summary(frame)
        self.assertIn("loan_amnt", summary["feature"].tolist())
        self.assertIn("default", summary["feature"].tolist())
        self.assertTrue(set(["address", "grade", "sub_grade"]).isdisjoint(summary["feature"]))

    def test_eda_rejects_missing_required_columns(self):
        with self.assertRaisesRegex(ValueError, "missing required columns"):
            run_eda(pd.DataFrame({"default": [0]}), save=False)


if __name__ == "__main__":
    unittest.main()
