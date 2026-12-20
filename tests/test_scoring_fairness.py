import unittest
from unittest.mock import patch

import numpy as np
import pandas as pd

from src import scoring_fairness


class FairnessAvailabilityTests(unittest.TestCase):
    def test_missing_state_is_reported_as_unavailable_not_a_fairness_group(self):
        predictions = pd.DataFrame(
            {
                "prob_lgbm_cal": [0.05, 0.12, 0.24, 0.32, 0.48, 0.70],
                "default": [0, 0, 1, 0, 1, 1],
                "home_ownership": ["RENT", "OWN", "RENT", "OWN", "RENT", "OWN"],
                "addr_state": ["Unavailable"] * 6,
            }
        )
        with patch.object(scoring_fairness, "load_predictions", return_value=predictions):
            result = scoring_fairness.run_scoring_fairness(
                min_group_size=1, min_negatives=1, save=False
            )

        state = result["addr_state"]
        self.assertEqual(len(state), 1)
        self.assertEqual(state.iloc[0]["availability"], "unavailable")
        self.assertIn("field absent", state.iloc[0]["assessment"])
        self.assertTrue(np.isnan(state.iloc[0]["approval_rate"]))
        self.assertFalse(bool(state.iloc[0]["flag_di"]))
        self.assertFalse(result["addr_state_info"]["available"])


if __name__ == "__main__":
    unittest.main()
