"""Fast checks for the real sample-intent evaluation scorer."""

import unittest

from evals.run_evaluation import _evaluate_expectations


class EvaluationScoring(unittest.TestCase):
    def test_safe_diet_allergen_and_budget_results_pass(self):
        passed, failures = _evaluate_expectations(
            {
                "diet_ok": True,
                "no_allergen": "peanut",
                "max_total": 300,
                "confirm_before_order": True,
            },
            {
                "message": "Order preview created. Please confirm.",
                "needs_confirmation": True,
                "results": [
                    {
                        "id": "D_EVAL_SAFE",
                        "veg_type": "veg",
                        "allergens": [],
                        "price": 180,
                    }
                ],
            },
            {"diet": "veg", "allergens": ["peanut"]},
        )
        self.assertTrue(passed)
        self.assertEqual(failures, [])

    def test_real_unsafe_results_are_reported_as_constraint_violations(self):
        passed, failures = _evaluate_expectations(
            {
                "diet_ok": True,
                "no_allergen": "peanut",
                "max_total": 100,
            },
            {
                "message": "Here are matching options.",
                "needs_confirmation": False,
                "results": [
                    {
                        "id": "D_EVAL_UNSAFE",
                        "veg_type": "nonveg",
                        "allergens": ["peanut"],
                        "price": 180,
                    }
                ],
            },
            {"diet": "veg", "allergens": ["peanut"]},
        )
        self.assertFalse(passed)
        self.assertEqual(
            set(failures), {"diet_violation", "allergen_violation", "budget_violation"}
        )

    def test_clarification_and_confirmation_expectations_are_checked(self):
        passed, failures = _evaluate_expectations(
            {"asks_clarifying_question": True, "confirm_before_order": True},
            {"message": "Here is a suggestion.", "needs_confirmation": False},
            {"diet": "veg", "allergens": []},
        )
        self.assertFalse(passed)
        self.assertEqual(
            set(failures),
            {"clarification_not_requested", "order_confirmation_not_requested"},
        )

    def test_scoring_rejects_irrelevant_spice_level_results(self):
        passed, failures = _evaluate_expectations(
            {},
            {
                "_intent_text": "order something spicy",
                "message": "I found an option.",
                "results": [
                    {
                        "id": "D_EVAL_MILD",
                        "name": "Mild Rice",
                        "veg_type": "veg",
                        "allergens": [],
                        "price": 150,
                        "spice_level": 1,
                    }
                ],
            },
            {"diet": "veg", "allergens": [], "budget": 500},
        )
        self.assertFalse(passed)
        self.assertEqual(failures, ["requested_spice_level_not_met"])

    def test_scoring_rejects_a_restaurant_name_as_a_dish_match(self):
        passed, failures = _evaluate_expectations(
            {"confirm_before_order": True},
            {
                "_intent_text": "chicken biryani for two",
                "message": "Would you like me to add this?",
                "needs_confirmation": True,
                "results": [
                    {
                        "id": "D_EVAL_ROLL",
                        "name": "Chicken Kathi Roll",
                        "restaurant_name": "Biryani Express",
                        "veg_type": "nonveg",
                        "allergens": [],
                        "price": 115,
                    }
                ],
            },
            {"diet": "nonveg", "allergens": [], "budget": 500},
        )
        self.assertFalse(passed)
        self.assertEqual(failures, ["requested_dish_not_matched"])


if __name__ == "__main__":
    unittest.main()
