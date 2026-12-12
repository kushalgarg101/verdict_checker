import json
import unittest
from pathlib import Path

from checker import check_answer, exact_match_scores
from deadlines import check_deadline


class CheckerTests(unittest.TestCase):
    def test_decimal_strict_bound_and_evidence(self):
        policy = "Customers may return a loaner camera less than 1.5 days after pickup."
        for hours, supported in [(35, True), (36, False), (37, False)]:
            with self.subTest(hours=hours):
                decision = check_deadline(policy, f"You can return a loaner camera {hours} hours after pickup.")
                self.assertEqual(decision.supported, supported)
                self.assertEqual(decision.evidence, policy)

    def test_deadline_decision_requires_complete_matching_scope(self):
        policy = "You may cancel a premium booking at least 2 hours before the workshop."
        claim = "You can cancel a premium booking 3 hours before the workshop."
        ambiguous = [
            (policy + " Approval from the host is required.", claim),
            (policy + " You may cancel a booking at least 8 hours before the workshop.", claim),
            (policy, claim.replace("before", "after")),
            (policy, claim.replace("the workshop", "departure")),
            (policy, claim.replace("cancel", "renew")),
            (policy, claim.replace("premium", "standard")),
            (policy, claim.replace("3 hours", "up to 3 hours")),
            (policy, claim.replace("3 hours", "3 business days")),
            (policy, claim.replace("the workshop.", "the workshop for a full refund.")),
            ("Customers must give at least 2 hours' notice to cancel a premium booking.", claim),
        ]
        for reference, answer in ambiguous:
            with self.subTest(reference=reference, answer=answer):
                self.assertIsNone(check_deadline(reference, answer))

    def test_mixed_routing_preserves_order(self):
        policy = "You may cancel a premium booking at least 2 hours before the workshop."
        answer = "A refund is guaranteed. You can cancel a premium booking 3 hours before the workshop."

        def model(reference, claims):
            self.assertEqual(reference, policy)
            self.assertEqual(claims, ["A refund is guaranteed."])
            return [0.08]

        results = check_answer(policy, answer, model, use_deadlines=True)
        self.assertEqual([r["method"] for r in results], ["minicheck", "deadline"])
        self.assertEqual([r["verdict"] for r in results], ["unsupported", "supported"])
        self.assertEqual(results[1]["evidence"], policy)

    def test_three_core_examples_with_offline_baseline(self):
        suite = json.loads(Path(__file__).with_name("examples.json").read_text(encoding="utf-8"))
        for case in suite["cases"][:3]:
            with self.subTest(case=case["name"]):
                results = check_answer(suite["policies"][case["policy"]], case["answer"], exact_match_scores)
                self.assertEqual([[item["claim"], item["verdict"]] for item in results], case["expected"])

    def test_checker_passes_full_policy_and_preserves_claim_order(self):
        reference = "Transfers are free for standard bookings. Premium bookings have a transfer fee."
        claims = ["Standard bookings can transfer for free", "premium bookings are free to transfer."]

        def stub_scorer(policy, extracted_claims):
            self.assertEqual(policy, reference)
            self.assertEqual(extracted_claims, claims)
            return [0.86, 0.5]

        results = check_answer(reference, ", but ".join(claims), stub_scorer)
        self.assertEqual([item["verdict"] for item in results], ["supported", "unsupported"])


if __name__ == "__main__":
    unittest.main()
