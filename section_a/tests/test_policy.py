from decimal import Decimal
from unittest import TestCase

from services.refund_calculator import PolicyInput, amount, eligibility, escalation


def facts(**changes):
    values = {
        "as_of": "2026-12-12T12:00:00+05:30",
        "delivered_at": "2026-12-10T12:00:00+05:30",
        "items": [
            {"sku": "milk", "perishable": True, "qty": 2, "unit_price": "2550"},
            {"sku": "rice", "perishable": False, "qty": 1, "unit_price": "150"},
        ],
        "quantities": {"milk": 2},
        "coupon": "0",
        "delivery_fee": "20",
        "tier": "gold",
        "tier_valid_until": "2026-12-12T12:00:00+05:30",
        "order_refund_dates": [],
        "customer_refund_dates": [],
    }
    return PolicyInput.model_validate(values | changes)


class RefundRules(TestCase):
    def test_inclusive_and_next_second_windows(self):
        self.assertTrue(eligibility(facts())["eligible"])
        self.assertFalse(eligibility(facts(delivered_at="2026-12-10T11:59:59+05:30"))["eligible"])
        self.assertTrue(eligibility(facts(quantities={"rice": 1}, delivered_at="2026-12-05T12:00:00+05:30"))["eligible"])
        self.assertFalse(eligibility(facts(quantities={"rice": 1}, delivered_at="2026-12-05T11:59:59+05:30"))["eligible"])
        self.assertTrue(eligibility(facts(delivered_at="2026-12-13T00:00:00+05:30"))["unknown"])
        self.assertTrue(eligibility(facts(delivered_at=None))["unknown"])

    def test_coupon_can_lower_amount_below_escalation_threshold(self):
        self.assertTrue(escalation(facts())["escalate"])
        self.assertFalse(escalation(facts())["wallet"])
        discounted = facts(coupon="125")
        self.assertEqual(Decimal(amount(discounted)["amount_inr"]), Decimal("4978.57"))
        self.assertFalse(escalation(discounted)["escalate"])
        self.assertTrue(escalation(discounted)["wallet"])

    def test_partial_quantity_and_full_delivery_fee(self):
        self.assertEqual(amount(facts(coupon="105", quantities={"milk": 1}))["amount_inr"], "2499.00")
        self.assertFalse(amount(facts(coupon="105", quantities={"milk": 1}))["delivery_fee_included"])
        full = facts(coupon="105", quantities={"milk": 2, "rice": 1})
        self.assertEqual(amount(full)["amount_inr"], "5165.00")
        self.assertTrue(amount(full)["delivery_fee_included"])

    def test_history_boundary_and_gold_override(self):
        recent = [
            "2026-11-12T12:00:00+05:30", "2026-12-01T12:00:00+05:30",
            "2026-12-11T12:00:00+05:30", "2026-12-12T12:00:00+05:30",
            "2026-11-12T11:59:59+05:30", "2026-12-13T12:00:00+05:30",
        ]
        result = escalation(facts(quantities={"milk": 1}, customer_refund_dates=recent))
        self.assertEqual(result["recent_prior_refunds"], 3)
        self.assertTrue(result["escalate"])
        self.assertFalse(result["wallet"])
        self.assertFalse(escalation(facts(quantities={"milk": 1}, tier_valid_until="2026-12-12T11:59:59+05:30"))["wallet"])

    def test_prior_partial_history_has_no_authoritative_current_amount(self):
        data = facts(order_refund_dates=["2026-12-11T12:00:00+05:30"])
        self.assertTrue(amount(data)["unknown"])
        self.assertIsNone(amount(data)["amount_inr"])
