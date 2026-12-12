import unittest
from unittest.mock import patch

from review_dataset import corrected_labels, verify


def example(index):
    row = {
        "id": f"FIXTURE-{index}",
        "input": f"Order REF-{index} is missing the paneer from my delivery. The amount was INR 200.",
        "output": {
            "intent": "missing_item", "sentiment": "neutral", "order_id": f"REF-{index}",
            "product_name": "paneer", "city": None, "amount_inr": 200,
        },
    }
    sample = {"row": row, "split": "train", "hinglish": False}
    cells = dict(zip("BCDEHIJKLM", (
        row["id"], "train", "English", row["input"], "missing_item",
        "neutral", f"REF-{index}", "paneer", "<NULL>", 200,
    )))
    return sample, cells


class ReviewVerificationTests(unittest.TestCase):
    def setUp(self):
        pairs = [example(index) for index in range(102)]
        self.samples, self.cells = map(list, zip(*pairs))

    def score(self, template=False):
        with patch("review_dataset.worksheet_rows", return_value=self.cells):
            return verify(None, self.samples, template)

    def test_issued_template_is_entirely_unreviewed(self):
        revisions, counts = self.score(template=True)
        self.assertEqual(revisions, {})
        self.assertEqual(counts, {"Unreviewed": 102})
        with self.assertRaisesRegex(ValueError, "Fewer than 100"):
            self.score()

    def test_explicit_decisions_and_real_correction(self):
        for cells in self.cells[:99]:
            cells["F"] = "Approved"
        self.cells[99].update(F="Corrected", G="Attitude is negative in the sample.", O="negative")
        self.cells[100].update(F="Needs discussion", G="Please confirm product interpretation.")
        revisions, counts = self.score()
        self.assertEqual(counts, {"Approved": 99, "Corrected": 1, "Needs discussion": 1, "Unreviewed": 1})
        self.assertEqual(revisions["FIXTURE-99"]["output_after"]["sentiment"], "negative")
        self.assertEqual(revisions["FIXTURE-101"]["status"], "Unreviewed")

    def test_rejects_modified_source_or_approved_row_with_correction(self):
        self.cells[0].update(F="Approved", N="other")
        with self.assertRaisesRegex(ValueError, "marked Approved"):
            self.score()
        self.cells[0].update(E="Changed source text.")
        with self.assertRaisesRegex(ValueError, "source cell"):
            self.score()

    def test_rejects_corrections_without_source_evidence(self):
        row = self.samples[0]["row"]
        with self.assertRaisesRegex(ValueError, "source span|matching text span"):
            corrected_labels(row["output"], [None, None, None, None, "Pune", None], row["input"])
        with self.assertRaisesRegex(ValueError, "numeric source-span"):
            corrected_labels(row["output"], [None, None, None, None, None, "300"], row["input"])


if __name__ == "__main__":
    unittest.main()
