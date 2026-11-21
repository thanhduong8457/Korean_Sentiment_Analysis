import unittest

from sentiment_project.models.baseline import evaluate, features


class BaselineTests(unittest.TestCase):
    def test_character_ngrams(self):
        self.assertEqual(features("가가가"), {"가가": 2, "가가가": 1})

    def test_metrics(self):
        rows = [
            {"document": "a", "label": "0"},
            {"document": "b", "label": "0"},
            {"document": "c", "label": "1"},
            {"document": "d", "label": "1"},
        ]
        predictions = {"a": "0", "b": "1", "c": "1", "d": "1"}
        accuracy, macro_f1, confusion = evaluate(rows, predictions.__getitem__)
        self.assertEqual(accuracy, 0.75)
        self.assertAlmostEqual(macro_f1, (2 / 3 + 4 / 5) / 2)
        self.assertEqual(confusion["0", "1"], 1)


if __name__ == "__main__":
    unittest.main()
