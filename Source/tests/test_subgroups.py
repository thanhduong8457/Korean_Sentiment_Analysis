import unittest

from sentiment_project.evaluation.subgroups import flags, groups


class SubgroupChecks(unittest.TestCase):
    def test_negation_and_contrast_examples(self):
        self.assertEqual(flags("연기는 좋았지만 이야기는 별로였어요"), {"negation": True, "contrast": True})
        self.assertEqual(flags("연기는 좋다. 하지만 결말은 싫다"), {"negation": True, "contrast": True})
        self.assertFalse(flags("극장 안은 감동의 도가니였습니다")["negation"])
        self.assertFalse(flags("안타까운 수작이다")["negation"])
        self.assertEqual(groups("정말 재미있어요"), ["all", "neither"])


if __name__ == "__main__":
    unittest.main()
