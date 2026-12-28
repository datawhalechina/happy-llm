import sys
import unittest
from pathlib import Path


CODE = Path(__file__).resolve().parents[1] / "docs" / "chapter8" / "search-r1"
sys.path.insert(0, str(CODE))

from reward import RewardResult, score_answer


class SearchRewardTests(unittest.TestCase):
    def test_requires_one_nonempty_final_answer_line(self):
        for text in (
            "Answer:\nParis",
            "Answer: \r\n Paris",
            "Answer:\nAnswer: Paris",
            "Answer: London\nAnswer: Paris",
            "Answer: Paris\nMore reasoning",
        ):
            with self.subTest(text=text):
                self.assertEqual(score_answer(text, ["Paris"]), RewardResult(-0.1, False, False, None))

    def test_valid_format_preserves_exact_match_scoring(self):
        self.assertEqual(
            score_answer("Reasoning\r\n  answer: Paris.  \r\n\r\n", ["Paris"]),
            RewardResult(1.0, True, True, "Paris."),
        )
        self.assertEqual(score_answer("Answer: London", ["Paris"]), RewardResult(0.0, True, False, "London"))
