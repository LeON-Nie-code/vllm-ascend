# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import unittest

from examples.rl.compare_logprobs import compare


class TestCompareLogprobs(unittest.TestCase):
    def test_response_alignment_and_largest_difference(self):
        rows = [
            {"prompt": [1, 2, 3], "response": [4, 5], "scores": [-2.0, -1.25]},
            {"prompt": [6], "response": [7], "scores": [-3.5]},
        ]
        # Prefix scores and the unused final position must not affect the comparison.
        result = compare([[-11.0, -12.0, -2.0, -1.0, -7.0], [-3.0, -10.0]], rows)
        self.assertEqual(result["response_tokens"], 3)
        self.assertEqual(result["mean_abs_diff"], 0.25)
        self.assertEqual(result["max_abs_diff"], 0.5)
        self.assertEqual((result["prompt"], result["position"], result["token_id"]), (2, 1, 7))

    def test_reject_incomplete_or_nonfinite_scores(self):
        rows = [{"prompt": [1], "response": [2], "scores": [-1.0]}]
        for scores in ([-1.0], [float("nan"), 0.0]):
            with self.subTest(scores=scores), self.assertRaises(ValueError):
                compare([scores], rows)
