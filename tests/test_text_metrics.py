"""Unit tests for generation, BLEU, ROUGE, chrF, edit similarity, and TF-IDF metrics."""

import math
import unittest

from evalprobe.errors import MetricInputError
from evalprobe.text_metrics import (
    bleu_score,
    chrf_score,
    corpus_bleu,
    distinct_n,
    edit_similarity,
    exact_match,
    levenshtein_distance,
    normalize_answer,
    rouge_l,
    rouge_lsum,
    rouge_n,
    tfidf_cosine_batch,
    token_f1,
)


class TextMetricsTests(unittest.TestCase):
    def test_squad_normalization_exact_match_and_token_f1(self) -> None:
        self.assertEqual(normalize_answer("The Eiffel Tower, Paris!"), "eiffel tower paris")
        self.assertEqual(exact_match("The Eiffel Tower!", ["eiffel tower", "Paris tower"]), 1.0)
        self.assertEqual(exact_match("The Eiffel Tower!", ["eiffel tower"], normalize=False), 0.0)
        self.assertAlmostEqual(token_f1("a quick fox", "the quick brown fox"), 2.0 * (2 / 2) * (2 / 3) / (1 + 2 / 3))
        self.assertEqual(token_f1("", ""), 1.0)
        self.assertEqual(token_f1("hello", ""), 0.0)

    def test_bleu_clipped_precision_and_brevity_penalty(self) -> None:
        # Repetition ("the the the the") must be clipped against max count in reference (1).
        rep_score = bleu_score("the the the the", "the cat sat on the mat", max_order=1, smooth="none")
        # 2 occurrences of 'the' in reference ("the cat sat on the mat"): clipped=2/4=0.5, BP=exp(1 - 6/4)
        expected = 0.5 * math.exp(1.0 - 6.0 / 4.0)
        self.assertAlmostEqual(rep_score, expected)

        self.assertAlmostEqual(
            bleu_score("the cat sat on the mat", "the cat sat on the mat", smooth="none"),
            1.0,
        )
        # Multi-reference brevity picks closest ref length.
        score_multi = bleu_score("short text", ["very long reference string", "short text"])
        self.assertAlmostEqual(score_multi, 1.0)

        c_bleu = corpus_bleu(
            ["the cat sat on the mat", "a fast red fox"],
            ["the cat sat on the mat", "a fast red fox"],
        )
        self.assertAlmostEqual(c_bleu, 1.0)

    def test_rouge_n_l_and_lsum(self) -> None:
        r1 = rouge_n("alpha beta gamma delta", "alpha beta epsilon", n=1)
        self.assertAlmostEqual(r1["precision"], 2.0 / 4.0)
        self.assertAlmostEqual(r1["recall"], 2.0 / 3.0)

        rl = rouge_l("a x b y c", "a b c")
        self.assertAlmostEqual(rl["precision"], 3.0 / 5.0)
        self.assertAlmostEqual(rl["recall"], 1.0)
        self.assertAlmostEqual(rl["f1"], 0.75)

        # ROUGE-Lsum takes union of LCS-matched words across multiple prediction sentences.
        ref_summary = "First sentence here. Second sentence there."
        pred_summary = "First sentence here.\nSecond sentence there."
        rls = rouge_lsum(pred_summary, ref_summary)
        self.assertAlmostEqual(rls["f1"], 1.0)

        # Verify union does not double-count if two pred sentences hit the same ref tokens.
        rls_dup = rouge_lsum("First sentence. First sentence.", "First sentence here.")
        self.assertAlmostEqual(rls_dup["recall"], 2.0 / 3.0)

    def test_chrf_levenshtein_and_tfidf(self) -> None:
        self.assertEqual(levenshtein_distance("kitten", "sitting"), 3)
        self.assertEqual(levenshtein_distance("", "abc"), 3)
        self.assertAlmostEqual(edit_similarity("abc", "abd"), 2.0 / 3.0)
        self.assertAlmostEqual(chrf_score("machine learning", "machine learning"), 1.0)
        self.assertGreater(chrf_score("colour", "color"), 0.4)

        sims = tfidf_cosine_batch(
            ["neural search index", "unrelated bananas", ""],
            ["neural search ranking", "database storage engine", "nonempty"],
        )
        self.assertGreater(sims[0], 0.4)
        self.assertEqual(sims[1], 0.0)
        self.assertEqual(sims[2], 0.0)

        self.assertAlmostEqual(distinct_n(["one two one two"], n=1), 0.5)

    def test_invalid_text_metric_inputs(self) -> None:
        with self.assertRaises(MetricInputError):
            exact_match("abc", [])
        with self.assertRaises(MetricInputError):
            bleu_score("abc", "abc", max_order=0)
        with self.assertRaises(MetricInputError):
            bleu_score("abc def ghi jkl", "abc", smooth="invalid")
        with self.assertRaises(MetricInputError):
            rouge_n("a", "b", n=0)
        with self.assertRaises(MetricInputError):
            chrf_score("a", "b", beta=0.0)


if __name__ == "__main__":
    unittest.main()
