"""Unit tests for statistical evaluators: Kappa, correlations, calibration, Bradley-Terry, and A/B tests."""

import math
import unittest

from evalprobe.errors import MetricInputError
from evalprobe.models import CalibrationSample, PairwiseVote
from evalprobe.statistics import (
    bootstrap_ci,
    bradley_terry,
    brier_score,
    cohens_kappa,
    compare_paired_metrics,
    expected_calibration_error,
    fleiss_kappa,
    kendall_tau_b,
    mcnemar_test,
    paired_permutation_test,
    spearman_rho,
)


class StatisticsTests(unittest.TestCase):
    def test_cohens_and_fleiss_kappa(self) -> None:
        a = [1, 2, 3, 1, 2, 3]
        self.assertAlmostEqual(cohens_kappa(a, a), 1.0)
        self.assertAlmostEqual(cohens_kappa(a, a, weights="quadratic"), 1.0)

        # Classic 2x2 contingency: [[20, 5], [10, 15]] -> Po=0.70, Pe=0.50*0.60 + 0.50*0.40 = 0.50 -> kappa=0.40
        ra = ["y"] * 25 + ["n"] * 25
        rb = ["y"] * 20 + ["n"] * 5 + ["y"] * 10 + ["n"] * 15
        self.assertAlmostEqual(cohens_kappa(ra, rb), 0.4, places=6)

        # Quadratic weighted penalizes distant disagreements more than linear.
        r1 = [0, 1, 2, 3, 0, 3]
        r2 = [0, 1, 2, 1, 0, 2]
        k_lin = cohens_kappa(r1, r2, weights="linear")
        k_quad = cohens_kappa(r1, r2, weights="quadratic")
        self.assertGreater(k_quad, 0.0)
        self.assertNotAlmostEqual(k_lin, k_quad)

        # Perfect multi-rater agreement in Fleiss' kappa
        self.assertAlmostEqual(fleiss_kappa([[5, 0, 0], [0, 5, 0], [0, 0, 5]]), 1.0)
        # Fleiss 1971 standard check: 3 subjects, 4 raters
        fk = fleiss_kappa([[4, 0, 0], [2, 2, 0], [0, 1, 3]])
        self.assertGreater(fk, 0.2)

    def test_spearman_and_kendall_with_ties(self) -> None:
        xs = [1.0, 2.0, 2.0, 4.0, 5.0]
        ys = [10.0, 20.0, 20.0, 40.0, 50.0]
        self.assertAlmostEqual(spearman_rho(xs, ys), 1.0)
        self.assertAlmostEqual(kendall_tau_b(xs, ys), 1.0)

        ys_rev = [50.0, 40.0, 40.0, 20.0, 10.0]
        self.assertAlmostEqual(spearman_rho(xs, ys_rev), -1.0)
        self.assertAlmostEqual(kendall_tau_b(xs, ys_rev), -1.0)

    def test_calibration_ece_and_brier(self) -> None:
        perfect = [
            CalibrationSample(1.0, True),
            CalibrationSample(1.0, True),
            CalibrationSample(0.0, False),
        ]
        res_perf = expected_calibration_error(perfect, n_bins=5)
        self.assertAlmostEqual(res_perf["ece"], 0.0)
        self.assertAlmostEqual(res_perf["brier_score"], 0.0)

        # Single bin [0.8, 1.0]: avg conf = 0.9, accuracy = 0.5 -> gap = 0.4
        overconf = [CalibrationSample(0.9, True), CalibrationSample(0.9, False)]
        res_over = expected_calibration_error(overconf, n_bins=5)
        self.assertAlmostEqual(res_over["ece"], 0.4)
        self.assertAlmostEqual(res_over["mce"], 0.4)
        self.assertAlmostEqual(brier_score(overconf), (0.01 + 0.81) / 2.0)

    def test_bradley_terry_elo_consistency(self) -> None:
        votes = [
            PairwiseVote("A", "B", "a"),
            PairwiseVote("A", "B", "a"),
            PairwiseVote("A", "B", "a"),
            PairwiseVote("B", "C", "a"),
            PairwiseVote("B", "C", "a"),
            PairwiseVote("A", "C", "a"),
            PairwiseVote("B", "A", "tie"),
        ]
        bt = bradley_terry(votes, prior=1e-4)
        self.assertTrue(bt["converged"])
        order = [row["model"] for row in bt["leaderboard"]]
        self.assertEqual(order, ["A", "B", "C"])

        elo_map = {row["model"]: row["elo"] for row in bt["leaderboard"]}
        prob_ab = bt["pairwise_win_probs"]["A"]["B"]
        elo_expected_prob = 1.0 / (1.0 + 10.0 ** ((elo_map["B"] - elo_map["A"]) / 400.0))
        self.assertAlmostEqual(prob_ab, elo_expected_prob, places=6)

    def test_bootstrap_permutation_and_mcnemar(self) -> None:
        vals = [0.2, 0.4, 0.6, 0.8, 1.0]
        ci1 = bootstrap_ci(vals, n_resamples=500, seed=123)
        ci2 = bootstrap_ci(vals, n_resamples=500, seed=123)
        self.assertEqual(ci1, ci2)
        self.assertLessEqual(ci1.lower, ci1.mean)
        self.assertLessEqual(ci1.mean, ci1.upper)

        # Exact permutation test on n=6 where candidate > baseline on every item: 2 / 2^6 = 1/32
        base = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6]
        cand = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8]
        p_exact = paired_permutation_test(base, cand)
        self.assertAlmostEqual(p_exact, 2.0 / 64.0)
        self.assertAlmostEqual(paired_permutation_test(base, base), 1.0)

        # Large n > 12 Monte Carlo path
        p_mc = paired_permutation_test([0.1] * 20, [0.9] * 20, n_resamples=1000, seed=7)
        self.assertLess(p_mc, 0.01)

        # McNemar exact binomial: b=10, c=0 -> 2 * 0.5^10
        mc = mcnemar_test([True] * 10, [False] * 10)
        self.assertTrue(mc["exact"])
        self.assertAlmostEqual(mc["p_value"], 2.0 * (0.5**10))

        # McNemar chi-square fallback (> 1000 discordant)
        mc_large = mcnemar_test([True] * 1100, [False] * 1100)
        self.assertFalse(mc_large["exact"])
        self.assertLess(mc_large["p_value"], 1e-6)

        comp = compare_paired_metrics(base, cand, metric="ndcg@5")
        self.assertTrue(comp.significant)
        self.assertAlmostEqual(comp.delta, 0.2)

    def test_invalid_statistics_inputs(self) -> None:
        with self.assertRaises(MetricInputError):
            cohens_kappa([1], [1, 2])
        with self.assertRaises(MetricInputError):
            fleiss_kappa([[2, 1], [1, 1]])
        with self.assertRaises(MetricInputError):
            bradley_terry([PairwiseVote("A", "A", "a")])
        with self.assertRaises(MetricInputError):
            expected_calibration_error([CalibrationSample(1.2, True)])


if __name__ == "__main__":
    unittest.main()
