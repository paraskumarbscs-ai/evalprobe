"""Unit tests for IR retrieval and RAG context evaluation metrics."""

import math
import unittest

from evalprobe.errors import MetricInputError
from evalprobe.models import RetrievalCase
from evalprobe.retrieval import (
    average_precision_at_k,
    context_precision_recall,
    dcg_at_k,
    evaluate_retrieval_batch,
    hit_rate_at_k,
    ndcg_at_k,
    precision_at_k,
    recall_at_k,
    reciprocal_rank,
)


class RetrievalMetricsTests(unittest.TestCase):
    def test_duplicate_retrieved_ids_do_not_inflate_metrics(self) -> None:
        retrieved = ["d1", "d1", "d1", "d2"]
        relevant = {"d1": 1.0, "d2": 1.0}
        # Deduplicated rank order is ["d1", "d2"].
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 2), 1.0)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 3), 2.0 / 3.0)
        self.assertAlmostEqual(average_precision_at_k(retrieved, relevant, 4), 1.0)

    def test_precision_recall_hit_rate_and_mrr(self) -> None:
        retrieved = ["x1", "d2", "x2", "d1", "x3"]
        relevant = ["d1", "d2", "d3"]
        self.assertAlmostEqual(hit_rate_at_k(retrieved, relevant, 1), 0.0)
        self.assertAlmostEqual(hit_rate_at_k(retrieved, relevant, 2), 1.0)
        self.assertAlmostEqual(reciprocal_rank(retrieved, relevant), 0.5)
        self.assertAlmostEqual(recall_at_k(retrieved, relevant, 4), 2.0 / 3.0)
        self.assertAlmostEqual(precision_at_k(retrieved, relevant, 4), 2.0 / 4.0)
        # Hits at ranks 2 (1/2) and 4 (2/4), normalized by min(3, 4) = 3 -> (0.5 + 0.5) / 3
        self.assertAlmostEqual(average_precision_at_k(retrieved, relevant, 4), 1.0 / 3.0)

    def test_graded_ndcg_exp_and_linear(self) -> None:
        relevant = {"a": 3.0, "b": 2.0, "c": 1.0}
        ideal = ["a", "b", "c"]
        self.assertAlmostEqual(ndcg_at_k(ideal, relevant, 3, gain_mode="exp"), 1.0)
        self.assertAlmostEqual(ndcg_at_k(ideal, relevant, 3, gain_mode="linear"), 1.0)

        suboptimal = ["c", "a", "b"]
        dcg_lin = (1.0 / math.log2(2)) + (3.0 / math.log2(3)) + (2.0 / math.log2(4))
        idcg_lin = (3.0 / math.log2(2)) + (2.0 / math.log2(3)) + (1.0 / math.log2(4))
        self.assertAlmostEqual(dcg_at_k(suboptimal, relevant, 3, gain_mode="linear"), dcg_lin)
        self.assertAlmostEqual(ndcg_at_k(suboptimal, relevant, 3, gain_mode="linear"), dcg_lin / idcg_lin)

    def test_no_relevant_documents_returns_zero(self) -> None:
        self.assertEqual(recall_at_k(["d1", "d2"], {}, 2), 0.0)
        self.assertEqual(ndcg_at_k(["d1", "d2"], {"d1": 0.0}, 2), 0.0)
        self.assertEqual(average_precision_at_k(["d1"], {}, 1), 0.0)

    def test_rag_context_precision_and_recall(self) -> None:
        gold = ["B-Trees store sorted keys across disk pages.", "Lookups take logarithmic time."]
        retrieved = [
            "B-Trees store sorted keys across disk pages in fixed blocks.",
            "Consistent hashing maps keys onto a ring.",
        ]
        scores = context_precision_recall(retrieved, gold)
        self.assertAlmostEqual(scores["context_precision"], 0.5)
        self.assertAlmostEqual(scores["context_recall"], 0.5)
        self.assertAlmostEqual(scores["context_f1"], 0.5)
        self.assertEqual(context_precision_recall([], [])["context_f1"], 1.0)
        self.assertEqual(context_precision_recall(["a"], [])["context_f1"], 0.0)

    def test_batch_evaluation_and_input_validation(self) -> None:
        cases = [
            RetrievalCase("q1", ("d1", "d2"), {"d1": 2.0}),
            RetrievalCase("q2", ("d3", "d4"), {"d4": 1.0}),
        ]
        agg, per_case = evaluate_retrieval_batch(cases, ks=(1, 2))
        self.assertEqual(len(per_case), 2)
        self.assertAlmostEqual(agg["mrr"], 0.75)
        self.assertAlmostEqual(agg["recall@1"], 0.5)
        self.assertAlmostEqual(agg["recall@2"], 1.0)

        with self.assertRaises(MetricInputError):
            recall_at_k(["d1"], ["d1"], 0)
        with self.assertRaises(MetricInputError):
            precision_at_k(["d1"], ["d1"], True)  # type: ignore[arg-type]
        with self.assertRaises(MetricInputError):
            ndcg_at_k(["d1"], {"d1": -1.0}, 1)
        with self.assertRaises(MetricInputError):
            ndcg_at_k(["d1"], {"d1": 1.0}, 1, gain_mode="cubic")
        with self.assertRaises(MetricInputError):
            evaluate_retrieval_batch([])


if __name__ == "__main__":
    unittest.main()
