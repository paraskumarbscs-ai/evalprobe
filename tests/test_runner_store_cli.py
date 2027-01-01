"""Integration tests for dataset runner, SQLite store, formatters, and CLI."""

import io
import json
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from evalprobe.cli import main
from evalprobe.errors import DatasetFormatError, StoreError
from evalprobe.runner import compare_datasets, evaluate_suite, parse_threshold, write_demo_datasets
from evalprobe.store import EvalStore


class RunnerStoreCliTests(unittest.TestCase):
    def test_demo_suites_evaluate_and_gates(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_demo_datasets(tmp)
            self.assertEqual(len(paths), 6)

            gen_sum = evaluate_suite(
                paths["rag_candidate.jsonl"],
                model_name="rag-v2",
                thresholds=[parse_threshold("rouge_l_f1>=0.80"), parse_threshold("context_recall>=0.90")],
            )
            self.assertEqual(gen_sum.mode, "generation")
            self.assertTrue(gen_sum.gate_passed)
            self.assertGreater(gen_sum.metrics["rouge_l_f1"], 0.80)

            fail_sum = evaluate_suite(
                paths["retrieval_eval.jsonl"],
                thresholds=[parse_threshold("ndcg@3>=0.99")],
            )
            self.assertEqual(fail_sum.mode, "retrieval")
            self.assertFalse(fail_sum.gate_passed)
            self.assertEqual(len(fail_sum.gate_failures), 1)

            arena_sum = evaluate_suite(paths["arena_votes.jsonl"])
            self.assertEqual(arena_sum.mode, "pairwise")
            self.assertEqual(arena_sum.case_scores[0]["case_id"], "model-alpha")

            cal_sum = evaluate_suite(paths["calibration_eval.jsonl"])
            self.assertEqual(cal_sum.mode, "calibration")
            self.assertIn("ece", cal_sum.metrics)

    def test_sqlite_store_roundtrip_and_queries(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_demo_datasets(tmp)
            db_path = Path(tmp) / "history.db"
            summary = evaluate_suite(paths["retrieval_eval.jsonl"], model_name="bm25-v1", run_id="run-001")

            with EvalStore(db_path) as store:
                store.save_run(summary)
                loaded = store.get_run("run-001")
                self.assertEqual(loaded.run_id, "run-001")
                self.assertEqual(loaded.metrics, summary.metrics)
                self.assertEqual(len(loaded.case_scores), 4)

                runs = store.list_runs(model_name="bm25-v1")
                self.assertEqual(len(runs), 1)
                self.assertTrue(store.delete_run("run-001"))
                self.assertFalse(store.delete_run("run-001"))
                with self.assertRaises(StoreError):
                    store.get_run("run-001")

    def test_compare_datasets_and_mismatched_ids(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            paths = write_demo_datasets(tmp)
            comp = compare_datasets(
                paths["rag_baseline.jsonl"],
                paths["rag_candidate.jsonl"],
                n_resamples=500,
                seed=42,
                fail_on_regression=True,
            )
            self.assertTrue(comp["gate_passed"])
            self.assertEqual(comp["regressions"], [])

            # Reverse comparison (strong -> weak) should detect regression on small n=4 (2/16 = 0.125 at alpha=0.20)
            rev = compare_datasets(
                paths["rag_candidate.jsonl"],
                paths["rag_baseline.jsonl"],
                alpha=0.20,
                n_resamples=500,
                seed=42,
                fail_on_regression=True,
            )
            self.assertFalse(rev["gate_passed"])
            self.assertGreater(len(rev["regressions"]), 0)

            bad_cand = Path(tmp) / "bad.jsonl"
            bad_cand.write_text(
                json.dumps({"id": "unknown-id", "prediction": "x", "reference": "x"}) + "\n",
                encoding="utf-8",
            )
            with self.assertRaises(DatasetFormatError):
                compare_datasets(paths["rag_baseline.jsonl"], bad_cand)

    def test_cli_end_to_end_subcommands(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            demo_dir = Path(tmp) / "demos"
            db_path = Path(tmp) / "cli.db"

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(["init-demo", "--out", str(demo_dir)])
            self.assertEqual(rc, 0)
            self.assertTrue((demo_dir / "rag_candidate.jsonl").is_file())

            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = main(
                    [
                        "eval",
                        str(demo_dir / "rag_candidate.jsonl"),
                        "--save",
                        "--db",
                        str(db_path),
                        "--run-id",
                        "ci-rag-1",
                        "--threshold",
                        "rouge_l_f1>=0.80",
                        "--format",
                        "json",
                    ]
                )
            self.assertEqual(rc, 0)
            payload = json.loads(buf.getvalue())
            self.assertEqual(payload["run_id"], "ci-rag-1")

            # Failing threshold returns exit code 2
            with redirect_stdout(io.StringIO()):
                rc_fail = main(
                    [
                        "eval",
                        str(demo_dir / "rag_baseline.jsonl"),
                        "--threshold",
                        "exact_match>=0.99",
                    ]
                )
            self.assertEqual(rc_fail, 2)

            for sub_args in [
                ["compare", str(demo_dir / "rag_baseline.jsonl"), str(demo_dir / "rag_candidate.jsonl"), "--format", "markdown"],
                ["arena", str(demo_dir / "arena_votes.jsonl"), "--format", "table"],
                ["calibrate", str(demo_dir / "calibration_eval.jsonl"), "--bins", "5"],
                ["agree", str(demo_dir / "rater_agreement.jsonl"), "--weights", "quadratic"],
                ["history", "--db", str(db_path)],
            ]:
                out = io.StringIO()
                with redirect_stdout(out):
                    sub_rc = main(sub_args)
                self.assertEqual(sub_rc, 0)
                self.assertTrue(out.getvalue().strip())

            err = io.StringIO()
            with redirect_stderr(err):
                bad_rc = main(["eval", str(demo_dir / "rag_candidate.jsonl"), "--k", "bad"])
            self.assertEqual(bad_rc, 1)
            self.assertIn("evalprobe error:", err.getvalue())

            # Fleiss counts schema and malformed JSONL validation
            fleiss_path = Path(tmp) / "fleiss.jsonl"
            fleiss_path.write_text(
                "\n".join(json.dumps({"counts": row}) for row in [[4, 0, 0], [3, 1, 0], [0, 0, 4]]) + "\n",
                encoding="utf-8",
            )
            fleiss_out = io.StringIO()
            with redirect_stdout(fleiss_out):
                self.assertEqual(main(["agree", str(fleiss_path), "--format", "json"]), 0)
            self.assertGreater(json.loads(fleiss_out.getvalue())["fleiss_kappa"], 0.5)

            bad_jsonl = Path(tmp) / "corrupt.jsonl"
            bad_jsonl.write_text("{not-json\n", encoding="utf-8")
            with self.assertRaises(DatasetFormatError):
                evaluate_suite(bad_jsonl)


if __name__ == "__main__":
    unittest.main()
