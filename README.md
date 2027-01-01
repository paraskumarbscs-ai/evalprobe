# evalprobe

**Deterministic, zero-dependency AI, RAG, and LLM evaluation harness in pure Python 3.**

`evalprobe` brings together information-retrieval ranking metrics, exact NLP scoring (BLEU, ROUGE-L/Lsum, chrF, Wagner-Fischer edit similarity, corpus TF-IDF), Bradley-Terry arena Elo estimation, inter-rater reliability, confidence calibration, and paired significance testing into a single standard-library package with a SQLite run ledger and CI regression gates.

### Why `evalprobe`?

- **Zero external wheels, reproducible CI:** Runs on stock Python 3.10+ with no heavy ML framework or tokenizer downloads, deterministic seeded resampling, and explicit exit codes (`0` pass, `1` bad input, `2` failed quality/regression gate).
- **Honest math on edge cases:** Deduplicates retrieved document lists so duplicate IDs cannot inflate Recall@k or NDCG@k, uses exact union-LCS tracking for ROUGE-Lsum, applies tie-corrected rank correlations, and enumerates exact $2^n$ paired sign-flips when $n \le 12$.
- **Ready for prompt/RAG iteration:** Compares paired baseline vs. candidate JSONL suites with bootstrap confidence intervals and McNemar's test, and logs historical runs into a local SQLite WAL database.

---

## 60-Second CLI Walkthrough

Generate built-in sample suites and run quality gates, A/B comparisons, and arena ranking from the repository root:

```powershell
python -m evalprobe init-demo --out .\demo_evals
python -m evalprobe eval .\demo_evals\rag_candidate.jsonl --threshold "rouge_l_f1>=0.85" --threshold "context_recall>=0.95" --save
python -m evalprobe compare .\demo_evals\rag_baseline.jsonl .\demo_evals\rag_candidate.jsonl --fail-on-regression
python -m evalprobe arena .\demo_evals\arena_votes.jsonl
```

Sample `compare` and `arena` output from the demo suites:

```text
Paired A/B Comparison (generation, n=6, alpha=0.05)

Metric            | Baseline | Candidate | Delta               | Bootstrap CI       | p-value | Sig
------------------+----------+-----------+---------------------+--------------------+---------+----
exact_match       | 0.0000   | 0.1667    | +0.1667 (n/a)       | [+0.0000, +0.5000] | 1.0000  | no 
token_f1          | 0.2838   | 0.8478    | +0.5640 (+198.69%)  | [+0.4461, +0.6747] | 0.0312  | yes
bleu              | 0.0317   | 0.7158    | +0.6841 (+2158.78%) | [+0.5438, +0.8330] | 0.0312  | yes
rouge1_f1         | 0.3022   | 0.8660    | +0.5638 (+186.53%)  | [+0.4516, +0.6763] | 0.0312  | yes
rouge2_f1         | 0.0987   | 0.7673    | +0.6687 (+677.82%)  | [+0.5527, +0.7842] | 0.0312  | yes
rouge_l_f1        | 0.2878   | 0.8660    | +0.5783 (+200.96%)  | [+0.4849, +0.6763] | 0.0312  | yes
chrf              | 0.3036   | 0.8492    | +0.5455 (+179.65%)  | [+0.4522, +0.6358] | 0.0312  | yes
tfidf_cosine      | 0.2711   | 0.8325    | +0.5615 (+207.11%)  | [+0.4423, +0.6808] | 0.0312  | yes
context_precision | 0.5833   | 1.0000    | +0.4167 (+71.43%)   | [+0.0833, +0.7521] | 0.2500  | no 
context_recall    | 0.5833   | 1.0000    | +0.4167 (+71.43%)   | [+0.0833, +0.7521] | 0.2500  | no 

Bradley-Terry Arena Leaderboard (votes=8, iters=64, converged=True)

Rank | Model       | Elo    | Strength | W-L-T | WinRate
-----+-------------+--------+----------+-------+--------
1    | model-alpha | 1755.7 | 4.358    | 4-0-1 | 90.0%  
2    | model-beta  | 1392.3 | 0.538    | 1-3-2 | 33.3%  
3    | model-gamma | 1352.0 | 0.426    | 1-3-1 | 30.0%  
```

Pass `--format markdown` for GitHub pull-request summaries or `--format json` for downstream automation.

---

## Architecture & Evaluation Flow

```text
  +--------------------+
  |  JSONL Suite(s)    |  retrieval / generation+RAG / pairwise / calibration / ratings
  +---------+----------+
            |
            v
  +--------------------+     +-------------------------------+
  |  evalprobe.runner  +---->+  Metric & Statistical Engines |
  +---------+----------+     |  - retrieval.py (IR + RAG)    |
            |                |  - text_metrics.py (NLP/DP)   |
            |                |  - statistics.py (BT/CI/Test) |
            v                +---------------+---------------+
  +--------------------+                     |
  | Threshold & A/B    |<--------------------+
  | Regression Gates   |
  +---------+----------+
            |
      +-----+------+
      |            |
      v            v
+-----------+  +----------------+
| EvalStore |  | report.py      |
| (SQLite   |  | table / md /   |
|  WAL DB)  |  | json stdout    |
+-----------+  +----------------+
```

---

## Metric & Algorithm Notes

### 1. Retrieval & RAG Context (`evalprobe.retrieval`)
- **Order-preserving deduplication:** Repeated chunk/document IDs in `retrieved` are collapsed at first occurrence before applying `@k` cutoffs.
- **Cutoffs & metrics:** `recall@k`, `precision@k` ($\text{hits}/k$), `hit_rate@k`, `mrr`, `map@k` (normalized by $\min(|\text{rel}|, k)$ so scores remain bounded in $[0, 1]$), and `ndcg@k` supporting both exponential (`2^g - 1`) and linear (`g`) gain curves.
- **Context precision & recall:** Matches retrieved passages against gold evidence passages via token containment or token-F1 overlap (`min_token_f1=0.5`).

### 2. Generation & Lexical Overlap (`evalprobe.text_metrics`)
- **QA normalization:** SQuAD-style normalization (`normalize_answer`) lowers case, strips punctuation, removes English articles (`a`, `an`, `the`), and collapses whitespace for `exact_match` and `token_f1`.
- **BLEU & Corpus BLEU:** Multi-reference clipped $n$-gram precisions with closest-reference brevity penalty and configurable smoothing (`none`, `epsilon`, `add_one`).
- **ROUGE-N, ROUGE-L, ROUGE-Lsum:** Space-optimized $O(\min(m, n))$ DP for `rouge_l`, plus Lin (2004) sentence-union LCS backtracking in `rouge_lsum` so multiple prediction sentences matching the same reference words never double-count recall.
- **Character & Edit Metrics:** `chrf_score` ($F_\beta$ over whitespace-stripped character 1..6-grams), `levenshtein_distance` / `edit_similarity`, corpus-IDF sublinear `tfidf_cosine_batch`, and `distinct_n`.

### 3. Arena Ranking, Calibration & Statistical Gates (`evalprobe.statistics`)
- **Bradley-Terry MLE:** Hunter's Minorization-Maximization fixed-point solver with symmetric Laplace pseudo-ties (`prior=0.01`), normalized so geometric mean strength equals `1.0` and mapped directly onto an Elo scale (`1500 + 400 * log10(strength)`).
- **Inter-Rater Agreement & Correlations:** Unweighted, linear-weighted, and quadratic-weighted `cohens_kappa`, multi-rater `fleiss_kappa`, plus tie-aware `spearman_rho` and `kendall_tau_b`.
- **Calibration:** Equal-width reliability binning for `expected_calibration_error` (ECE), Max Calibration Error (MCE), and `brier_score`.
- **Paired Significance Testing:**
  - `bootstrap_ci`: Deterministic seeded percentile bootstrap confidence intervals.
  - `paired_permutation_test`: Exact $2^n$ sign-flip enumeration for $n \le 12$, transitioning cleanly to seeded Monte Carlo with $(k + 1) / (R + 1)$ Phipson-Smyth correction above $n = 12$.
  - `mcnemar_test`: Exact two-sided binomial p-values via `math.comb` up to 1,000 discordant pairs, switching to continuity-corrected $\chi^2$ with `math.erfc` above 1,000.

---

## Python Library Usage

```python
from evalprobe import (
    CalibrationSample,
    PairwiseVote,
    RetrievalCase,
    bradley_terry,
    compare_paired_metrics,
    evaluate_retrieval_batch,
    expected_calibration_error,
    rouge_lsum,
)

# 1. Ranked retrieval evaluation
cases = [
    RetrievalCase("q1", ("doc-b", "doc-a", "doc-c"), {"doc-a": 3.0, "doc-b": 1.0}),
    RetrievalCase("q2", ("doc-x", "doc-y"), {"doc-x": 2.0}),
]
summary, per_case = evaluate_retrieval_batch(cases, ks=(1, 3))
print(summary["ndcg@3"], summary["mrr"])

# 2. Union-LCS summary scoring
print(rouge_lsum("First point here.\nSecond point there.", "First point here. Second point there."))

# 3. Pairwise judge ranking
arena = bradley_terry([
    PairwiseVote("model-a", "model-b", "a"),
    PairwiseVote("model-a", "model-c", "a"),
    PairwiseVote("model-b", "model-c", "tie"),
])
print(arena["leaderboard"][0])

# 4. Calibration & paired A/B test
cal = expected_calibration_error([CalibrationSample(0.9, True), CalibrationSample(0.8, False)], n_bins=5)
ab = compare_paired_metrics([0.4, 0.5, 0.45, 0.6, 0.55, 0.5], [0.7, 0.75, 0.72, 0.8, 0.78, 0.74], metric="f1")
print(cal["ece"], ab.p_value, ab.significant)
```

---

## JSONL Input Schemas

| Subcommand / Mode | Required Fields per JSONL Line | Optional Fields |
| --- | --- | --- |
| `eval` (`retrieval`) | `retrieved` (`list[str]`), `relevant` (`dict[str, float]` or `list[str]`) | `id` / `case_id` |
| `eval` (`generation`) | `prediction` (`str`), `reference` (`str`) or `references` (`list[str]`) | `id`, `retrieved_contexts`, `gold_contexts` |
| `arena` (`pairwise`) | `item_a` (`str`), `item_b` (`str`), `winner` (`"a"` \| `"b"` \| `"tie"`) | `judge_id` |
| `calibrate` | `confidence` (`float` in `[0, 1]`), `correct` (`bool`) | — |
| `agree` | `rater_a`, `rater_b` **or** `counts` (`list[int]`) | — |

---

## Project Layout & Testing

```text
evalprobe/
  evalprobe/
    __init__.py      # Public package exports
    __main__.py      # `python -m evalprobe` entry point
    errors.py        # Domain exception hierarchy
    models.py        # Immutable dataclasses for cases, votes, and summaries
    retrieval.py     # Recall@k, Precision@k, MRR, MAP@k, NDCG@k, RAG context F1
    text_metrics.py  # EM, Token F1, BLEU, ROUGE-N/L/Lsum, chrF, Levenshtein, TF-IDF
    statistics.py    # Kappa, Spearman/Kendall, ECE, Bradley-Terry, Bootstrap, Permutation, McNemar
    store.py         # SQLite WAL benchmark ledger
    runner.py        # JSONL loaders, auto-mode detection, threshold & A/B gates
    report.py        # Table, Markdown, and JSON formatters
    cli.py           # Subcommand CLI (`eval`, `compare`, `arena`, `calibrate`, `agree`, `history`, `init-demo`)
  tests/             # 21 unit and end-to-end CLI tests (`unittest`)
  pyproject.toml
  LICENSE
```

Run the complete test suite (zero external dependencies):

```powershell
python -m unittest discover -s tests -t . -v
```
