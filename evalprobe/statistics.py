"""Statistical evaluation engines: inter-rater agreement, calibration, Bradley-Terry, and A/B tests."""

from __future__ import annotations

import math
import random
from collections import Counter
from typing import Any, Sequence

from evalprobe.errors import MetricInputError
from evalprobe.models import CalibrationSample, ComparisonResult, ConfidenceInterval, PairwiseVote


def cohens_kappa(
    rater_a: Sequence[Any],
    rater_b: Sequence[Any],
    *,
    weights: str | None = None,
) -> float:
    """Compute unweighted, linear-weighted, or quadratic-weighted Cohen's kappa."""
    if len(rater_a) != len(rater_b) or not rater_a:
        raise MetricInputError("rater_a and rater_b must be non-empty sequences of equal length")
    norm_weights = None if weights in (None, "none") else weights
    if norm_weights not in (None, "linear", "quadratic"):
        raise MetricInputError(f"weights must be None, 'linear', or 'quadratic', got {weights!r}")

    categories = sorted(set(rater_a) | set(rater_b), key=lambda x: (str(type(x)), x))
    k = len(categories)
    if k == 1:
        return 1.0
    idx_map = {cat: idx for idx, cat in enumerate(categories)}
    n = len(rater_a)
    matrix = [[0] * k for _ in range(k)]
    row_sums = [0] * k
    col_sums = [0] * k
    for a_val, b_val in zip(rater_a, rater_b):
        i = idx_map[a_val]
        j = idx_map[b_val]
        matrix[i][j] += 1
        row_sums[i] += 1
        col_sums[j] += 1

    if norm_weights is None:
        po = sum(matrix[i][i] for i in range(k)) / n
        pe = sum(row_sums[i] * col_sums[i] for i in range(k)) / (n * n)
        if abs(1.0 - pe) < 1e-12:
            return 1.0 if abs(1.0 - po) < 1e-12 else 0.0
        return (po - pe) / (1.0 - pe)

    denom_span = k - 1
    observed_disagreement = 0.0
    expected_disagreement = 0.0
    for i in range(k):
        for j in range(k):
            dist = abs(i - j) / denom_span
            w = dist if norm_weights == "linear" else (dist * dist)
            observed_disagreement += w * (matrix[i][j] / n)
            expected_disagreement += w * ((row_sums[i] * col_sums[j]) / (n * n))
    if abs(expected_disagreement) < 1e-12:
        return 1.0 if abs(observed_disagreement) < 1e-12 else 0.0
    return 1.0 - (observed_disagreement / expected_disagreement)


def fleiss_kappa(ratings_matrix: Sequence[Sequence[int]]) -> float:
    """Compute Fleiss' kappa across N subjects and K categories (constant raters per subject)."""
    if not ratings_matrix or not ratings_matrix[0]:
        raise MetricInputError("ratings_matrix must be non-empty")
    k = len(ratings_matrix[0])
    n_subjects = len(ratings_matrix)
    row_sums: list[int] = []
    for row in ratings_matrix:
        if len(row) != k:
            raise MetricInputError("All rows in ratings_matrix must have the same number of categories")
        if any(c < 0 or isinstance(c, bool) or not isinstance(c, int) for c in row):
            raise MetricInputError("ratings_matrix entries must be non-negative integers")
        row_sums.append(sum(row))
    n_raters = row_sums[0]
    if n_raters < 2:
        raise MetricInputError(f"Fleiss' kappa requires at least 2 raters per subject, got {n_raters}")
    if any(r != n_raters for r in row_sums):
        raise MetricInputError("All subjects in Fleiss' kappa must have the same rater count")

    p_j = [
        sum(ratings_matrix[i][j] for i in range(n_subjects)) / (n_subjects * n_raters)
        for j in range(k)
    ]
    p_e = sum(p * p for p in p_j)
    p_i = [
        (sum(c * c for c in row) - n_raters) / (n_raters * (n_raters - 1))
        for row in ratings_matrix
    ]
    p_bar = sum(p_i) / n_subjects
    if abs(1.0 - p_e) < 1e-12:
        return 1.0 if abs(1.0 - p_bar) < 1e-12 else 0.0
    return (p_bar - p_e) / (1.0 - p_e)


def _average_ranks(values: Sequence[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda pair: pair[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i + 1
        while j < n and indexed[j][1] == indexed[i][1]:
            j += 1
        avg_rank = ((i + 1) + j) / 2.0
        for pos in range(i, j):
            ranks[indexed[pos][0]] = avg_rank
        i = j
    return ranks


def _pearson(xs: Sequence[float], ys: Sequence[float]) -> float:
    n = len(xs)
    mean_x = sum(xs) / n
    mean_y = sum(ys) / n
    num = sum((x - mean_x) * (y - mean_y) for x, y in zip(xs, ys))
    den_x = sum((x - mean_x) ** 2 for x in xs)
    den_y = sum((y - mean_y) ** 2 for y in ys)
    denom = math.sqrt(den_x * den_y)
    if denom <= 1e-15:
        return 0.0
    return max(-1.0, min(1.0, num / denom))


def spearman_rho(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Tie-aware Spearman rank correlation coefficient."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise MetricInputError("xs and ys must have equal length >= 2")
    return _pearson(_average_ranks(xs), _average_ranks(ys))


def kendall_tau_b(xs: Sequence[float], ys: Sequence[float]) -> float:
    """Exact tie-corrected Kendall's tau-b rank correlation."""
    if len(xs) != len(ys) or len(xs) < 2:
        raise MetricInputError("xs and ys must have equal length >= 2")
    n = len(xs)
    concordant = 0
    discordant = 0
    ties_x = 0
    ties_y = 0
    for i in range(n):
        for j in range(i + 1, n):
            dx = xs[i] - xs[j]
            dy = ys[i] - ys[j]
            if dx == 0 and dy == 0:
                continue
            if dx == 0:
                ties_x += 1
            elif dy == 0:
                ties_y += 1
            elif (dx > 0 and dy > 0) or (dx < 0 and dy < 0):
                concordant += 1
            else:
                discordant += 1
    denom = math.sqrt((concordant + discordant + ties_x) * (concordant + discordant + ties_y))
    if denom <= 1e-15:
        return 0.0
    return max(-1.0, min(1.0, (concordant - discordant) / denom))


def brier_score(samples: Sequence[CalibrationSample]) -> float:
    """Mean squared error between predicted confidence and binary correctness."""
    if not samples:
        raise MetricInputError("samples cannot be empty")
    total = 0.0
    for s in samples:
        if math.isnan(s.confidence) or not (0.0 <= s.confidence <= 1.0):
            raise MetricInputError(f"confidence must be in [0, 1], got {s.confidence!r}")
        target = 1.0 if s.correct else 0.0
        total += (s.confidence - target) ** 2
    return total / len(samples)


def expected_calibration_error(
    samples: Sequence[CalibrationSample],
    *,
    n_bins: int = 10,
) -> dict[str, Any]:
    """Compute Expected Calibration Error (ECE), Max Calibration Error (MCE), and Brier score."""
    if not samples:
        raise MetricInputError("samples cannot be empty")
    if isinstance(n_bins, bool) or not isinstance(n_bins, int) or n_bins <= 0:
        raise MetricInputError(f"n_bins must be a positive integer, got {n_bins!r}")

    brier = brier_score(samples)
    buckets: list[list[CalibrationSample]] = [[] for _ in range(n_bins)]
    for s in samples:
        idx = min(n_bins - 1, int(s.confidence * n_bins))
        buckets[idx].append(s)

    n = len(samples)
    ece = 0.0
    mce = 0.0
    bin_summaries: list[dict[str, Any]] = []
    for idx, bucket in enumerate(buckets):
        lower = idx / n_bins
        upper = (idx + 1) / n_bins
        if not bucket:
            bin_summaries.append(
                {
                    "bin": f"[{lower:.2f}, {upper:.2f}]",
                    "count": 0,
                    "avg_confidence": 0.0,
                    "accuracy": 0.0,
                    "gap": 0.0,
                }
            )
            continue
        avg_conf = sum(s.confidence for s in bucket) / len(bucket)
        acc = sum(1.0 for s in bucket if s.correct) / len(bucket)
        gap = abs(acc - avg_conf)
        ece += (len(bucket) / n) * gap
        if gap > mce:
            mce = gap
        bin_summaries.append(
            {
                "bin": f"[{lower:.2f}, {upper:.2f}]",
                "count": len(bucket),
                "avg_confidence": avg_conf,
                "accuracy": acc,
                "gap": gap,
            }
        )

    return {
        "ece": ece,
        "mce": mce,
        "brier_score": brier,
        "n_samples": n,
        "n_bins": n_bins,
        "bins": bin_summaries,
    }


def bradley_terry(
    votes: Sequence[PairwiseVote],
    *,
    max_iter: int = 2000,
    tol: float = 1e-8,
    prior: float = 0.01,
) -> dict[str, Any]:
    """Fit Bradley-Terry strengths and Elo ratings using Hunter's MM fixed-point iteration."""
    if not votes:
        raise MetricInputError("votes cannot be empty")
    if prior < 0.0 or math.isnan(prior) or math.isinf(prior):
        raise MetricInputError(f"prior must be finite and >= 0, got {prior!r}")

    models_set: set[str] = set()
    raw_wins: dict[tuple[str, str], float] = {}
    record: dict[str, dict[str, int]] = {}

    for vote in votes:
        a = vote.item_a
        b = vote.item_b
        if a == b:
            raise MetricInputError(f"Self-comparison vote is invalid for model {a!r}")
        if vote.winner not in {"a", "b", "tie"}:
            raise MetricInputError(f"winner must be 'a', 'b', or 'tie', got {vote.winner!r}")
        models_set.add(a)
        models_set.add(b)
        for m in (a, b):
            if m not in record:
                record[m] = {"wins": 0, "losses": 0, "ties": 0, "matches": 0}
        record[a]["matches"] += 1
        record[b]["matches"] += 1
        if vote.winner == "a":
            raw_wins[(a, b)] = raw_wins.get((a, b), 0.0) + 1.0
            record[a]["wins"] += 1
            record[b]["losses"] += 1
        elif vote.winner == "b":
            raw_wins[(b, a)] = raw_wins.get((b, a), 0.0) + 1.0
            record[b]["wins"] += 1
            record[a]["losses"] += 1
        else:
            raw_wins[(a, b)] = raw_wins.get((a, b), 0.0) + 0.5
            raw_wins[(b, a)] = raw_wins.get((b, a), 0.0) + 0.5
            record[a]["ties"] += 1
            record[b]["ties"] += 1

    models = sorted(models_set)
    m_count = len(models)
    strengths = [1.0] * m_count

    # Effective win matrix W[i][j] includes symmetric Laplace pseudo-ties for connectivity.
    eff_wins = [[0.0] * m_count for _ in range(m_count)]
    total_pairs = [[0.0] * m_count for _ in range(m_count)]
    win_totals = [0.0] * m_count

    for i, mi in enumerate(models):
        for j, mj in enumerate(models):
            if i == j:
                continue
            w_ij = raw_wins.get((mi, mj), 0.0) + 0.5 * prior
            w_ji = raw_wins.get((mj, mi), 0.0) + 0.5 * prior
            eff_wins[i][j] = w_ij
            total_pairs[i][j] = w_ij + w_ji
            win_totals[i] += w_ij

    converged = False
    iters = 0
    for iters in range(1, max_iter + 1):
        updated = [0.0] * m_count
        for i in range(m_count):
            denom = 0.0
            si = strengths[i]
            for j in range(m_count):
                if i != j and total_pairs[i][j] > 0.0:
                    denom += total_pairs[i][j] / (si + strengths[j])
            updated[i] = (win_totals[i] / denom) if denom > 0.0 else strengths[i]

        # Normalize geometric mean to 1.0 for identifiability.
        geo_mean = math.exp(sum(math.log(max(s, 1e-18)) for s in updated) / m_count)
        updated = [s / geo_mean for s in updated]
        max_rel_diff = max(
            abs(a - b) / max(abs(b), 1e-12) for a, b in zip(updated, strengths)
        )
        strengths = updated
        if max_rel_diff < tol:
            converged = True
            break

    leaderboard: list[dict[str, Any]] = []
    for idx, model in enumerate(models):
        rec = record[model]
        s_val = strengths[idx]
        elo = 1500.0 + 400.0 * math.log10(max(s_val, 1e-18))
        win_rate = (rec["wins"] + 0.5 * rec["ties"]) / rec["matches"]
        leaderboard.append(
            {
                "model": model,
                "elo": elo,
                "strength": s_val,
                "wins": rec["wins"],
                "losses": rec["losses"],
                "ties": rec["ties"],
                "matches": rec["matches"],
                "win_rate": win_rate,
            }
        )
    leaderboard.sort(key=lambda row: (-row["elo"], row["model"]))

    strength_map = {models[i]: strengths[i] for i in range(m_count)}
    pairwise_probs: dict[str, dict[str, float]] = {}
    for mi in models:
        pairwise_probs[mi] = {}
        for mj in models:
            if mi != mj:
                si = strength_map[mi]
                sj = strength_map[mj]
                pairwise_probs[mi][mj] = si / (si + sj)

    return {
        "leaderboard": leaderboard,
        "pairwise_win_probs": pairwise_probs,
        "converged": converged,
        "iterations": iters,
        "n_votes": len(votes),
    }


def _quantile(sorted_vals: Sequence[float], q: float) -> float:
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    frac = pos - lo
    return sorted_vals[lo] * (1.0 - frac) + sorted_vals[hi] * frac


def bootstrap_ci(
    values: Sequence[float],
    *,
    confidence_level: float = 0.95,
    n_resamples: int = 1000,
    seed: int = 42,
) -> ConfidenceInterval:
    """Compute a deterministic percentile bootstrap confidence interval for the sample mean."""
    if not values:
        raise MetricInputError("values cannot be empty")
    if not (0.0 < confidence_level < 1.0):
        raise MetricInputError(f"confidence_level must be in (0, 1), got {confidence_level!r}")
    if n_resamples <= 0:
        raise MetricInputError(f"n_resamples must be >= 1, got {n_resamples!r}")

    n = len(values)
    sample_mean = sum(values) / n
    if n == 1:
        return ConfidenceInterval(
            mean=sample_mean,
            lower=sample_mean,
            upper=sample_mean,
            confidence_level=confidence_level,
            n_resamples=n_resamples,
        )

    rng = random.Random(seed)
    boot_means: list[float] = []
    for _ in range(n_resamples):
        total = 0.0
        for _ in range(n):
            total += values[rng.randrange(n)]
        boot_means.append(total / n)
    boot_means.sort()
    alpha = 1.0 - confidence_level
    return ConfidenceInterval(
        mean=sample_mean,
        lower=_quantile(boot_means, alpha / 2.0),
        upper=_quantile(boot_means, 1.0 - alpha / 2.0),
        confidence_level=confidence_level,
        n_resamples=n_resamples,
    )


def paired_permutation_test(
    baseline: Sequence[float],
    candidate: Sequence[float],
    *,
    n_resamples: int = 5000,
    seed: int = 42,
) -> float:
    """Two-sided paired sign-flip permutation test (exact for n <= 12, seeded Monte Carlo otherwise)."""
    if len(baseline) != len(candidate) or not baseline:
        raise MetricInputError("baseline and candidate must be non-empty sequences of equal length")
    if n_resamples <= 0:
        raise MetricInputError(f"n_resamples must be >= 1, got {n_resamples!r}")

    diffs = [c - b for b, c in zip(baseline, candidate)]
    n = len(diffs)
    observed = abs(sum(diffs) / n)
    if observed <= 1e-15:
        return 1.0

    if n <= 12:
        total_perms = 1 << n
        exceed = 0
        for mask in range(total_perms):
            signed_sum = 0.0
            for idx, d in enumerate(diffs):
                signed_sum += -d if ((mask >> idx) & 1) else d
            if abs(signed_sum / n) >= observed - 1e-12:
                exceed += 1
        return exceed / total_perms

    rng = random.Random(seed)
    exceed = 0
    for _ in range(n_resamples):
        signed_sum = 0.0
        for d in diffs:
            signed_sum += d if rng.getrandbits(1) else -d
        if abs(signed_sum / n) >= observed - 1e-12:
            exceed += 1
    return (exceed + 1) / (n_resamples + 1)


def mcnemar_test(
    baseline_pass: Sequence[bool],
    candidate_pass: Sequence[bool],
) -> dict[str, Any]:
    """Two-sided McNemar test (exact binomial for discordant <= 1000, chi-square fallback above)."""
    if len(baseline_pass) != len(candidate_pass) or not baseline_pass:
        raise MetricInputError("baseline_pass and candidate_pass must be non-empty and equal length")
    b = 0  # baseline passed, candidate failed
    c = 0  # baseline failed, candidate passed
    for bp, cp in zip(baseline_pass, candidate_pass):
        if bp and not cp:
            b += 1
        elif cp and not bp:
            c += 1

    discordant = b + c
    if discordant == 0:
        return {
            "b_only_baseline": 0,
            "c_only_candidate": 0,
            "discordant": 0,
            "p_value": 1.0,
            "exact": True,
        }

    if discordant <= 1000:
        k = min(b, c)
        tail = sum(math.comb(discordant, i) for i in range(k + 1)) * (0.5**discordant)
        p_value = min(1.0, 2.0 * tail)
        return {
            "b_only_baseline": b,
            "c_only_candidate": c,
            "discordant": discordant,
            "p_value": p_value,
            "exact": True,
        }

    chi2 = ((abs(b - c) - 1.0) ** 2) / discordant
    p_value = math.erfc(math.sqrt(chi2 / 2.0))
    return {
        "b_only_baseline": b,
        "c_only_candidate": c,
        "discordant": discordant,
        "p_value": min(1.0, max(0.0, p_value)),
        "exact": False,
    }


def compare_paired_metrics(
    baseline_scores: Sequence[float],
    candidate_scores: Sequence[float],
    *,
    metric: str,
    alpha: float = 0.05,
    n_resamples: int = 2000,
    seed: int = 42,
) -> ComparisonResult:
    """Compare paired baseline vs candidate per-sample metric vectors with bootstrap CI & permutation p-value."""
    if len(baseline_scores) != len(candidate_scores) or not baseline_scores:
        raise MetricInputError("baseline_scores and candidate_scores must be non-empty and equal length")
    if not (0.0 < alpha < 1.0):
        raise MetricInputError(f"alpha must be in (0, 1), got {alpha!r}")

    n = len(baseline_scores)
    b_mean = sum(baseline_scores) / n
    c_mean = sum(candidate_scores) / n
    deltas = [c - b for b, c in zip(baseline_scores, candidate_scores)]
    delta_mean = c_mean - b_mean
    rel_pct = ((delta_mean / abs(b_mean)) * 100.0) if abs(b_mean) > 1e-12 else None

    ci = bootstrap_ci(
        deltas,
        confidence_level=1.0 - alpha,
        n_resamples=n_resamples,
        seed=seed,
    )
    p_val = paired_permutation_test(
        baseline_scores,
        candidate_scores,
        n_resamples=n_resamples,
        seed=seed,
    )
    test_name = "exact_paired_permutation" if n <= 12 else "mc_paired_permutation"
    return ComparisonResult(
        metric=metric,
        baseline_mean=b_mean,
        candidate_mean=c_mean,
        delta=delta_mean,
        relative_delta_pct=rel_pct,
        ci_lower=ci.lower,
        ci_upper=ci.upper,
        p_value=p_val,
        significant=(p_val < alpha),
        test_name=test_name,
        n_pairs=n,
    )
