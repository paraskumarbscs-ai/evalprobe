"""Reference-based generation, LCS ROUGE, chrF, edit similarity, and TF-IDF metrics."""

from __future__ import annotations

import math
import re
import string
from collections import Counter
from typing import Sequence

from evalprobe.errors import MetricInputError

_PUNCT_TABLE = str.maketrans("", "", string.punctuation + "“”‘’—–…")
_ARTICLE_RE = re.compile(r"\b(a|an|the)\b")
_WORD_RE = re.compile(r"\w+")
_SENT_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")


def _coerce_references(references: Sequence[str] | str) -> tuple[str, ...]:
    if isinstance(references, str):
        return (references,)
    refs = tuple(str(r) for r in references)
    if not refs:
        raise MetricInputError("references must contain at least one reference string")
    return refs


def normalize_answer(text: str) -> str:
    """Lowercase, strip punctuation and English articles, and collapse whitespace."""
    lowered = text.lower().translate(_PUNCT_TABLE)
    without_articles = _ARTICLE_RE.sub(" ", lowered)
    return " ".join(without_articles.split())


def word_tokens(text: str, *, normalize: bool = False) -> list[str]:
    """Tokenize text into alphanumeric word tokens (optionally normalized)."""
    if normalize:
        return normalize_answer(text).split()
    return _WORD_RE.findall(text.lower())


def exact_match(
    prediction: str,
    references: Sequence[str] | str,
    *,
    normalize: bool = True,
) -> float:
    """1.0 if prediction matches any reference (after optional SQuAD normalization), else 0.0."""
    refs = _coerce_references(references)
    if normalize:
        norm_pred = normalize_answer(prediction)
        return 1.0 if any(norm_pred == normalize_answer(ref) for ref in refs) else 0.0
    pred_clean = prediction.strip()
    return 1.0 if any(pred_clean == ref.strip() for ref in refs) else 0.0


def _token_overlap_f1(pred_toks: Sequence[str], ref_toks: Sequence[str]) -> float:
    if not pred_toks and not ref_toks:
        return 1.0
    if not pred_toks or not ref_toks:
        return 0.0
    common = Counter(pred_toks) & Counter(ref_toks)
    num_same = sum(common.values())
    if num_same == 0:
        return 0.0
    prec = num_same / len(pred_toks)
    rec = num_same / len(ref_toks)
    return (2.0 * prec * rec) / (prec + rec)


def token_f1(
    prediction: str,
    references: Sequence[str] | str,
    *,
    normalize: bool = True,
) -> float:
    """Maximum token-level F1 across reference strings."""
    refs = _coerce_references(references)
    pred_toks = word_tokens(prediction, normalize=normalize)
    return max(_token_overlap_f1(pred_toks, word_tokens(ref, normalize=normalize)) for ref in refs)


def _extract_ngrams(tokens: Sequence[str], n: int) -> Counter[tuple[str, ...]]:
    if len(tokens) < n:
        return Counter()
    return Counter(tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1))


def _closest_ref_length(pred_len: int, ref_lens: Sequence[int]) -> int:
    return min(ref_lens, key=lambda rl: (abs(rl - pred_len), rl))


def _bleu_from_order_counts(
    clipped_counts: Sequence[int],
    total_counts: Sequence[int],
    pred_len: int,
    closest_ref_len: int,
    *,
    smooth: str,
) -> float:
    if pred_len == 0:
        return 0.0
    order = len(clipped_counts)
    if order == 0:
        return 0.0

    log_prec_sum = 0.0
    for idx, (clipped, total) in enumerate(zip(clipped_counts, total_counts)):
        if total == 0:
            return 0.0
        if clipped == 0:
            if smooth == "none":
                return 0.0
            if smooth == "epsilon":
                prec = 0.1 / total
            elif smooth == "add_one":
                # Laplace smoothing on higher orders (or all orders if idx > 0 / order == 1)
                add = 1.0 if (idx > 0 or order == 1) else 0.1
                prec = (clipped + add) / (total + add)
            else:
                raise MetricInputError(
                    f"smooth must be 'none', 'epsilon', or 'add_one', got {smooth!r}"
                )
        else:
            prec = clipped / total
        log_prec_sum += math.log(prec) / order

    bp = 1.0 if pred_len >= closest_ref_len else math.exp(1.0 - (closest_ref_len / pred_len))
    return bp * math.exp(log_prec_sum)


def bleu_score(
    prediction: str,
    references: Sequence[str] | str,
    *,
    max_order: int = 4,
    smooth: str = "epsilon",
    effective_order: bool = True,
) -> float:
    """Sentence-level multi-reference BLEU-N score with brevity penalty and smoothing."""
    if max_order <= 0:
        raise MetricInputError(f"max_order must be >= 1, got {max_order!r}")
    refs = _coerce_references(references)
    pred_toks = word_tokens(prediction)
    ref_tok_lists = [word_tokens(ref) for ref in refs]
    pred_len = len(pred_toks)
    if pred_len == 0:
        return 1.0 if all(len(rt) == 0 for rt in ref_tok_lists) else 0.0

    active_order = min(max_order, pred_len) if effective_order else max_order
    clipped_counts: list[int] = []
    total_counts: list[int] = []
    for n in range(1, active_order + 1):
        pred_ngrams = _extract_ngrams(pred_toks, n)
        max_ref_ngrams: Counter[tuple[str, ...]] = Counter()
        for rt in ref_tok_lists:
            ref_ng = _extract_ngrams(rt, n)
            for gram, cnt in ref_ng.items():
                if cnt > max_ref_ngrams[gram]:
                    max_ref_ngrams[gram] = cnt
        clipped = sum(min(cnt, max_ref_ngrams[gram]) for gram, cnt in pred_ngrams.items())
        clipped_counts.append(clipped)
        total_counts.append(sum(pred_ngrams.values()))

    closest_ref = _closest_ref_length(pred_len, [len(rt) for rt in ref_tok_lists])
    return _bleu_from_order_counts(
        clipped_counts,
        total_counts,
        pred_len,
        closest_ref,
        smooth=smooth,
    )


def corpus_bleu(
    predictions: Sequence[str],
    references_list: Sequence[Sequence[str] | str],
    *,
    max_order: int = 4,
    smooth: str = "none",
) -> float:
    """Corpus-level multi-reference BLEU score aggregating counts across all segments."""
    if len(predictions) != len(references_list):
        raise MetricInputError("predictions and references_list must have equal length")
    if not predictions:
        raise MetricInputError("predictions cannot be empty")
    if max_order <= 0:
        raise MetricInputError(f"max_order must be >= 1, got {max_order!r}")

    clipped_totals = [0] * max_order
    candidate_totals = [0] * max_order
    total_pred_len = 0
    total_ref_len = 0

    for pred, refs_raw in zip(predictions, references_list):
        refs = _coerce_references(refs_raw)
        pred_toks = word_tokens(pred)
        ref_tok_lists = [word_tokens(r) for r in refs]
        total_pred_len += len(pred_toks)
        total_ref_len += _closest_ref_length(len(pred_toks), [len(rt) for rt in ref_tok_lists])

        for idx, n in enumerate(range(1, max_order + 1)):
            pred_ngrams = _extract_ngrams(pred_toks, n)
            max_ref_ngrams: Counter[tuple[str, ...]] = Counter()
            for rt in ref_tok_lists:
                for gram, cnt in _extract_ngrams(rt, n).items():
                    if cnt > max_ref_ngrams[gram]:
                        max_ref_ngrams[gram] = cnt
            clipped_totals[idx] += sum(
                min(cnt, max_ref_ngrams[gram]) for gram, cnt in pred_ngrams.items()
            )
            candidate_totals[idx] += sum(pred_ngrams.values())

    return _bleu_from_order_counts(
        clipped_totals,
        candidate_totals,
        total_pred_len,
        total_ref_len,
        smooth=smooth,
    )


def _prf_from_overlap(overlap: int, pred_len: int, ref_len: int) -> dict[str, float]:
    if pred_len == 0 and ref_len == 0:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0}
    if pred_len == 0 or ref_len == 0 or overlap == 0:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0}
    prec = overlap / pred_len
    rec = overlap / ref_len
    f1 = (2.0 * prec * rec) / (prec + rec)
    return {"precision": prec, "recall": rec, "f1": f1}


def rouge_n(
    prediction: str,
    references: Sequence[str] | str,
    *,
    n: int = 1,
) -> dict[str, float]:
    """Compute ROUGE-N precision, recall, and F1 (best matching reference by F1)."""
    if n <= 0:
        raise MetricInputError(f"n must be >= 1, got {n!r}")
    refs = _coerce_references(references)
    pred_toks = word_tokens(prediction)
    pred_ng = _extract_ngrams(pred_toks, n)
    pred_total = sum(pred_ng.values())

    best = {"precision": 0.0, "recall": 0.0, "f1": -1.0}
    for ref in refs:
        ref_ng = _extract_ngrams(word_tokens(ref), n)
        ref_total = sum(ref_ng.values())
        overlap = sum((pred_ng & ref_ng).values())
        scores = _prf_from_overlap(overlap, pred_total, ref_total)
        if scores["f1"] > best["f1"]:
            best = scores
    return best


def _lcs_length(seq_a: Sequence[str], seq_b: Sequence[str]) -> int:
    if len(seq_a) < len(seq_b):
        seq_a, seq_b = seq_b, seq_a
    if not seq_b:
        return 0
    prev = [0] * (len(seq_b) + 1)
    for tok_a in seq_a:
        curr = [0] * (len(seq_b) + 1)
        for j, tok_b in enumerate(seq_b, start=1):
            if tok_a == tok_b:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    return prev[-1]


def _lcs_matched_ref_indices(ref_toks: Sequence[str], pred_toks: Sequence[str]) -> set[int]:
    """Return indices in ref_toks matched by one LCS with pred_toks."""
    m = len(ref_toks)
    n = len(pred_toks)
    if m == 0 or n == 0:
        return set()
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(1, m + 1):
        row = dp[i]
        prev_row = dp[i - 1]
        r_tok = ref_toks[i - 1]
        for j in range(1, n + 1):
            if r_tok == pred_toks[j - 1]:
                row[j] = prev_row[j - 1] + 1
            else:
                row[j] = prev_row[j] if prev_row[j] >= row[j - 1] else row[j - 1]

    matched: set[int] = set()
    i, j = m, n
    while i > 0 and j > 0:
        if ref_toks[i - 1] == pred_toks[j - 1]:
            matched.add(i - 1)
            i -= 1
            j -= 1
        elif dp[i - 1][j] >= dp[i][j - 1]:
            i -= 1
        else:
            j -= 1
    return matched


def rouge_l(
    prediction: str,
    references: Sequence[str] | str,
) -> dict[str, float]:
    """Compute token-level Longest Common Subsequence ROUGE-L precision, recall, and F1."""
    refs = _coerce_references(references)
    pred_toks = word_tokens(prediction)
    best = {"precision": 0.0, "recall": 0.0, "f1": -1.0}
    for ref in refs:
        ref_toks = word_tokens(ref)
        lcs = _lcs_length(pred_toks, ref_toks)
        scores = _prf_from_overlap(lcs, len(pred_toks), len(ref_toks))
        if scores["f1"] > best["f1"]:
            best = scores
    return best


def _split_sentences_tokens(text: str) -> list[list[str]]:
    raw_sents = [s.strip() for s in _SENT_SPLIT_RE.split(text.strip()) if s.strip()]
    return [word_tokens(s) for s in raw_sents if word_tokens(s)]


def rouge_lsum(
    prediction: str,
    references: Sequence[str] | str,
) -> dict[str, float]:
    """Compute summary-level ROUGE-Lsum using union-LCS across sentences (Lin 2004)."""
    refs = _coerce_references(references)
    pred_sents = _split_sentences_tokens(prediction)
    pred_total = sum(len(s) for s in pred_sents)

    best = {"precision": 0.0, "recall": 0.0, "f1": -1.0}
    for ref in refs:
        ref_sents = _split_sentences_tokens(ref)
        ref_total = sum(len(s) for s in ref_sents)
        union_hits = 0
        for ref_sent in ref_sents:
            matched_indices: set[int] = set()
            for pred_sent in pred_sents:
                matched_indices.update(_lcs_matched_ref_indices(ref_sent, pred_sent))
            union_hits += len(matched_indices)
        scores = _prf_from_overlap(union_hits, pred_total, ref_total)
        if scores["f1"] > best["f1"]:
            best = scores
    return best


def _char_ngrams(compact_text: str, n: int) -> Counter[str]:
    if len(compact_text) < n:
        return Counter()
    return Counter(compact_text[i : i + n] for i in range(len(compact_text) - n + 1))


def chrf_score(
    prediction: str,
    references: Sequence[str] | str,
    *,
    char_order: int = 6,
    beta: float = 2.0,
) -> float:
    """Character n-gram F-beta score (chrF) over whitespace-stripped strings."""
    if char_order <= 0:
        raise MetricInputError(f"char_order must be >= 1, got {char_order!r}")
    if beta <= 0.0:
        raise MetricInputError(f"beta must be > 0, got {beta!r}")
    refs = _coerce_references(references)
    pred_compact = "".join(prediction.split())

    best_score = 0.0
    for ref in refs:
        ref_compact = "".join(ref.split())
        if not pred_compact and not ref_compact:
            return 1.0
        if not pred_compact or not ref_compact:
            continue
        precisions: list[float] = []
        recalls: list[float] = []
        for n in range(1, char_order + 1):
            p_ng = _char_ngrams(pred_compact, n)
            r_ng = _char_ngrams(ref_compact, n)
            p_total = sum(p_ng.values())
            r_total = sum(r_ng.values())
            if p_total == 0 and r_total == 0:
                continue
            overlap = sum((p_ng & r_ng).values())
            precisions.append(overlap / p_total if p_total > 0 else 0.0)
            recalls.append(overlap / r_total if r_total > 0 else 0.0)
        if not precisions:
            continue
        avg_p = sum(precisions) / len(precisions)
        avg_r = sum(recalls) / len(recalls)
        if avg_p == 0.0 and avg_r == 0.0:
            continue
        b2 = beta * beta
        f_beta = ((1.0 + b2) * avg_p * avg_r) / (b2 * avg_p + avg_r)
        if f_beta > best_score:
            best_score = f_beta
    return best_score


def levenshtein_distance(a: str, b: str) -> int:
    """Exact Wagner-Fischer Levenshtein edit distance in O(min(|a|, |b|)) space."""
    if len(a) < len(b):
        a, b = b, a
    if not b:
        return len(a)
    prev = list(range(len(b) + 1))
    for i, ch_a in enumerate(a, start=1):
        curr = [i] + [0] * len(b)
        for j, ch_b in enumerate(b, start=1):
            cost = 0 if ch_a == ch_b else 1
            curr[j] = min(
                prev[j] + 1,      # deletion
                curr[j - 1] + 1,  # insertion
                prev[j - 1] + cost,  # substitution
            )
        prev = curr
    return prev[-1]


def edit_similarity(prediction: str, references: Sequence[str] | str) -> float:
    """Normalized 1 - Levenshtein/max_len similarity (best across references)."""
    refs = _coerce_references(references)
    best = 0.0
    for ref in refs:
        max_len = max(len(prediction), len(ref))
        if max_len == 0:
            return 1.0
        sim = 1.0 - (levenshtein_distance(prediction, ref) / max_len)
        if sim > best:
            best = sim
    return best


def _tfidf_vector(tokens: Sequence[str], idf: dict[str, float]) -> dict[str, float]:
    counts = Counter(tokens)
    return {
        term: (1.0 + math.log(cnt)) * idf.get(term, 1.0)
        for term, cnt in counts.items()
    }


def _cosine(vec_a: dict[str, float], vec_b: dict[str, float]) -> float:
    if not vec_a or not vec_b:
        return 0.0
    norm_a = math.sqrt(sum(v * v for v in vec_a.values()))
    norm_b = math.sqrt(sum(v * v for v in vec_b.values()))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    if len(vec_a) > len(vec_b):
        vec_a, vec_b = vec_b, vec_a
    dot = sum(val * vec_b[term] for term, val in vec_a.items() if term in vec_b)
    return min(1.0, max(0.0, dot / (norm_a * norm_b)))


def tfidf_cosine_batch(
    predictions: Sequence[str],
    references_list: Sequence[Sequence[str] | str],
) -> list[float]:
    """Compute corpus-IDF weighted cosine similarity for each prediction against best reference."""
    if len(predictions) != len(references_list):
        raise MetricInputError("predictions and references_list must have equal length")
    if not predictions:
        return []

    pred_tok_list = [word_tokens(p) for p in predictions]
    ref_tok_groups = [[word_tokens(r) for r in _coerce_references(rs)] for rs in references_list]

    all_docs: list[list[str]] = list(pred_tok_list)
    for group in ref_tok_groups:
        all_docs.extend(group)
    n_docs = len(all_docs)
    df: Counter[str] = Counter()
    for doc in all_docs:
        df.update(set(doc))
    idf = {term: math.log((n_docs + 1.0) / (freq + 1.0)) + 1.0 for term, freq in df.items()}

    similarities: list[float] = []
    for p_toks, r_group in zip(pred_tok_list, ref_tok_groups):
        p_vec = _tfidf_vector(p_toks, idf)
        if not p_toks and any(not rt for rt in r_group):
            similarities.append(1.0)
            continue
        best = max(_cosine(p_vec, _tfidf_vector(rt, idf)) for rt in r_group)
        similarities.append(best)
    return similarities


def distinct_n(texts: Sequence[str], *, n: int = 1) -> float:
    """Lexical diversity metric: unique n-grams divided by total n-grams across texts."""
    if n <= 0:
        raise MetricInputError(f"n must be >= 1, got {n!r}")
    unique_grams: set[tuple[str, ...]] = set()
    total_grams = 0
    for text in texts:
        toks = word_tokens(text)
        grams = _extract_ngrams(toks, n)
        unique_grams.update(grams.keys())
        total_grams += sum(grams.values())
    if total_grams == 0:
        return 0.0
    return len(unique_grams) / total_grams
