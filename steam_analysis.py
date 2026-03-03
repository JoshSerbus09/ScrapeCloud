#!/usr/bin/env python3
"""Sentiment and element analysis for Steam review word-count data.

Operates entirely on the pre-aggregated Counter dicts produced by the pipeline
(no raw review text). All functions are pure / stateless so they can be called
from GUI threads without side effects.

Key concepts
------------
- **Element**: a unigram or bigram that survives stopword filtering.
- **Liked elements**: high-frequency terms in positive-sentiment buckets.
- **Disliked elements**: high-frequency terms in negative-sentiment buckets.
- **Distinctive terms**: terms that stand out for a genre combo vs. a baseline
  computed from all games in the corpus (TF-IDF-like weighting).
- **Positive lift**: how much more a term appears in positive vs. negative reviews.
"""

import math
from collections import Counter
from dataclasses import dataclass, field

from steam_pipeline import _expand_with_stems, _stem

# ---------------------------------------------------------------------------
# Sentiment groupings
# ---------------------------------------------------------------------------

POSITIVE_SENTIMENTS = {
    "overwhelmingly_positive",
    "very_positive",
    "mostly_positive",
}
NEGATIVE_SENTIMENTS = {
    "overwhelmingly_negative",
    "very_negative",
    "mostly_negative",
}
# "mixed" is intentionally excluded from both poles for the lift calculation.

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------


@dataclass
class ElementScore:
    term: str
    positive_count: int
    negative_count: int
    total_count: int
    lift: float          # log-ratio: positive vs negative frequency
    tfidf: float         # distinctiveness vs corpus baseline
    is_bigram: bool


@dataclass
class AnalysisResult:
    """Structured output of run_analysis()."""
    liked: list[ElementScore]          # top positive-lift terms
    disliked: list[ElementScore]       # top negative-lift terms
    distinctive_positive: list[ElementScore]   # TF-IDF-weighted liked
    distinctive_negative: list[ElementScore]   # TF-IDF-weighted disliked
    all_scores: list[ElementScore]     # full untruncated scored list (for panel rendering)
    # Per-sentiment token totals for display
    sentiment_totals: dict[str, int]   # {sentiment: total_token_count}
    total_reviews: int


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _merge_by_polarity(
    buckets: dict[str, Counter],
    bigrams: dict[str, Counter],
) -> tuple[Counter, Counter]:
    """Merge sentiment buckets into (positive_counter, negative_counter)."""
    pos: Counter = Counter()
    neg: Counter = Counter()
    for s, c in buckets.items():
        if s in POSITIVE_SENTIMENTS:
            pos.update(c)
        elif s in NEGATIVE_SENTIMENTS:
            neg.update(c)
    for s, c in bigrams.items():
        if s in POSITIVE_SENTIMENTS:
            pos.update(c)
        elif s in NEGATIVE_SENTIMENTS:
            neg.update(c)
    return pos, neg


def _build_corpus_df(
    all_game_buckets: dict[str, dict[str, Counter]],
    all_game_bigrams: dict[str, dict[str, Counter]],
) -> Counter:
    """Document frequency: how many games contain each term (at least once)."""
    df: Counter = Counter()
    for game, buckets in all_game_buckets.items():
        game_terms: set[str] = set()
        for c in buckets.values():
            game_terms.update(c.keys())
        for s, c in all_game_bigrams.get(game, {}).items():
            game_terms.update(c.keys())
        df.update(game_terms)
    return df


def _smooth_log_ratio(pos_freq: float, neg_freq: float, alpha: float = 0.5) -> float:
    """Log-ratio of positive vs negative frequency, Laplace-smoothed."""
    return math.log((pos_freq + alpha) / (neg_freq + alpha))


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def run_analysis(
    game_review_counts: dict[str, int],
    game_buckets: dict[str, dict[str, Counter]],
    game_bigrams: dict[str, dict[str, Counter]],
    top_n: int = 20,
    extra_stopwords: set[str] | None = None,
) -> AnalysisResult:
    """Produce liked/disliked/distinctive element lists from aggregated data.

    Parameters
    ----------
    game_review_counts  {game_name: review_count}
    game_buckets        {game_name: {sentiment: unigram_Counter}}
    game_bigrams        {game_name: {sentiment: bigram_Counter}}
    top_n               how many terms to return in each list
    """
    total_reviews = sum(game_review_counts.values())
    n_games = len(game_review_counts)

    # Corpus document frequency for IDF
    df = _build_corpus_df(game_buckets, game_bigrams)
    idf: dict[str, float] = {
        term: math.log((n_games + 1) / (count + 1))
        for term, count in df.items()
    }

    # Aggregate across all games
    corpus_pos: Counter = Counter()
    corpus_neg: Counter = Counter()
    for game in game_buckets:
        p, n = _merge_by_polarity(
            game_buckets[game],
            game_bigrams.get(game, {}),
        )
        corpus_pos.update(p)
        corpus_neg.update(n)

    pos_total = sum(corpus_pos.values()) or 1
    neg_total = sum(corpus_neg.values()) or 1

    # Build ElementScore for every term that appears in at least one pole
    all_terms = set(corpus_pos.keys()) | set(corpus_neg.keys())
    if extra_stopwords:
        # Expand to cover inflectional variants (loved, loving, etc.)
        blocked_unigrams = _expand_with_stems(extra_stopwords, {t for t in all_terms if " " not in t})
        blocked_stems = {_stem(w) for w in blocked_unigrams}
        # Remove any term (unigram or bigram) whose stem — or any component word's stem — is blocked
        all_terms = {
            t for t in all_terms
            if not any(_stem(w) in blocked_stems for w in t.split())
        }
    scores: list[ElementScore] = []

    for term in all_terms:
        p_count = corpus_pos[term]
        n_count = corpus_neg[term]
        total = p_count + n_count
        if total < 3:               # ignore noise
            continue

        p_freq = p_count / pos_total
        n_freq = n_count / neg_total
        lift = _smooth_log_ratio(p_freq, n_freq)

        # TF-IDF: use the dominant-polarity frequency as TF
        tf = max(p_freq, n_freq)
        tfidf_val = tf * idf.get(term, 0.0)

        scores.append(ElementScore(
            term=term,
            positive_count=p_count,
            negative_count=n_count,
            total_count=total,
            lift=lift,
            tfidf=tfidf_val,
            is_bigram=" " in term,
        ))

    # Liked: highest positive lift (pos >> neg), min positive presence
    liked = sorted(
        [s for s in scores if s.positive_count >= 5],
        key=lambda s: s.lift,
        reverse=True,
    )[:top_n]

    # Disliked: lowest lift (neg >> pos), min negative presence
    disliked = sorted(
        [s for s in scores if s.negative_count >= 5],
        key=lambda s: s.lift,
    )[:top_n]

    # Distinctive positive: TF-IDF weighted, only from positive-dominant terms
    distinctive_positive = sorted(
        [s for s in scores if s.lift > 0 and s.positive_count >= 5],
        key=lambda s: s.tfidf * s.lift,
        reverse=True,
    )[:top_n]

    # Distinctive negative: TF-IDF weighted, only from negative-dominant terms
    distinctive_negative = sorted(
        [s for s in scores if s.lift < 0 and s.negative_count >= 5],
        key=lambda s: s.tfidf * abs(s.lift),
        reverse=True,
    )[:top_n]

    # Per-sentiment token totals (for display proportions)
    sentiment_totals: dict[str, int] = {}
    for game, buckets in game_buckets.items():
        for s, c in buckets.items():
            sentiment_totals[s] = sentiment_totals.get(s, 0) + sum(c.values())

    return AnalysisResult(
        liked=liked,
        disliked=disliked,
        distinctive_positive=distinctive_positive,
        distinctive_negative=distinctive_negative,
        all_scores=scores,
        sentiment_totals=sentiment_totals,
        total_reviews=total_reviews,
    )


def format_analysis_text(result: AnalysisResult, genres: list[str]) -> str:
    """Render an AnalysisResult as a readable text report for the GUI log."""
    lines: list[str] = []

    genre_str = ", ".join(genres) if genres else "All"
    lines.append(f"=== Element Analysis: {genre_str} ===")
    lines.append(f"Total reviews: {result.total_reviews:,}")
    lines.append("")

    def _fmt_list(items: list[ElementScore], label: str) -> None:
        lines.append(f"--- {label} ---")
        for s in items:
            kind = "phrase" if s.is_bigram else "word"
            lines.append(
                f"  {s.term:<30}  +{s.positive_count:>5} / -{s.negative_count:<5}  "
                f"lift={s.lift:+.2f}  [{kind}]"
            )
        lines.append("")

    _fmt_list(result.liked, "What players LIKE (positive-dominant elements)")
    _fmt_list(result.disliked, "What players DISLIKE (negative-dominant elements)")
    _fmt_list(result.distinctive_positive, "Most DISTINCTIVE positive elements")
    _fmt_list(result.distinctive_negative, "Most DISTINCTIVE negative elements")

    return "\n".join(lines)
