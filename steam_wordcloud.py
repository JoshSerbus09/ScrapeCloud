#!/usr/bin/env python3
"""Step 4: Generate sentiment-grouped word clouds from normalized Steam reviews."""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

import matplotlib.pyplot as plt
from wordcloud import WordCloud

# Ordered from most positive to most negative
SENTIMENT_ORDER: list[str] = [
    "overwhelmingly_positive",
    "very_positive",
    "mostly_positive",
    "mixed",
    "mostly_negative",
    "very_negative",
    "overwhelmingly_negative",
]

SENTIMENT_DISPLAY: dict[str, str] = {
    "overwhelmingly_positive": "Overwhelmingly Positive",
    "very_positive": "Very Positive",
    "mostly_positive": "Mostly Positive",
    "mixed": "Mixed",
    "mostly_negative": "Mostly Negative",
    "very_negative": "Very Negative",
    "overwhelmingly_negative": "Overwhelmingly Negative",
}

# Matplotlib colormap per sentiment tier
SENTIMENT_COLORMAP: dict[str, str] = {
    "overwhelmingly_positive": "YlGn",
    "very_positive": "Greens",
    "mostly_positive": "BuGn",
    "mixed": "Oranges",
    "mostly_negative": "OrRd",
    "very_negative": "Reds",
    "overwhelmingly_negative": "RdPu",
}

MIN_UNIQUE_TOKENS = 10
WORDCLOUD_WIDTH = 1600
WORDCLOUD_HEIGHT = 900
WORDCLOUD_DPI = 150
WORDCLOUD_MAX_WORDS = 200
ALL_SENTIMENT_COLORMAP = "Blues"


def build_word_counts(reviews: list[dict]) -> Counter:
    """Aggregate token lists from all reviews into a word frequency Counter."""
    counts: Counter = Counter()
    for review in reviews:
        tokens = review.get("tokens", [])
        if isinstance(tokens, list):
            counts.update(tokens)
    return counts


def generate_wordcloud(
    word_counts: Counter,
    title: str,
    review_count: int,
    output_path: Path,
    colormap: str,
) -> str | None:
    """
    Render a word cloud and save as PNG.
    Returns the output file path, or None if skipped.
    """
    if len(word_counts) < MIN_UNIQUE_TOKENS:
        print(f"  [skip] {title}: only {len(word_counts)} unique tokens (min {MIN_UNIQUE_TOKENS})")
        return None

    wc = WordCloud(
        width=WORDCLOUD_WIDTH,
        height=WORDCLOUD_HEIGHT,
        max_words=WORDCLOUD_MAX_WORDS,
        background_color="white",
        colormap=colormap,
        stopwords=set(),  # pre-cleaned in normalize step
        prefer_horizontal=0.85,
        collocations=False,
    ).generate_from_frequencies(word_counts)

    fig, ax = plt.subplots(figsize=(WORDCLOUD_WIDTH / 100, WORDCLOUD_HEIGHT / 100), dpi=100)
    ax.imshow(wc, interpolation="bilinear")
    ax.axis("off")
    ax.set_title(
        f"{title}  —  {review_count:,} reviews",
        fontsize=18,
        fontweight="bold",
        pad=14,
    )
    fig.tight_layout(pad=0.5)

    fig.savefig(output_path, dpi=WORDCLOUD_DPI, bbox_inches="tight")
    plt.close(fig)

    return str(output_path)


def print_summary(
    buckets: dict[str, list[dict]],
    word_counts: dict[str, Counter],
    output_paths: dict[str, str | None],
) -> None:
    """Print a summary table of review counts and top words per sentiment tier."""
    total = sum(len(v) for v in buckets.values())

    print(f"\n{'Sentiment':<30} {'Reviews':>8}  {'%':>6}  Top 10 Words")
    print("-" * 90)

    for sentiment in SENTIMENT_ORDER:
        reviews = buckets.get(sentiment, [])
        counts = word_counts.get(sentiment, Counter())
        n = len(reviews)
        pct = f"{n / total * 100:.1f}%" if total > 0 else "—"
        top_words = ", ".join(w for w, _ in counts.most_common(10)) or "—"
        status = "" if output_paths.get(sentiment) else "  [skipped]"
        display = SENTIMENT_DISPLAY.get(sentiment, sentiment)
        print(f"  {display:<28} {n:>8}  {pct:>6}  {top_words}{status}")

    print("-" * 90)
    print(f"  {'Total':<28} {total:>8}")

    print("\nOutput files:")
    all_path = output_paths.get("all")
    if all_path:
        print(f"  {all_path}  [all sentiments]")
    for sentiment in SENTIMENT_ORDER:
        path = output_paths.get(sentiment)
        if path:
            print(f"  {path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Generate word clouds from normalized Steam reviews grouped by sentiment."
    )
    parser.add_argument(
        "--input",
        default="data/reviews_clean.json",
        help="Path to normalized reviews JSON (default: data/reviews_clean.json)",
    )
    parser.add_argument(
        "--output-dir",
        default="output",
        help="Directory to save PNG word clouds (default: output/)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_path = Path(args.input)
    output_dir = Path(args.output_dir)

    if not input_path.exists():
        print(f"[error] Input file not found: {input_path}", file=sys.stderr)
        sys.exit(1)

    print(f"Loading reviews from {input_path}...")
    reviews = json.loads(input_path.read_text(encoding="utf-8"))
    print(f"  {len(reviews)} reviews loaded")

    # Group reviews by sentiment
    buckets: dict[str, list[dict]] = {s: [] for s in SENTIMENT_ORDER}
    for review in reviews:
        sentiment = review.get("sentiment", "")
        if sentiment in buckets:
            buckets[sentiment].append(review)
        else:
            print(f"  [warning] Unknown sentiment '{sentiment}' — skipping", file=sys.stderr)

    output_dir.mkdir(parents=True, exist_ok=True)

    word_counts: dict[str, Counter] = {}
    output_paths: dict[str, str | None] = {}

    print("\nGenerating word clouds...")

    # All-sentiment combined cloud
    all_counts = build_word_counts(reviews)
    print(f"  All sentiments: {len(reviews)} reviews, {len(all_counts)} unique tokens")
    output_paths["all"] = generate_wordcloud(
        all_counts,
        "All Reviews",
        len(reviews),
        output_dir / "wordcloud_all.png",
        ALL_SENTIMENT_COLORMAP,
    )

    for sentiment in SENTIMENT_ORDER:
        group = buckets[sentiment]
        if not group:
            output_paths[sentiment] = None
            word_counts[sentiment] = Counter()
            continue

        counts = build_word_counts(group)
        word_counts[sentiment] = counts

        display = SENTIMENT_DISPLAY.get(sentiment, sentiment)
        print(f"  {display}: {len(group)} reviews, {len(counts)} unique tokens")

        path = generate_wordcloud(
            counts,
            display,
            len(group),
            output_dir / f"wordcloud_{sentiment}.png",
            SENTIMENT_COLORMAP[sentiment],
        )
        output_paths[sentiment] = path

    print_summary(buckets, word_counts, output_paths)


if __name__ == "__main__":
    main()
