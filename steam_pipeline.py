#!/usr/bin/env python3
"""Combined pipeline: scrape Steam reviews, normalize, and generate word clouds."""

import argparse
import asyncio
import json
import re
import sys
import time
from collections import Counter
from pathlib import Path

import aiohttp
import matplotlib.pyplot as plt
from wordcloud import WordCloud

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
RAW_PATH = DATA_DIR / "reviews_raw.json"
CLEAN_PATH = DATA_DIR / "reviews_clean.json"
GAME_CACHE_DIR = DATA_DIR / "game_cache"

RAW_MAX_AGE_SECONDS = 86_400  # 1 day


# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------

STEAMSPY_BASE = "https://steamspy.com/api.php"
REVIEWS_URL = "https://store.steampowered.com/appreviews/{appid}"

CONCURRENCY = 5
REQUEST_INTERVAL = 1.0


class RateLimiter:
    def __init__(self, interval: float = REQUEST_INTERVAL) -> None:
        self._interval = interval
        self._lock = asyncio.Lock()
        self._last = 0.0

    async def acquire(self) -> None:
        async with self._lock:
            now = time.monotonic()
            wait = self._interval - (now - self._last)
            if wait > 0:
                await asyncio.sleep(wait)
            self._last = time.monotonic()


async def get_json(
    session: aiohttp.ClientSession,
    url: str,
    params: dict,
    rate_limiter: RateLimiter,
    retries: int = 3,
) -> dict | None:
    for attempt in range(retries):
        await rate_limiter.acquire()
        try:
            async with session.get(url, params=params, timeout=aiohttp.ClientTimeout(total=30)) as resp:
                if resp.status == 429:
                    backoff = 2 ** (attempt + 1)
                    retry_after = int(resp.headers.get("Retry-After", backoff))
                    print(f"  [429] rate limited — waiting {retry_after}s", file=sys.stderr)
                    await asyncio.sleep(retry_after)
                    continue
                if resp.status >= 500:
                    backoff = 2 ** (attempt + 1)
                    print(f"  [5xx] server error {resp.status} — retry in {backoff}s", file=sys.stderr)
                    await asyncio.sleep(backoff)
                    continue
                resp.raise_for_status()
                return await resp.json(content_type=None)
        except (aiohttp.ClientError, asyncio.TimeoutError) as e:
            backoff = 2 ** (attempt + 1)
            print(f"  [error] {e} — retry in {backoff}s", file=sys.stderr)
            await asyncio.sleep(backoff)
    return None


async def get_appids_for_genre(
    session: aiohttp.ClientSession,
    genre: str,
    rate_limiter: RateLimiter,
) -> list[dict]:
    for request_type in ("genre", "tag"):
        data = await get_json(
            session,
            STEAMSPY_BASE,
            {"request": request_type, request_type: genre},
            rate_limiter,
        )
        if data and isinstance(data, dict) and data:
            return [
                {"appid": int(appid), "name": info.get("name", f"App {appid}")}
                for appid, info in data.items()
                if appid.isdigit()
            ]
    print(f"  [warning] No games found for '{genre}'", file=sys.stderr)
    return []


def _game_cache_path(appid: int) -> Path:
    return GAME_CACHE_DIR / f"{appid}.json"


def _load_game_cache(appid: int) -> list[dict] | None:
    p = _game_cache_path(appid)
    if p.exists():
        try:
            return json.loads(p.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            return None
    return None


def _save_game_cache(appid: int, reviews: list[dict]) -> None:
    GAME_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    _game_cache_path(appid).write_text(
        json.dumps(reviews, ensure_ascii=False), encoding="utf-8"
    )


async def fetch_reviews_for_game(
    session: aiohttp.ClientSession,
    appid: int,
    game_name: str,
    target_count: int,
    rate_limiter: RateLimiter,
) -> list[dict]:
    cached = _load_game_cache(appid)
    if cached is not None:
        print(f"  [{game_name}] loaded {len(cached)} reviews from cache")
        return cached

    url = REVIEWS_URL.format(appid=appid)
    base_params = {
        "json": 1,
        "filter": "all",
        "language": "english",
        "num_per_page": 100,
        "purchase_type": "all",
    }

    collected: list[dict] = []
    cursor = "*"
    seen_cursors: set[str] = set()

    while len(collected) < target_count:
        params = {**base_params, "cursor": cursor}
        data = await get_json(session, url, params, rate_limiter)

        if not data or data.get("success") != 1:
            print(f"  [warning] Failed to fetch reviews for {game_name} (appid={appid})", file=sys.stderr)
            break

        reviews = data.get("reviews", [])
        if not reviews:
            break

        next_cursor = data.get("cursor", "")
        if next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

        query_summary = data.get("query_summary", {})
        game_review_score_desc = query_summary.get("review_score_desc", "")

        remaining = target_count - len(collected)
        for review in reviews[:remaining]:
            collected.append({
                "appid": appid,
                "game_name": game_name,
                "game_review_score_desc": game_review_score_desc,
                "review": review.get("review", ""),
                "voted_up": review.get("voted_up", False),
                "weighted_vote_score": review.get("weighted_vote_score", "0"),
                "votes_up": review.get("votes_up", 0),
                "timestamp_created": review.get("timestamp_created", 0),
                "playtime_forever": review.get("author", {}).get("playtime_forever", 0),
            })

        if len(collected) >= target_count:
            break

    print(f"  [{game_name}] fetched {len(collected)} reviews")
    if collected:
        _save_game_cache(appid, collected)
    return collected


async def run_fetch_games(
    genres: list[str],
    max_games: int,
) -> list[dict]:
    """Query SteamSpy for games matching the given genres. Returns list of {appid, name} dicts."""
    rate_limiter = RateLimiter()
    connector = aiohttp.TCPConnector(limit=CONCURRENCY, ssl=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        print(f"Searching SteamSpy for genres: {', '.join(genres)}")
        genre_results = await asyncio.gather(
            *[get_appids_for_genre(session, g, rate_limiter) for g in genres]
        )

    seen: set[int] = set()
    all_games: list[dict] = []
    for game_list in genre_results:
        for game in game_list:
            if game["appid"] not in seen:
                seen.add(game["appid"])
                all_games.append(game)

    if not all_games:
        raise ValueError("No games found for any of the specified genres.")

    all_games = all_games[:max_games]
    print(f"Found {len(all_games)} unique games (capped at {max_games}).")
    return all_games


async def run_fetch_reviews(
    games: list[dict],
    reviews_per_game: int,
) -> tuple[list[dict], list[str]]:
    """Fetch reviews for a list of games and save to RAW_PATH. Returns (reviews, game_names)."""
    semaphore = asyncio.Semaphore(CONCURRENCY)
    rate_limiter = RateLimiter()

    connector = aiohttp.TCPConnector(limit=CONCURRENCY, ssl=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        print(f"Fetching reviews for {len(games)} games…")

        async def fetch_with_semaphore(game: dict) -> list[dict]:
            async with semaphore:
                return await fetch_reviews_for_game(
                    session,
                    game["appid"],
                    game["name"],
                    reviews_per_game,
                    rate_limiter,
                )

        results = await asyncio.gather(*[fetch_with_semaphore(g) for g in games])

    all_reviews: list[dict] = [r for batch in results for r in batch]
    game_names: list[str] = [g["name"] for g in games]

    RAW_PATH.parent.mkdir(parents=True, exist_ok=True)
    RAW_PATH.write_text(json.dumps(all_reviews, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nTotal reviews collected: {len(all_reviews)}")
    print(f"Saved to {RAW_PATH}")
    return all_reviews, game_names


async def run_scraper(
    genres: list[str],
    max_games: int,
    reviews_per_game: int,
) -> tuple[list[dict], list[str]]:
    """Convenience wrapper: fetch games then reviews. Returns (reviews, game_names)."""
    games = await run_fetch_games(genres, max_games)
    return await run_fetch_reviews(games, reviews_per_game)


def raw_data_is_fresh() -> bool:
    """Return True if RAW_PATH exists and was modified within the last day."""
    if not RAW_PATH.exists():
        return False
    age = time.time() - RAW_PATH.stat().st_mtime
    return age < RAW_MAX_AGE_SECONDS


# ---------------------------------------------------------------------------
# Normalizer
# ---------------------------------------------------------------------------

# fmt: off
STOPWORDS: set[str] = {
    "the", "and", "for", "that", "this", "with", "you", "are", "was",
    "but", "not", "have", "had", "has", "its", "they", "from", "been",
    "will", "would", "could", "should", "there", "their", "what", "when",
    "your", "all", "out", "about", "who", "more", "into", "than", "then",
    "some", "her", "him", "his", "she", "they", "them", "which", "were",
    "our", "any", "may", "can", "did", "how", "now", "way", "off",
    "too", "use", "each", "other", "see", "after", "before", "over",
    "under", "where", "while", "only", "own", "same", "few", "both",
    "through", "during", "between", "down", "here", "those", "just",
    "because", "against", "without", "does", "doing", "being", "every",
    "most", "these", "until", "above", "below", "having", "put", "say",
    "said", "take", "come", "came", "give", "gave", "find", "keep",
    "let", "seem", "show", "set", "long", "large", "hand", "high",
    "place", "old", "small", "large", "next", "never", "such", "man",
    "men", "world", "life", "might", "again", "upon", "three", "four",
    "five", "also", "back", "even", "still", "around", "another",
    "move", "right", "left", "side", "else", "something", "nothing",
    "anything", "everything", "though", "although", "always", "since",
    "however", "either", "nor", "neither", "whether",
    "game", "games", "play", "played", "playing", "player", "players",
    "steam", "review", "reviews", "hours", "hour", "time", "fun",
    "good", "bad", "really", "like", "get", "got", "one", "make",
    "made", "much", "very", "feel", "lot", "little", "better", "want",
    "think", "know", "well", "great", "best", "new", "need", "go",
    "going", "able", "buy", "bought", "worth", "price", "recommend",
    "recommended", "definitely", "overall", "experience", "pretty",
    "quite", "actually", "honestly", "personally", "basically", "totally",
}
# fmt: on

SENTIMENT_TIERS: list[tuple[bool, float, float, str]] = [
    (True,  0.85, 1.01, "overwhelmingly_positive"),
    (True,  0.70, 0.85, "very_positive"),
    (True,  0.55, 0.70, "mostly_positive"),
    (True,  0.00, 0.55, "mixed"),
    (False, 0.00, 0.16, "overwhelmingly_negative"),
    (False, 0.00, 0.31, "very_negative"),
    (False, 0.00, 1.01, "mostly_negative"),
]


def assign_sentiment(voted_up: bool, score_raw: str | float) -> str:
    try:
        score = float(score_raw)
    except (ValueError, TypeError):
        score = 0.5

    for tier_up, tier_min, tier_max, label in SENTIMENT_TIERS:
        if voted_up == tier_up and tier_min <= score < tier_max:
            return label

    return "mostly_positive" if voted_up else "mostly_negative"


def clean_text(text: str) -> list[str]:
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = text.lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return [tok for tok in text.split() if len(tok) >= 3 and tok not in STOPWORDS]


def run_normalizer(raw: list[dict]) -> list[dict]:
    """Normalize raw reviews, save to CLEAN_PATH, return cleaned list."""
    cleaned: list[dict] = []
    skipped = 0

    for review in raw:
        text = review.get("review", "") or ""
        if len(text.strip()) < 10:
            skipped += 1
            continue

        tokens = clean_text(text)
        if not tokens:
            skipped += 1
            continue

        cleaned.append({
            "appid": review.get("appid"),
            "game_name": review.get("game_name", ""),
            "game_review_score_desc": review.get("game_review_score_desc", ""),
            "sentiment": assign_sentiment(
                voted_up=bool(review.get("voted_up", False)),
                score_raw=review.get("weighted_vote_score", "0"),
            ),
            "tokens": tokens,
            "voted_up": bool(review.get("voted_up", False)),
            "weighted_vote_score": float(review.get("weighted_vote_score", 0) or 0),
            "playtime_forever": review.get("playtime_forever", 0),
        })

    CLEAN_PATH.parent.mkdir(parents=True, exist_ok=True)
    CLEAN_PATH.write_text(json.dumps(cleaned, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"  {len(cleaned)} reviews kept, {skipped} skipped (too short or empty)")
    print(f"  Saved to {CLEAN_PATH}")
    return cleaned


# ---------------------------------------------------------------------------
# Word cloud generator
# ---------------------------------------------------------------------------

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
    subtitle: str = "",
) -> str | None:
    if len(word_counts) < MIN_UNIQUE_TOKENS:
        print(f"  [skip] {title}: only {len(word_counts)} unique tokens (min {MIN_UNIQUE_TOKENS})")
        return None

    wc = WordCloud(
        width=WORDCLOUD_WIDTH,
        height=WORDCLOUD_HEIGHT,
        max_words=WORDCLOUD_MAX_WORDS,
        background_color="white",
        colormap=colormap,
        stopwords=set(),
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
        pad=4 if subtitle else 14,
    )
    if subtitle:
        ax.text(
            0.5, 1.01, subtitle,
            transform=ax.transAxes,
            ha="center", va="bottom",
            fontsize=11, color="#888888",
        )
    fig.tight_layout(pad=0.5)

    fig.savefig(output_path, dpi=WORDCLOUD_DPI, bbox_inches="tight")
    plt.close(fig)
    return str(output_path)


def run_wordclouds(
    reviews: list[dict],
    genres: list[str] | None = None,
    game_names: list[str] | None = None,
) -> Path:
    """Generate word clouds into a timestamped run directory. Returns the run dir path."""
    from datetime import datetime, timezone
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    # Build subtitle shown on every image
    genres = genres or []
    game_names = game_names or sorted({r.get("game_name", "") for r in reviews if r.get("game_name")})
    subtitle = ""
    if genres:
        subtitle = f"Genres: {', '.join(genres)}"
        if game_names:
            shown = game_names[:6]
            more = len(game_names) - len(shown)
            games_str = ", ".join(shown) + (f"  +{more} more" if more else "")
            subtitle += f"   |   Games: {games_str}"

    buckets: dict[str, list[dict]] = {s: [] for s in SENTIMENT_ORDER}
    for review in reviews:
        sentiment = review.get("sentiment", "")
        if sentiment in buckets:
            buckets[sentiment].append(review)

    output_paths: dict[str, str | None] = {}

    print("\nGenerating word clouds...")

    all_counts = build_word_counts(reviews)
    print(f"  All sentiments: {len(reviews)} reviews, {len(all_counts)} unique tokens")
    output_paths["all"] = generate_wordcloud(
        all_counts,
        "All Reviews",
        len(reviews),
        run_dir / "wordcloud_all.png",
        ALL_SENTIMENT_COLORMAP,
        subtitle=subtitle,
    )

    word_counts: dict[str, Counter] = {}
    for sentiment in SENTIMENT_ORDER:
        group = buckets[sentiment]
        if not group:
            output_paths[sentiment] = None
            word_counts[sentiment] = Counter()
            continue

        counts = build_word_counts(group)
        word_counts[sentiment] = counts

        display = SENTIMENT_DISPLAY[sentiment]
        print(f"  {sentiment}: {len(group)} reviews, {len(counts)} unique tokens")

        output_paths[sentiment] = generate_wordcloud(
            counts,
            display,
            len(group),
            run_dir / f"wordcloud_{sentiment}.png",
            SENTIMENT_COLORMAP[sentiment],
            subtitle=subtitle,
        )

    # Save run metadata
    meta = {
        "timestamp": timestamp,
        "genres": genres,
        "game_names": game_names,
        "review_count": len(reviews),
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    _print_summary(buckets, word_counts, output_paths)
    return run_dir


def _print_summary(
    buckets: dict[str, list[dict]],
    word_counts: dict[str, Counter],
    output_paths: dict[str, str | None],
) -> None:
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
        print(f"  {SENTIMENT_DISPLAY[sentiment]:<28} {n:>8}  {pct:>6}  {top_words}{status}")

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


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Steam review pipeline: scrape → normalize → word clouds. "
            "Scraping is skipped when cached raw data is less than 1 day old."
        )
    )
    parser.add_argument(
        "--genres",
        nargs="+",
        required=True,
        metavar="GENRE",
        help="1–5 genre or tag names (e.g. 'Roguelike' 'Survival')",
    )
    parser.add_argument(
        "--max-games",
        type=int,
        default=10,
        help="Max games to scrape across all genres (default: 10)",
    )
    parser.add_argument(
        "--reviews-per-game",
        type=int,
        default=200,
        help="Max reviews to fetch per game (default: 200)",
    )
    parser.add_argument(
        "--force-scrape",
        action="store_true",
        help="Re-scrape even if cached raw data is fresh",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    if len(args.genres) > 5:
        print("[error] Maximum 5 genres allowed.", file=sys.stderr)
        sys.exit(1)

    # --- Scrape + normalize ---
    if not args.force_scrape and raw_data_is_fresh():
        age_hours = (time.time() - RAW_PATH.stat().st_mtime) / 3600
        print(f"Using cached raw data ({age_hours:.1f}h old): {RAW_PATH}")
        raw = json.loads(RAW_PATH.read_text(encoding="utf-8"))
    else:
        reason = "--force-scrape" if args.force_scrape else "no fresh cache found"
        print(f"Scraping ({reason})...")
        raw = await run_scraper(
            genres=args.genres,
            max_games=args.max_games,
            reviews_per_game=args.reviews_per_game,
        )

    print("\nNormalizing...")
    reviews = run_normalizer(raw)

    # --- Word clouds ---
    run_wordclouds(reviews)


if __name__ == "__main__":
    asyncio.run(main())
