#!/usr/bin/env python3
"""Combined pipeline: scrape Steam reviews, normalize, and generate word clouds."""

import argparse
import asyncio
import json
import os
import re
import sys
import time
from collections import Counter
from collections.abc import Callable
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import aiohttp
import matplotlib
matplotlib.use("Agg")  # non-interactive backend — required before any other matplotlib import
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

# ---------------------------------------------------------------------------
# Shared constants
# ---------------------------------------------------------------------------

DATA_DIR = Path("data")
OUTPUT_DIR = Path("output")
TAG_CACHE_DIR = DATA_DIR / "tag_cache"
REVIEW_CACHE_DIR = DATA_DIR / "review_cache"
TAG_CACHE_TTL = 86400  # 24 hours

# ---------------------------------------------------------------------------
# Scraper
# ---------------------------------------------------------------------------

STEAM_SEARCH_URL = "https://store.steampowered.com/search/results/"
REVIEWS_URL = "https://store.steampowered.com/appreviews/{appid}"
GENRES_CACHE_PATH = DATA_DIR / "genres.json"

CONCURRENCY = 5
SEARCH_INTERVAL = 1.0
REVIEWS_INTERVAL = 0.25
# Worker process/thread caps — prevent runaway RAM on machines with many cores
_CPU_COUNT = os.cpu_count() or 2
PROCESS_WORKERS = max(1, min(4, _CPU_COUNT - 1))  # leave one core for main + aiohttp
WORDCLOUD_THREADS = max(1, min(4, _CPU_COUNT))


class RateLimiter:
    def __init__(self, interval: float) -> None:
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


def _load_tag_cache(genre: str) -> list[dict] | None:
    slug = re.sub(r"[^a-z0-9_]", "_", genre.lower())
    p = TAG_CACHE_DIR / f"{slug}.json"
    if p.exists():
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
            if time.time() - data.get("ts", 0) < TAG_CACHE_TTL:
                print(f"  [tag_cache] hit for {genre!r} ({len(data['games'])} games)", file=sys.stderr)
                return data["games"]
            print(f"  [tag_cache] stale for {genre!r}, re-fetching", file=sys.stderr)
        except (json.JSONDecodeError, OSError, KeyError):
            pass
    return None


def _save_tag_cache(genre: str, games: list[dict]) -> None:
    TAG_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    slug = re.sub(r"[^a-z0-9_]", "_", genre.lower())
    p = TAG_CACHE_DIR / f"{slug}.json"
    p.write_text(json.dumps({"ts": time.time(), "games": games}), encoding="utf-8")


def _load_review_cache(appid: int) -> dict | None:
    """Return cached review data for a game, or None if not cached."""
    p = REVIEW_CACHE_DIR / f"{appid}.json"
    if not p.exists():
        return None
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        # Restore Counters from plain dicts
        data["buckets"] = {k: Counter(v) for k, v in data["buckets"].items()}
        data["bigrams"] = {k: Counter(v) for k, v in data["bigrams"].items()}
        return data
    except (json.JSONDecodeError, OSError, KeyError):
        return None


def _save_review_cache(
    appid: int,
    game_name: str,
    last_review_ts: int,
    review_count: int,
    buckets: dict[str, Counter],
    bigrams: dict[str, Counter],
) -> None:
    REVIEW_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    p = REVIEW_CACHE_DIR / f"{appid}.json"
    p.write_text(
        json.dumps({
            "appid": appid,
            "game_name": game_name,
            "last_review_ts": last_review_ts,
            "review_count": review_count,
            "buckets": {k: dict(v) for k, v in buckets.items()},
            "bigrams": {k: dict(v) for k, v in bigrams.items()},
        }),
        encoding="utf-8",
    )


def _load_tag_id_map() -> dict[str, int]:
    """Return {name_lower: tag_id} from genres.json cache."""
    if not GENRES_CACHE_PATH.exists():
        return {}
    try:
        data = json.loads(GENRES_CACHE_PATH.read_text(encoding="utf-8"))
        result: dict[str, int] = {}
        for entry in data.get("genres", []):
            result[entry["name"].lower()] = int(entry["id"])
        for entry in data.get("tags", []):
            result[entry["name"].lower()] = int(entry["id"])
        return result
    except (json.JSONDecodeError, OSError, KeyError, ValueError):
        return {}


_APPID_RE = re.compile(r"/apps/(\d+)/")


async def get_appids_for_genre(
    session: aiohttp.ClientSession,
    genre: str,
    rate_limiter: RateLimiter,
    fetch_limit: int = 500,
) -> list[dict]:
    """Fetch games matching a genre/tag from the Steam store search, sorted by review count."""
    cached = _load_tag_cache(genre)
    if cached is not None:
        return cached[:fetch_limit]

    tag_map = _load_tag_id_map()
    tag_id = tag_map.get(genre.lower())
    if tag_id is None:
        print(f"  [warning] No tag ID found for '{genre}' — skipping", file=sys.stderr)
        return []

    print(f"  [steam] searching tag={genre!r} (id={tag_id})", file=sys.stderr)
    results: list[dict] = []
    seen: set[int] = set()
    start = 0

    while len(results) < fetch_limit:
        params = {
            "tags": tag_id,
            "sort_by": "Reviews_DESC",
            "count": 50,
            "start": start,
            "json": 1,
            "ndl": 1,
        }
        data = await get_json(session, STEAM_SEARCH_URL, params, rate_limiter)
        if not data:
            break
        items = data.get("items", [])
        if not items:
            break
        for item in items:
            m = _APPID_RE.search(item.get("logo", ""))
            if not m:
                continue
            appid = int(m.group(1))
            if appid in seen:
                continue
            seen.add(appid)
            results.append({
                "appid": appid,
                "name": item.get("name", f"App {appid}"),
                "reviews": 0,  # populated lazily via review summary
            })
        start += len(items)
        if len(items) < 50:
            break

    print(f"  [steam] tag={genre!r} -> {len(results)} games", file=sys.stderr)
    if results:
        _save_tag_cache(genre, results)
    return results



# ---------------------------------------------------------------------------
# Normalizer (inline — no file I/O)
# ---------------------------------------------------------------------------

# fmt: off
STOPWORDS: set[str] = {
    # articles / determiners
    "the", "a", "an",
    # conjunctions / prepositions
    "and", "but", "or", "nor", "so", "yet", "for", "with", "into",
    "from", "about", "against", "between", "through", "during", "before",
    "after", "above", "below", "over", "under", "again", "around",
    "upon", "without", "because", "although", "though", "since",
    "however", "whether", "either", "neither", "than", "then", "else",
    # pronouns
    "you", "your", "yours", "they", "them", "their", "theirs",
    "she", "her", "hers", "him", "his", "our", "ours",
    "who", "which", "what", "that", "this", "these", "those",
    # common verbs / auxiliaries
    "are", "was", "were", "been", "being", "have", "has", "had",
    "having", "will", "would", "could", "should", "may", "might",
    "can", "did", "does", "doing", "just", "also", "now", "way",
    "not", "here", "there", "where", "when", "while", "how",
    "say", "said", "take", "come", "came", "give", "gave", "find",
    "keep", "let", "seem", "show", "set", "move", "put", "use",
    "see", "get", "got", "go", "going", "back", "down", "off",
    "out", "own", "still", "even", "each", "both", "few", "some",
    "any", "all", "more", "most", "same", "such", "only", "every",
    "make", "made", "need", "want", "know", "think", "feel",
    # collapsed contractions (apostrophe stripped before punctuation removal)
    "dont", "cant", "wont", "wouldnt", "couldnt", "shouldnt",
    "doesnt", "didnt", "isnt", "arent", "wasnt", "werent", "havent",
    "hasnt", "hadnt", "im", "ive", "ill", "id", "youre", "youve",
    "youll", "youd", "theyre", "theyve", "theyll", "weve",
    "itll", "its",
    # filler / review-speak
    "its", "it", "lot", "bit", "kind", "sort", "well", "right",
    "left", "side", "old", "new", "small", "large", "long", "high",
    "hand", "place", "man", "men", "world", "life", "three", "four",
    "five", "one", "two", "much", "very", "little", "next", "last",
    "first", "second", "never", "always", "ever", "until", "upon",
    "nothing", "something", "anything", "everything",
    # Steam / review meta
    "game", "games", "play", "played", "playing", "player", "players",
    "steam", "review", "reviews", "time", "fun",
    "good", "bad", "really", "like", "better", "worth",
    "buy", "bought", "recommend", "recommended", "definitely",
    "overall", "experience", "pretty", "quite", "actually",
    "honestly", "personally", "basically", "totally", "great", "best",
    "able", "also", "another", "around", "back", "even", "still",
}
# fmt: on

# Noun anchors for bigram filtering: a bigram (left, right) is kept only when
# right is in this set, ensuring phrases like "smooth combat" / "skill tree"
# rather than noise like "game really" or "bad stuff".
GAME_NOUNS: frozenset[str] = frozenset({
    # Gameplay systems
    "combat", "gameplay", "mechanics", "controls", "movement",
    "progression", "leveling", "crafting", "building", "exploration",
    "stealth", "shooting", "platforming", "puzzles", "boss", "bosses",
    "enemies", "enemy", "ai", "physics",
    # Economy / progression
    "loot", "drops", "grinding", "microtransactions", "mtx",
    "dlc", "paywall", "monetization", "shop", "currency", "grind",
    # World / narrative
    "story", "narrative", "lore", "writing", "dialogue", "cutscenes",
    "map", "dungeon", "biome", "characters", "character", "protagonist", "npc",
    # Technical
    "performance", "fps", "framerate", "stuttering", "lag", "crashes",
    "crash", "optimization", "loading", "graphics", "visuals",
    "resolution", "textures", "lighting", "shadows",
    # Audio
    "music", "soundtrack", "audio", "sound", "voice", "voiceovers",
    # Social
    "multiplayer", "coop", "pvp", "matchmaking", "lobby", "servers", "community",
    # Content
    "replayability", "endgame", "difficulty", "modes", "campaign",
    # Value
    "value", "price", "hours",
})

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


_RE_URL        = re.compile(r"https?://\S+|www\.\S+")
_RE_APOSTROPHE = re.compile(r"'")
_RE_NON_ALPHA  = re.compile(r"[^a-z\s]")
_RE_WHITESPACE = re.compile(r"\s+")


def _clean_batch(texts: list[str]) -> list[tuple[list[str], list[str]]]:
    """Process a batch of raw review texts. Called in a worker process."""
    return [clean_text(t) for t in texts]


def clean_text(text: str, extra_stopwords: set[str] = frozenset()) -> tuple[list[str], list[str]]:
    """Return (unigrams, bigrams) after cleaning.

    Bigrams require the right-hand token to be in GAME_NOUNS, ensuring phrases
    are anchored to a concrete game concept (e.g. "smooth combat", "open world",
    "skill tree") rather than two generic adjectives or fillers.
    """
    text = _RE_URL.sub(" ", text)
    text = text.lower()
    text = _RE_APOSTROPHE.sub("", text)   # collapse contractions: don't → dont
    text = _RE_NON_ALPHA.sub(" ", text)   # strip remaining punctuation
    text = _RE_WHITESPACE.sub(" ", text).strip()
    stop = STOPWORDS if not extra_stopwords else STOPWORDS | extra_stopwords
    tokens = [tok for tok in text.split() if len(tok) >= 3 and tok not in stop]
    bigrams = [
        f"{tokens[i]} {tokens[i+1]}"
        for i in range(len(tokens) - 1)
        if tokens[i+1] in GAME_NOUNS
    ]
    return tokens, bigrams


# ---------------------------------------------------------------------------
# Streaming review fetcher — normalizes each batch, accumulates Counters only
# ---------------------------------------------------------------------------

async def _fetch_review_pass(
    session: aiohttp.ClientSession,
    url: str,
    base_params: dict,
    review_type: str,
    rate_limiter: RateLimiter,
    game_name: str,
    on_review_count: Callable[[int], None] | None,
    executor: ProcessPoolExecutor,
    since_ts: int = 0,
) -> tuple[int, dict[str, Counter], dict[str, Counter], int]:
    """Fetch one sentiment pass (positive or negative) for a game.

    If since_ts > 0, fetches only reviews newer than that timestamp (incremental).
    Returns (count, unigram_buckets, bigram_buckets, newest_ts).
    Text cleaning is offloaded to a ProcessPoolExecutor per page batch.
    """
    buckets: dict[str, Counter] = {s: Counter() for s in SENTIMENT_ORDER}
    bigram_buckets: dict[str, Counter] = {s: Counter() for s in SENTIMENT_ORDER}
    cursor = "*"
    seen_cursors: set[str] = set()
    type_count = 0
    newest_ts = since_ts
    loop = asyncio.get_running_loop()
    # When fetching incrementally, use recency filter so pages are time-ordered
    incremental = since_ts > 0
    effective_params = dict(base_params)
    if incremental:
        effective_params["filter"] = "recent"

    while True:
        params = {**effective_params, "review_type": review_type, "cursor": cursor}
        data = await get_json(session, url, params, rate_limiter)

        if not data or data.get("success") != 1:
            print(f"  [warning] Failed to fetch {review_type} reviews for {game_name}", file=sys.stderr)
            break

        reviews = data.get("reviews", [])
        if not reviews:
            break

        next_cursor = data.get("cursor", "")
        if next_cursor in seen_cursors:
            break
        seen_cursors.add(next_cursor)
        cursor = next_cursor

        # When incremental, drop reviews at or before the cutoff; stop page if all old
        if incremental:
            new_reviews = [r for r in reviews if r.get("timestamp_created", 0) > since_ts]
            if not new_reviews:
                break
            page_reviews = new_reviews
        else:
            page_reviews = reviews

        # Extract metadata before offloading text processing
        meta = [
            (bool(r.get("voted_up", False)), r.get("weighted_vote_score", "0"))
            for r in page_reviews
        ]
        texts = [r.get("review", "") or "" for r in page_reviews]
        timestamps = [r.get("timestamp_created", 0) for r in page_reviews]

        # Offload entire page's text cleaning to a worker process
        cleaned: list[tuple[list[str], list[str]]] = await loop.run_in_executor(
            executor, _clean_batch, texts
        )

        batch_count = 0
        for ts, (text_len_ok, (voted_up, score)), (tokens, bigrams) in zip(
            timestamps,
            ((len(t.strip()) >= 10, m) for t, m in zip(texts, meta)),
            cleaned,
        ):
            if not text_len_ok or not tokens:
                continue
            sentiment = assign_sentiment(voted_up, score)
            buckets[sentiment].update(tokens)
            bigram_buckets[sentiment].update(bigrams)
            type_count += 1
            batch_count += 1
            if ts > newest_ts:
                newest_ts = ts

        if on_review_count and batch_count:
            on_review_count(batch_count)

    return type_count, buckets, bigram_buckets, newest_ts


async def fetch_reviews_for_game(
    session: aiohttp.ClientSession,
    appid: int,
    game_name: str,
    rate_limiter: RateLimiter,
    executor: ProcessPoolExecutor,
    on_game_done: Callable[[str, int], None] | None = None,
    on_review_count: Callable[[int], None] | None = None,
) -> tuple[int, dict[str, Counter], dict[str, Counter]]:
    """Fetch, normalize, and aggregate reviews for one game.

    Loads from cache if available and fetches only reviews newer than the last
    cached timestamp. Returns (review_count, unigram_buckets, bigram_buckets).
    Positive and negative passes run concurrently.
    """
    url = REVIEWS_URL.format(appid=appid)
    base_params = {
        "json": 1,
        "filter": "all",
        "language": "english",
        "num_per_page": 100,
        "purchase_type": "all",
    }

    cached = _load_review_cache(appid)
    since_ts = cached["last_review_ts"] if cached else 0
    if cached:
        print(f"  [{game_name}] cache hit — fetching reviews after ts={since_ts}", file=sys.stderr)
    else:
        print(f"  [{game_name}] no cache — full fetch", file=sys.stderr)

    # Run both passes concurrently — each has its own cursor state and they
    # hit different review_type endpoints, so there's no shared mutable state.
    (pos_count, pos_buckets, pos_bigrams, pos_ts), (neg_count, neg_buckets, neg_bigrams, neg_ts) = (
        await asyncio.gather(
            _fetch_review_pass(session, url, base_params, "positive", rate_limiter, game_name, on_review_count, executor, since_ts=since_ts),
            _fetch_review_pass(session, url, base_params, "negative", rate_limiter, game_name, on_review_count, executor, since_ts=since_ts),
        )
    )

    buckets: dict[str, Counter] = {s: Counter() for s in SENTIMENT_ORDER}
    bigrams: dict[str, Counter] = {s: Counter() for s in SENTIMENT_ORDER}
    for s in SENTIMENT_ORDER:
        buckets[s].update(pos_buckets[s])
        buckets[s].update(neg_buckets[s])
        bigrams[s].update(pos_bigrams[s])
        bigrams[s].update(neg_bigrams[s])

    new_reviews = pos_count + neg_count

    # Merge with cached counters if present
    if cached:
        for s in SENTIMENT_ORDER:
            buckets[s].update(cached["buckets"].get(s, Counter()))
            bigrams[s].update(cached["bigrams"].get(s, Counter()))
        total_count = cached["review_count"] + new_reviews
        label = f"  [{game_name}] +{new_reviews:,} new reviews (total {total_count:,})"
    else:
        total_count = new_reviews
        label = f"  [{game_name}] fetched {total_count:,} reviews"

    newest_ts = max(pos_ts, neg_ts, since_ts)
    if new_reviews > 0 or not cached:
        _save_review_cache(appid, game_name, newest_ts, total_count, buckets, bigrams)

    print(label)
    if on_game_done:
        on_game_done(game_name, total_count)

    return total_count, buckets, bigrams


async def _fetch_review_count(
    session: aiohttp.ClientSession,
    appid: int,
    rate_limiter: RateLimiter,
) -> int:
    """Return total review count for a game via the review summary API."""
    params = {"json": 1, "num_per_page": 0, "language": "all"}
    data = await get_json(session, REVIEWS_URL.format(appid=appid), params, rate_limiter)
    if data:
        return data.get("query_summary", {}).get("total_reviews", 0)
    return 0


async def run_fetch_games(
    genres: list[str],
    max_games: int,
    min_reviews: int = 0,
) -> list[dict]:
    """Fetch games from the Steam store matching the given genres/tags.

    Results are round-robin merged across all tags so each tag contributes equally.
    When min_reviews > 0, review counts are fetched for candidate games and used to filter.
    """
    rate_limiter = RateLimiter(SEARCH_INTERVAL)
    connector = aiohttp.TCPConnector(limit=CONCURRENCY, ssl=False)
    async with aiohttp.ClientSession(connector=connector) as session:
        # When min_reviews filtering is needed we fetch more candidates so there's
        # room after filtering; otherwise we only need max_games per tag.
        candidates_per_tag = max_games * 3 if min_reviews > 0 else max_games
        print(f"Searching Steam store for genres/tags: {', '.join(genres)}")
        genre_results = await asyncio.gather(
            *[get_appids_for_genre(session, g, rate_limiter, fetch_limit=candidates_per_tag) for g in genres]
        )

        if min_reviews > 0:
            # Deduplicate candidates across all tag lists before enriching, so we don't
            # waste rate-limited requests on the same game fetched via multiple tags.
            # candidates_per_tag already computed above.
            rev_rate_limiter = RateLimiter(REVIEWS_INTERVAL)

            # Build per-tag candidate lists (preserving order), deduped globally
            seen_appids: set[int] = set()
            per_tag_candidates: list[list[dict]] = []
            for lst in genre_results:
                tag_candidates = []
                for g in lst:
                    if g["appid"] not in seen_appids:
                        seen_appids.add(g["appid"])
                        tag_candidates.append(g)
                per_tag_candidates.append(tag_candidates)

            # Flatten, enrich all concurrently (skip games that already have a count), then re-split by tag
            flat = [g for lst in per_tag_candidates for g in lst]

            async def enrich(game: dict) -> dict:
                if game.get("reviews", 0) > 0:
                    return game
                count = await _fetch_review_count(session, game["appid"], rev_rate_limiter)
                return {**game, "reviews": count}

            flat_enriched = list(await asyncio.gather(*[enrich(g) for g in flat]))

            # Re-split enriched results back into per-tag lists and update the tag cache
            enriched_by_tag: list[list[dict]] = []
            idx = 0
            for genre, tag_candidates in zip(genres, per_tag_candidates):
                n = len(tag_candidates)
                enriched_by_tag.append(flat_enriched[idx:idx + n])
                idx += n
            # Persist review counts back into each tag's cache so subsequent calls skip enrichment
            for genre, enriched_list in zip(genres, enriched_by_tag):
                _save_tag_cache(genre, enriched_list)
            genre_results = enriched_by_tag

    # Deduplicate across tag lists before applying min_reviews filter and cap
    seen_appids_global: set[int] = set()
    deduped_results: list[list[dict]] = []
    for lst in genre_results:
        deduped: list[dict] = []
        for g in lst:
            if g["appid"] not in seen_appids_global:
                seen_appids_global.add(g["appid"])
                deduped.append(g)
        deduped_results.append(deduped)

    filtered_results = [
        [g for g in lst if g.get("reviews", 0) >= min_reviews]
        for lst in deduped_results
    ]

    # Round-robin across tag result lists so every tag contributes games equally
    merged: list[dict] = []
    iterators = [iter(lst) for lst in filtered_results]
    while len(merged) < max_games and iterators:
        exhausted = []
        for it in iterators:
            if len(merged) >= max_games:
                break
            game = next(it, None)
            if game is None:
                exhausted.append(it)
                continue
            merged.append(game)
        for it in exhausted:
            iterators.remove(it)

    if not merged:
        raise ValueError(
            f"No games found for any of the specified genres"
            + (f" with at least {min_reviews} reviews." if min_reviews else ".")
        )

    print(f"Found {len(merged)} unique games (capped at {max_games}, min reviews: {min_reviews}).")
    return merged


async def run_fetch_reviews(
    games: list[dict],
    on_game_done: Callable[[str, int], None] | None = None,
    on_review_count: Callable[[int], None] | None = None,
) -> tuple[dict[str, int], dict[str, dict[str, Counter]], dict[str, dict[str, Counter]], list[str]]:
    """Fetch and aggregate reviews for a list of games.

    Uses per-game cache: full fetch on first run, incremental on subsequent runs.
    Returns (game_review_counts, game_buckets, game_bigrams, game_names).
    """
    semaphore = asyncio.Semaphore(CONCURRENCY)
    rate_limiter = RateLimiter(REVIEWS_INTERVAL)

    connector = aiohttp.TCPConnector(limit=CONCURRENCY * 2, ssl=False)
    with ProcessPoolExecutor(max_workers=PROCESS_WORKERS) as executor:
        async with aiohttp.ClientSession(connector=connector) as session:
            print(f"Fetching reviews for {len(games)} games…")

            async def fetch_with_semaphore(game: dict) -> tuple[str, int, dict[str, Counter], dict[str, Counter]]:
                async with semaphore:
                    count, buckets, bigrams = await fetch_reviews_for_game(
                        session,
                        game["appid"],
                        game["name"],
                        rate_limiter,
                        executor,
                        on_game_done=on_game_done,
                        on_review_count=on_review_count,
                    )
                    return game["name"], count, buckets, bigrams

            results = await asyncio.gather(*[fetch_with_semaphore(g) for g in games])

    game_review_counts: dict[str, int] = {}
    game_buckets: dict[str, dict[str, Counter]] = {}
    game_bigrams: dict[str, dict[str, Counter]] = {}
    game_names: list[str] = []

    for name, count, buckets, bigrams in results:
        game_review_counts[name] = count
        game_buckets[name] = buckets
        game_bigrams[name] = bigrams
        game_names.append(name)

    total = sum(game_review_counts.values())
    print(f"\nTotal reviews collected: {total}")
    return game_review_counts, game_buckets, game_bigrams, game_names


async def run_scraper(
    genres: list[str],
    max_games: int,
    min_reviews: int = 0,
) -> tuple[dict[str, int], dict[str, dict[str, Counter]], dict[str, dict[str, Counter]], list[str]]:
    """Convenience wrapper: fetch games then reviews."""
    games = await run_fetch_games(genres, max_games, min_reviews=min_reviews)
    return await run_fetch_reviews(games)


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

PANEL_WIDTH = 1600
PANEL_HEIGHT = 900
PANEL_DPI = 150

# Sentiment bucket groupings for the 3 consolidated panels
_POSITIVE_SENTIMENTS = {"overwhelmingly_positive", "very_positive", "mostly_positive"}
_NEGATIVE_SENTIMENTS = {"overwhelmingly_negative", "very_negative", "mostly_negative"}
_MIXED_SENTIMENTS = {"mixed"}

# Lift threshold below which a term is considered contested/mixed
MIXED_LIFT_THRESHOLD = 0.3


def _lift_color(lift: float, alpha: float = 1.0) -> tuple:
    """Map a lift value to an RGBA color: green (positive) → gray (neutral) → red (negative)."""
    import colorsys
    t = max(-1.0, min(1.0, lift / 1.5))   # clamp to [-1, 1], 1.5 = ~soft saturation point
    if t >= 0:
        # green: hue=0.33, saturation scales with t
        r, g, b = colorsys.hsv_to_rgb(0.33, t * 0.85 + 0.15, 0.75)
    else:
        # red: hue=0.0
        r, g, b = colorsys.hsv_to_rgb(0.0, (-t) * 0.85 + 0.15, 0.80)
    return (r, g, b, alpha)


def _draw_bar_section(
    ax,
    scores,
    max_count: int,
    title: str,
    top_n: int = 18,
    color_by_lift: bool = True,
    fixed_color: tuple | None = None,
) -> None:
    """Draw a horizontal bar chart section onto *ax*."""
    items = scores[:top_n]
    if not items:
        ax.text(0.5, 0.5, "No data", ha="center", va="center",
                transform=ax.transAxes, color="#aaaaaa", fontsize=11)
        ax.axis("off")
        return

    labels = [s.term for s in items]
    values = [s.total_count for s in items]
    colors = [
        (_lift_color(s.lift) if color_by_lift else fixed_color or (0.5, 0.5, 0.7, 1.0))
        for s in items
    ]

    y = range(len(items) - 1, -1, -1)   # top item at top
    bars = ax.barh(list(y), values, color=colors, height=0.65, left=0)

    # Labels: italic for bigrams, normal for unigrams
    for i, (score, yi) in enumerate(zip(items, y)):
        style = "italic" if score.is_bigram else "normal"
        weight = "bold" if abs(score.lift) > 1.0 else "normal"
        ax.text(
            values[i] + max_count * 0.01, yi,
            score.term,
            va="center", fontsize=10, style=style, fontweight=weight,
            color="#e8e8e8",
        )

    ax.set_xlim(0, max_count * 1.35)
    ax.set_yticks([])
    ax.set_xticks([])
    ax.spines[["top", "right", "left", "bottom"]].set_visible(False)
    ax.set_title(title, fontsize=12, fontweight="bold", pad=6, loc="left", color="#cccccc")


def generate_overview_panel(
    all_scores,           # list[ElementScore] — full untruncated list
    total_reviews: int,
    output_path: Path,
    subtitle: str = "",
    top_n: int = 18,
) -> str:
    """3-column overview: Positive Signals | Contested | Negative Signals."""
    from steam_analysis import ElementScore  # local import avoids circular at module level

    # Partition scores into three buckets
    positive = sorted(
        [s for s in all_scores if s.lift > MIXED_LIFT_THRESHOLD and s.positive_count >= 5],
        key=lambda s: s.lift * s.positive_count,
        reverse=True,
    )
    negative = sorted(
        [s for s in all_scores if s.lift < -MIXED_LIFT_THRESHOLD and s.negative_count >= 5],
        key=lambda s: abs(s.lift) * s.negative_count,
        reverse=True,
    )
    contested = sorted(
        [s for s in all_scores if abs(s.lift) <= MIXED_LIFT_THRESHOLD and s.total_count >= 10],
        key=lambda s: s.total_count,
        reverse=True,
    )

    fig = Figure(figsize=(PANEL_WIDTH / 100, PANEL_HEIGHT / 100), dpi=100)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("#1a1a1a")

    # Header
    fig.text(0.5, 0.97, f"Overview  —  {total_reviews:,} reviews",
             ha="center", va="top", fontsize=18, fontweight="bold", color="#f0f0f0")
    if subtitle:
        fig.text(0.5, 0.935, subtitle,
                 ha="center", va="top", fontsize=10, color="#888888")

    top = 0.90
    axes = fig.subplots(1, 3)
    fig.subplots_adjust(left=0.02, right=0.98, top=top, bottom=0.04, wspace=0.08)

    # Use per-column max so bars fill each column — global max would shrink minority columns
    def _col_max(items) -> int:
        return max((s.total_count for s in items[:top_n]), default=1)

    col_bg = "#242424"
    for ax in axes:
        ax.set_facecolor(col_bg)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")

    _draw_bar_section(axes[0], positive, _col_max(positive),
                      title="Positive Signals", top_n=top_n)
    _draw_bar_section(axes[1], contested, _col_max(contested),
                      title="Contested / Mixed", top_n=top_n,
                      color_by_lift=False, fixed_color=(0.55, 0.55, 0.60, 0.85))
    _draw_bar_section(axes[2], negative, _col_max(negative),
                      title="Negative Signals", top_n=top_n)

    fig.savefig(output_path, dpi=PANEL_DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    return str(output_path)


def generate_sentiment_panel(
    label: str,
    by_frequency: list,    # list[ElementScore] sorted by frequency (Most Mentioned)
    by_distinctive: list,  # list[ElementScore] sorted by tfidf×|lift| (Most Distinctive)
    total_reviews: int,
    output_path: Path,
    subtitle: str = "",
    top_n: int = 18,
) -> str:
    """2-section panel: Most Mentioned (top) + Most Distinctive (bottom)."""
    fig = Figure(figsize=(PANEL_WIDTH / 100, PANEL_HEIGHT / 100), dpi=100)
    FigureCanvasAgg(fig)
    fig.patch.set_facecolor("#1a1a1a")

    fig.text(0.5, 0.97, f"{label}  —  {total_reviews:,} reviews",
             ha="center", va="top", fontsize=18, fontweight="bold", color="#f0f0f0")
    if subtitle:
        fig.text(0.5, 0.935, subtitle,
                 ha="center", va="top", fontsize=10, color="#888888")

    axes = fig.subplots(1, 2)
    fig.subplots_adjust(left=0.02, right=0.98, top=0.88, bottom=0.04, wspace=0.10)

    max_freq = max((s.total_count for s in by_frequency[:top_n]), default=1)
    max_dist = max((s.total_count for s in by_distinctive[:top_n]), default=1)

    col_bg = "#242424"
    for ax in axes:
        ax.set_facecolor(col_bg)
        for spine in ax.spines.values():
            spine.set_edgecolor("#333333")

    _draw_bar_section(axes[0], by_frequency, max_freq,
                      title="Most Mentioned", top_n=top_n)
    _draw_bar_section(axes[1], by_distinctive, max_dist,
                      title="Most Distinctive", top_n=top_n)

    fig.savefig(output_path, dpi=PANEL_DPI, bbox_inches="tight", facecolor=fig.get_facecolor())
    return str(output_path)


def _merge_buckets(game_buckets: dict[str, dict[str, Counter]]) -> dict[str, Counter]:
    """Merge per-game sentiment buckets into a single set of sentiment counters."""
    merged: dict[str, Counter] = {s: Counter() for s in SENTIMENT_ORDER}
    for buckets in game_buckets.values():
        for sentiment, counter in buckets.items():
            if sentiment in merged:
                merged[sentiment].update(counter)
    return merged


def _stem(word: str) -> str:
    """Minimal suffix-stripping stemmer (no external deps).

    Strips common English inflectional suffixes so that blacklisted terms
    also block their variants (love → loved, loving, lover, loves, etc.).
    Not perfect, but good enough for user-supplied exclude terms.
    """
    stem = word
    # Order matters — try longest suffixes first.
    for suffix in ("ingly", "ation", "ness", "ment", "edly",
                   "ing", "ion", "ful", "ous", "ive", "ize", "ise",
                   "ed", "er", "es", "ly", "al", "en", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            stem = word[: -len(suffix)]
            # Drop trailing double consonant produced by doubling rule (e.g. running→runn→run)
            if len(stem) >= 3 and stem[-1] == stem[-2] and stem[-1] not in "aeiou":
                stem = stem[:-1]
            break
    # Normalize silent-e drop: love→lov, loving→lov — so bare word and derived forms match
    if stem.endswith("e") and len(stem) > 3:
        stem = stem[:-1]
    return stem


def _expand_with_stems(user_terms: set[str], vocab: set[str]) -> set[str]:
    """Expand *user_terms* to include all *vocab* words that share the same stem.

    E.g. blacklisting 'love' also blocks 'loved', 'loving', 'lover', 'loves'.
    """
    target_stems = {_stem(t) for t in user_terms}
    expanded = set(user_terms)
    for word in vocab:
        if _stem(word) in target_stems:
            expanded.add(word)
    return expanded


def _filter_counter(counter: Counter, extra_stopwords: set[str]) -> Counter:
    """Return a new Counter with extra_stopwords keys removed."""
    return Counter({w: c for w, c in counter.items() if w not in extra_stopwords})


def _name_tokens(name: str) -> set[str]:
    """Tokenise a game/genre name into lowercase words usable as stopwords."""
    tokens = re.sub(r"[^a-z\s]", " ", name.lower()).split()
    return {t for t in tokens if len(t) >= 3}


def run_wordclouds(
    game_review_counts: dict[str, int],
    game_buckets: dict[str, dict[str, Counter]],
    analysis,                              # AnalysisResult — drives panel content
    genres: list[str] | None = None,
    game_names: list[str] | None = None,
    user_stopwords: set[str] | None = None,
) -> Path:
    """Generate insight panels into a timestamped run directory. Returns the run dir path."""
    from datetime import datetime, timezone
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%d_%H%M%S")
    run_dir = OUTPUT_DIR / timestamp
    run_dir.mkdir(parents=True, exist_ok=True)

    genres = genres or []
    game_names = game_names or sorted(game_review_counts.keys())
    total_reviews = sum(game_review_counts.values())

    subtitle = ""
    if genres:
        subtitle = f"Genres: {', '.join(genres)}"
        if game_names:
            shown = game_names[:6]
            more = len(game_names) - len(shown)
            games_str = ", ".join(shown) + (f"  +{more} more" if more else "")
            subtitle += f"   |   Games: {games_str}"

    # Merge raw buckets → 3 consolidated poles for sentiment panels
    raw_buckets = _merge_buckets(game_buckets)
    if user_stopwords:
        extra_sw: set[str] = set(user_stopwords)
        for tag in genres:
            extra_sw |= _name_tokens(tag)
        for name in game_names:
            extra_sw |= _name_tokens(name)
        vocab = {w for c in raw_buckets.values() for w in c}
        extra_sw = _expand_with_stems(extra_sw, vocab)
        buckets = {s: _filter_counter(c, extra_sw) for s, c in raw_buckets.items()}
    else:
        buckets = raw_buckets

    # Approximate per-pole review counts from token density
    total_tokens = sum(sum(c.values()) for c in buckets.values()) or 1

    def _pole_reviews(sentiments: set[str]) -> int:
        tokens = sum(sum(buckets[s].values()) for s in sentiments if s in buckets)
        return round(total_reviews * tokens / total_tokens)

    pos_reviews = _pole_reviews(_POSITIVE_SENTIMENTS)
    mixed_reviews = _pole_reviews(_MIXED_SENTIMENTS)
    neg_reviews = _pole_reviews(_NEGATIVE_SENTIMENTS)

    # Merge counters per pole (unigrams only; bigrams come from analysis.all_scores)
    def _pole_counter(sentiments: set[str]) -> Counter:
        c: Counter = Counter()
        for s in sentiments:
            c.update(buckets.get(s, Counter()))
        return c

    # Build per-pole ElementScore lists from all_scores for the sentiment panels
    scores = analysis.all_scores

    def _pole_scores_by_freq(sentiments: set[str], pos_pole: bool) -> list:
        """Top scores for a pole, sorted by the dominant-pole count (frequency)."""
        if pos_pole:
            eligible = [s for s in scores if s.lift > 0 and s.positive_count >= 5]
            return sorted(eligible, key=lambda s: s.positive_count, reverse=True)
        else:
            eligible = [s for s in scores if s.lift < 0 and s.negative_count >= 5]
            return sorted(eligible, key=lambda s: s.negative_count, reverse=True)

    def _pole_scores_by_distinctive(pos_pole: bool) -> list:
        if pos_pole:
            eligible = [s for s in scores if s.lift > 0 and s.positive_count >= 5]
            return sorted(eligible, key=lambda s: s.tfidf * s.lift, reverse=True)
        else:
            eligible = [s for s in scores if s.lift < 0 and s.negative_count >= 5]
            return sorted(eligible, key=lambda s: s.tfidf * abs(s.lift), reverse=True)

    def _mixed_scores_by_freq() -> list:
        eligible = [s for s in scores if abs(s.lift) <= MIXED_LIFT_THRESHOLD and s.total_count >= 10]
        return sorted(eligible, key=lambda s: s.total_count, reverse=True)

    def _mixed_scores_by_distinctive() -> list:
        eligible = [s for s in scores if abs(s.lift) <= MIXED_LIFT_THRESHOLD and s.total_count >= 10]
        return sorted(eligible, key=lambda s: s.tfidf, reverse=True)

    print("\nGenerating insight panels...")

    tasks = [
        ("overview", lambda: generate_overview_panel(
            scores, total_reviews, run_dir / "panel_overview.png", subtitle=subtitle,
        )),
        ("positive", lambda: generate_sentiment_panel(
            "Positive Reviews",
            _pole_scores_by_freq(_POSITIVE_SENTIMENTS, pos_pole=True),
            _pole_scores_by_distinctive(pos_pole=True),
            pos_reviews, run_dir / "panel_positive.png", subtitle=subtitle,
        )),
        ("mixed", lambda: generate_sentiment_panel(
            "Mixed Reviews",
            _mixed_scores_by_freq(),
            _mixed_scores_by_distinctive(),
            mixed_reviews, run_dir / "panel_mixed.png", subtitle=subtitle,
        )),
        ("negative", lambda: generate_sentiment_panel(
            "Negative Reviews",
            _pole_scores_by_freq(_NEGATIVE_SENTIMENTS, pos_pole=False),
            _pole_scores_by_distinctive(pos_pole=False),
            neg_reviews, run_dir / "panel_negative.png", subtitle=subtitle,
        )),
    ]

    def _run_task(item: tuple) -> tuple[str, str]:
        key, fn = item
        return key, fn()

    with ThreadPoolExecutor(max_workers=WORDCLOUD_THREADS) as pool:
        results = dict(pool.map(_run_task, tasks))

    print(f"  overview: {total_reviews:,} reviews, {len(scores)} scored terms")
    print(f"  positive: ~{pos_reviews:,} reviews")
    print(f"  mixed:    ~{mixed_reviews:,} reviews")
    print(f"  negative: ~{neg_reviews:,} reviews")

    meta = {
        "timestamp": timestamp,
        "genres": genres,
        "game_names": game_names,
        "review_count": total_reviews,
        "game_review_counts": game_review_counts,
    }
    (run_dir / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

    print("\nOutput files:")
    for key, path in results.items():
        print(f"  [{key}] {path}")

    return run_dir


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Steam review pipeline: scrape → normalize → word clouds."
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
        "--min-reviews",
        type=int,
        default=0,
        help="Exclude games with fewer total reviews than this (default: 0)",
    )
    return parser.parse_args()


async def main() -> None:
    args = parse_args()

    if len(args.genres) > 5:
        print("[error] Maximum 5 genres allowed.", file=sys.stderr)
        sys.exit(1)

    game_review_counts, game_buckets, game_bigrams, game_names = await run_scraper(
        genres=args.genres,
        max_games=args.max_games,
        min_reviews=args.min_reviews,
    )

    run_wordclouds(game_review_counts, game_buckets, genres=args.genres, game_names=game_names)


if __name__ == "__main__":
    asyncio.run(main())
