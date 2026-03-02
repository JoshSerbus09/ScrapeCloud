#!/usr/bin/env python3
"""Step 1: Fetch all available Steam genres and tags, save to JSON."""

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import requests

# Steam store genres endpoint — returns a fixed official set
STEAM_GENRES_URL = "https://store.steampowered.com/api/appdetails"
# Steam popular tags endpoint — returns {tagid, name} list
STEAM_TAGS_URL = "https://store.steampowered.com/tagdata/populartags/english"

# Sentinel appid used only to retrieve the genre list from the store API
_GENRE_SENTINEL_APPID = "570"  # Dota 2 — always has a full genre set


def fetch_json(url: str, params: dict | None = None) -> object:
    """GET a URL and return parsed JSON, or None on failure."""
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException as e:
        print(f"[error] Request to {url} failed: {e}", file=sys.stderr)
        return None
    except json.JSONDecodeError as e:
        print(f"[error] Failed to parse response from {url}: {e}", file=sys.stderr)
        return None


def fetch_genres() -> list[dict]:
    """Fetch official Steam genre list. Returns [{id, name}, ...] sorted by name."""
    data = fetch_json(STEAM_GENRES_URL, {"appids": _GENRE_SENTINEL_APPID, "filters": "genres"})
    if not data:
        return []
    genres = data.get(_GENRE_SENTINEL_APPID, {}).get("data", {}).get("genres", [])
    return sorted(
        [{"id": g["id"], "name": g["description"]} for g in genres],
        key=lambda g: g["name"],
    )


def fetch_tags() -> list[dict]:
    """Fetch popular Steam tags. Returns [{id, name}, ...] sorted by name."""
    data = fetch_json(STEAM_TAGS_URL)
    if not isinstance(data, list):
        return []
    return sorted(
        [{"id": t["tagid"], "name": t["name"]} for t in data],
        key=lambda t: t["name"],
    )


def print_columns(items: list[dict], title: str, cols: int = 4) -> None:
    """Print items in a multi-column layout."""
    print(f"\n{'=' * 60}")
    print(f"  {title} ({len(items)} total)")
    print(f"{'=' * 60}")
    names = [f"{item['name']} ({item['id']})" for item in items]
    col_width = max((len(s) for s in names), default=0) + 2
    for i, label in enumerate(names):
        end = "\n" if (i + 1) % cols == 0 or i == len(names) - 1 else ""
        print(f"  {label:<{col_width}}", end=end)
    print()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Fetch Steam genre and tag lists from the Steam store."
    )
    parser.add_argument(
        "--output",
        default="data/genres.json",
        help="Path to save the genres JSON file (default: data/genres.json)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    print("Fetching genres from Steam store...")
    genres = fetch_genres()
    if not genres:
        print("[warning] No genres returned.", file=sys.stderr)

    print("Fetching tags from Steam store...")
    tags = fetch_tags()
    if not tags:
        print("[warning] No tags returned.", file=sys.stderr)

    result = {
        "genres": genres,
        "tags": tags,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }

    output_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(f"\nSaved to {output_path}")

    print_columns(genres, "Genres")
    print_columns(tags, "Tags")

    print(f"\nUse genre/tag names above with steam_scraper.py --genres")


if __name__ == "__main__":
    main()
