# ScrapeCloud

Scrapes Steam reviews by genre/tag and generates sentiment-grouped word clouds.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate       # Windows
# source .venv/bin/activate  # macOS/Linux
pip install -r requirements.txt
```

## Usage

Run the four scripts in order:

### Step 1 — Fetch genres and tags

```bash
python steam_genres.py
```

Saves `data/genres.json` with the available genre and tag names to use in step 2.

### Step 2 — Scrape reviews

```bash
python steam_scraper.py --genres "Roguelike" "Survival"
```

| Flag | Default | Description |
|---|---|---|
| `--genres` | required | 1-5 genre or tag names |
| `--max-games` | `10` | Max games to scrape across all genres |
| `--reviews-per-game` | `200` | Max reviews per game |
| `--output` | `data/reviews_raw.json` | Output path |

### Step 3 — Normalize reviews

```bash
python steam_normalize.py
```

Sanitizes review text and assigns sentiment labels (overwhelmingly positive through overwhelmingly negative). Reads `data/reviews_raw.json`, saves `data/reviews_clean.json`.

### Step 4 — Generate word clouds

```bash
python steam_wordcloud.py
```

Outputs one PNG per sentiment tier to `output/`. Reads `data/reviews_clean.json`.

## Output

```
data/
  genres.json         # available genres and tags
  reviews_raw.json    # raw scraped reviews
  reviews_clean.json  # normalized reviews with sentiment labels
output/
  overwhelmingly_positive.png
  very_positive.png
  ... etc
```
