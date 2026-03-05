import json
from pathlib import Path

from fastapi import APIRouter, HTTPException

from api.models import FetchGamesRequest, GameItem
from steam_pipeline import run_fetch_games, DATA_DIR

router = APIRouter()

GENRES_CACHE_PATH = DATA_DIR / "genres.json"


@router.get("/api/genres")
async def get_genres():
    if not GENRES_CACHE_PATH.exists():
        return {"genres": [], "tags": []}
    data = json.loads(GENRES_CACHE_PATH.read_text(encoding="utf-8"))
    return {"genres": data.get("genres", []), "tags": data.get("tags", [])}


@router.post("/api/games", response_model=list[GameItem])
async def fetch_games(req: FetchGamesRequest):
    try:
        games = await run_fetch_games(req.genres, req.max_games, min_reviews=req.min_reviews)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    return [GameItem(appid=g["appid"], name=g["name"], reviews=g.get("reviews", 0)) for g in games]
