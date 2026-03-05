import json
from pathlib import Path

from fastapi import APIRouter

from api.models import StopwordsPayload

router = APIRouter()

EXCLUDE_TERMS_PATH = Path("data/exclude_terms.json")


@router.get("/api/stopwords")
async def get_stopwords():
    if not EXCLUDE_TERMS_PATH.exists():
        return {"terms": []}
    return {"terms": json.loads(EXCLUDE_TERMS_PATH.read_text(encoding="utf-8"))}


@router.put("/api/stopwords")
async def put_stopwords(payload: StopwordsPayload):
    EXCLUDE_TERMS_PATH.parent.mkdir(parents=True, exist_ok=True)
    EXCLUDE_TERMS_PATH.write_text(
        json.dumps(sorted(payload.terms), indent=2), encoding="utf-8"
    )
    return {"ok": True}
