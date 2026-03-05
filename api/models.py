from pydantic import BaseModel, Field


class FetchGamesRequest(BaseModel):
    genres: list[str] = Field(min_length=1)
    max_games: int = Field(default=10, ge=1)
    min_reviews: int = Field(default=0, ge=0)


class GameItem(BaseModel):
    appid: int
    name: str
    reviews: int


class RunRequest(BaseModel):
    games: list[GameItem]
    genres: list[str]
    min_reviews: int = 0
    user_stopwords: list[str] = []


class RunStarted(BaseModel):
    run_id: str


class RunResult(BaseModel):
    run_id: str
    status: str
    timestamp: str
    genres: list[str]
    game_names: list[str]
    review_count: int
    game_review_counts: dict[str, int]
    images: list[str]
    analysis: dict | None = None


class RunSummary(BaseModel):
    run_id: str
    timestamp: str
    genres: list[str]
    game_names: list[str]
    review_count: int
    images: list[str]


class StopwordsPayload(BaseModel):
    terms: list[str]
