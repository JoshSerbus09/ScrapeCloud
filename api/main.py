from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from api.routes import games, runs, settings


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield


app = FastAPI(title="ScrapeCloud", lifespan=lifespan)

app.include_router(games.router)
app.include_router(runs.router)
app.include_router(settings.router)


@app.get("/")
async def index():
    return FileResponse("static/index.html", headers={"Cache-Control": "no-store"})


# Static files must be mounted AFTER API routes
app.mount("/", StaticFiles(directory="static", html=True), name="static")
