import asyncio
import dataclasses
import json
from pathlib import Path

from fastapi import APIRouter, BackgroundTasks, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse

from api import run_manager
from api.models import RunRequest, RunResult, RunStarted, RunSummary
from steam_analysis import run_analysis
from steam_pipeline import OUTPUT_DIR, run_fetch_reviews, run_wordclouds

router = APIRouter()


@router.post("/api/run", response_model=RunStarted)
async def start_run(req: RunRequest, background_tasks: BackgroundTasks):
    games = [g.model_dump() for g in req.games]
    state = run_manager.create_run(games_total=len(games))
    background_tasks.add_task(_run_pipeline, state, games, req)
    return RunStarted(run_id=state.run_id)


async def _run_pipeline(state: run_manager.RunState, games: list[dict], req: RunRequest) -> None:
    state.status = "running"
    try:
        loop = asyncio.get_running_loop()

        def on_game_done(name: str, count: int) -> None:
            state.games_done += 1
            loop.create_task(run_manager.broadcast(state, {
                "type": "progress",
                "games_done": state.games_done,
                "games_total": state.games_total,
                "reviews_done": state.reviews_done,
            }))
            loop.create_task(run_manager.broadcast(state, {
                "type": "log",
                "message": f"{name}: {count:,} reviews",
            }))

        def on_review_count(n: int) -> None:
            state.reviews_done += n
            loop.create_task(run_manager.broadcast(state, {
                "type": "progress",
                "games_done": state.games_done,
                "games_total": state.games_total,
                "reviews_done": state.reviews_done,
            }))

        await run_manager.broadcast(state, {"type": "log", "message": "Fetching reviews..."})

        game_review_counts, game_buckets, game_bigrams, game_names = await run_fetch_reviews(
            games,
            on_game_done=on_game_done,
            on_review_count=on_review_count,
        )

        await run_manager.broadcast(state, {"type": "log", "message": "Running analysis..."})

        user_stopwords = set(req.user_stopwords) if req.user_stopwords else None
        analysis = run_analysis(
            game_review_counts,
            game_buckets,
            game_bigrams,
            extra_stopwords=user_stopwords,
        )

        await run_manager.broadcast(state, {"type": "log", "message": "Generating panels..."})

        run_dir: Path = await asyncio.to_thread(
            run_wordclouds,
            game_review_counts,
            game_buckets,
            analysis,
            req.genres,
            game_names,
            user_stopwords,
        )

        images = sorted(p.name for p in run_dir.glob("*.png"))

        state.result = {
            "run_id": run_dir.name,
            "status": "done",
            "timestamp": run_dir.name,
            "genres": req.genres,
            "game_names": game_names,
            "review_count": sum(game_review_counts.values()),
            "game_review_counts": game_review_counts,
            "images": images,
            "analysis": dataclasses.asdict(analysis),
        }
        state.status = "done"
        await run_manager.broadcast(state, {"type": "done", "run_id": state.run_id})

    except Exception as exc:
        state.status = "error"
        state.error = str(exc)
        await run_manager.broadcast(state, {"type": "error", "message": str(exc)})


@router.websocket("/ws/run/{run_id}")
async def ws_run(websocket: WebSocket, run_id: str):
    state = run_manager.get_run(run_id)
    if state is None:
        await websocket.close(code=4004)
        return

    await websocket.accept()
    conn_id, queue = await run_manager.subscribe(state)

    try:
        for msg in run_manager.catchup_messages(state):
            await websocket.send_json(msg)

        if state.status in ("done", "error"):
            return

        async def _send_loop() -> None:
            while True:
                msg = await queue.get()
                await websocket.send_json(msg)
                if msg.get("type") in ("done", "error"):
                    break

        async def _recv_loop() -> None:
            while True:
                try:
                    await websocket.receive_text()
                except Exception:
                    break

        await asyncio.gather(_send_loop(), _recv_loop())

    except WebSocketDisconnect:
        pass
    finally:
        run_manager.unsubscribe(state, conn_id)


@router.get("/api/runs", response_model=list[RunSummary])
async def list_runs():
    summaries: list[RunSummary] = []
    output_dir = Path(OUTPUT_DIR)
    if not output_dir.exists():
        return summaries
    for run_dir in sorted(output_dir.iterdir(), reverse=True):
        meta_path = run_dir / "meta.json"
        if not meta_path.exists():
            continue
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            images = sorted(p.name for p in run_dir.glob("*.png"))
            summaries.append(RunSummary(
                run_id=meta["timestamp"],
                timestamp=meta["timestamp"],
                genres=meta.get("genres", []),
                game_names=meta.get("game_names", []),
                review_count=meta.get("review_count", 0),
                images=images,
            ))
        except Exception:
            continue
    return summaries


@router.get("/api/results/{run_id}", response_model=RunResult)
async def get_result(run_id: str):
    state = run_manager.get_run(run_id)
    if state and state.result:
        return state.result

    run_dir = Path(OUTPUT_DIR) / run_id
    meta_path = run_dir / "meta.json"
    if not meta_path.exists():
        raise HTTPException(status_code=404, detail="Run not found")

    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    images = sorted(p.name for p in run_dir.glob("*.png"))
    return RunResult(
        run_id=run_id,
        status="done",
        timestamp=meta["timestamp"],
        genres=meta.get("genres", []),
        game_names=meta.get("game_names", []),
        review_count=meta.get("review_count", 0),
        game_review_counts=meta.get("game_review_counts", {}),
        images=images,
        analysis=None,
    )


@router.get("/api/results/{run_id}/{filename}")
async def get_image(run_id: str, filename: str):
    if not filename.endswith(".png") or "/" in filename or ".." in filename:
        raise HTTPException(status_code=400, detail="Invalid filename")
    path = Path(OUTPUT_DIR) / run_id / filename
    if not path.exists():
        raise HTTPException(status_code=404, detail="Image not found")
    return FileResponse(path, media_type="image/png")
