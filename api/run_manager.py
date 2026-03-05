import asyncio
import uuid
from dataclasses import dataclass, field
from typing import Literal

WsMessage = dict


@dataclass
class RunState:
    run_id: str
    status: Literal["pending", "running", "done", "error"] = "pending"
    games_done: int = 0
    games_total: int = 0
    reviews_done: int = 0
    log_lines: list[str] = field(default_factory=list)
    result: dict | None = None
    error: str | None = None
    _queues: dict[str, asyncio.Queue] = field(default_factory=dict, repr=False)


_registry: dict[str, RunState] = {}


def create_run(games_total: int) -> RunState:
    run_id = str(uuid.uuid4())
    state = RunState(run_id=run_id, games_total=games_total)
    _registry[run_id] = state
    return state


def get_run(run_id: str) -> RunState | None:
    return _registry.get(run_id)


async def subscribe(state: RunState) -> tuple[str, asyncio.Queue]:
    conn_id = str(uuid.uuid4())
    q: asyncio.Queue = asyncio.Queue()
    state._queues[conn_id] = q
    return conn_id, q


def unsubscribe(state: RunState, conn_id: str) -> None:
    state._queues.pop(conn_id, None)


async def broadcast(state: RunState, message: WsMessage) -> None:
    if message.get("type") == "log":
        state.log_lines.append(message["message"])
    for q in list(state._queues.values()):
        await q.put(message)


def catchup_messages(state: RunState) -> list[WsMessage]:
    msgs: list[WsMessage] = []
    for line in state.log_lines:
        msgs.append({"type": "log", "message": line})
    msgs.append({
        "type": "progress",
        "games_done": state.games_done,
        "games_total": state.games_total,
        "reviews_done": state.reviews_done,
    })
    if state.status == "done":
        msgs.append({"type": "done", "run_id": state.run_id})
    elif state.status == "error":
        msgs.append({"type": "error", "message": state.error})
    return msgs
