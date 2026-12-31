"""FastAPI Playable Sandbox server, WebSocket binary broadcaster, and CLI entry point."""

from __future__ import annotations

import os

# Keep small-matrix BLAS ops single-threaded to avoid OpenBLAS thread-wakeup cliffs
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import argparse
import asyncio
from contextlib import asynccontextmanager, suppress
import importlib.util
import json
from pathlib import Path
import threading
import time
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple
import webbrowser

from fastapi import Body, FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse
from fastapi.staticfiles import StaticFiles

from evolutionary.config import DEFAULT_PRESET, PRESET_NAMES, SimulationConfig
from sandbox.session import SandboxSession


STATIC_DIR = Path(__file__).resolve().parent / "static"
_WS_SEND_TIMEOUT_SECONDS = 5.0


class _WsClient:
    """Isolated per-client WebSocket sender state so one slow tab cannot block others."""

    __slots__ = (
        "ws",
        "direct_queue",
        "pending_seq",
        "pending_frame",
        "wakeup",
        "closed",
    )

    def __init__(self, ws: WebSocket) -> None:
        self.ws = ws
        self.direct_queue: asyncio.Queue[Tuple[str, Any]] = asyncio.Queue(maxsize=32)
        self.pending_seq: int = -1
        self.pending_frame: Optional[bytes] = None
        self.wakeup = asyncio.Event()
        self.closed: bool = False


def websockets_available() -> bool:
    """Return True if an ASGI WebSocket driver (websockets or wsproto) is installed."""
    return any(importlib.util.find_spec(mod) is not None for mod in ("websockets", "wsproto"))


def create_app(
    config: Optional[SimulationConfig] = None,
    *,
    preset: str = DEFAULT_PRESET,
    auto_play: bool = False,
    fps: float = 8.0,
) -> FastAPI:
    """Create the Evolutionary Leviathan Playable Sandbox FastAPI application."""
    session = SandboxSession(
        config=config,
        preset=preset,
        paused=not bool(auto_play),
        fps=fps,
    )
    ws_clients: Set[_WsClient] = set()
    playback_wakeup: Optional[asyncio.Event] = None
    last_broadcast_seq: int = -1

    def _notify_playback() -> None:
        if playback_wakeup is not None:
            playback_wakeup.set()

    def _publish_frame(frame_bytes: Optional[bytes], seq: Optional[int] = None) -> None:
        """Non-blocking publish of the latest frame to every connected WS client."""
        nonlocal last_broadcast_seq
        if not frame_bytes:
            return
        if seq is None:
            seq = last_broadcast_seq + 1
        elif seq < last_broadcast_seq:
            # Drop stale frame that completed after a newer control/reset state
            return
        last_broadcast_seq = seq
        for client in list(ws_clients):
            if client.closed:
                continue
            if seq >= client.pending_seq:
                client.pending_seq = seq
                client.pending_frame = frame_bytes
                client.wakeup.set()

    async def _publish_current_frame() -> None:
        seq, frame = await asyncio.to_thread(session.get_versioned_frame)
        _publish_frame(frame, seq)

    def _enqueue_direct(client: _WsClient, kind: str, payload: Any) -> None:
        if client.closed:
            return
        try:
            client.direct_queue.put_nowait((kind, payload))
        except asyncio.QueueFull:
            with suppress(asyncio.QueueEmpty):
                client.direct_queue.get_nowait()
            with suppress(asyncio.QueueFull):
                client.direct_queue.put_nowait((kind, payload))
        client.wakeup.set()

    async def _sender_loop(client: _WsClient) -> None:
        last_sent_seq = -1
        try:
            while not client.closed:
                sent_any = False
                while not client.direct_queue.empty():
                    kind, payload = client.direct_queue.get_nowait()
                    if kind == "bytes":
                        await asyncio.wait_for(
                            client.ws.send_bytes(payload),
                            timeout=_WS_SEND_TIMEOUT_SECONDS,
                        )
                    else:
                        await asyncio.wait_for(
                            client.ws.send_json(payload),
                            timeout=_WS_SEND_TIMEOUT_SECONDS,
                        )
                    sent_any = True

                if client.pending_frame is not None and client.pending_seq > last_sent_seq:
                    seq = client.pending_seq
                    frame = client.pending_frame
                    last_sent_seq = seq
                    await asyncio.wait_for(
                        client.ws.send_bytes(frame),
                        timeout=_WS_SEND_TIMEOUT_SECONDS,
                    )
                    sent_any = True

                if sent_any:
                    continue

                client.wakeup.clear()
                if not client.direct_queue.empty() or (
                    client.pending_frame is not None and client.pending_seq > last_sent_seq
                ):
                    continue
                await client.wakeup.wait()
        except (asyncio.CancelledError, WebSocketDisconnect):
            pass
        except Exception:
            client.closed = True
            with suppress(Exception):
                await client.ws.close(code=1011)
        finally:
            client.closed = True
            ws_clients.discard(client)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        nonlocal playback_wakeup
        stop_event = asyncio.Event()
        playback_wakeup = asyncio.Event()

        async def _wait_for_wakeup_or_stop(timeout: float) -> None:
            assert playback_wakeup is not None
            wait_stop = asyncio.create_task(stop_event.wait())
            wait_wake = asyncio.create_task(playback_wakeup.wait())
            try:
                _done, pending = await asyncio.wait(
                    (wait_stop, wait_wake),
                    timeout=timeout,
                    return_when=asyncio.FIRST_COMPLETED,
                )
                for task in pending:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
            except asyncio.CancelledError:
                wait_stop.cancel()
                wait_wake.cancel()
                raise

        async def _playback_loop() -> None:
            assert playback_wakeup is not None
            while not stop_event.is_set():
                playback_wakeup.clear()
                if session.paused:
                    await _wait_for_wakeup_or_stop(timeout=0.1)
                    continue

                t0 = time.monotonic()
                step_res = None
                try:
                    step_res = await asyncio.to_thread(session.step_if_playing)
                    if step_res is not None:
                        seq, frame = step_res
                        if session.paused:
                            await _publish_current_frame()
                        else:
                            _publish_frame(frame, seq)
                except Exception:
                    # Keep loop alive on transient errors
                    pass

                if step_res is None:
                    # Paused or extinct — avoid spinning tightly
                    await _wait_for_wakeup_or_stop(timeout=0.1)
                    continue

                interval = 1.0 / max(0.5, float(session.fps))
                elapsed = time.monotonic() - t0
                remaining = max(0.005, interval - elapsed)
                await _wait_for_wakeup_or_stop(timeout=remaining)

        loop_task = asyncio.create_task(_playback_loop())
        try:
            yield
        finally:
            stop_event.set()
            playback_wakeup.set()
            loop_task.cancel()
            with suppress(asyncio.CancelledError):
                await loop_task
            playback_wakeup = None

    app = FastAPI(
        title="Evolutionary Leviathan — Playable Sandbox",
        version="0.3.0",
        lifespan=lifespan,
    )
    app.state.session = session

    @app.middleware("http")
    async def _no_cache_static(request: Request, call_next):
        response = await call_next(request)
        path = request.url.path
        if path == "/" or path.startswith("/static/"):
            response.headers["Cache-Control"] = "no-cache"
        return response

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR), check_dir=False), name="static")

    # ── Frontend Entry ───────────────────────────────────────────────────────

    @app.get("/")
    async def serve_index():
        index_path = STATIC_DIR / "index.html"
        if index_path.is_file():
            return FileResponse(str(index_path), media_type="text/html")
        return HTMLResponse(
            "<h1>Evolutionary Leviathan Sandbox</h1><p>Static UI not found at sandbox/static/index.html.</p>",
            status_code=200,
        )

    # ── Core Telemetry & Health REST Endpoints ───────────────────────────────

    @app.get("/api/health")
    async def api_health() -> Dict[str, Any]:
        return {
            "status": "ok",
            "websockets_available": websockets_available(),
        }

    @app.get("/api/state")
    async def api_state() -> Dict[str, Any]:
        return await asyncio.to_thread(
            session.get_state_payload,
            websockets_available=websockets_available(),
        )

    @app.get("/api/frame.bin")
    async def api_frame_bin(round: Optional[int] = Query(default=None, ge=0)) -> Response:
        frame = await asyncio.to_thread(session.get_frame_bytes, round)
        if frame is None:
            raise HTTPException(
                status_code=404,
                detail=f"Replay frame for round {round} is not available.",
            )
        return Response(
            content=frame,
            media_type="application/octet-stream",
            headers={"Cache-Control": "no-store"},
        )

    # ── Simulation Control, World Laws, Brushes, Glass Brain & Splicer ───────

    @app.post("/api/control")
    async def api_control(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        cmd = payload.get("cmd")
        if not cmd:
            raise HTTPException(status_code=400, detail="Missing 'cmd' field.")
        params = {k: v for k, v in payload.items() if k != "cmd"}
        try:
            result = await asyncio.to_thread(session.handle_control, str(cmd), **params)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _notify_playback()
        await _publish_current_frame()
        return result

    @app.post("/api/laws")
    async def api_laws(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        updates = payload.get("updates")
        if updates is None:
            # Tolerate flat payload if caller sends law keys directly
            updates = {k: v for k, v in payload.items() if k != "cmd"}
        if not isinstance(updates, dict):
            raise HTTPException(status_code=400, detail="'updates' must be a JSON object.")
        try:
            laws = await asyncio.to_thread(session.update_world_laws, updates)
        except (ValueError, KeyError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await _publish_current_frame()
        return {"ok": True, "laws": laws}

    @app.post("/api/brush")
    async def api_brush(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        kind = payload.get("kind")
        if not kind or payload.get("r") is None or payload.get("c") is None:
            raise HTTPException(status_code=400, detail="Brush requires 'kind', 'r', and 'c'.")
        try:
            result = await asyncio.to_thread(
                session.apply_brush,
                str(kind),
                int(payload["r"]),
                int(payload["c"]),
                float(payload.get("radius", 1.5)),
                payload.get("archetype"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _notify_playback()
        await _publish_current_frame()
        return result

    @app.get("/api/inspect/{member_id}")
    async def api_inspect(member_id: int) -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(session.inspect_member, member_id)
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

    @app.get("/api/history")
    async def api_history(
        round: Optional[int] = Query(default=None, ge=0),
        from_round: Optional[int] = Query(default=None, ge=0),
        to_round: Optional[int] = Query(default=None, ge=0),
        member_id: Optional[int] = Query(default=None, ge=0),
        types: Optional[str] = Query(default=None),
        limit: int = Query(default=200, ge=1, le=1000),
    ) -> Dict[str, Any]:
        type_list = [t.strip() for t in types.split(",") if t.strip()] if types else None
        return await asyncio.to_thread(
            session.get_history,
            round_num=round,
            from_round=from_round,
            to_round=to_round,
            member_id=member_id,
            types=type_list,
            limit=limit,
        )

    @app.get("/api/members")
    async def api_members() -> Dict[str, Any]:
        roster = await asyncio.to_thread(session.get_member_roster)
        return {"members": roster}

    @app.post("/api/splice")
    async def api_splice(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        member_id = payload.get("member_id")
        action = payload.get("action")
        input_name = payload.get("input_name", payload.get("input"))
        value = payload.get("value")
        if member_id is None or not action or not input_name or value is None:
            raise HTTPException(
                status_code=400,
                detail="Splice requires 'member_id', 'action', 'input_name', and 'value'.",
            )
        try:
            result = await asyncio.to_thread(
                session.splice_member_gene,
                int(member_id),
                str(action),
                str(input_name),
                float(value),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        await _publish_current_frame()
        return result

    # ── Specimen Freezer & Champions Arena ───────────────────────────────────

    @app.get("/api/freezer")
    async def api_freezer_list() -> List[Dict[str, Any]]:
        return session.list_freezer()

    @app.post("/api/freezer/freeze")
    async def api_freezer_freeze(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        member_id = payload.get("member_id")
        if member_id is None:
            raise HTTPException(status_code=400, detail="Missing 'member_id'.")
        try:
            specimen = await asyncio.to_thread(
                session.freeze_member,
                int(member_id),
                payload.get("label"),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"ok": True, "specimen": specimen}

    @app.post("/api/freezer/drop")
    async def api_freezer_drop(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        specimen_id = payload.get("specimen_id")
        if not specimen_id or payload.get("r") is None or payload.get("c") is None:
            raise HTTPException(status_code=400, detail="Drop requires 'specimen_id', 'r', and 'c'.")
        try:
            result = await asyncio.to_thread(
                session.drop_specimen,
                str(specimen_id),
                int(payload["r"]),
                int(payload["c"]),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _notify_playback()
        await _publish_current_frame()
        return result

    @app.delete("/api/freezer/{specimen_id}")
    async def api_freezer_delete(specimen_id: str) -> Dict[str, Any]:
        deleted = session.delete_specimen(specimen_id)
        if not deleted:
            raise HTTPException(status_code=404, detail=f"Specimen {specimen_id!r} not found.")
        return {"ok": True}

    @app.post("/api/freezer/arena")
    async def api_freezer_arena(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        specimen_ids = payload.get("specimen_ids")
        if not isinstance(specimen_ids, list) or not specimen_ids:
            raise HTTPException(status_code=400, detail="Arena requires a non-empty 'specimen_ids' list.")
        try:
            result = await asyncio.to_thread(
                session.launch_arena,
                [str(sid) for sid in specimen_ids],
                rows=int(payload.get("rows", 20)),
                cols=int(payload.get("cols", 20)),
                copies_each=int(payload.get("copies_each", 4)),
                seed=int(payload.get("seed", 42)),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        _notify_playback()
        await _publish_current_frame()
        return result

    # ── 4x4 Multiverse Phase-Space Wall ──────────────────────────────────────

    @app.post("/api/multiverse/start")
    async def api_multiverse_start(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        try:
            return await asyncio.to_thread(
                session.start_multiverse,
                x_param=payload.get("x_param"),
                x_values=payload.get("x_values"),
                y_param=payload.get("y_param"),
                y_values=payload.get("y_values"),
                rows=int(payload.get("rows", 14)),
                cols=int(payload.get("cols", 14)),
                members=int(payload.get("members", 20)),
                seed=int(payload.get("seed", 42)),
                base_preset=str(payload.get("base_preset", "modern")),
                axis_preset=payload.get("axis_preset"),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    @app.post("/api/multiverse/step")
    async def api_multiverse_step(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        rounds = int(payload.get("rounds", 5))
        return await asyncio.to_thread(session.step_multiverse, rounds=rounds)

    @app.get("/api/multiverse/state")
    async def api_multiverse_state() -> Dict[str, Any]:
        return session.get_multiverse_state()

    @app.post("/api/multiverse/promote")
    async def api_multiverse_promote(payload: Dict[str, Any] = Body(default_factory=dict)) -> Dict[str, Any]:
        if payload.get("row") is None or payload.get("col") is None:
            raise HTTPException(status_code=400, detail="Promote requires 'row' and 'col'.")
        try:
            result = await asyncio.to_thread(
                session.promote_multiverse_cell,
                int(payload["row"]),
                int(payload["col"]),
                scale_up=bool(payload.get("scale_up", True)),
            )
        except KeyError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        _notify_playback()
        await _publish_current_frame()
        return result

    # ── Live Binary WebSocket Endpoint ───────────────────────────────────────

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        await websocket.accept()
        client = _WsClient(websocket)
        ws_clients.add(client)

        seq, initial = await asyncio.to_thread(session.get_versioned_frame)
        if initial:
            client.pending_seq = seq
            client.pending_frame = initial
            client.wakeup.set()

        sender_task = asyncio.create_task(_sender_loop(client))
        try:
            while not client.closed:
                raw_text = await websocket.receive_text()
                try:
                    msg = json.loads(raw_text)
                except json.JSONDecodeError:
                    _enqueue_direct(client, "json", {"ok": False, "error": "Invalid JSON message"})
                    continue

                if not isinstance(msg, dict):
                    continue
                cmd = str(msg.get("cmd", "")).strip().lower()
                if not cmd:
                    continue

                try:
                    if cmd == "replay_seek":
                        target_round = int(msg.get("round", 0))
                        frame = await asyncio.to_thread(session.get_replay_frame, target_round)
                        if frame is not None:
                            _enqueue_direct(client, "bytes", frame)
                        else:
                            _enqueue_direct(
                                client,
                                "json",
                                {"ok": False, "error": f"Replay round {target_round} unavailable"},
                            )
                    elif cmd == "laws":
                        updates = msg.get("updates", {})
                        await asyncio.to_thread(session.update_world_laws, updates)
                        await _publish_current_frame()
                    elif cmd == "brush":
                        await asyncio.to_thread(
                            session.apply_brush,
                            str(msg.get("kind", "")),
                            int(msg.get("r", 0)),
                            int(msg.get("c", 0)),
                            float(msg.get("radius", 1.5)),
                            msg.get("archetype"),
                        )
                        _notify_playback()
                        await _publish_current_frame()
                    else:
                        params = {k: v for k, v in msg.items() if k != "cmd"}
                        await asyncio.to_thread(session.handle_control, cmd, **params)
                        _notify_playback()
                        await _publish_current_frame()
                except Exception as exc:
                    _enqueue_direct(client, "json", {"ok": False, "cmd": cmd, "error": str(exc)})
        except WebSocketDisconnect:
            pass
        finally:
            client.closed = True
            ws_clients.discard(client)
            sender_task.cancel()
            with suppress(asyncio.CancelledError):
                await sender_task

    return app


def _parse_land_shape(spec: str) -> Tuple[int, int]:
    parts = spec.lower().split("x")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError(f"Expected RxC grid spec (e.g. 24x24), got: {spec!r}")
    return int(parts[0]), int(parts[1])


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Launch the Evolutionary Leviathan Playable Sandbox web server.",
    )
    parser.add_argument("--host", type=str, default="127.0.0.1", help="Bind host (default: 127.0.0.1)")
    parser.add_argument("--port", type=int, default=8050, help="Bind port (default: 8050)")
    parser.add_argument(
        "--preset",
        type=lambda value: value.strip().lower(),
        choices=PRESET_NAMES,
        default=DEFAULT_PRESET,
        help="Starting world preset (default: %(default)s)",
    )
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed override")
    parser.add_argument("--members", type=int, default=None, help="Optional initial population override")
    parser.add_argument("--land", type=_parse_land_shape, default=None, help="Optional grid shape RxC (e.g. 24x24)")
    parser.add_argument("--fps", type=float, default=8.0, help="Initial playback speed in rounds/sec (default: 8.0)")
    parser.add_argument("--paused", action="store_true", help="Start paused instead of auto-playing")
    parser.add_argument("--open", action="store_true", dest="open_browser", help="Open the sandbox in your default browser")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Console entry point for `leviathan-sandbox` and `scripts/run_sandbox.py`."""
    import uvicorn

    args = build_parser().parse_args(argv)
    overrides: Dict[str, Any] = {}
    if args.seed is not None:
        overrides["random_seed"] = int(args.seed)
    if args.members is not None:
        overrides["init_member_num"] = int(args.members)
    if args.land is not None:
        overrides["land_shape"] = args.land

    cfg = SimulationConfig.preset(args.preset, **overrides)
    app = create_app(
        config=cfg,
        preset=args.preset,
        auto_play=not bool(args.paused),
        fps=float(args.fps),
    )

    url = f"http://{args.host}:{args.port}/"
    print(f"Evolutionary Leviathan Sandbox listening on {url} (preset={args.preset}, ws={'on' if websockets_available() else 'http-fallback'})")

    if args.open_browser:
        def _open_later() -> None:
            time.sleep(0.8)
            with suppress(Exception):
                webbrowser.open(url)

        threading.Thread(target=_open_later, daemon=True).start()

    uvicorn.run(app, host=args.host, port=int(args.port), log_level="info")
    return 0


__all__ = [
    "STATIC_DIR",
    "build_parser",
    "create_app",
    "main",
    "websockets_available",
]
