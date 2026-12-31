"""FastAPI TestClient integration tests for the Playable Sandbox (`sandbox/app.py`)."""

from __future__ import annotations

import base64
import struct

from fastapi.testclient import TestClient
import pytest

from evolutionary import SimulationConfig, unpack_binary_frame
from sandbox.app import build_parser, create_app


@pytest.fixture
def client():
    cfg = SimulationConfig.preset(
        "modern",
        init_member_num=12,
        land_shape=(10, 10),
        random_seed=42,
    )
    app = create_app(config=cfg, preset="modern", auto_play=False)
    with TestClient(app) as tc:
        yield tc


def _assert_valid_lvf1(raw: bytes) -> dict:
    assert len(raw) >= 20
    magic, round_num, H, W, json_len, flags = struct.unpack("<4sIHHII", raw[:20])
    assert magic == b"LVF1"
    assert H > 0 and W > 0
    assert (flags & 1) == 1
    expected_len = 20 + 13 * H * W + json_len
    assert len(raw) == expected_len
    unpacked = unpack_binary_frame(raw)
    assert unpacked["round"] == round_num
    assert (unpacked["H"], unpacked["W"]) == (H, W)
    return unpacked


# ── Static, Health, State & Binary Frame ─────────────────────────────────────


def test_static_health_state_and_binary_frame(client: TestClient):
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "text/html" in r_index.headers["content-type"]
    assert "<canvas" in r_index.text.lower()

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "decodeBinaryFrame" in r_js.text

    r_renderer = client.get("/static/renderer.js")
    assert r_renderer.status_code == 200
    assert "LVF1" in r_renderer.text

    r_health = client.get("/api/health")
    assert r_health.status_code == 200
    health = r_health.json()
    assert health["status"] == "ok"
    assert isinstance(health["websockets_available"], bool)

    r_state = client.get("/api/state")
    assert r_state.status_code == 200
    state = r_state.json()
    assert "metadata" in state
    assert "presets" in state
    assert "tour_chapters" in state
    assert "freezer" in state
    assert isinstance(state["freezer"], list)
    assert len(state["tour_chapters"]) >= 5

    r_frame = client.get("/api/frame.bin")
    assert r_frame.status_code == 200
    assert "application/octet-stream" in r_frame.headers["content-type"]
    frame = _assert_valid_lvf1(r_frame.content)
    assert (frame["H"], frame["W"]) == (10, 10)
    assert frame["metadata"]["metrics"]["population"] == 12


def test_default_world_and_reset_use_minimal_preset():
    assert build_parser().parse_args([]).preset == "minimal"
    with TestClient(create_app()) as client:
        state = client.get("/api/state").json()
        assert state["preset"] == "minimal"
        assert state["presets"][0]["id"] == "minimal"
        assert {p["id"] for p in state["presets"]} == set(SimulationConfig.PRESET_NAMES)

        frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
        assert (frame["H"], frame["W"]) == (24, 24)
        assert frame["metadata"]["metrics"]["population"] == 36
        laws = frame["metadata"]["laws"]
        assert laws == state["metadata"]["laws"]
        assert laws["direct_memory_only"] is True
        assert laws["adjacent_reproduction"] is True
        assert laws["color_visible"] is False
        assert laws["color_schisms"] is False
        assert laws["color_adopt_prob"] == 0.0
        assert laws["parameter_influence"] == 0.0
        assert laws["trade_synergy"] == 1.0
        assert laws["seasonal_amplitude"] == 0.0
        assert laws["learning_mode"] == "none"

        agent_id = frame["metadata"]["agents"][0]["id"]
        genes = client.get(f"/api/inspect/{agent_id}").json()["editable_genes"]
        assert "bias" in {gene["input"] for gene in genes}
        assert not {"same_color", "benefit_overlap", "recent_help_received", "recent_harm_received"} & {
            gene["input"] for gene in genes
        }

        result = client.post("/api/control", json={"cmd": "reset", "seed": 7}).json()
        assert result["preset"] == "minimal"
        assert client.get("/api/state").json()["metadata"]["laws"] == laws

        result = client.post("/api/control", json={"cmd": "preset", "preset": "modern"}).json()
        assert result["preset"] == "modern"
        modern_laws = client.get("/api/state").json()["metadata"]["laws"]
        assert modern_laws["color_visible"] is True
        assert modern_laws["trade_synergy"] == 1.15

        result = client.post("/api/control", json={"cmd": "preset", "preset": "minimal"}).json()
        assert result["preset"] == "minimal"
        assert client.get("/api/state").json()["metadata"]["laws"] == laws


# ── Simulation Control, Tour Chapters & Live World Laws ──────────────────────


def test_control_step_pause_speed_preset_chapter_and_reset(client: TestClient):
    r_step = client.post("/api/control", json={"cmd": "step"})
    assert r_step.status_code == 200
    data = r_step.json()
    assert data["ok"] is True
    assert data["round"] == 1

    r_pause = client.post("/api/control", json={"cmd": "pause"})
    assert r_pause.status_code == 200
    assert r_pause.json()["paused"] is True

    r_speed = client.post("/api/control", json={"cmd": "speed", "fps": 18})
    assert r_speed.status_code == 200
    assert r_speed.json()["fps"] == pytest.approx(18.0)

    r_preset = client.post(
        "/api/control",
        json={"cmd": "preset", "preset": "mountain_divide", "rows": 10, "cols": 10, "members": 12, "seed": 7},
    )
    assert r_preset.status_code == 200
    assert r_preset.json()["ok"] is True
    assert r_preset.json()["round"] == 0

    r_chapter = client.post("/api/control", json={"cmd": "chapter", "chapter_id": "neighbors_raids"})
    assert r_chapter.status_code == 200
    ch_data = r_chapter.json()
    assert ch_data["ok"] is True
    assert ch_data["active_chapter"] == "neighbors_raids"

    r_reset = client.post(
        "/api/control",
        json={"cmd": "reset", "rows": 8, "cols": 8, "members": 8, "seed": 9},
    )
    assert r_reset.status_code == 200
    assert r_reset.json()["round"] == 0
    frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    assert (frame["H"], frame["W"]) == (8, 8)


def test_laws_live_update(client: TestClient):
    updates = {
        "color_visible": False,
        "loot_efficiency": 0.4,
        "attack_cost": 3.5,
        "trade_synergy": 1.3,
        "learning_mode": "baldwin",
    }
    resp = client.post("/api/laws", json={"updates": updates})
    assert resp.status_code == 200
    payload = resp.json()
    assert payload["ok"] is True
    laws = payload["laws"]
    assert laws["color_visible"] is False
    assert laws["loot_efficiency"] == pytest.approx(0.4)
    assert laws["attack_cost"] == pytest.approx(3.5)
    assert laws["trade_synergy"] == pytest.approx(1.3)
    assert laws["learning_mode"] == "baldwin"


# ── God-Mode Brushes ─────────────────────────────────────────────────────────


def test_all_brushes_via_api(client: TestClient):
    brush_calls = [
        {"kind": "wall", "r": 2, "c": 2, "radius": 1.0},
        {"kind": "pass", "r": 2, "c": 2, "radius": 1.0},
        {"kind": "oasis", "r": 3, "c": 3, "radius": 1.5},
        {"kind": "desert", "r": 4, "c": 4, "radius": 1.5},
        {"kind": "famine", "r": 5, "c": 5, "radius": 2.0},
        {"kind": "clear_bridge", "r": 5, "c": 5, "radius": 2.5},
        {"kind": "iron_curtain", "r": 5, "c": 5, "radius": 2.5},
        {"kind": "drop_archetype", "r": 1, "c": 1, "radius": 1.0, "archetype": "trojan_betrayer"},
    ]
    for body in brush_calls:
        resp = client.post("/api/brush", json=body)
        assert resp.status_code == 200, f"Brush failed for {body}: {resp.text}"
        data = resp.json()
        assert data["ok"] is True
        assert "affected" in data

    # Verify wall side-effect actually shows up in binary frame passable buffer
    client.post("/api/brush", json={"kind": "wall", "r": 0, "c": 0, "radius": 0.5})
    frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    assert int(frame["passable"][0, 0]) == 0


# ── Glass Brain Inspector & Gene Splicing ────────────────────────────────────


def test_inspect_member_and_splice_gene(client: TestClient):
    client.post("/api/control", json={"cmd": "step"})
    frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    agent_id = frame["metadata"]["agents"][0]["id"]

    r_ins = client.get(f"/api/inspect/{agent_id}")
    assert r_ins.status_code == 200
    ins = r_ins.json()
    assert ins["id"] == agent_id
    assert "personality_bars" in ins
    assert "editable_genes" in ins
    assert "ego_links" in ins

    r_splice = client.post(
        "/api/splice",
        json={"member_id": agent_id, "action": "attack", "input_name": "same_color", "value": -0.75},
    )
    assert r_splice.status_code == 200
    spliced = r_splice.json()
    assert spliced["ok"] is True
    assert spliced["inspector"]["id"] == agent_id
    matching = [
        g
        for g in spliced["inspector"]["editable_genes"]
        if g["action"] == "attack" and g["input"] == "same_color"
    ]
    assert len(matching) == 1
    assert matching[0]["value"] == pytest.approx(-0.75)

    # Non-existent member returns 404
    r_missing = client.get("/api/inspect/999999")
    assert r_missing.status_code == 404


# ── Specimen Freezer Lifecycle & Champions Arena ─────────────────────────────


def test_specimen_freezer_lifecycle_and_arena(client: TestClient):
    frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    id_a = frame["metadata"]["agents"][0]["id"]
    id_b = frame["metadata"]["agents"][1]["id"]

    # Freeze two specimens
    r_f1 = client.post("/api/freezer/freeze", json={"member_id": id_a, "label": "Alpha Raider"})
    assert r_f1.status_code == 200
    spec_1 = r_f1.json()["specimen"]
    spec_1_id = spec_1["id"]

    r_f2 = client.post("/api/freezer/freeze", json={"member_id": id_b, "label": "Beta Trader"})
    assert r_f2.status_code == 200
    spec_2_id = r_f2.json()["specimen"]["id"]

    # List freezer (returns JSON list of specimen objects)
    r_list = client.get("/api/freezer")
    assert r_list.status_code == 200
    listed = r_list.json()
    assert isinstance(listed, list)
    listed_ids = {s["id"] for s in listed}
    assert {spec_1_id, spec_2_id}.issubset(listed_ids)

    # Drop a specimen onto the grid
    r_drop = client.post("/api/freezer/drop", json={"specimen_id": spec_1_id, "r": 0, "c": 0})
    assert r_drop.status_code == 200
    assert r_drop.json()["ok"] is True
    assert isinstance(r_drop.json()["member_id"], int)

    # Launch Champions Arena with both specimens
    r_arena = client.post(
        "/api/freezer/arena",
        json={"specimen_ids": [spec_1_id, spec_2_id], "rows": 10, "cols": 10, "copies_each": 3, "seed": 13},
    )
    assert r_arena.status_code == 200
    arena_resp = r_arena.json()
    assert arena_resp["ok"] is True
    assert arena_resp["population"] == 6
    arena_frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    assert arena_frame["metadata"]["metrics"]["population"] == 6

    # Delete a specimen
    r_del = client.delete(f"/api/freezer/{spec_1_id}")
    assert r_del.status_code == 200
    assert r_del.json()["ok"] is True
    after_ids = {s["id"] for s in client.get("/api/freezer").json()}
    assert spec_1_id not in after_ids


# ── Instant Replay ───────────────────────────────────────────────────────────


def test_instant_replay_historical_frame(client: TestClient):
    for _ in range(5):
        resp = client.post("/api/control", json={"cmd": "step"})
        assert resp.status_code == 200

    live_frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    avail = live_frame["metadata"]["replay_available_rounds"]
    assert len(avail) == 2
    assert avail[0] <= 2 <= avail[1]
    assert avail[1] == 5

    r_hist = client.get("/api/frame.bin?round=2")
    assert r_hist.status_code == 200
    hist_frame = _assert_valid_lvf1(r_hist.content)
    assert hist_frame["round"] == 2
    assert hist_frame["metadata"]["round"] == 2

    # Pause control response preserves live replay bounds [0, 5] rather than shrinking to historical frame round
    r_pause = client.post("/api/control", json={"cmd": "pause"})
    assert r_pause.status_code == 200
    assert r_pause.json()["replay_available_rounds"] == [0, 5]

    # Missing round outside ring buffer returns 404
    r_missing = client.get("/api/frame.bin?round=999")
    assert r_missing.status_code == 404


# ── WebSocket Live Stream ────────────────────────────────────────────────────


def test_websocket_live_binary_frames_and_commands(client: TestClient):
    with client.websocket_connect("/ws/live") as ws:
        initial = ws.receive_bytes()
        f0 = _assert_valid_lvf1(initial)
        r0 = f0["round"]

        ws.send_json({"cmd": "step"})
        stepped = ws.receive_bytes()
        f1 = _assert_valid_lvf1(stepped)
        assert f1["round"] == r0 + 1

        ws.send_json({"cmd": "laws", "updates": {"trade_synergy": 1.42}})
        updated = ws.receive_bytes()
        f2 = _assert_valid_lvf1(updated)
        assert f2["metadata"]["laws"]["trade_synergy"] == pytest.approx(1.42)

        ws.send_json({"cmd": "replay_seek", "round": r0})
        replayed = ws.receive_bytes()
        f_rep = _assert_valid_lvf1(replayed)
        assert f_rep["round"] == r0


# ── 4x4 Multiverse Grid & Promote ────────────────────────────────────────────


def test_multiverse_start_step_state_and_promote(client: TestClient):
    r_start = client.post(
        "/api/multiverse/start",
        json={
            "x_param": "attack_cost",
            "x_values": [0.0, 1.5, 3.0, 5.0],
            "y_param": "parameter_influence",
            "y_values": [0.0, 0.03, 0.08, 0.2],
            "rows": 8,
            "cols": 8,
            "members": 8,
            "seed": 42,
        },
    )
    assert r_start.status_code == 200
    start_data = r_start.json()
    assert len(start_data["cells"]) == 16

    r_step = client.post("/api/multiverse/step", json={"rounds": 2})
    assert r_step.status_code == 200
    step_data = r_step.json()
    assert len(step_data["cells"]) == 16
    for cell in step_data["cells"]:
        assert cell["round"] >= 1
        assert (cell["H"], cell["W"]) == (8, 8)
        rgb_bytes = base64.b64decode(cell["rgb_b64"])
        assert len(rgb_bytes) == 8 * 8 * 3
        assert "dominant_color_share" in cell
        assert "clear_density" in cell
        assert "sparkline" in cell

    r_state = client.get("/api/multiverse/state")
    assert r_state.status_code == 200
    assert len(r_state.json()["cells"]) == 16

    r_promote = client.post("/api/multiverse/promote", json={"row": 1, "col": 2, "scale_up": False})
    assert r_promote.status_code == 200
    prom = r_promote.json()
    assert prom["ok"] is True
    assert prom["laws"]["attack_cost"] == pytest.approx(3.0)
    assert prom["laws"]["parameter_influence"] == pytest.approx(0.03)
    # Verify promoted world law took effect in main Petri Dish frame
    frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    assert frame["metadata"]["laws"]["attack_cost"] == pytest.approx(3.0)
    assert frame["metadata"]["laws"]["parameter_influence"] == pytest.approx(0.03)


# ── Pause / Play Reliability, Control Sequencing & Non-Blocking WS Broadcast ─


def test_pause_stops_autoplay_and_increments_control_seq():
    import time

    cfg = SimulationConfig.preset(
        "modern",
        init_member_num=12,
        land_shape=(10, 10),
        random_seed=42,
    )
    app = create_app(config=cfg, auto_play=True, fps=20.0)
    with TestClient(app) as tc:
        # Let autoplay advance at least 1 round
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            meta = _assert_valid_lvf1(tc.get("/api/frame.bin").content)["metadata"]
            if meta["round"] >= 1:
                break
            time.sleep(0.03)
        assert meta["round"] >= 1
        assert meta["paused"] is False

        # Pause via /api/control
        r_pause = tc.post("/api/control", json={"cmd": "pause"})
        assert r_pause.status_code == 200
        p_data = r_pause.json()
        assert p_data["paused"] is True
        seq1 = p_data["control_seq"]
        assert isinstance(seq1, int) and seq1 >= 1

        frame_after_pause = _assert_valid_lvf1(tc.get("/api/frame.bin").content)
        assert frame_after_pause["metadata"]["paused"] is True
        assert frame_after_pause["metadata"]["control_seq"] == seq1
        paused_round = frame_after_pause["round"]

        # Confirm simulation remains stopped while paused
        time.sleep(0.25)
        frame_later = _assert_valid_lvf1(tc.get("/api/frame.bin").content)
        assert frame_later["round"] == paused_round
        assert frame_later["metadata"]["paused"] is True

        # Resume and verify control_seq increases and rounds advance again
        r_play = tc.post("/api/control", json={"cmd": "play", "fps": 20})
        assert r_play.status_code == 200
        assert r_play.json()["paused"] is False
        assert r_play.json()["control_seq"] > seq1

        deadline = time.monotonic() + 2.0
        advanced = False
        while time.monotonic() < deadline:
            if _assert_valid_lvf1(tc.get("/api/frame.bin").content)["round"] > paused_round:
                advanced = True
                break
            time.sleep(0.03)
        assert advanced

        # Pause again before teardown
        assert tc.post("/api/control", json={"cmd": "pause"}).json()["paused"] is True


def test_static_assets_disable_stale_browser_cache(client: TestClient):
    r_index = client.get("/")
    assert r_index.status_code == 200
    assert "no-cache" in r_index.headers.get("cache-control", "")

    r_js = client.get("/static/app.js")
    assert r_js.status_code == 200
    assert "no-cache" in r_js.headers.get("cache-control", "")


def test_stalled_second_ws_client_cannot_block_pause():
    """Regression test: a backgrounded/unreading WS tab must not block pause or emit stale paused=False."""
    import asyncio
    import json
    import socket
    import threading
    import time
    import uvicorn
    import websockets

    # Pick an available ephemeral localhost port
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    cfg = SimulationConfig.preset(
        "modern",
        init_member_num=16,
        land_shape=(12, 12),
        random_seed=42,
    )
    app = create_app(config=cfg, auto_play=True, fps=25.0)
    server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error"))
    thread = threading.Thread(target=server.run, daemon=True)
    thread.start()

    # Wait for server to bind
    deadline = time.monotonic() + 5.0
    while not server.started and time.monotonic() < deadline:
        time.sleep(0.02)
    assert server.started

    async def _run() -> None:
        ws_url = f"ws://127.0.0.1:{port}/ws/live"
        # Client 1 connects and deliberately stops reading (simulating a throttled background tab)
        ws_stalled = await websockets.connect(ws_url, max_size=None)
        ws_active = await websockets.connect(ws_url, max_size=None)
        try:
            # Let several live frames stream while ws_stalled never drains
            for _ in range(5):
                raw = await asyncio.wait_for(ws_active.recv(), timeout=2.0)
                _assert_valid_lvf1(raw)

            for _ in range(12):
                await ws_active.send(json.dumps({"cmd": "play", "fps": 25}))
                await asyncio.sleep(0.03)
                await ws_active.send(json.dumps({"cmd": "pause"}))

                # Wait until the paused=True frame arrives (bounded by 2s), then verify
                # no stale paused=False frame follows it.
                frames = []
                got_paused = False
                end_at = time.monotonic() + 2.0
                while time.monotonic() < end_at:
                    timeout = 0.06 if got_paused else 0.5
                    try:
                        raw = await asyncio.wait_for(ws_active.recv(), timeout=timeout)
                        if isinstance(raw, bytes):
                            meta = _assert_valid_lvf1(raw)["metadata"]
                            frames.append(meta)
                            if meta["paused"] is True:
                                got_paused = True
                    except asyncio.TimeoutError:
                        if got_paused:
                            break

                assert app.state.session.paused is True
                assert got_paused, f"Never received paused=True frame; got: {frames[-4:]}"
                saw_paused = False
                for meta in frames:
                    if meta["paused"] is True:
                        saw_paused = True
                    elif saw_paused:
                        raise AssertionError(f"Stale paused=False frame arrived after paused=True: {frames[-4:]}")
                assert frames[-1]["paused"] is True
        finally:
            await ws_active.close()
            await ws_stalled.close()

    try:
        asyncio.run(_run())
    finally:
        server.should_exit = True
        thread.join(timeout=5.0)


# ── Forensic Round Trace, Autopsy, and Member Roster ─────────────────────────


def test_history_and_members_endpoints_and_inspector_trace(client: TestClient):
    for _ in range(4):
        assert client.post("/api/control", json={"cmd": "step"}).status_code == 200

    # Single-round trace query
    r_hist = client.get("/api/history?round=4")
    assert r_hist.status_code == 200
    h = r_hist.json()
    assert h["mode"] == "round"
    assert h["round"] == 4
    assert h["found"] is True
    assert isinstance(h["events"], list)
    assert isinstance(h["member_deltas"], list) and len(h["member_deltas"]) > 0
    assert "counts" in h and "digest" in h
    assert h["available_rounds"][-1] == 4

    # Cross-round timeline query
    r_all = client.get("/api/history?limit=100")
    assert r_all.status_code == 200
    tl = r_all.json()
    assert tl["mode"] == "timeline"
    assert isinstance(tl["events"], list)
    assert isinstance(tl["rounds"], list) and len(tl["rounds"]) >= 4

    # Member roster lists living and deceased members
    r_roster = client.get("/api/members")
    assert r_roster.status_code == 200
    roster = r_roster.json()["members"]
    assert len(roster) >= 12
    sample_id = roster[0]["id"]

    # Member-filtered history + enriched Glass Brain fields
    r_mhist = client.get(f"/api/history?member_id={sample_id}&limit=50")
    assert r_mhist.status_code == 200
    for ev in r_mhist.json()["events"]:
        pids = ev.get("parent_ids") or []
        assert sample_id in (ev.get("actor_id"), ev.get("target_id")) or sample_id in pids

    r_ins = client.get(f"/api/inspect/{sample_id}")
    assert r_ins.status_code == 200
    ins = r_ins.json()
    assert "upkeep_per_round" in ins
    assert "combat_margin" in ins
    assert "death_record" in ins
    assert isinstance(ins["round_history"], list) and len(ins["round_history"]) >= 1
    assert isinstance(ins["recent_events"], list)


def test_deterministic_upkeep_after_combat_autopsy_and_chronicle():
    """Verify forensic autopsy, Chronicle death headline, and roster for an upkeep-after-combat death."""
    cfg = SimulationConfig.preset("modern", random_seed=42)
    app = create_app(config=cfg, auto_play=False)
    with TestClient(app) as tc:
        assert tc.post("/api/control", json={"cmd": "step", "steps": 40}).status_code == 200

        # Find a deterministic multi-attacker upkeep_after_combat death from the forensic timeline
        tl = tc.get("/api/history?types=death&limit=200").json()
        state = tc.get("/api/state").json()
        chronicle_death_headlines = [
            c["headline"] for c in state["metadata"]["chronicle"] if c["kind"] == "death"
        ]
        target_death = next(
            (
                ev
                for ev in tl["events"]
                if ev.get("cause") == "upkeep_after_combat"
                and len(ev.get("attackers") or []) >= 2
                and (ev.get("land_lost") or 0) >= 6
                and any(str(ev.get("actor_name")) in h for h in chronicle_death_headlines)
            ),
            None,
        )
        if target_death is None:
            target_death = next(
                (
                    ev
                    for ev in tl["events"]
                    if ev.get("cause") == "upkeep_after_combat"
                    and len(ev.get("attackers") or []) >= 1
                    and any(str(ev.get("actor_name")) in h for h in chronicle_death_headlines)
                ),
                None,
            )
        assert target_death is not None, "Expected at least one notable upkeep_after_combat death in first 40 rounds"
        death_round = int(target_death["round"])
        victim_id = int(target_death["actor_id"])
        victim_name = str(target_death["actor_name"])

        # Round trace captures the death with exact cause, upkeep, and attacker breakdown
        hist = tc.get(f"/api/history?round={death_round}").json()
        assert hist["found"] is True
        matched_deaths = [d for d in hist["deaths"] if d["actor_id"] == victim_id]
        assert len(matched_deaths) == 1
        death_ev = matched_deaths[0]
        assert death_ev["cause"] == "upkeep_after_combat"
        assert death_ev["land_lost"] >= 6
        assert death_ev["upkeep"] >= 15.0
        assert death_ev["cargo_left"] < 2000.0
        assert len(death_ev["attackers"]) >= 1

        # Glass Brain autopsy matches and preserves recent round history
        ins = tc.get(f"/api/inspect/{victim_id}").json()
        assert ins["alive"] is False
        assert ins["death_record"]["round"] == death_round
        assert ins["death_record"]["cause"] == "upkeep_after_combat"
        assert ins["round_history"][0]["round"] == death_round
        assert ins["round_history"][0]["died"] is True

        # Chronicle emitted a notable death headline for this creature
        assert any(
            victim_name in h for h in chronicle_death_headlines
        )

        # Deceased member appears in /api/members roster
        roster = tc.get("/api/members").json()["members"]
        victim_row = [m for m in roster if m["id"] == victim_id][0]
        assert victim_row["alive"] is False
        assert victim_row["death_round"] == death_round
        assert victim_row["death_cause"] == "upkeep_after_combat"


def test_frame_events_capped_while_preserving_high_signal_events(client: TestClient):
    """LVF1 binary frames cap routine offer spam while preserving deaths, schisms, and total count."""
    session = client.app.state.session
    island = session.engine.island
    synthetic = [
        {
            "type": "offer",
            "round": 1,
            "actor_id": 0,
            "target_id": 1,
            "from_pos": [0, 0],
            "to_pos": [1, 1],
            "amount": float(i + 1),
            "actor_rgb": [200, 100, 50],
            "target_rgb": [50, 100, 200],
            "same_color": False,
            "coalition_id": 0,
        }
        for i in range(600)
    ]
    synthetic.append(
        {
            "type": "death",
            "round": 1,
            "actor_id": 2,
            "target_id": None,
            "from_pos": [2, 2],
            "to_pos": [2, 2],
            "amount": 0.0,
            "actor_rgb": [200, 50, 50],
            "target_rgb": [200, 50, 50],
            "same_color": False,
            "coalition_id": 2,
        }
    )
    synthetic.append(
        {
            "type": "schism",
            "round": 1,
            "actor_id": 3,
            "target_id": 4,
            "from_pos": [3, 3],
            "to_pos": [4, 4],
            "amount": 10.0,
            "actor_rgb": [180, 50, 220],
            "target_rgb": [50, 200, 100],
            "same_color": True,
            "coalition_id": 3,
        }
    )
    island.last_round_events = synthetic
    session._invalidate_cache()

    frame = _assert_valid_lvf1(client.get("/api/frame.bin").content)
    meta = frame["metadata"]
    assert meta["total_round_events"] == 602
    assert len(meta["events"]) <= 240
    types_present = {ev["type"] for ev in meta["events"]}
    assert "death" in types_present
    assert "schism" in types_present
