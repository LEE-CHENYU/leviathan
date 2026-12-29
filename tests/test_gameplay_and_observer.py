"""Tests for balanced game mechanics, standing mechanism deltas, and observer API."""

import tempfile

import pytest
from starlette.testclient import TestClient

from kernel.execution_sandbox import SandboxContext
from kernel.schemas import WorldConfig
from kernel.subprocess_sandbox import SubprocessSandbox
from kernel.world_kernel import WorldKernel
from scripts.run_server import build_app


class TestBalancedGameMechanics:
    def _make_kernel(self, members=5, land=(10, 10), seed=42):
        tmpdir = tempfile.mkdtemp()
        config = WorldConfig(init_member_number=members, land_shape=land, random_seed=seed)
        return WorldKernel(config, save_path=tmpdir)

    def test_snapshot_is_pure_and_repeatable(self):
        """Calling get_snapshot() twice must not mutate RNG or change state_hash."""
        wk = self._make_kernel()
        s1 = wk.get_snapshot()
        s2 = wk.get_snapshot()
        assert s1.state_hash == s2.state_hash
        assert "owner_grid" in s1.land
        assert len(s1.land["owner_grid"]) == 10
        assert "season" in s1.land

    def test_expand_works_without_manual_get_neighbors(self):
        """expand() lazily refreshes adjacent tiles and grows land_num."""
        wk = self._make_kernel()
        wk.begin_round()
        m0 = wk._execution.current_members[0]
        m0.cargo = 50.0
        old_land = m0.land_num
        old_cargo = m0.cargo

        res = wk.apply_intended_actions([{"action": "expand", "member_id": m0.id}])
        assert res[0]["applied"] is True
        assert m0.land_num == old_land + 1
        assert m0.cargo < old_cargo  # expansion costs cargo
        assert any(e["type"] == "expand" and e["actor_id"] == m0.id for e in wk._execution.round_events)

    def test_action_budget_prevents_spam(self):
        """Per-round action caps prevent unlimited expand or attack spam."""
        wk = self._make_kernel()
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo = 100.0
        res = wk.apply_intended_actions([
            {"action": "expand", "member_id": m0.id},
            {"action": "expand", "member_id": m0.id},
            {"action": "attack", "member_id": m0.id, "target_id": m1.id},
            {"action": "attack", "member_id": m0.id, "target_id": m1.id},
        ])
        assert res[0]["applied"] is True
        assert res[1]["applied"] is False and res[1]["error"] == "expand_limit_reached"
        assert res[2]["applied"] is True
        assert res[3]["applied"] is False and res[3]["error"] == "attack_limit_reached"

    def test_earned_reciprocity_and_bilateral_alliance(self):
        """Fresh members start with no fake allies; mutual offers form a real alliance & trade dividend."""
        wk = self._make_kernel()
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo = 40.0
        m1.cargo = 40.0
        assert wk._execution._count_mutual_allies(m0, exclude_id=-1) == []

        # First unilateral offer: NOT reciprocal yet
        wk.apply_intended_actions([{"action": "offer", "member_id": m0.id, "target_id": m1.id}])
        ev1 = [e for e in wk._execution.round_events if e["type"] == "offer"][-1]
        assert ev1["reciprocal"] is False

        # Second offer back from m1 -> m0: NOW reciprocal & earns trade dividend!
        wk.apply_intended_actions([{"action": "offer", "member_id": m1.id, "target_id": m0.id}])
        ev2 = [e for e in wk._execution.round_events if e["type"] == "offer"][-1]
        assert ev2["reciprocal"] is True
        assert ev2["trade_dividend"] > 0

        # Bilateral alliance is now active
        assert m1.id in wk._execution._count_mutual_allies(m0, exclude_id=-1)
        assert m0.id in wk._execution._count_mutual_allies(m1, exclude_id=-1)

    def test_attack_transfers_loot_and_inflicts_recoil(self):
        """Attack transfers loot (minus spoilage) and applies realistic combat recoil."""
        wk = self._make_kernel()
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.vitality, m0.cargo = 80.0, 20.0
        m1.vitality, m1.cargo = 80.0, 50.0

        wk.apply_intended_actions([{"action": "attack", "member_id": m0.id, "target_id": m1.id}])
        assert m1.vitality < 80.0
        assert m1.cargo < 50.0
        assert m0.cargo > 20.0     # attacker received loot
        assert m0.vitality < 80.0  # attacker suffered combat recoil

    def test_consume_uses_cargo_before_vitality_and_spoils_excess(self):
        """A low-vitality member with ample cargo survives consumption; excess >40 spoils."""
        wk = self._make_kernel()
        wk.begin_round()
        m0 = wk._execution.current_members[0]
        m0.vitality = 8.0
        m0.cargo = 80.0

        wk._execution.consume()
        assert m0 in wk._execution.current_members  # survived!
        assert m0.vitality > 8.0                   # recovered from surplus cargo
        assert m0.cargo < 80.0                     # ate & spoiled surplus

    def test_standing_mechanism_deltas_and_real_round_metrics(self):
        """SubprocessSandbox returns mechanism deltas; WorldKernel applies bounded deltas and real trade/conflict metrics."""
        wk = self._make_kernel()
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo, m1.cargo = 30.0, 30.0

        wk.apply_intended_actions([
            {"action": "offer", "member_id": m0.id, "target_id": m1.id},
            {"action": "attack", "member_id": m1.id, "target_id": m0.id},
        ])

        sb = SubprocessSandbox()
        code = (
            "def propose_modification(execution_engine):\n"
            "    if execution_engine.season in ('Spring', 'Summer', 'Autumn', 'Winter'):\n"
            "        for m in execution_engine.current_members:\n"
            "            m.cargo += 3.5\n"
        )
        res = sb.execute_mechanism_code(code, SandboxContext(execution_engine=wk._execution, member_index=0))
        assert res.success is True
        assert len(res.member_deltas) == 5

        before_cargo = m0.cargo
        applied = wk.apply_mechanism_deltas(res.member_deltas, mechanism_id="m1", description="Seasonal stimulus")
        assert len(applied) == 5
        assert m0.cargo == pytest.approx(before_cargo + 3.5, abs=0.05)

        receipt = wk.settle_round(seed=1)
        assert receipt.round_metrics["trade_volume"] > 0
        assert receipt.round_metrics["conflict_count"] == 1


class TestObserverAndResetAPI:
    def test_observer_agents_chronicle_messages_and_reset(self):
        app = build_app(members=4, land_w=8, land_h=8, seed=99)
        client = TestClient(app)

        # Register two agents
        r0 = client.post("/v1/agents/register", json={"name": "Diplomat", "description": "Peace builder"}).json()
        r1 = client.post("/v1/agents/register", json={"name": "Merchant", "description": "Trader"}).json()

        agents = client.get("/v1/agents").json()
        assert len(agents) == 2
        assert "api_key" not in agents[0]

        kernel = app.state.leviathan["kernel"]
        kernel.begin_round()
        kernel.apply_intended_actions([
            {"action": "expand", "member_id": r0["member_id"]},
            {"action": "offer", "member_id": r0["member_id"], "target_id": r1["member_id"]},
            {"action": "message", "from_id": r0["member_id"], "to_id": r1["member_id"], "message": "Let us trade!"},
        ])
        kernel.settle_round(seed=1)

        obs = client.get("/v1/world/observer").json()
        assert obs["world"]["round_id"] == 1
        assert obs["world"]["season"] == "Spring"
        assert len(obs["snapshot"]["land"]["owner_grid"]) == 8
        assert obs["member_directory"][str(r0["member_id"])]["agent_name"] == "Diplomat"
        assert len(obs["messages"]) == 1
        assert obs["messages"][0]["message"] == "Let us trade!"
        assert len(obs["chronicle"]) == 1

        # Reset world in-place
        old_world_id = obs["world"]["world_id"]
        reset_resp = client.post("/v1/admin/reset?seed=1234")
        assert reset_resp.status_code == 200
        reset_data = reset_resp.json()
        assert reset_data["status"] == "reset"
        assert reset_data["world_id"] != old_world_id

        obs_after = client.get("/v1/world/observer").json()
        assert obs_after["world"]["round_id"] == 0
        assert obs_after["world"]["member_count"] == 4
        assert obs_after["agents"] == []
        assert obs_after["messages"] == []
        assert obs_after["round_snapshots"] == {}


class TestConsensualReproductionAndLineage:
    def _make_kernel(self, members=5, land=(12, 12), seed=42):
        tmpdir = tempfile.mkdtemp()
        config = WorldConfig(init_member_number=members, land_shape=land, random_seed=seed)
        return WorldKernel(config, save_path=tmpdir)

    def test_bear_requires_bilateral_alliance_and_creates_gen1_heir(self):
        wk = self._make_kernel()
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        for m in (m0, m1):
            m.age = 30
            m.vitality = 85.0
            m.cargo = 60.0
            while m.land_num < 5:
                wk._execution._expand(m, free=True)

        # Without bilateral alliance consent -> rejected
        res_no_consent = wk.apply_intended_actions([{"action": "bear", "member_id": m0.id, "target_id": m1.id}])
        assert res_no_consent[0]["applied"] is False
        assert "consent" in res_no_consent[0]["error"]

        # Forge genuine bilateral alliance via mutual offers
        wk.apply_intended_actions([
            {"action": "offer", "member_id": m0.id, "target_id": m1.id},
            {"action": "offer", "member_id": m1.id, "target_id": m0.id},
        ])
        m0.cargo, m1.cargo = 60.0, 60.0

        # Reset action budget via next round, then bear via SubprocessSandbox
        wk.settle_round(seed=1)
        wk.begin_round()
        m0.cargo, m1.cargo = 60.0, 60.0
        sb = SubprocessSandbox()
        code = (
            "def agent_action(execution_engine, member_index):\n"
            "    me = execution_engine.current_members[member_index]\n"
            "    partner = next(m for m in execution_engine.current_members if m.id == 1)\n"
            "    execution_engine.bear(me, partner)\n"
        )
        sres = sb.execute_agent_code(code, SandboxContext(execution_engine=wk._execution, member_index=0))
        assert sres.success is True
        assert sres.intended_actions == [{"action": "bear", "member_id": m0.id, "target_id": m1.id}]

        applied = wk.apply_intended_actions(sres.intended_actions)
        assert applied[0]["applied"] is True
        child_id = applied[0]["child_id"]
        assert len(wk._execution.current_members) == 6

        child = wk._find_member_by_id(child_id)
        assert child is not None
        assert child.generation == 1
        assert child.parent_ids == [m0.id, m1.id]
        assert child.id in m0.children_ids and child.id in m1.children_ids
        assert child.land_num >= 2
        assert child.vitality >= 50.0
        assert any(e["type"] == "birth" and e["child_id"] == child_id for e in wk._execution.round_events)

        # Cooldown prevents immediate second birth next round
        wk.settle_round(seed=2)
        wk.begin_round()
        m0.cargo, m1.cargo = 60.0, 60.0
        res_cd = wk.apply_intended_actions([{"action": "bear", "member_id": m0.id, "target_id": m1.id}])
        assert res_cd[0]["applied"] is False
        assert "cooldown" in res_cd[0]["error"]

    def test_targeted_registration_and_inherited_persona(self):
        from scripts.agents import ollama_arena as arena

        app = build_app(members=3, land_w=10, land_h=10, seed=7)
        client = TestClient(app)
        r0 = client.post("/v1/agents/register", json={"name": "Expansionist", "description": "d0", "preferred_member_id": 0}).json()
        r1 = client.post("/v1/agents/register", json={"name": "Diplomat", "description": "d1", "preferred_member_id": 1}).json()
        assert r0["member_id"] == 0 and r1["member_id"] == 1

        kernel = app.state.leviathan["kernel"]
        kernel.begin_round()
        m0, m1 = kernel._execution.current_members[0], kernel._execution.current_members[1]
        for m in (m0, m1):
            m.age, m.vitality, m.cargo = 30, 85.0, 60.0
            while m.land_num < 5:
                kernel._execution._expand(m, free=True)
        child = kernel._execution.bear(m0, m1, require_consent=False)
        assert child is not None

        # Register specifically for the newborn child_id
        persona = arena.build_inherited_persona(
            {"id": child.id, "name": child.name, "generation": 1, "parent_ids": [0, 1]},
            {0: arena.PERSONAS[0], 1: arena.PERSONAS[1]},
        )
        assert "Gen-1" in persona["archetype"]
        assert "Expansionist" in persona["archetype"] and "Diplomat" in persona["archetype"]

        rc = client.post(
            "/v1/agents/register",
            json={"name": persona["name"], "description": persona["style"], "preferred_member_id": child.id},
        ).json()
        assert rc["member_id"] == child.id

        obs = client.get("/v1/world/observer").json()
        assert obs["world"]["total_births"] == 1
        assert obs["world"]["max_generation"] == 1
        assert obs["member_directory"][str(child.id)]["parent_ids"] == [0, 1]
        assert obs["member_directory"][str(child.id)]["generation"] == 1


class TestRoundMapSnapshotsAndScrubber:
    def test_round_snapshots_preserve_historical_land_across_expand_transfer_and_death(self):
        """Each settled round stores an immutable owner_grid + member snapshot for map scrubbing."""
        app = build_app(members=4, land_w=8, land_h=8, seed=99)
        client = TestClient(app)
        kernel = app.state.leviathan["kernel"]

        def _tile_count(grid, member_id):
            return sum(cell == member_id for row in grid for cell in row)

        # Round 0 snapshot is available immediately via direct endpoint
        r0_snap_resp = client.get("/v1/world/rounds/0/snapshot")
        assert r0_snap_resp.status_code == 200
        r0_grid = r0_snap_resp.json()["owner_grid"]
        m0_id = kernel._execution.current_members[0].id
        m1_id = kernel._execution.current_members[1].id
        m2_id = kernel._execution.current_members[2].id
        assert _tile_count(r0_grid, m0_id) == 1
        assert _tile_count(r0_grid, m2_id) == 1

        # Round 1: m0 expands (1 -> 2 tiles), m0 and m1 trade reciprocally to form an alliance
        kernel.begin_round()
        for m in kernel._execution.current_members:
            m.cargo = 60.0
        kernel.apply_intended_actions([
            {"action": "expand", "member_id": m0_id},
            {"action": "offer", "member_id": m0_id, "target_id": m1_id},
            {"action": "offer", "member_id": m1_id, "target_id": m0_id},
        ])
        kernel.settle_round(seed=1)

        # Round 2: m0 expands again (2 -> 3 tiles), then m2 dies (loses all land)
        kernel.begin_round()
        m0 = kernel._find_member_by_id(m0_id)
        m2 = kernel._find_member_by_id(m2_id)
        m0.cargo = 60.0
        kernel.apply_intended_actions([
            {"action": "expand", "member_id": m0_id},
        ])
        # Force m2 starvation death during settlement
        m2.vitality = 0.5
        m2.cargo = 0.0
        kernel.settle_round(seed=2)

        obs = client.get("/v1/world/observer?chronicle_limit=25").json()
        rs = obs["round_snapshots"]
        assert set(rs.keys()) == {"0", "1", "2"}

        # Historical grids must reflect each round's exact land ownership, not live land
        assert _tile_count(rs["0"]["owner_grid"], m0_id) == 1
        assert _tile_count(rs["1"]["owner_grid"], m0_id) == 2
        assert _tile_count(rs["2"]["owner_grid"], m0_id) == 3

        # m2 owned land & was present in rounds 0 and 1, then vanished in round 2
        assert _tile_count(rs["0"]["owner_grid"], m2_id) == 1
        assert _tile_count(rs["1"]["owner_grid"], m2_id) == 1
        assert _tile_count(rs["2"]["owner_grid"], m2_id) == 0
        assert any(m["id"] == m2_id for m in rs["1"]["members"])
        assert not any(m["id"] == m2_id for m in rs["2"]["members"])

        # Round 1 alliance metadata is preserved on the historical member snapshot
        r1_m0 = next(m for m in rs["1"]["members"] if m["id"] == m0_id)
        assert m1_id in r1_m0["allies"]

        # Truncated chronicle window omits R0 when R1 is outside the window (no gap)
        obs_short = client.get("/v1/world/observer?chronicle_limit=1").json()
        assert list(obs_short["round_snapshots"].keys()) == ["2"]

        # Direct round snapshot endpoint returns exact rounds and 404 for unknown rounds
        assert client.get("/v1/world/rounds/1/snapshot").json()["owner_grid"] == rs["1"]["owner_grid"]
        assert client.get("/v1/world/rounds/999/snapshot").status_code == 404

        # Reset clears old round snapshots and captures fresh round 0
        client.post("/v1/admin/reset?seed=777")
        assert client.get("/v1/world/rounds/1/snapshot").status_code == 404
        assert client.get("/v1/world/rounds/0/snapshot").status_code == 200

    def test_dashboard_map_scrubber_renders_historical_land(self):
        """Execute dashboard.html JS in Node to verify going back in rounds renders prior land."""
        import json
        import re
        import shutil
        import subprocess
        from pathlib import Path

        if not shutil.which("node"):
            pytest.skip("node not installed")

        html = Path("static/dashboard.html").read_text(encoding="utf-8")
        m = re.search(r"<script>([\s\S]*?)</script>", html)
        assert m is not None, "script tag missing in static/dashboard.html"
        script_src = m.group(1)

        # Harness mocks minimal DOM + Canvas 2D and feeds real observer payload shapes
        harness = r"""
const vm = require('vm');
const scriptSrc = process.env.DASHBOARD_JS;

function makeEl(id) {
  const classes = new Set();
  const listeners = {};
  const ctxCalls = [];
  const ctx = {
    setTransform() {},
    fillRect(x, y, w, h) { ctxCalls.push({ op: 'fillRect', x, y, w, h, fill: this.fillStyle, alpha: this.globalAlpha }); },
    strokeRect() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    quadraticCurveTo() {},
    arc(x, y, r) { ctxCalls.push({ op: 'arc', x, y, r }); },
    closePath() {},
    fill() {},
    stroke() {},
    save() {},
    restore() {},
    setLineDash() {},
    measureText(t) { return { width: String(t).length * 6 }; },
    fillText(t, x, y) { ctxCalls.push({ op: 'fillText', t, x, y }); },
    fillStyle: '',
    strokeStyle: '',
    lineWidth: 1,
    globalAlpha: 1,
    font: '',
    textAlign: '',
    textBaseline: '',
  };
  return {
    id,
    style: {},
    disabled: false,
    textContent: '',
    innerHTML: '',
    scrollTop: 0,
    width: 560,
    height: 440,
    parentElement: { clientWidth: 500, querySelectorAll: () => [] },
    classList: {
      add: c => classes.add(c),
      remove: c => classes.delete(c),
      toggle: (c, f) => (f === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (f ? classes.add(c) : classes.delete(c))),
      contains: c => classes.has(c),
    },
    getContext: () => ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 560, height: 440 }),
    addEventListener: (ev, fn) => { listeners[ev] = fn; },
    _listeners: listeners,
    _ctxCalls: ctxCalls,
  };
}

const elements = {};
const getEl = id => (elements[id] || (elements[id] = makeEl(id)));

const sandbox = {
  console,
  Math,
  Number,
  String,
  Object,
  Array,
  Set,
  Map,
  Date,
  JSON,
  isFinite,
  window: { location: { origin: 'http://localhost:8000' }, devicePixelRatio: 1, innerWidth: 1200, innerHeight: 800, addEventListener() {} },
  document: { getElementById: getEl, querySelectorAll: () => [] },
  fetch: () => new Promise(() => {}), // prevent initial refresh() from completing
  setInterval: () => 0,
  confirm: () => true,
};

vm.createContext(sandbox);
vm.runInContext(scriptSrc + '\n;this.__test = { state, syncRoundCache, stepMapRound, pinLiveRound, renderMap, getDisplayRoundState };', sandbox);
const api = sandbox.__test;

const assert = require('assert');

// Build a 3-round scenario:
// R0: m0@(0,0), m1@(2,2)
// R1: m0 expands to (0,1); m1 still alive at (2,2)
// R2: m0 expands to (0,2); m1 dies (loses (2,2))
const grid0 = [
  [0, -1, -1],
  [-1, -1, -1],
  [-1, -1, 1],
];
const grid1 = [
  [0, 0, -1],
  [-1, -1, -1],
  [-1, -1, 1],
];
const grid2 = [
  [0, 0, 0],
  [-1, -1, -1],
  [-1, -1, -1],
];

const payload = {
  world: { world_id: 'w1', round_id: 3, member_count: 1, paused: false, season: 'Spring', season_multiplier: 1.05 },
  snapshot: {
    round_id: 3,
    land: { shape: [3, 3], owner_grid: grid2, season: 'Spring', season_multiplier: 1.05 },
    members: [{ id: 0, vitality: 70, cargo: 25, land_num: 3, net_income: 5, age: 3, allies: [] }],
  },
  member_directory: {
    '0': { id: 0, name: 'M0', agent_name: 'Expansionist', color: [240, 100, 40], alive: true },
    '1': { id: 1, name: 'M1', agent_name: 'Diplomat', color: [50, 200, 140], alive: false },
  },
  chronicle: [
    { round_id: 1, events: [{ type: 'expand', actor_id: 0, coord: [0, 1], cost: 5.5, new_land_num: 2 }] },
    { round_id: 2, events: [{ type: 'expand', actor_id: 0, coord: [0, 2], cost: 6.0, new_land_num: 3 }, { type: 'death', member_id: 1, cause: 'starvation' }] },
  ],
  round_snapshots: {
    '0': {
      round_id: 0,
      owner_grid: grid0,
      season: 'Spring',
      season_multiplier: 1.05,
      members: [
        { id: 0, vitality: 100, cargo: 10, land_num: 1, net_income: 2, age: 0, allies: [] },
        { id: 1, vitality: 100, cargo: 10, land_num: 1, net_income: 2, age: 0, allies: [] },
      ],
    },
    '1': {
      round_id: 1,
      owner_grid: grid1,
      season: 'Spring',
      season_multiplier: 1.05,
      members: [
        { id: 0, vitality: 85, cargo: 20, land_num: 2, net_income: 4, age: 1, allies: [1] },
        { id: 1, vitality: 40, cargo: 5, land_num: 1, net_income: -2, age: 1, allies: [0] },
      ],
    },
    '2': {
      round_id: 2,
      owner_grid: grid2,
      season: 'Spring',
      season_multiplier: 1.05,
      members: [
        { id: 0, vitality: 70, cargo: 25, land_num: 3, net_income: 5, age: 2, allies: [] },
      ],
    },
  },
};

api.state.data = payload;
api.syncRoundCache(payload);
api.renderMap();

// Live mode: shows R2 land (m0 owns 3 tiles, m1 dead)
assert.deepStrictEqual(api.state.mapGeom.grid, grid2);
assert.strictEqual(getEl('map-round-badge').textContent, 'Live R2');
assert.strictEqual(getEl('btn-map-next').disabled, true);
assert.strictEqual(getEl('btn-map-prev').disabled, false);

// Step back 1 round -> R1: m0 owns 2 tiles, m1 is ALIVE at (2,2) with R1 stats
api.stepMapRound(-1);
assert.deepStrictEqual(api.state.mapGeom.grid, grid1);
assert.strictEqual(api.state.mapGeom.roundId, 1);
assert.strictEqual(api.state.mapGeom.isHistorical, true);
assert.strictEqual(api.state.mapGeom.members.length, 2);
assert.strictEqual(getEl('map-round-badge').textContent, 'R1');
assert.strictEqual(getEl('btn-map-next').disabled, false);
assert.strictEqual(getEl('btn-map-prev').disabled, false);

// Step back again -> R0: initial land (1 tile each)
api.stepMapRound(-1);
assert.deepStrictEqual(api.state.mapGeom.grid, grid0);
assert.strictEqual(api.state.mapGeom.roundId, 0);
assert.strictEqual(getEl('map-round-badge').textContent, 'R0');
assert.strictEqual(getEl('btn-map-prev').disabled, true);

// Step forward twice -> returns to Live R2
api.stepMapRound(1);
assert.deepStrictEqual(api.state.mapGeom.grid, grid1);
api.stepMapRound(1);
assert.strictEqual(api.state.pinnedRoundId, null);
assert.deepStrictEqual(api.state.mapGeom.grid, grid2);
assert.strictEqual(getEl('map-round-badge').textContent, 'Live R2');

// Fallback path (legacy server omitting round_snapshots): unwinds expand & offer_land
const fallbackPayload = {
  world: { world_id: 'w2', round_id: 3, member_count: 2, paused: false, season: 'Spring', season_multiplier: 1.05 },
  snapshot: {
    round_id: 3,
    land: {
      shape: [3, 3],
      owner_grid: [
        [0, 1, 0],
        [-1, -1, -1],
        [-1, -1, 1],
      ],
    },
    members: [
      { id: 0, vitality: 80, cargo: 20, land_num: 2, net_income: 3, age: 3, allies: [] },
      { id: 1, vitality: 80, cargo: 20, land_num: 2, net_income: 3, age: 3, allies: [] },
    ],
  },
  member_directory: payload.member_directory,
  chronicle: [
    { round_id: 1, events: [{ type: 'expand', actor_id: 0, coord: [0, 1] }] },
    { round_id: 2, events: [{ type: 'offer_land', actor_id: 0, target_id: 1, coord: [0, 1] }, { type: 'expand', actor_id: 0, coord: [0, 2] }] },
  ],
};

api.state.data = fallbackPayload;
api.syncRoundCache(fallbackPayload); // world_id changed -> cache cleared & unpinned
assert.strictEqual(api.state.pinnedRoundId, null);
api.renderMap();
api.stepMapRound(-1); // back to R1: (0,2) unclaimed again, (0,1) reverted to actor 0!
assert.deepStrictEqual(api.state.mapGeom.grid, [
  [0, 0, -1],
  [-1, -1, -1],
  [-1, -1, 1],
]);
console.log('DASHBOARD_SCRUBBER_OK');
"""
        proc = subprocess.run(
            ["node", "-e", harness],
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "DASHBOARD_JS": script_src},
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "DASHBOARD_SCRUBBER_OK" in proc.stdout


