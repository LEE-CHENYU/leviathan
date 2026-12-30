"""Tests for balanced game mechanics, standing mechanism deltas, and observer API."""

import tempfile

import pytest
from starlette.testclient import TestClient

from llm.kernel.execution_sandbox import SandboxContext
from llm.kernel.schemas import WorldConfig
from llm.kernel.subprocess_sandbox import SubprocessSandbox
from llm.kernel.world_kernel import WorldKernel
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
        """SubprocessSandbox returns mechanism deltas; WorldKernel applies conserved deltas and real trade/conflict metrics."""
        wk = self._make_kernel()
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo, m1.cargo = 60.0, 10.0

        wk.apply_intended_actions([
            {"action": "offer", "member_id": m0.id, "target_id": m1.id},
            {"action": "attack", "member_id": m1.id, "target_id": m0.id},
        ])

        # Ensure a clear rich/poor spread for conserved redistribution
        m0.cargo, m1.cargo = 60.0, 10.0
        for other in wk._execution.current_members[2:]:
            other.cargo = 20.0

        sb = SubprocessSandbox()
        code = (
            "def propose_modification(execution_engine):\n"
            "    if execution_engine.season in ('Spring', 'Summer', 'Autumn', 'Winter'):\n"
            "        ms = execution_engine.current_members\n"
            "        rich = max(ms, key=lambda x: x.cargo)\n"
            "        poor = min(ms, key=lambda x: x.cargo)\n"
            "        if rich.id != poor.id and rich.cargo > 40:\n"
            "            transfer = min(4.0, rich.cargo - 40)\n"
            "            rich.cargo -= transfer\n"
            "            poor.cargo += transfer\n"
        )
        res = sb.execute_mechanism_code(code, SandboxContext(execution_engine=wk._execution, member_index=0))
        assert res.success is True
        assert len(res.member_deltas) == 2

        total_cargo_before = sum(m.cargo for m in wk._execution.current_members)
        before_m0, before_m1 = m0.cargo, m1.cargo
        applied = wk.apply_mechanism_deltas(res.member_deltas, mechanism_id="m1", description="Granary transfer")
        assert len(applied) == 2
        assert m0.cargo == pytest.approx(before_m0 - 4.0, abs=0.05)
        assert m1.cargo == pytest.approx(before_m1 + 4.0, abs=0.05)
        assert sum(m.cargo for m in wk._execution.current_members) == pytest.approx(total_cargo_before, abs=1e-6)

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

        html = Path("llm/static/dashboard.html").read_text(encoding="utf-8")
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

    def test_dashboard_labels_citizens_by_name_not_persona(self):
        """Dashboard labels living, Gen-1+, and fallen citizens consistently by personal name, not repeatable persona."""
        import re
        import shutil
        import subprocess
        from pathlib import Path

        if not shutil.which("node"):
            pytest.skip("node not installed")

        html = Path("llm/static/dashboard.html").read_text(encoding="utf-8")
        m = re.search(r"<script>([\s\S]*?)</script>", html)
        assert m is not None, "script tag missing in static/dashboard.html"
        script_src = m.group(1)

        harness = r"""
const vm = require('vm');
const assert = require('assert');
const scriptSrc = process.env.DASHBOARD_JS;

function makeEl(id) {
  const classes = new Set();
  const ctxCalls = [];
  const ctx = {
    setTransform() {},
    fillRect() {},
    strokeRect() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    quadraticCurveTo() {},
    arc() {},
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
    addEventListener() {},
    _ctxCalls: ctxCalls,
  };
}

const elements = {};
const getEl = id => (elements[id] || (elements[id] = makeEl(id)));

const sandbox = {
  console, Math, Number, String, Object, Array, Set, Map, Date, JSON, isFinite,
  window: { location: { origin: 'http://localhost:8000' }, devicePixelRatio: 1, innerWidth: 1200, innerHeight: 800, addEventListener() {} },
  document: { getElementById: getEl, querySelectorAll: () => [] },
  fetch: () => new Promise(() => {}),
  setInterval: () => 0,
  confirm: () => true,
};

vm.createContext(sandbox);
vm.runInContext(
  scriptSrc + '\n;this.__test = { state, memberLabel, renderAll, selectMember };',
  sandbox,
);
const api = sandbox.__test;

const payload = {
  world: {
    world_id: 'w-names',
    round_id: 4,
    member_count: 3,
    max_population: 10,
    total_births: 2,
    max_generation: 1,
    paused: false,
    season: 'Spring',
    season_multiplier: 1.05,
    active_mechanisms_count: 1,
    pending_proposals_count: 0,
  },
  deadline: { round_id: 4, state: 'accepting', seconds_remaining: 5, pace: 10 },
  metrics: { round_id: 4, total_vitality: 240, gini_coefficient: 0.1, trade_volume: 10, conflict_count: 1 },
  metrics_history: [{ round_id: 4, population: 3, total_vitality: 240, gini_coefficient: 0.1, trade_volume: 10, conflict_count: 1 }],
  snapshot: {
    round_id: 4,
    land: {
      shape: [3, 3],
      owner_grid: [
        [1, -1, 2],
        [-1, -1, -1],
        [-1, 5, -1],
      ],
      season: 'Spring',
      season_multiplier: 1.05,
    },
    members: [
      { id: 1, name: 'Milos', agent_name: 'Diplomat', vitality: 85, cargo: 30, land_num: 1, overall_productivity: 5, consumption: 2, net_income: 3, age: 20, generation: 0, allies: [2], last_round_actions: {} },
      { id: 2, name: 'Tauna', agent_name: 'Diplomat', vitality: 80, cargo: 25, land_num: 1, overall_productivity: 4, consumption: 2, net_income: 2, age: 19, generation: 0, allies: [1], last_round_actions: {} },
      { id: 5, name: 'Norvell', agent_name: 'Norvell', vitality: 75, cargo: 20, land_num: 1, overall_productivity: 4, consumption: 2, net_income: 2, age: 3, generation: 1, parent_ids: [1, 2], allies: [1, 2], last_round_actions: {} },
    ],
  },
  member_directory: {
    '0': { id: 0, name: 'Carmon', agent_name: 'Expansionist', agent_description: 'Frontier Baron: bold', alive: false, generation: 0, parent_ids: [], children_ids: [] },
    '1': { id: 1, name: 'Milos', agent_name: 'Diplomat', agent_description: 'Peacemaker: coalition builder', alive: true, generation: 0, parent_ids: [], children_ids: [5] },
    '2': { id: 2, name: 'Tauna', agent_name: 'Diplomat', agent_description: 'Peacemaker: second diplomat', alive: true, generation: 0, parent_ids: [], children_ids: [5] },
    '5': { id: 5, name: 'Norvell', agent_name: 'Norvell', agent_description: 'Gen-1 Dynasty Guardian (DiplomatxDiplomat): Born to Milos and Tauna', alive: true, generation: 1, parent_ids: [1, 2], children_ids: [] },
    '6': { id: 6, name: 'Zosia', agent_name: 'Zosia', agent_description: 'Gen-1 Pioneer', alive: false, generation: 1, parent_ids: [0, 1], children_ids: [] },
  },
  chronicle: [
    {
      round_id: 4,
      events: [
        { type: 'offer', actor_id: 1, target_id: 2, amount: 10, reciprocal: true, trade_dividend: 2 },
        { type: 'birth', child_id: 5, parent_ids: [1, 2], generation: 1, land_num: 2, vitality: 60 },
        { type: 'death', member_id: 0, cause: 'starvation' },
      ],
    },
  ],
  messages: [{ round_id: 4, from_id: 1, to_id: 2, message: 'Trade pact!' }],
  mechanisms: [
    { mechanism_id: 'm1', proposer_id: 1, description: 'Granary Fund', status: 'active', submitted_round: 2, votes_yes: 3, votes_no: 0, vote_threshold: 2, code: 'pass' },
  ],
  last_actions: {},
};

api.state.data = payload;
api.renderAll();

// 1. memberLabel always prefers personal name, even with repeated personas and fallen members
assert.strictEqual(api.memberLabel(0), 'Carmon');
assert.strictEqual(api.memberLabel(1), 'Milos');
assert.strictEqual(api.memberLabel(2), 'Tauna');
assert.strictEqual(api.memberLabel(5), 'Norvell');
assert.strictEqual(api.memberLabel(6), 'Zosia');

// 2. Roster shows personal names (and G1 badges) consistently for living and fallen, never personas
const rosterHtml = getEl('roster-body').innerHTML;
for (const expected of ['Milos', 'Tauna', 'Norvell', 'Carmon', 'Zosia']) {
  assert.ok(rosterHtml.includes(expected), 'Roster missing ' + expected);
}
assert.ok(!rosterHtml.includes('Diplomat'), 'Roster must not display persona Diplomat');
assert.ok(!rosterHtml.includes('Expansionist'), 'Roster must not display persona Expansionist');
assert.strictEqual((rosterHtml.match(/>G1</g) || []).length, 2, 'Both living and fallen Gen-1 citizens should display G1 badge');

// 3. Map capital badges and network graph use personal name abbreviations
const mapLabels = getEl('map-canvas')._ctxCalls.filter(c => c.op === 'fillText').map(c => c.t);
assert.ok(mapLabels.includes('MIL') && mapLabels.includes('TAU') && mapLabels.includes('NOR'), 'Unexpected map labels: ' + JSON.stringify(mapLabels));
assert.ok(!mapLabels.includes('DIP'), 'Map must not use persona abbreviation DIP');

const netSvg = getEl('network-svg').innerHTML;
assert.ok(netSvg.includes('>Milo<') && netSvg.includes('>Taun<') && netSvg.includes('>Norv<'));
assert.ok(!netSvg.includes('>Dipl<'));

// 4. Chronicle, Comms, Laws all label citizens by personal name
for (const elId of ['chronicle-list', 'comms-list', 'laws-list']) {
  const txt = getEl(elId).innerHTML;
  assert.ok(txt.includes('Milos'), elId + ' missing Milos');
  assert.ok(!txt.includes('Diplomat') && !txt.includes('Expansionist'), elId + ' leaked persona label');
}

// 5. Strategy Inspector uses personal name cleanly without duplicating it
api.selectMember(1);
const inspMilos = getEl('agent-inspector').innerHTML;
assert.ok(inspMilos.includes('>Milos<'));
assert.ok(!inspMilos.includes('(Milos #1)'), 'Inspector must not duplicate citizen name');
assert.ok(inspMilos.includes('[Diplomat]'), 'Inspector description should retain persona context');

api.selectMember(5);
const inspNorvell = getEl('agent-inspector').innerHTML;
assert.ok(inspNorvell.includes('>Norvell<'));
assert.ok(!inspNorvell.includes('(Norvell #5)'), 'Inspector must not duplicate Gen-1 name');
assert.ok(!inspNorvell.includes('[Norvell]'), 'Inspector must not emit redundant [Name] badge');

console.log('DASHBOARD_NAMES_OK');
"""
        proc = subprocess.run(
            ["node", "-e", harness],
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "DASHBOARD_JS": script_src},
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "DASHBOARD_NAMES_OK" in proc.stdout


class TestRoundScalingAndResponsiveness:
    def test_ephemeral_event_log_evicts_and_recent_is_chronological(self):
        """EventLog bounds _mem even without SQLite and recent() returns latest matching events."""
        from llm.api.models import EventEnvelope
        from llm.kernel.event_log import EventLog

        log = EventLog(store=None)
        for i in range(600):
            log.append(EventEnvelope(
                event_id=i + 1,
                event_type="round_settled" if i % 2 == 0 else "admin_pause",
                round_id=i + 1,
                timestamp="t",
                payload={"round_metrics": {"population": 5}},
            ))

        assert len(log) == 600
        assert len(log._mem) == EventLog._MAX_CACHE
        recent = log.recent(5, event_type="round_settled")
        assert [e.round_id for e in recent] == [591, 593, 595, 597, 599]
        assert len(log.since_event_id(595)) == 5

    def test_kernel_bounds_execution_history_and_engine_messages(self):
        """WorldKernel keeps execution_history rounds and engine message inboxes bounded."""
        app = build_app(members=3, land_w=10, land_h=10, seed=42)
        kernel = app.state.leviathan["kernel"]
        for r in range(1, 35):
            kernel.begin_round()
            for _ in range(3):
                kernel.apply_intended_actions([
                    {"action": "message", "from_id": 0, "to_id": 1, "message": f"r{r} note"},
                ])
            kernel.settle_round(seed=r)

        assert len(kernel._execution.execution_history["rounds"]) <= 20
        assert len(kernel._execution.messages.get(1, [])) <= 50

    def test_observer_payload_strips_bulky_canary_snapshots_and_caps_terminal_mechs(self):
        """Observer compacts canary_report and caps rejected/superseded history while preserving detail endpoint."""
        app = build_app(members=4, land_w=10, land_h=10, seed=42, rate_limit=1000)
        client = TestClient(app)
        mech_reg = app.state.leviathan["mechanism_registry"]

        # Create 1 active, 1 pending, and 18 rejected mechanisms with bulky canary reports
        big_report = {
            "proposal_id": "p",
            "proposer_id": 0,
            "snapshot_before": {"0": {"vitality": 80, "cargo": 30}, "_total_vitality": 320},
            "snapshot_after": {"0": {"vitality": 80, "cargo": 30}, "_total_vitality": 320},
            "vitality_change_pct": 0.0,
            "cargo_change_pct": 0.0,
            "agents_died": [],
            "divergence_flags": [],
            "conservation_violated": False,
        }
        active_rec = mech_reg.submit(0, "def propose_modification(e): pass", "Active Law", round_id=1)
        mech_reg.mark_canary_result(active_rec.mechanism_id, dict(big_report))
        mech_reg.activate(active_rec.mechanism_id, round_id=1)

        pending_rec = mech_reg.submit(1, "def propose_modification(e): pass", "Pending Law", round_id=2)
        mech_reg.mark_canary_result(pending_rec.mechanism_id, dict(big_report))

        for r in range(3, 21):
            rec = mech_reg.submit(0, "def propose_modification(e): pass", f"Rejected Law {r}", round_id=r)
            mech_reg.mark_canary_result(rec.mechanism_id, dict(big_report))
            mech_reg.mark_rejected(rec.mechanism_id, round_id=r, reason="test reject")

        obs = client.get("/v1/world/observer?history_limit=10&chronicle_limit=5").json()
        mechs = obs["mechanisms"]
        statuses = [m["status"] for m in mechs]
        assert statuses.count("active") == 1
        assert statuses.count("canary_clean") == 1
        assert statuses.count("rejected") == 12  # capped at 12 most recent terminal laws
        for m in mechs:
            cr = m["canary_report"]
            assert cr is not None
            assert "snapshot_before" not in cr
            assert "snapshot_after" not in cr
            assert "vitality_change_pct" in cr

        # Individual mechanism endpoint still exposes full canary_report snapshots
        detail = client.get(f"/v1/world/mechanisms/{active_rec.mechanism_id}").json()
        assert "snapshot_before" in detail["canary_report"]
        assert "snapshot_after" in detail["canary_report"]

    def test_early_settle_finishes_promptly_when_all_living_submit(self):
        """With early_settle=True, the round settles quickly once every living member submits."""
        import threading
        import time
        from scripts.run_server import _simulation_loop

        app = build_app(members=3, land_w=10, land_h=10, seed=42, rate_limit=1000)
        client = TestClient(app)
        st = app.state.leviathan

        agents = [client.post("/v1/agents/register", json={"name": f"Bot{i}"}).json() for i in range(3)]

        stop = threading.Event()
        t0 = time.monotonic()
        sim = threading.Thread(
            target=_simulation_loop,
            args=(
                st["kernel"], st["event_log"], st["round_state"],
                st["mechanism_registry"], st["judge"], st["moderator"],
                12.0, 1, stop,
            ),
            kwargs={"early_settle": True, "early_settle_grace": 0.05},
        )
        sim.start()
        try:
            for _ in range(50):
                if st["round_state"].state == "accepting":
                    break
                time.sleep(0.02)
            assert st["round_state"].state == "accepting"

            code = "def agent_action(e, i):\n    e.expand(e.current_members[i])\n"
            for idx, ag in enumerate(agents):
                resp = client.post(
                    "/v1/world/actions",
                    json={"code": code, "idempotency_key": f"r1-{idx}"},
                    headers={"X-API-Key": ag["api_key"]},
                )
                assert resp.status_code == 200
                assert resp.json()["status"] == "accepted"

            sim.join(timeout=5.0)
            elapsed = time.monotonic() - t0
            assert not sim.is_alive(), "Round did not settle early"
            assert elapsed < 4.0, f"Expected early settle well before 12s pace, took {elapsed:.2f}s"
            assert len(st["event_log"]) == 1
        finally:
            stop.set()
            sim.join(timeout=2.0)

    def test_dashboard_skips_redundant_redraws_and_canvas_reallocations(self):
        """Dashboard renderAll() skips duplicate renders and renderMap() avoids resizing canvas when unchanged."""
        import re
        import shutil
        import subprocess
        from pathlib import Path

        if not shutil.which("node"):
            pytest.skip("node not installed")

        html = Path("llm/static/dashboard.html").read_text(encoding="utf-8")
        m = re.search(r"<script>([\s\S]*?)</script>", html)
        assert m is not None
        script_src = m.group(1)

        harness = r"""
const vm = require('vm');
const assert = require('assert');
const scriptSrc = process.env.DASHBOARD_JS;

function makeEl(id) {
  const classes = new Set();
  let widthSets = 0, heightSets = 0;
  let _w = 560, _h = 440;
  const ctxCalls = [];
  const ctx = {
    setTransform() {},
    fillRect() { ctxCalls.push('fillRect'); },
    strokeRect() {},
    beginPath() {},
    moveTo() {},
    lineTo() {},
    quadraticCurveTo() {},
    arc() {},
    closePath() {},
    fill() {},
    stroke() {},
    save() {},
    restore() {},
    setLineDash() {},
    measureText(t) { return { width: String(t).length * 6 }; },
    fillText() {},
    fillStyle: '', strokeStyle: '', lineWidth: 1, globalAlpha: 1, font: '', textAlign: '', textBaseline: '',
  };
  const el = {
    id,
    style: {},
    disabled: false,
    textContent: '',
    innerHTML: '',
    scrollTop: 0,
    parentElement: { clientWidth: 500, querySelectorAll: () => [] },
    classList: {
      add: c => classes.add(c),
      remove: c => classes.delete(c),
      toggle: (c, f) => (f === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (f ? classes.add(c) : classes.delete(c))),
      contains: c => classes.has(c),
    },
    getContext: () => ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 560, height: 440 }),
    addEventListener() {},
    _ctxCalls: ctxCalls,
    _getResizeCounts: () => ({ widthSets, heightSets }),
  };
  Object.defineProperty(el, 'width', {
    get() { return _w; },
    set(v) { widthSets += 1; _w = v; },
  });
  Object.defineProperty(el, 'height', {
    get() { return _h; },
    set(v) { heightSets += 1; _h = v; },
  });
  return el;
}

const elements = {};
const getEl = id => (elements[id] || (elements[id] = makeEl(id)));
let fetchCount = 0;
let resolveFetch = null;

const sandbox = {
  console, Math, Number, String, Object, Array, Set, Map, Date, JSON, isFinite,
  window: { location: { origin: 'http://localhost:8000' }, devicePixelRatio: 1, innerWidth: 1200, innerHeight: 800, addEventListener() {} },
  document: { getElementById: getEl, querySelectorAll: () => [] },
  fetch: () => {
    fetchCount += 1;
    return new Promise(r => { resolveFetch = r; });
  },
  setInterval: () => 0,
  confirm: () => true,
};

vm.createContext(sandbox);
vm.runInContext(scriptSrc + '\n;this.__test = { state, renderAll, renderMap, refresh };', sandbox);
const api = sandbox.__test;

// Initial refresh() kicked off 1 fetch; calling refresh() again while in-flight must NOT start a second fetch
assert.strictEqual(fetchCount, 1);
api.refresh();
assert.strictEqual(fetchCount, 1, 'refresh() must not stack overlapping requests');

const payload = {
  world: { world_id: 'w-opt', round_id: 2, member_count: 1, max_population: 10, total_births: 0, max_generation: 0, paused: false, season: 'Spring', season_multiplier: 1.05, active_mechanisms_count: 0, pending_proposals_count: 0 },
  deadline: { round_id: 2, state: 'accepting', seconds_remaining: 8, pace: 15 },
  metrics: { round_id: 2, total_vitality: 80, gini_coefficient: 0, trade_volume: 0, conflict_count: 0 },
  metrics_history: [{ round_id: 2, population: 1, total_vitality: 80, gini_coefficient: 0, trade_volume: 0, conflict_count: 0 }],
  snapshot: { round_id: 2, state_hash: 'h1', land: { shape: [3, 3], owner_grid: [[0,-1,-1],[-1,-1,-1],[-1,-1,-1]], season: 'Spring', season_multiplier: 1.05 }, members: [{ id: 0, name: 'Ada', vitality: 80, cargo: 20, land_num: 1, overall_productivity: 5, consumption: 2, net_income: 3, age: 15, allies: [], last_round_actions: {} }] },
  member_directory: { '0': { id: 0, name: 'Ada', alive: true } },
  chronicle: [],
  messages: [],
  mechanisms: [],
  last_actions: {},
};

const canvas = getEl('map-canvas');
api.state.data = payload;
api.state.deadlineSnapshot = payload.deadline;
api.state.lastFetchMs = Date.now();

// First renderAll draws map and resizes canvas once
api.renderAll();
const callsAfterFirst = canvas._ctxCalls.length;
const resizesAfterFirst = canvas._getResizeCounts();
assert.ok(callsAfterFirst > 0);
assert.strictEqual(resizesAfterFirst.widthSets, 1);

// Second renderAll with identical data skips map redraw completely
api.renderAll();
assert.strictEqual(canvas._ctxCalls.length, callsAfterFirst, 'Duplicate renderAll() should skip canvas redraw');

// Direct renderMap() with same dimensions does NOT re-assign canvas.width/height
api.renderMap();
assert.strictEqual(canvas._getResizeCounts().widthSets, 1, 'renderMap() must not resize canvas when dimensions match');

// Changing round/hash triggers a fresh renderAll() redraw without resizing canvas again
const payload2 = JSON.parse(JSON.stringify(payload));
payload2.world.round_id = 3;
payload2.snapshot.round_id = 3;
payload2.snapshot.state_hash = 'h2';
api.state.data = payload2;
api.renderAll();
assert.ok(canvas._ctxCalls.length > callsAfterFirst, 'New round must trigger redraw');
assert.strictEqual(canvas._getResizeCounts().widthSets, 1, 'Same-size canvas should still not reallocate');

console.log('DASHBOARD_OPT_OK');
"""
        proc = subprocess.run(
            ["node", "-e", harness],
            env={"PATH": "/usr/local/bin:/usr/bin:/bin", "DASHBOARD_JS": script_src},
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "DASHBOARD_OPT_OK" in proc.stdout

    def test_admin_reset_clears_persistent_sqlite_store(self, tmp_path):
        from llm.api.models import EventEnvelope
        from llm.kernel.store import Store

        data_dir = str(tmp_path / "persisted")
        app = build_app(members=4, land_w=8, land_h=8, seed=42, data_dir=data_dir)
        client = TestClient(app)
        state = app.state.leviathan

        # Populate all persisted tables before reset
        state["event_log"].append(
            EventEnvelope(
                event_id=1,
                event_type="round_settled",
                round_id=1,
                timestamp="2026-01-01T00:00:00Z",
                payload={"round_id": 1},
            )
        )
        state["mechanism_registry"].submit(
            proposer_id=0,
            code="def propose_modification(e):\n    pass\n",
            description="No-op law",
            round_id=1,
        )
        state["moderator"].store_snapshot(state["kernel"].get_snapshot())
        state["store"].store_idempotency_key("k-old", round_id=1, result_json='{"ok": true}')

        assert state["store"].event_count() == 1
        assert len(state["store"].get_mechanisms()) == 1
        assert len(state["store"].get_all_mechanism_submissions()) == 1
        assert state["store"].snapshot_count() == 1
        assert state["store"].get_idempotency_result("k-old") is not None

        reset_resp = client.post("/v1/admin/reset?seed=999")
        assert reset_resp.status_code == 200

        # Simulate restart by opening a fresh Store pointing at the same DB
        reopened = Store(str(tmp_path / "persisted" / "leviathan.db"))
        try:
            assert reopened.get_mechanisms() == []
            assert reopened.get_all_mechanism_submissions() == set()
            assert reopened.snapshot_count() == 0
            assert reopened.get_idempotency_result("k-old") is None
            events = reopened.get_events()
            assert len(events) == 1
            assert events[0]["event_type"] == "admin_reset"
        finally:
            reopened.close()

    def test_production_packaging_static_fallback_and_admin_gating(self, tmp_path, monkeypatch):
        from pathlib import Path
        import llm.api.app as app_module

        root = Path(__file__).resolve().parents[1]
        dockerfile = (root / "Dockerfile").read_text(encoding="utf-8")
        fly_toml = (root / "fly.toml").read_text(encoding="utf-8")
        dashboard_html = (root / "llm" / "static" / "dashboard.html").read_text(encoding="utf-8")

        assert "COPY llm/ llm/" in dockerfile
        assert "COPY shared/ shared/" in dockerfile
        assert 'LEVIATHAN_EARLY_SETTLE = "0"' in fly_toml
        assert 'id="btn-pause" onclick="togglePause()" style="display:none"' in dashboard_html
        assert 'id="btn-reset" onclick="resetWorld()" style="display:none"' in dashboard_html
        assert "w.open_admin" in dashboard_html

        # Auth-enabled server advertises open_admin=False and blocks unauthenticated reset
        locked_app = build_app(
            members=4, land_w=8, land_h=8, seed=42, moderator_keys={"mod-secret"}
        )
        locked_client = TestClient(locked_app)
        obs_locked = locked_client.get("/v1/world/observer").json()
        assert obs_locked["world"]["open_admin"] is False
        assert locked_client.post("/v1/admin/reset").status_code == 401
        assert locked_client.post(
            "/v1/admin/reset", headers={"X-API-Key": "mod-secret"}
        ).status_code == 200

        # Open server advertises open_admin=True
        open_app = build_app(members=4, land_w=8, land_h=8, seed=42)
        open_client = TestClient(open_app)
        assert open_client.get("/v1/world/observer").json()["world"]["open_admin"] is True

        # Missing static assets return graceful 404 instead of 500
        monkeypatch.setattr(app_module, "STATIC_DIR", tmp_path / "missing_static")
        missing_app = build_app(members=4, land_w=8, land_h=8, seed=42)
        missing_client = TestClient(missing_app)
        assert missing_client.get("/").status_code == 404
        assert missing_client.get("/about").status_code == 404



