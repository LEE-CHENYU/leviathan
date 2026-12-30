"""Tests for simplified strategic world geography, Map Sites, border conquest,
anti-snowball imperial overstretch, multi-generation longevity, small-LLM strategic brief,
and upgraded dashboard UI.
"""

import contextlib
import io
import math
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest
from starlette.testclient import TestClient

from llm.kernel.engine_proxy import EngineProxy
from llm.kernel.execution_sandbox import SandboxContext
from llm.kernel.mechanism_registry import MechanismRegistry
from llm.kernel.schemas import WorldConfig
from llm.kernel.subprocess_sandbox import SubprocessSandbox
from llm.kernel.world_kernel import WorldKernel
from scripts.agents import ollama_arena as arena
from scripts.run_server import build_app


def _make_kernel(members=5, land=(14, 14), seed=42) -> WorldKernel:
    tmpdir = tempfile.mkdtemp()
    config = WorldConfig(init_member_number=members, land_shape=land, random_seed=seed)
    return WorldKernel(config, save_path=tmpdir)


class TestGeographySitesAndDeterminism:
    def test_I1_deterministic_geography_and_three_map_sites(self):
        """Same seed yields identical Fertile Groves, 3 Map Sites, and state_hash across rounds."""
        wk1 = _make_kernel(members=5, land=(14, 14), seed=777)
        wk2 = _make_kernel(members=5, land=(14, 14), seed=777)

        s1 = wk1.get_snapshot()
        s2 = wk2.get_snapshot()
        assert s1.state_hash == s2.state_hash
        assert s1.land["terrain_grid"] == s2.land["terrain_grid"]
        assert s1.land["landmarks"] == s2.land["landmarks"]
        assert len(s1.land["landmarks"]) == 3
        assert {lm["kind"] for lm in s1.land["landmarks"]} == {"oasis", "citadel", "market"}

        # All initial Map Sites spawn unclaimed (contested frontier prizes)
        assert all(lm["owner_id"] is None for lm in s1.land["landmarks"])

        # Simple 2-tier terrain (Plains + Fertile Groves, no punishing barren traps)
        flat = {cell for row in s1.land["terrain_grid"] for cell in row}
        assert flat == {"F", "P"}

        for r in range(1, 7):
            wk1.begin_round()
            wk2.begin_round()
            wk1.apply_intended_actions([{"action": "expand", "member_id": 0}])
            wk2.apply_intended_actions([{"action": "expand", "member_id": 0}])
            r1 = wk1.settle_round(seed=r)
            r2 = wk2.settle_round(seed=r)
            assert r1.snapshot_hash_after == r2.snapshot_hash_after

    def test_directed_expand_marches_toward_map_site_and_claims_it(self):
        """expand(me, target_coord) moves monotonically toward a Map Site and emits landmark_claimed."""
        wk = _make_kernel(members=3, land=(10, 10), seed=19)
        wk.begin_round()
        m0 = wk._execution.current_members[0]
        m0.cargo = 200.0

        lms = wk._execution.land.serialize_landmarks()
        assert len(lms) >= 2
        lm = min(
            lms,
            key=lambda x: wk._execution.land.distance(m0.owned_land[0], tuple(x["coord"])),
        )
        target_coord = tuple(lm["coord"])

        sb = SubprocessSandbox()
        claimed = False
        for step in range(15):
            if step > 0:
                wk.settle_round(seed=step)
                wk.begin_round()
                m0.cargo = 200.0
            prev_dist = min(wk._execution.land.distance(loc, target_coord) for loc in m0.owned_land)
            code = (
                f"def agent_action(execution_engine, member_index):\n"
                f"    me = execution_engine.current_members[member_index]\n"
                f"    execution_engine.expand(me, ({target_coord[0]}, {target_coord[1]}))\n"
            )
            res = sb.execute_agent_code(code, SandboxContext(execution_engine=wk._execution, member_index=0))
            assert res.success is True
            applied = wk.apply_intended_actions(res.intended_actions)
            assert applied[0]["applied"] is True
            new_dist = min(wk._execution.land.distance(loc, target_coord) for loc in m0.owned_land)
            assert new_dist <= prev_dist
            if target_coord in m0.owned_land:
                claimed = True
                assert any(
                    ev.get("type") == "landmark_claimed" and ev.get("actor_id") == m0.id
                    for ev in wk._execution.round_events
                )
                break
        assert claimed, "Failed to reach Map Site via directed expand()"

    def test_imperial_overstretch_upkeep_prevents_map_snowball(self):
        """Superlinear upkeep beyond 10 tiles naturally caps runaway empire snowballing."""
        wk = _make_kernel(members=3, land=(10, 10), seed=55)
        m0 = wk._execution.current_members[0]
        m0.age = 25
        m0.land_num = 6
        c6 = m0.consumption
        m0.land_num = 10
        c10 = m0.consumption
        m0.land_num = 20
        c20 = m0.consumption
        # Upkeep from 6->10 is gentle (+2.4); from 10->20 climbs steeply (+9.84) due to overstretch
        assert (c10 - c6) == pytest.approx(2.4, abs=0.05)
        assert (c20 - c10) > 9.0


class TestBorderConquestBetrayalAndLongevity:
    def test_border_raid_seizes_tile_and_betrayal_breaks_alliance(self):
        """Bordering raid conquers a frontier tile; attacking an ally flags betrayal and breaks the pact."""
        wk = _make_kernel(members=3, land=(10, 10), seed=11)
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        for m in (m0, m1):
            for loc in list(m.owned_land):
                wk._execution._discard_land(m, loc)
        for loc in ((2, 2), (2, 3), (2, 4), (2, 5)):
            if wk._execution.land[loc] is not None:
                wk._execution._discard_land(wk._execution.land[loc], loc)
        wk._execution._acquire_land(m0, (2, 2))
        wk._execution._acquire_land(m0, (2, 3))
        wk._execution._acquire_land(m1, (2, 4))
        wk._execution._acquire_land(m1, (2, 5))

        m0.vitality, m0.cargo = 95.0, 50.0
        m1.vitality, m1.cargo = 45.0, 40.0

        wk.apply_intended_actions([
            {"action": "offer", "member_id": m0.id, "target_id": m1.id},
            {"action": "offer", "member_id": m1.id, "target_id": m0.id},
        ])
        assert m1.id in wk._execution._count_mutual_allies(m0, exclude_id=-1)
        assert m1.id in wk._execution.land.member_borders(m0)

        old_m0_land = m0.land_num
        old_m1_land = m1.land_num
        wk.apply_intended_actions([{"action": "attack", "member_id": m0.id, "target_id": m1.id}])

        atk_ev = [e for e in wk._execution.round_events if e["type"] == "attack"][-1]
        assert atk_ev["border_raid"] is True
        assert atk_ev["betrayal"] is True
        assert atk_ev["captured_tile"] is not None
        assert m0.land_num == old_m0_land + 1
        assert m1.land_num == old_m1_land - 1
        assert m1.id not in wk._execution._count_mutual_allies(m0, exclude_id=-1)

    def test_close_kin_reproduction_blocked_and_pair_capped(self):
        """can_bear blocks parent-child & sibling reproduction and caps a couple at 2 living heirs."""
        wk = _make_kernel(members=4, land=(12, 12), seed=33)
        wk.begin_round()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        for m in (m0, m1):
            m.age, m.vitality, m.cargo = 30, 90.0, 70.0
            while m.land_num < 8:
                wk._execution._expand(m, free=True)
        child1 = wk._execution.bear(m0, m1, require_consent=False)
        assert child1 is not None
        child1.age, child1.vitality, child1.cargo = 26, 85.0, 60.0
        while child1.land_num < 4:
            wk._execution._expand(child1, free=True)
        m0.last_reproduce_round = -100
        m1.last_reproduce_round = -100

        ok_incest, reason = wk._execution.can_bear(m0, child1, require_consent=False)
        assert ok_incest is False
        assert "parent or child" in reason

        m0.cargo, m1.cargo = 70.0, 70.0
        child2 = wk._execution.bear(m0, m1, require_consent=False)
        assert child2 is not None
        child2.age, child2.vitality, child2.cargo = 26, 85.0, 60.0
        while child2.land_num < 4:
            wk._execution._expand(child2, free=True)

        ok_sib, sib_reason = wk._execution.can_bear(child1, child2, require_consent=False)
        assert ok_sib is False
        assert "sibling" in sib_reason

        m0.last_reproduce_round = -100
        m1.last_reproduce_round = -100
        m0.cargo, m1.cargo = 70.0, 70.0
        ok_third, third_reason = wk._execution.can_bear(m0, m1, require_consent=False)
        assert ok_third is False
        assert "2 living heirs" in third_reason

    def test_message_deduplication_and_equal_majority_votes_with_impact(self):
        """Duplicate broadcast spam is blocked; 1-citizen-1-vote majority resolves laws and tracks impact."""
        wk = _make_kernel(members=4, land=(10, 10), seed=88)
        wk.begin_round()
        res = wk.apply_intended_actions([
            {"action": "message", "from_id": 0, "to_id": 1, "message": "Vote yes on my bill!"},
            {"action": "message", "from_id": 0, "to_id": 2, "message": "Vote yes on my bill!"},
            {"action": "message", "from_id": 0, "to_id": 2, "message": "Back my border pact for 10 cargo."},
        ])
        assert res[0]["applied"] is True
        assert res[1]["applied"] is False and res[1]["error"] == "duplicate_message"
        assert res[2]["applied"] is True

        reg = MechanismRegistry()
        rec = reg.submit(0, "def propose_modification(e):\n    pass", "Test Law", round_id=1)
        reg.mark_canary_result(rec.mechanism_id, {"execution_error": None, "divergence_flags": []})
        reg.cast_vote(rec.mechanism_id, 0, True)
        reg.cast_vote(rec.mechanism_id, 1, True)
        reg.cast_vote(rec.mechanism_id, 2, True)
        approved, _ = reg.resolve_votes(4, 2)
        assert len(approved) == 1
        assert "3/4" in approved[0].judge_reason

        reg.activate(rec.mechanism_id, 2)
        reg.record_impact(rec.mechanism_id, 2, [
            {"member_id": 0, "cargo_delta": -4.0, "vitality_delta": 0.0},
            {"member_id": 1, "cargo_delta": 4.0, "vitality_delta": 0.0},
        ])
        updated = reg.get_by_id(rec.mechanism_id)
        assert updated.times_triggered == 1
        assert updated.total_cargo_shifted == 4.0

    def test_canary_preserves_member_identity_interaction_memory_and_alliances(self):
        """Regression: CanaryRunner deep-copy/restore must preserve all_members identity & interaction memory."""
        from llm.kernel.canary import CanaryRunner

        wk = _make_kernel(members=4, land=(10, 10), seed=99)
        wk.begin_round()
        canary = CanaryRunner()
        law_code = (
            "def propose_modification(execution_engine):\n"
            "    for m in execution_engine.current_members:\n"
            "        pass\n"
        )
        report = canary.run_canary(wk._execution, law_code, "p1", 0)
        assert report.execution_error is None

        # Object identity between current_members and all_members must survive Canary!
        for m in wk._execution.current_members:
            assert wk._execution.all_members[m.id] is m

        # Offers made after a Canary run must persist into interaction_memory & form bilateral allies!
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo, m1.cargo = 50.0, 50.0
        wk.apply_intended_actions([
            {"action": "offer", "member_id": m0.id, "target_id": m1.id},
            {"action": "offer", "member_id": m1.id, "target_id": m0.id},
        ])
        wk.settle_round(seed=1)
        wk.begin_round()
        m0_after = wk._execution.current_members[0]
        m1_after = wk._execution.current_members[1]
        assert m0_after.interaction_memory["benefit_given"][m1_after.id] > 2.0
        assert m0_after.interaction_memory["benefit_received"][m1_after.id] > 2.0
        assert m1_after.id in wk._execution._count_mutual_allies(m0_after, exclude_id=-1)
        assert wk._execution.detect_coalitions(), "Expected coalition bloc after reciprocal offers post-canary"

    def test_100_round_multi_generation_longevity_and_rich_dynamics(self):
        """A 100-round simulation survives across generations with alliances, border conquests, and turnover."""
        with tempfile.TemporaryDirectory() as tmp:
            with contextlib.redirect_stdout(io.StringIO()):
                k = WorldKernel(WorldConfig(init_member_number=10, land_shape=(14, 14), random_seed=808), save_path=tmp)
            sb = SubprocessSandbox()
            births, raids, seized, max_gen, coalition_rounds = 0, 0, 0, 0, 0
            for r in range(1, 101):
                with contextlib.redirect_stdout(io.StringIO()):
                    k.begin_round()
                    assert len(k._execution.current_members) > 0, f"World went extinct at round {r}"
                    state = sb._extract_state(SandboxContext(execution_engine=k._execution, member_index=0))
                    acts = []
                    for idx, m in enumerate(k._execution.current_members):
                        kind = arena.PERSONAS[m.id % len(arena.PERSONAS)]["fallback"]
                        code = arena.fallback_action(kind, m.name)
                        proxy = EngineProxy(state)
                        ns = {"math": math}
                        exec(compile(code, "<sim>", "exec"), ns)
                        ns["agent_action"](proxy, idx)
                        acts.extend(proxy.actions)
                    k.apply_intended_actions(acts)
                    k.settle_round(seed=808 + r)
                for ev in k.get_round_chronicles(limit=1)[-1]["events"]:
                    if ev.get("type") == "birth":
                        births += 1
                        max_gen = max(max_gen, int(ev.get("generation", 0)))
                    elif ev.get("type") == "attack":
                        raids += 1
                        if ev.get("captured_tile"):
                            seized += 1
                if k.get_strategic_summary()["coalitions"]:
                    coalition_rounds += 1

            end_pop = len(k._execution.current_members)
            assert end_pop >= 5, f"Population collapsed to {end_pop}"
            assert births >= 5, f"Expected multi-generation births, got {births}"
            assert max_gen >= 2, f"Expected Gen-2+, reached Gen-{max_gen}"
            assert raids >= 15 and seized >= 10, f"Expected border warfare, got raids={raids} seized={seized}"
            assert coalition_rounds >= 50, f"Expected persistent coalitions, got {coalition_rounds}/100"


class TestSmallLLMStrategicPromptAndDashboardUI:
    def test_strategic_brief_verified_facts_and_placeholder_rejection(self):
        """Prompt surfaces verified facts, borders, Map Sites, and rejects placeholder # NOTE echoes."""
        raw_placeholder = (
            "```python\n"
            "# NOTE: <goal <=140ch>\n"
            "# STANCE: CONQUER\n"
            "def agent_action(execution_engine, member_index):\n"
            "    me = execution_engine.current_members[member_index]\n"
            "    execution_engine.expand(me, (4, 5))\n"
            "```"
        )
        assert arena.extract_comment_tag(raw_placeholder, "NOTE") is None

        raw = (
            "```python\n"
            "# NOTE: March to Stone Citadel at (4,5) and raid rival border.\n"
            "# STANCE: CONQUER\n"
            "def agent_action(execution_engine, member_index):\n"
            "    me = execution_engine.current_members[member_index]\n"
            "    execution_engine.expand(me, (4, 5))\n"
            "```"
        )
        code = arena.extract_python(raw, "agent_action")
        assert code is not None
        assert code.startswith("# NOTE: ")
        assert "# STANCE: CONQUER" in code

        bot = arena.Bot(arena.PERSONAS[0], "http://localhost:8000", "http://localhost:11434", "test-model")
        bot.member_id = 0
        snap = {
            "round_id": 8,
            "land": {
                "shape": [14, 14],
                "season": "Autumn",
                "season_multiplier": 1.00,
                "landmarks": [{"kind": "citadel", "name": "Stone Citadel", "coord": [4, 5], "owner_id": None, "bonus": "+25% raid defense"}],
            },
            "members": [
                {
                    "id": 0, "name": "Alden", "vitality": 82.0, "cargo": 54.0, "land_num": 6,
                    "overall_productivity": 18.0, "consumption": 14.0, "net_income": 4.0, "age": 24,
                    "avg_tile_fertility": 1.12, "owned_land": [[4, 3]],
                    "allies": [], "borders": [1], "landmarks": [], "power_score": 78.0,
                    "last_round_attacks_received": {}, "last_round_offers_received": {},
                },
                {
                    "id": 1, "name": "Bryn", "vitality": 75.0, "cargo": 35.0, "land_num": 7,
                    "overall_productivity": 19.0, "consumption": 15.0, "net_income": 4.0, "age": 25,
                    "allies": [], "borders": [0],
                    "landmarks": [{"kind": "oasis", "name": "Emerald Oasis"}],
                    "power_score": 92.0,
                },
            ],
        }
        last_actions = {
            "0": {"round_id": 7, "results": [{"action": "bear", "applied": False, "error": "population cap reached (10)"}]}
        }
        prompt = bot.build_action_prompt(
            round_id=8,
            snapshot=snap,
            name_map={0: "Alden", 1: "Bryn"},
            all_msgs=[],
            all_mechs=[],
            chronicle=[],
            metrics_history=[],
            last_actions=last_actions,
        )
        assert prompt is not None
        assert "Nearest unclaimed landmark: Stone Citadel at (4,5)" in prompt
        assert "Shared borders (border raid seizes tiles): Bryn(id=1,RIVAL,7L,0a,holds:oasis)" in prompt
        assert "Attacked you r-1: NONE" in prompt
        assert "Failed r-1: bear(population cap reached" in prompt
        assert "Winter squeeze:" in prompt
        assert len(prompt) < 3800

    def test_observer_and_dashboard_render_map_sites_power_and_dynasty_tree(self):
        """Observer emits strategic_summary + landmarks + terrain, and dashboard.html renders all views in Node."""
        app = build_app(members=4, land_w=10, land_h=10, seed=42)
        client = TestClient(app)
        kernel = app.state.leviathan["kernel"]
        kernel.begin_round()
        m0 = kernel._execution.current_members[0]
        m0.cargo = 100.0
        applied = kernel.apply_intended_actions([
            {"action": "expand", "member_id": m0.id},
        ])
        kernel.record_submitted_action(
            m0.id,
            "# NOTE: Claim fertile frontier.\n# STANCE: EXPAND\ndef agent_action(e, i): pass",
            actions=[{"action": "expand", "member_id": m0.id}],
            results=applied,
        )
        kernel.settle_round(seed=1)

        obs = client.get("/v1/world/observer").json()
        assert "strategic_summary" in obs
        assert len(obs["strategic_summary"]["power_ranking"]) == 4
        assert obs["strategic_summary"]["round_headline"]
        assert len(obs["snapshot"]["land"]["terrain_grid"]) == 10
        assert len(obs["snapshot"]["land"]["landmarks"]) == 3
        assert obs["snapshot"]["members"][0]["stance"] == "EXPAND"

        if not shutil.which("node"):
            pytest.skip("node not installed")

        html = Path("llm/static/dashboard.html").read_text(encoding="utf-8")
        m = re.search(r"<script>([\s\S]*?)</script>", html)
        assert m is not None
        script_src = m.group(1)

        import json as _json
        harness = r"""
const vm = require('vm');
const assert = require('assert');
const scriptSrc = process.env.DASHBOARD_JS;
const obsPayload = JSON.parse(process.env.OBS_JSON);

function makeEl(id) {
  const classes = new Set();
  const ctx = {
    setTransform() {}, fillRect() {}, strokeRect() {}, beginPath() {}, moveTo() {}, lineTo() {},
    quadraticCurveTo() {}, arc() {}, closePath() {}, fill() {}, stroke() {}, save() {}, restore() {},
    setLineDash() {}, measureText(t) { return { width: String(t).length * 6 }; }, fillText() {},
    fillStyle: '', strokeStyle: '', lineWidth: 1, globalAlpha: 1, font: '', textAlign: '', textBaseline: '',
  };
  return {
    id, style: {}, disabled: false, textContent: '', innerHTML: '', scrollTop: 0, width: 560, height: 440,
    parentElement: { clientWidth: 520, querySelectorAll: () => [] },
    classList: {
      add: c => classes.add(c), remove: c => classes.delete(c),
      toggle: (c, f) => (f === undefined ? (classes.has(c) ? classes.delete(c) : classes.add(c)) : (f ? classes.add(c) : classes.delete(c))),
      contains: c => classes.has(c),
    },
    getContext: () => ctx,
    getBoundingClientRect: () => ({ left: 0, top: 0, width: 560, height: 440 }),
    addEventListener() {},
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
vm.runInContext(scriptSrc + '\n;this.__test = { state, renderAll, setGraphTab, selectMember };', sandbox);
const api = sandbox.__test;

api.state.data = obsPayload;
api.renderAll(true);

assert.ok(getEl('power-bar').innerHTML.includes('power-seg'), 'Power bar segments missing');
assert.ok(getEl('landmarks-grid').innerHTML.includes('lm-card'), 'Map Site cards missing');
assert.ok(getEl('struct-summary').textContent.includes('sites claimed'), 'Map site summary missing');
assert.ok(getEl('roster-body').innerHTML.includes('EXPAND'), 'Stance pill missing in roster');

// Switch graph to Dynasty Tree tab
api.setGraphTab('dynasty', { parentElement: { querySelectorAll: () => [] }, classList: { add() {}, remove() {} } });
assert.ok(getEl('network-svg').innerHTML.includes('Generations:'), 'Dynasty tree SVG missing');

// Inspector shows borders/Map Sites and execution result badge
api.selectMember(0);
const insp = getEl('agent-inspector').innerHTML;
assert.ok(insp.includes('Territory &amp; Borders'), 'Inspector territory section missing');
assert.ok(insp.includes('✓ expand'), 'Inspector applied action badge missing');
console.log('STRATEGIC_DASHBOARD_OK');
"""
        proc = subprocess.run(
            ["node", "-e", harness],
            env={
                "PATH": "/usr/local/bin:/usr/bin:/bin",
                "DASHBOARD_JS": script_src,
                "OBS_JSON": _json.dumps(obs),
            },
            capture_output=True,
            text=True,
            timeout=15,
        )
        assert proc.returncode == 0, f"Node harness failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        assert "STRATEGIC_DASHBOARD_OK" in proc.stdout
