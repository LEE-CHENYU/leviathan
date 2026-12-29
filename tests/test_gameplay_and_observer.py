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
