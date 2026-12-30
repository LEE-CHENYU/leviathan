"""Tests for Layer 0 I-5 Mass & Energy Conservation on standing mechanisms.

Verifies conservation enforcement across:
- WorldKernel.apply_mechanism_deltas() (atomic rejection of net cargo/vitality/productivity creation
  and clamping loopholes, while allowing zero-sum redistribution, cargo->vitality healing, and sinks)
- CanaryRunner (live snapshot checks + multi-season EngineProxy probes for conditional laws)
- MechanismRegistry & server pipeline (auto-rejection of non-conserving laws before voting)
- AgentReviewNode (auto-rejection of non-conserving laws in graph engine)
- ollama_arena FALLBACK_MECHANISMS and proposal prompt
"""

import tempfile

import pytest
from starlette.testclient import TestClient

from llm.MetaIsland.nodes.canary_node import AgentReviewNode
from llm.kernel.canary import CanaryRunner
from llm.kernel.schemas import WorldConfig
from llm.kernel.world_kernel import WorldKernel
from scripts.agents import ollama_arena as arena
from scripts.run_server import build_app
from tests.test_canary_server_pipeline import _open_submissions, _propose, _register_agent, _run_one_sim_round


MERCHANT_MINT_LAW = (
    "# DESC: Trade Incentive Bonus: Rewards active traders with extra cargo.\n"
    "def propose_modification(execution_engine):\n"
    "    for m in execution_engine.current_members:\n"
    "        if m.last_round_actions.get('offer', 0) > 0:\n"
    "            m.cargo += 2.0\n"
)

WINTER_MINT_LAW = (
    "def propose_modification(execution_engine):\n"
    "    if execution_engine.season == 'Winter':\n"
    "        for m in execution_engine.current_members:\n"
    "            m.vitality = min(100.0, m.vitality + 4.0)\n"
)

CONSERVED_REDISTRIBUTION_LAW = (
    "def propose_modification(execution_engine):\n"
    "    ms = execution_engine.current_members\n"
    "    pool = 0.0\n"
    "    for m in ms:\n"
    "        if m.cargo > 40:\n"
    "            tax = min(5.0, (m.cargo - 40) * 0.1)\n"
    "            m.cargo -= tax\n"
    "            pool += tax\n"
    "    if pool > 0 and ms:\n"
    "        needy = min(ms, key=lambda x: x.cargo)\n"
    "        needy.cargo += pool\n"
)

CONSERVED_CARGO_TO_VITALITY_LAW = (
    "def propose_modification(execution_engine):\n"
    "    ms = execution_engine.current_members\n"
    "    needy = [m for m in ms if m.vitality < 50]\n"
    "    if not needy:\n"
    "        return\n"
    "    pool = 0.0\n"
    "    for m in ms:\n"
    "        if m.cargo > 30:\n"
    "            tax = min(3.0, (m.cargo - 30) * 0.1)\n"
    "            m.cargo -= tax\n"
    "            pool += tax\n"
    "    if pool > 0:\n"
    "        share = pool / len(needy)\n"
    "        for n in needy:\n"
    "            n.vitality = min(100.0, n.vitality + share)\n"
)

FINE_SINK_LAW = (
    "def propose_modification(execution_engine):\n"
    "    for m in execution_engine.current_members:\n"
    "        if m.last_round_actions.get('attack', 0) > 0:\n"
    "            m.cargo -= min(3.0, m.cargo)\n"
)


def _make_kernel(members=5, land=(10, 10), seed=42) -> WorldKernel:
    tmpdir = tempfile.mkdtemp()
    config = WorldConfig(init_member_number=members, land_shape=land, random_seed=seed)
    wk = WorldKernel(config, save_path=tmpdir)
    wk.begin_round()
    return wk


class TestI5KernelConservation:
    def test_I5_kernel_rejects_cargo_minting(self):
        wk = _make_kernel()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        c0_before, c1_before = m0.cargo, m1.cargo

        applied = wk.apply_mechanism_deltas(
            [{"member_id": m0.id, "cargo_delta": 2.0}, {"member_id": m1.id, "cargo_delta": 2.0}],
            mechanism_id="mint-cargo",
            description="Trade Incentive Bonus",
        )
        assert applied == []
        assert m0.cargo == c0_before
        assert m1.cargo == c1_before
        assert any(e["type"] == "mechanism_blocked" for e in wk._execution.round_events)

    def test_I5_kernel_rejects_vitality_minting(self):
        wk = _make_kernel()
        m0 = wk._execution.current_members[0]
        m0.vitality = 50.0

        applied = wk.apply_mechanism_deltas(
            [{"member_id": m0.id, "vitality_delta": 4.0}],
            mechanism_id="mint-vit",
            description="Free Heal",
        )
        assert applied == []
        assert m0.vitality == 50.0

    def test_I5_kernel_rejects_productivity_minting(self):
        wk = _make_kernel()
        m0 = wk._execution.current_members[0]
        p0_before = m0.productivity

        applied = wk.apply_mechanism_deltas(
            [{"member_id": m0.id, "productivity_delta": 1.5}],
            mechanism_id="mint-prod",
            description="Free Productivity",
        )
        assert applied == []
        assert m0.productivity == p0_before

    def test_I5_kernel_rejects_vitality_to_cargo_alchemy(self):
        wk = _make_kernel()
        m0 = wk._execution.current_members[0]
        m0.vitality, m0.cargo = 80.0, 10.0

        applied = wk.apply_mechanism_deltas(
            [{"member_id": m0.id, "vitality_delta": -5.0, "cargo_delta": 5.0}],
            mechanism_id="alchemy",
            description="Health to Food",
        )
        assert applied == []
        assert m0.vitality == 80.0
        assert m0.cargo == 10.0

    def test_I5_kernel_rejects_floor_clamping_loophole(self):
        """Deducting 5 from a member with only 2 cargo cannot fund +5 for another member."""
        wk = _make_kernel()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo, m1.cargo = 2.0, 10.0

        applied = wk.apply_mechanism_deltas(
            [
                {"member_id": m0.id, "cargo_delta": -5.0},
                {"member_id": m1.id, "cargo_delta": 5.0},
            ],
            mechanism_id="floor-cheat",
            description="Unchecked Tax",
        )
        assert applied == []
        assert m0.cargo == 2.0
        assert m1.cargo == 10.0

    def test_I5_kernel_rejects_per_member_cap_loophole(self):
        """Deducting -30 (clamped to -25) cannot fund +30 split across two recipients."""
        wk = _make_kernel()
        m0, m1, m2 = wk._execution.current_members[0], wk._execution.current_members[1], wk._execution.current_members[2]
        m0.cargo, m1.cargo, m2.cargo = 100.0, 10.0, 10.0

        applied = wk.apply_mechanism_deltas(
            [
                {"member_id": m0.id, "cargo_delta": -30.0},
                {"member_id": m1.id, "cargo_delta": 15.0},
                {"member_id": m2.id, "cargo_delta": 15.0},
            ],
            mechanism_id="cap-cheat",
            description="Over-Cap Tax",
        )
        assert applied == []
        assert (m0.cargo, m1.cargo, m2.cargo) == (100.0, 10.0, 10.0)

    def test_I5_kernel_allows_zero_sum_redistribution(self):
        wk = _make_kernel()
        m0, m1, m2 = wk._execution.current_members[0], wk._execution.current_members[1], wk._execution.current_members[2]
        m0.cargo, m1.cargo, m2.cargo = 50.0, 10.0, 10.0

        applied = wk.apply_mechanism_deltas(
            [
                {"member_id": m0.id, "cargo_delta": -6.0},
                {"member_id": m1.id, "cargo_delta": 3.0},
                {"member_id": m2.id, "cargo_delta": 3.0},
            ],
            mechanism_id="granary",
            description="Granary Pool",
        )
        assert len(applied) == 3
        assert m0.cargo == pytest.approx(44.0)
        assert m1.cargo == pytest.approx(13.0)
        assert m2.cargo == pytest.approx(13.0)

    def test_I5_kernel_allows_cargo_funded_healing(self):
        wk = _make_kernel()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo, m0.vitality = 50.0, 90.0
        m1.cargo, m1.vitality = 5.0, 35.0

        applied = wk.apply_mechanism_deltas(
            [
                {"member_id": m0.id, "cargo_delta": -4.0},
                {"member_id": m1.id, "vitality_delta": 4.0},
            ],
            mechanism_id="relief",
            description="Cargo-Funded Healing",
        )
        assert len(applied) == 2
        assert m0.cargo == pytest.approx(46.0)
        assert m1.vitality == pytest.approx(39.0)

    def test_I5_kernel_allows_fine_sink(self):
        wk = _make_kernel()
        m0 = wk._execution.current_members[0]
        m0.cargo = 20.0

        applied = wk.apply_mechanism_deltas(
            [{"member_id": m0.id, "cargo_delta": -4.0}],
            mechanism_id="fine",
            description="Raider Burn Fine",
        )
        assert len(applied) == 1
        assert m0.cargo == pytest.approx(16.0)


class TestI5CanaryConservation:
    def test_I5_canary_catches_conditional_cargo_minting_even_when_idle(self):
        """Merchant's Trade Incentive Bonus is caught even when nobody offered last round."""
        wk = _make_kernel()
        # Confirm nobody offered last round on the live engine
        for m in wk._execution.current_members:
            assert m.last_round_actions.get("offer", 0) == 0

        report = CanaryRunner().run_canary(wk._execution, MERCHANT_MINT_LAW, "prop_mint", 0)
        assert report.execution_error is None
        assert report.conservation_violated is True
        assert "conservation_violation" in report.divergence_flags
        assert report.conservation_reason is not None
        assert "cargo created from nothing" in report.conservation_reason

    def test_I5_canary_catches_winter_only_minting_in_spring(self):
        """A Winter-only vitality minting law proposed in Spring is caught via seasonal probe."""
        wk = _make_kernel()
        assert wk._execution.season == "Spring"

        report = CanaryRunner().run_canary(wk._execution, WINTER_MINT_LAW, "prop_winter", 0)
        assert report.conservation_violated is True
        assert "conservation_violation" in report.divergence_flags
        assert "Winter probe" in (report.conservation_reason or "")

    def test_I5_canary_catches_floor_cheating_law(self):
        wk = _make_kernel()
        m0, m1 = wk._execution.current_members[0], wk._execution.current_members[1]
        m0.cargo, m1.cargo = 2.0, 10.0
        cheat_code = (
            "def propose_modification(execution_engine):\n"
            "    ms = execution_engine.current_members\n"
            "    ms[0].cargo -= 10.0\n"
            "    ms[1].cargo += 10.0\n"
        )
        report = CanaryRunner().run_canary(wk._execution, cheat_code, "prop_cheat", 0)
        assert report.conservation_violated is True
        assert "conservation_violation" in report.divergence_flags

    @pytest.mark.parametrize(
        "code",
        [CONSERVED_REDISTRIBUTION_LAW, CONSERVED_CARGO_TO_VITALITY_LAW, FINE_SINK_LAW],
    )
    def test_I5_canary_allows_conserved_laws(self, code):
        wk = _make_kernel()
        wk._execution.current_members[0].cargo = 60.0
        wk._execution.current_members[1].vitality = 35.0
        report = CanaryRunner().run_canary(wk._execution, code, "prop_ok", 0)
        assert report.execution_error is None
        assert report.conservation_violated is False
        assert "conservation_violation" not in report.divergence_flags


class TestI5PipelineAndArena:
    def test_I5_server_pipeline_auto_rejects_cargo_minting_law(self):
        app = build_app(members=5, land_w=10, land_h=10, seed=42, moderator_keys={"mod1"})
        client = TestClient(app)
        agent = _register_agent(client, "Merchant")

        _open_submissions(app, round_id=1, pace=0.5)
        resp = _propose(client, agent["api_key"], MERCHANT_MINT_LAW, description="Trade Incentive Bonus")
        assert resp.status_code == 200
        mech_id = resp.json()["mechanism_id"]

        _run_one_sim_round(app)

        detail = client.get(f"/v1/world/mechanisms/{mech_id}").json()
        assert detail["status"] == "rejected"
        assert detail["canary_report"]["conservation_violated"] is True
        assert "Conservation violation" in (detail["judge_reason"] or "")

        # Voting on an auto-rejected non-conserving law must fail with 400
        vote_resp = client.post(
            f"/v1/world/mechanisms/{mech_id}/vote",
            json={"vote": True, "idempotency_key": "v-mint"},
            headers={"X-API-Key": agent["api_key"]},
        )
        assert vote_resp.status_code == 400

    def test_I5_agent_review_node_auto_rejects_conservation_violation(self):
        wk = _make_kernel()
        node = AgentReviewNode()
        proposal = {
            "proposal_id": "p_mint",
            "member_id": 0,
            "code": MERCHANT_MINT_LAW,
            "canary_report": {
                "execution_error": None,
                "conservation_violated": True,
                "conservation_reason": "cargo created from nothing (+4.00)",
                "divergence_flags": ["conservation_violation"],
            },
        }
        res = node.execute({"execution": wk._execution, "round": 1}, {"proposals": [proposal]})
        assert len(res["approved"]) == 0
        assert len(res["rejected"]) == 1
        assert "Conservation violation" in res["rejected"][0]["reason"]

    def test_I5_all_ollama_arena_fallback_mechanisms_conserve_mass(self):
        wk = _make_kernel()
        wk._execution.current_members[0].cargo = 65.0
        wk._execution.current_members[1].vitality = 30.0
        runner = CanaryRunner()

        for idx, (desc, code) in enumerate(arena.FALLBACK_MECHANISMS):
            report = runner.run_canary(wk._execution, code, f"fallback_{idx}", 0)
            assert report.execution_error is None, f"Fallback '{desc}' failed: {report.execution_error}"
            assert report.conservation_violated is False, f"Fallback '{desc}' violated conservation: {report.conservation_reason}"
            assert "conservation_violation" not in report.divergence_flags

    def test_I5_ollama_arena_propose_prompt_mandates_conservation(self):
        bot = arena.Bot(arena.PERSONAS[4], "http://localhost:8000", "http://localhost:11434", "test-model")
        bot.member_id = 4
        snap = {
            "round_id": 6,
            "land": {"season": "Summer", "season_multiplier": 1.2},
            "members": [
                {"id": 4, "name": "m4", "vitality": 80.0, "cargo": 35.0, "land_num": 6, "allies": []},
            ],
        }
        prompt = bot.build_propose_prompt(6, snap, {"gini_coefficient": 0.2, "trade_volume": 10, "conflict_count": 0}, [])
        assert "MASS CONSERVATION" in prompt
        assert "sum(delta cargo) <= 0" in prompt

    def test_I5_all_starter_scripts_and_persona_docs_conserve_mass(self):
        import re
        from pathlib import Path

        root = Path(__file__).resolve().parents[1]
        targets = [
            root / "scripts" / "agents" / "diplomat_agent.py",
            root / "scripts" / "agents" / "strategist_agent.py",
            root / "scripts" / "strategist_agent.py",
            root / "docs" / "personas" / "diplomat.md",
            root / "docs" / "personas" / "expansionist.md",
            root / "docs" / "personas" / "strategist.md",
        ]
        block_re = re.compile(
            r'"""\\?\n?(def propose_modification\(execution_engine\):.*?)"""',
            re.DOTALL,
        )

        wk = _make_kernel()
        wk._execution.current_members[0].cargo = 65.0
        wk._execution.current_members[0].vitality = 85.0
        wk._execution.current_members[0].land_num = 8
        wk._execution.current_members[1].vitality = 22.0
        wk._execution.current_members[1].cargo = 8.0
        wk._execution.current_members[1].last_round_actions = {"offer": 1, "expand": 1, "attack": 0, "offer_land": 0}
        wk._execution.current_members[2].last_round_actions = {"offer": 0, "expand": 0, "attack": 1, "offer_land": 0}
        wk._execution.current_members[2].cargo = 42.0
        runner = CanaryRunner()

        total_checked = 0
        for path in targets:
            text = path.read_text(encoding="utf-8")
            matches = block_re.findall(text)
            assert matches, f"Expected at least one propose_modification block in {path.name}"
            for idx, code in enumerate(matches):
                total_checked += 1
                report = runner.run_canary(wk._execution, code.strip(), f"{path.stem}_{idx}", 0)
                assert report.execution_error is None, (
                    f"{path.name}[{idx}] failed canary: {report.execution_error}"
                )
                assert report.conservation_violated is False, (
                    f"{path.name}[{idx}] violated conservation: {report.conservation_reason}"
                )
                assert "conservation_violation" not in report.divergence_flags

        assert total_checked >= 15
