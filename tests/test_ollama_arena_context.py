"""Unit tests for strictly bounded ('potato-mode') historical context in ollama_arena."""

from unittest.mock import MagicMock, patch

from scripts.agents import ollama_arena as arena


def _make_snapshot(round_id: int = 10, season: str = "Autumn") -> dict:
    return {
        "round_id": round_id,
        "land": {"season": season, "season_multiplier": 0.95},
        "members": [
            {
                "id": 0,
                "name": "m0",
                "vitality": 82.0,
                "cargo": 35.0,
                "land_num": 9,
                "net_income": 3.5,
                "age": 25,
                "allies": [1],
                "last_round_offers_received": {"1": 12.0},
                "last_round_offers_made": {"1": 10.0, "2": 8.0},
                "last_round_attacks_received": {"3": 14.0},
                "last_round_attacks_made": {"4": 11.0},
                "interaction_memory": {
                    "benefit_received": {"1": 45.0, "2": 10.0},
                    "benefit_given": {"1": 42.0, "2": 22.0},
                    "attack_received": {"3": 28.0},
                    "attack_made": {"4": 19.0},
                },
            },
            {"id": 1, "name": "m1", "vitality": 95.0, "cargo": 30.0, "land_num": 8, "net_income": 4.0, "age": 24, "allies": [0]},
            {"id": 2, "name": "m2", "vitality": 78.0, "cargo": 24.0, "land_num": 7, "net_income": 2.1, "age": 26, "allies": []},
            {"id": 3, "name": "m3", "vitality": 88.0, "cargo": 48.0, "land_num": 11, "net_income": 5.0, "age": 27, "allies": []},
            {"id": 4, "name": "m4", "vitality": 65.0, "cargo": 19.0, "land_num": 6, "net_income": 1.2, "age": 23, "allies": []},
        ],
    }


NAME_MAP = {0: "Expansionist", 1: "Diplomat", 2: "Strategist", 3: "Reformer", 4: "Merchant"}


def test_extract_python_preserves_note_and_truncates():
    long_note = "Plan: " + ("ally with Diplomat and watch Reformer " * 20)
    raw = (
        f"```python\n"
        f"# NOTE: {long_note}\n"
        f"def agent_action(execution_engine, member_index):\n"
        f"    me = execution_engine.current_members[member_index]\n"
        f"    execution_engine.expand(me)\n"
        f"```"
    )
    code = arena.extract_python(raw, "agent_action")
    assert code is not None
    assert code.startswith("# NOTE: ")
    note = arena.extract_comment_tag(code, "NOTE")
    assert note is not None
    assert len(note) <= arena.MAX_JOURNAL_CHARS
    compile(code, "<test>", "exec")


def test_extract_python_captures_note_outside_fence():
    raw = (
        "# NOTE: Retaliate against Reformer next turn if vitality > 60.\n"
        "```python\n"
        "def agent_action(execution_engine, member_index):\n"
        "    me = execution_engine.current_members[member_index]\n"
        "    execution_engine.expand(me)\n"
        "```"
    )
    code = arena.extract_python(raw, "agent_action")
    assert code is not None
    assert "# NOTE: Retaliate against Reformer next turn if vitality > 60." in code
    compile(code, "<test>", "exec")


def test_format_diplomacy_two_way_and_bounded():
    msgs = []
    for r in range(1, 31):
        msgs.append({"round_id": r, "from_id": 1, "to_id": 0, "message": f"Old/new incoming msg r{r} " + "x" * 150})
        msgs.append({"round_id": r, "from_id": 0, "to_id": 2, "message": f"My outgoing promise r{r} " + "y" * 150})
        msgs.append({"round_id": r, "from_id": 3, "to_id": 4, "message": f"Third-party chatter r{r}"})

    lines = arena.format_diplomacy(msgs, my_id=0, name_map=NAME_MAP, current_round=30)
    assert len(lines) == arena.MAX_DIPLOMACY_MSGS
    assert any("YOU -> Strategist(id=2)" in ln for ln in lines)
    assert any("Diplomat(id=1) -> YOU" in ln for ln in lines)
    assert not any("Third-party chatter" in ln for ln in lines)
    assert all("[r26]" not in ln for ln in lines)  # strictly inside lookback window
    assert all(len(ln) < 160 for ln in lines)


def test_summarize_chronicle_prioritizes_high_signal_and_caps():
    chronicle = [
        {
            "round_id": 5,  # too old for round 10
            "events": [{"type": "death", "member_id": 4, "cause": "starvation"}],
        },
        {
            "round_id": 9,
            "events": [
                {"type": "offer", "actor_id": 1, "target_id": 2, "amount": 20.0, "reciprocal": True, "trade_dividend": 3.0},
                {"type": "offer", "actor_id": 2, "target_id": 1, "amount": 18.0, "reciprocal": True, "trade_dividend": 3.0},
                {"type": "offer", "actor_id": 3, "target_id": 4, "amount": 22.0, "reciprocal": False},
                {"type": "offer", "actor_id": 4, "target_id": 3, "amount": 21.0, "reciprocal": False},
                {"type": "attack", "actor_id": 0, "target_id": 4, "damage": 14.0, "loot": 9.0, "recoil": 4.0, "killed": False},
                {"type": "mechanism_approved", "proposer_id": 3, "description": "Winter Relief"},
                {"type": "death", "member_id": 4, "cause": "combat", "killer_id": 0},
                {"type": "expand", "actor_id": 1, "coord": [1, 1], "cost": 7.0, "new_land_num": 9},
                {"type": "message", "from_id": 1, "to_id": 2, "message": "hello"},
            ],
        },
    ]
    lines = arena.summarize_chronicle(chronicle, NAME_MAP, current_round=10)
    assert len(lines) <= arena.MAX_CHRONICLE_EVENTS
    assert any("DEATH:" in ln for ln in lines)
    assert any("RAID:" in ln for ln in lines)
    assert any("LAW PASSED:" in ln for ln in lines)
    # Reciprocal pair deduplicated into one line
    assert sum("TRADE PACT:" in ln for ln in lines) == 1
    assert not any("[r5]" in ln for ln in lines)
    assert all(len(ln) <= arena.MAX_CHRONICLE_LINE_CHARS for ln in lines)


def test_bot_bidirectional_ledger_and_resolved_outcome_and_staleness():
    bot = arena.Bot(arena.PERSONAS[0], "http://localhost:8000", "http://localhost:11434", "test-model")
    bot.member_id = 0
    bot.journal = "Protect pact with Diplomat; punish Reformer."
    bot.journal_round = 9
    bot._pending_turn = {
        "round_id": 9,
        "season": "Autumn",
        "vit": 76.0,
        "cargo": 28.0,
        "land": 8,
        "hints": ["expand", "offer"],
    }

    snap = _make_snapshot(round_id=10)
    chronicle = [
        {
            "round_id": 9,
            "events": [
                {"type": "expand", "actor_id": 0},
                {"type": "offer", "actor_id": 0, "target_id": 1, "amount": 10.0, "reciprocal": True},
                {"type": "attack", "actor_id": 3, "target_id": 0, "damage": 14.0, "loot": 6.0},
            ],
        }
    ]
    me = snap["members"][0]
    bot._sync_resolved_outcome(10, me, chronicle, NAME_MAP)

    assert len(bot.memory) == 1
    assert "expanded" in bot.memory[0]
    assert "offered->Diplomat(10,recip)" in bot.memory[0]
    assert "raided_by<-Reformer(-14v)" in bot.memory[0]
    assert "vit 76->82(+6)" in bot.memory[0]
    assert "land 8->9" in bot.memory[0]

    prompt = bot.build_action_prompt(
        round_id=10,
        snapshot=snap,
        name_map=NAME_MAP,
        all_msgs=[{"round_id": 9, "from_id": 0, "to_id": 1, "message": "Let us hold the winter line!"}],
        all_mechs=[
            {"status": "active", "description": "Peace Dividend"},
            {"status": "pending_vote", "proposer_id": 3, "description": "Winter Granary", "votes_yes": 2, "vote_threshold": 3},
        ],
        chronicle=chronicle,
        metrics_history=[
            {"round_id": 7, "population": 5, "total_vitality": 400.0, "gini_coefficient": 0.18, "trade_volume": 40, "conflict_count": 2},
            {"round_id": 9, "population": 5, "total_vitality": 425.0, "gini_coefficient": 0.12, "trade_volume": 75, "conflict_count": 1},
        ],
    )
    assert prompt is not None
    assert "you_offered_r-1:10" in prompt
    assert "offered_you_r-1:12" in prompt
    assert "ATTACKED_YOU_r-1:14" in prompt
    assert "you_attacked_r-1:11" in prompt
    assert "trades(in/out):45/42" in prompt
    assert "YOU -> Diplomat(id=1)" in prompt
    assert "Pending vote bills:" in prompt
    assert "Winter Granary" in prompt
    assert "Your strategic journal: Protect pact with Diplomat; punish Reformer." in prompt

    # Journal expires after JOURNAL_STALE_ROUNDS without refresh
    bot._sync_resolved_outcome(10 + arena.JOURNAL_STALE_ROUNDS + 1, me, [], NAME_MAP)
    assert bot.journal == ""


def test_propose_and_vote_prompts_have_situational_context():
    bot = arena.Bot(arena.PERSONAS[1], "http://localhost:8000", "http://localhost:11434", "test-model")
    bot.member_id = 0
    bot.journal = "Build coalition with Diplomat and pass winter relief."
    bot.journal_round = 10

    snap = _make_snapshot(round_id=10)
    mechs = [
        {"status": "active", "description": "Peace Dividend"},
        {"status": "rejected", "description": "Harsh Land Confiscation"},
        {
            "mechanism_id": "m_99",
            "status": "pending_vote",
            "proposer_id": 1,
            "description": "Winter Safety Net",
            "code": "def propose_modification(execution_engine):\n    pass",
            "canary_report": {"vitality_change_pct": 2.5, "agents_died": [], "divergence_flags": []},
        },
    ]
    hist = [
        {"round_id": 7, "population": 5, "total_vitality": 400.0, "gini_coefficient": 0.22, "trade_volume": 30, "conflict_count": 3},
        {"round_id": 9, "population": 5, "total_vitality": 380.0, "gini_coefficient": 0.28, "trade_volume": 45, "conflict_count": 2},
    ]
    prop_prompt = bot.build_propose_prompt(
        round_id=10,
        snapshot=snap,
        metrics=hist[-1],
        all_mechs=mechs,
        name_map=NAME_MAP,
        metrics_history=hist,
    )
    assert "World trend: r7->r9" in prop_prompt
    assert "Recently rejected laws (do NOT repeat): Harsh Land Confiscation" in prop_prompt
    assert "allies=[Diplomat]" in prop_prompt
    assert "Your strategic journal: Build coalition" in prop_prompt

    vote_prompt = bot.build_vote_prompt(
        mech=mechs[2],
        round_id=10,
        snapshot=snap,
        name_map=NAME_MAP,
        all_msgs=[
            {"round_id": 9, "from_id": 1, "to_id": 0, "message": "Please vote YES on Winter Safety Net!"},
            {"round_id": 9, "from_id": 4, "to_id": 2, "message": "Unrelated chatter"},
        ],
    )
    assert "Proposed by: Diplomat(id=1) [ALLY, trades(in/out):45/42]" in vote_prompt
    assert "Your status (r10, Autumn, 0r to Winter): vit=82, cargo=35, land=9" in vote_prompt
    assert "Please vote YES on Winter Safety Net!" in vote_prompt
    assert "Unrelated chatter" not in vote_prompt


def test_o1_prompt_size_never_blows_up_after_500_rounds():
    """Verify prompt size stays strictly bounded at round 500 just like round 20."""
    bot = arena.Bot(arena.PERSONAS[2], "http://localhost:8000", "http://localhost:11434", "test-model")
    bot.member_id = 0
    bot.api_key = "test-key"

    def run_sim_round(r: int) -> str:
        snap = _make_snapshot(round_id=r)
        # Simulate huge server logs accumulated over hundreds of rounds
        msgs = [
            {"round_id": rr, "from_id": 1 if rr % 2 == 0 else 0, "to_id": 0 if rr % 2 == 0 else 1, "message": f"Long diplomatic message r{rr} " + ("abc " * 40)}
            for rr in range(max(1, r - 30), r + 1)
        ]
        chronicle = [
            {
                "round_id": rr,
                "events": [
                    {"type": "attack", "actor_id": 3, "target_id": 4, "damage": 12.0, "loot": 8.0, "recoil": 3.0},
                    {"type": "offer", "actor_id": 0, "target_id": 1, "amount": 15.0, "reciprocal": True, "trade_dividend": 2.0},
                    {"type": "offer", "actor_id": 1, "target_id": 0, "amount": 15.0, "reciprocal": True, "trade_dividend": 2.0},
                    {"type": "mechanism_approved", "proposer_id": 3, "description": f"Standing Law Number {rr} " + ("long " * 20)},
                ],
            }
            for rr in range(max(1, r - 10), r)
        ]
        mechs = [
            {"status": "active", "description": f"Active law {i} " + ("details " * 20)}
            for i in range(15)
        ] + [
            {"status": "pending_vote", "proposer_id": 3, "description": f"Bill {i} " + ("clause " * 20), "votes_yes": 1, "vote_threshold": 3}
            for i in range(5)
        ]
        hist = [
            {"round_id": rr, "population": 5, "total_vitality": 420.0, "gini_coefficient": 0.15, "trade_volume": 60, "conflict_count": 1}
            for rr in range(max(1, r - 20), r)
        ]

        bot._sync_resolved_outcome(r, snap["members"][0], chronicle, NAME_MAP)
        prompt = bot.build_action_prompt(r, snap, NAME_MAP, msgs, mechs, chronicle, hist)
        assert prompt is not None
        # Simulate LLM returning a huge note every round
        bot.journal = arena._truncate(f"Round {r} strategy: " + ("keep trading and guarding borders " * 20), arena.MAX_JOURNAL_CHARS)
        bot.journal_round = r
        bot._pending_turn = {"round_id": r, "season": "Autumn", "vit": 82.0, "cargo": 35.0, "land": 9, "hints": ["expand", "offer"]}
        return prompt

    prompt_r20 = ""
    prompt_r500 = ""
    for r in range(1, 501):
        p = run_sim_round(r)
        if r == 20:
            prompt_r20 = p
        if r == 500:
            prompt_r500 = p

    assert len(bot.memory) == arena.MAX_HISTORY_ROUNDS
    assert len(bot.journal) <= arena.MAX_JOURNAL_CHARS
    # Strictly O(1): round 500 prompt stays tiny (< 4800 chars, ~1200 tokens) and barely differs from round 20
    assert len(prompt_r500) < 4800
    assert abs(len(prompt_r500) - len(prompt_r20)) < 150


def test_bot_act_updates_journal_from_llm_response():
    bot = arena.Bot(arena.PERSONAS[0], "http://localhost:8000", "http://localhost:11434", "test-model")
    bot.member_id = 0
    bot.api_key = "k"
    snap = _make_snapshot(round_id=4)

    llm_out = (
        "```python\n"
        "# NOTE: Trade with Diplomat(id=1) and prepare to raid Reformer(id=3) next round.\n"
        "def agent_action(execution_engine, member_index):\n"
        "    me = execution_engine.current_members[member_index]\n"
        "    execution_engine.expand(me)\n"
        "```"
    )
    mock_resp = MagicMock(status_code=200, ok=True)
    mock_resp.json.return_value = {"status": "accepted"}

    with patch.object(arena, "ask_llm", return_value=llm_out), patch.object(arena.requests, "post", return_value=mock_resp) as post_mock:
        bot.act(4, snap, NAME_MAP, [], [], [], [])

    assert bot.journal == "Trade with Diplomat(id=1) and prepare to raid Reformer(id=3) next round."
    assert bot.journal_round == 4
    assert bot._pending_turn is not None and bot._pending_turn["round_id"] == 4
    submitted_code = post_mock.call_args.kwargs["json"]["code"]
    assert submitted_code.startswith("# NOTE: Trade with Diplomat(id=1)")


def test_dynasty_prompt_gating_and_member_proxy_vit_alias():
    """Dynasty bear() cue appears for prosperous/aging allies, not for tight/poor agents, and MemberProxy.vit aliases vitality."""
    from llm.kernel.engine_proxy import EngineProxy

    bot = arena.Bot(arena.PERSONAS[1], "http://localhost:8000", "http://localhost:11434", "test-model")
    bot.member_id = 0

    rich_snap = _make_snapshot(round_id=35)
    rich_snap["members"][0].update({"age": 52, "vitality": 90.0, "cargo": 95.0, "land_num": 10, "can_reproduce": True})
    rich_snap["members"][1].update({"age": 50, "vitality": 85.0, "cargo": 80.0, "land_num": 9, "can_reproduce": True})
    p_rich = bot.build_action_prompt(35, rich_snap, NAME_MAP, [], [], [], [], max_population=10)
    assert p_rich is not None
    assert "Dynasty status:" in p_rich
    assert "execution_engine.bear(me, by_id[1])" in p_rich
    assert "spoiling_cargo" not in p_rich  # avoid snake_case hallucination in LLM Python code

    poor_snap = _make_snapshot(round_id=12)
    poor_snap["members"][0].update({"age": 27, "vitality": 52.0, "cargo": 18.0, "land_num": 4, "can_reproduce": True})
    poor_snap["members"][1].update({"age": 26, "vitality": 60.0, "cargo": 25.0, "land_num": 5, "can_reproduce": True})
    p_poor = bot.build_action_prompt(12, poor_snap, NAME_MAP, [], [], [], [], max_population=10)
    assert p_poor is not None
    assert "execution_engine.bear(me, by_id[1])" not in p_poor

    # MemberProxy.vit alias prevents LLM AttributeError on `me.vit`
    proxy = EngineProxy({
        "round_id": 1,
        "land": {"shape": [10, 10]},
        "members": [{"id": 0, "vitality": 77.5, "cargo": 40.0, "land_num": 6}],
    })
    assert proxy.current_members[0].vit == 77.5
    proxy.current_members[0].vit = 81.0
    assert proxy.current_members[0].vitality == 81.0


def test_name_map_and_prompts_use_personal_names_not_repeated_personas():
    """Arena prompts and name_map identify people by unique personal name even when personas repeat."""
    member_dir = {
        "0": {"id": 0, "name": "Carmon", "agent_name": "Expansionist", "alive": False},
        "1": {"id": 1, "name": "Milos", "agent_name": "Diplomat", "alive": True},
        "2": {"id": 2, "name": "Tauna", "agent_name": "Diplomat", "alive": True},
    }
    live_members = [
        {"id": 1, "name": "Milos", "vitality": 85.0, "cargo": 30.0, "land_num": 7, "net_income": 3.0, "age": 20, "allies": [2]},
        {"id": 2, "name": "Tauna", "vitality": 82.0, "cargo": 28.0, "land_num": 6, "net_income": 2.5, "age": 19, "allies": [1]},
        {"id": 5, "name": "Norvell", "vitality": 60.0, "cargo": 20.0, "land_num": 2, "net_income": 1.0, "age": 1, "generation": 1, "parent_ids": [1, 2], "allies": [1, 2]},
    ]
    nmap = arena.build_name_map(member_dir, live_members)
    assert nmap == {0: "Carmon", 1: "Milos", 2: "Tauna", 5: "Norvell"}

    bot = arena.Bot(arena.PERSONAS[1], "http://localhost:8000", "http://localhost:11434", "test-model")
    bot.member_id = 1
    snap = {"round_id": 8, "land": {"season": "Spring", "season_multiplier": 1.05}, "members": live_members}

    act_prompt = bot.build_action_prompt(8, snap, nmap, [], [], [], [])
    assert act_prompt is not None
    assert act_prompt.startswith("You are Milos (Peacemaker, member id=1) in Leviathan.")
    assert "Tauna(id=2)" in act_prompt
    assert "Norvell(id=5,G1)" in act_prompt
    assert "Diplomat(id=" not in act_prompt

    prop_prompt = bot.build_propose_prompt(8, snap, {"gini_coefficient": 0.1}, [], name_map=nmap)
    assert prop_prompt.startswith("You are Milos (Peacemaker) in Leviathan.")
    assert "allies=[Tauna]" in prop_prompt

    vote_prompt = bot.build_vote_prompt(
        {"proposer_id": 2, "description": "Granary", "code": "pass", "canary_report": {}},
        round_id=8,
        snapshot=snap,
        name_map=nmap,
    )
    assert vote_prompt.startswith("You are Milos (Peacemaker).")
    assert "Proposed by: Tauna(id=2)" in vote_prompt

    child_persona = arena.build_inherited_persona(
        live_members[2],
        {1: arena.PERSONAS[1], 2: arena.PERSONAS[1]},
        name_map=nmap,
    )
    assert child_persona["name"] == "Norvell"
    assert "Born to Milos(id=1) and Tauna(id=2)" in child_persona["style"]


def test_sync_bots_handles_large_founding_populations_and_children_separately():
    """Worlds with >5 (and >len(PERSONAS)) Gen-0 founders assign founding personas, reserving inheritance for Gen-1+ children."""
    members = [
        {"id": i, "name": f"Founder{i}", "generation": 0, "parent_ids": []}
        for i in range(12)
    ]
    name_map = {m["id"]: m["name"] for m in members}
    persona_by_member = {}

    def fake_register(self, preferred_member_id=None):
        self.member_id = preferred_member_id
        self.api_key = f"key-{preferred_member_id}"
        return True

    with patch.object(arena.Bot, "register", fake_register):
        bots, slot = arena.sync_bots_with_members(
            bots=[],
            members=members,
            persona_by_member=persona_by_member,
            name_map=name_map,
            founding_slot=0,
            base_url="http://localhost:8000",
            llm_url="http://localhost:11434",
            model="test-model",
        )

        assert len(bots) == 12
        assert slot == 12
        # First 10 founders get 10 distinct founding personas (never misclassified as Gen-1 children)
        first_ten_names = [persona_by_member[i]["name"] for i in range(10)]
        assert len(set(first_ten_names)) == 10
        assert all("FounderxFounder" not in persona_by_member[i]["archetype"] for i in range(12))
        assert all(not persona_by_member[i]["archetype"].startswith("Gen-") for i in range(12))
        # Extra founders beyond len(PERSONAS) cycle cleanly with staggered proposal offset
        assert persona_by_member[10]["name"] == arena.PERSONAS[0]["name"]
        assert persona_by_member[10]["propose_offset"] != arena.PERSONAS[0]["propose_offset"]

        # Now a Gen-1 child is born to members 1 and 7 -> gets inherited persona, slot unchanged
        child = {"id": 12, "name": "HeirA", "generation": 1, "parent_ids": [1, 7]}
        members_with_child = members + [child]
        name_map[12] = "HeirA"
        bots, slot_after = arena.sync_bots_with_members(
            bots=bots,
            members=members_with_child,
            persona_by_member=persona_by_member,
            name_map=name_map,
            founding_slot=slot,
            base_url="http://localhost:8000",
            llm_url="http://localhost:11434",
            model="test-model",
        )
        assert len(bots) == 13
        assert slot_after == 12
        assert persona_by_member[12]["archetype"].startswith("Gen-1 ")
        assert "Founder1(id=1) and Founder7(id=7)" in persona_by_member[12]["style"]

