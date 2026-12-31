"""Regression tests for the non-LLM Evolutionary Leviathan (`evolutionary/`)."""

import json
import numpy as np
import pytest

from evolutionary import Analyzer, Engine, Island, Member, SimulationConfig, Tracer
from evolutionary.cli import build_config_from_args, build_parser
from evolutionary.cli import main as cli_main


def test_small_population_and_headless_init():
    island = Island(init_member_number=2, land_shape=(4, 4), random_seed=1)
    assert island.current_member_num == 2
    assert island.enable_learning is False
    assert island.learning_mode == "none"
    assert all(m.enable_learning is False for m in island.current_members)
    assert all(m.strategy_profile is None for m in island.current_members)
    summary = island.step()
    assert summary["round"] == 0
    assert island.current_round == 1
    for key in (
        "color_entropy",
        "color_evenness",
        "clear_density",
        "giant_clear_component_share",
        "schism_count",
        "clade_count",
    ):
        assert key in summary


def test_inner_product_decision_exact_and_no_llm_backends():
    assert len(Member._DECISION_INPUT_NAMES) == 23
    assert Member._DECISION_INPUT_NAMES[21] == "same_color"
    assert Member._DECISION_INPUT_NAMES[22] == "bias"

    island = Island(init_member_number=4, land_shape=(6, 6), random_seed=7, decision_threshold=0.5)
    m0, m1 = island.current_members[0], island.current_members[1]
    inputs = m0._generate_decision_inputs(m1, island)
    assert len(inputs) == 23
    vec = np.array([inputs[name] for name in Member._DECISION_INPUT_NAMES], dtype=float)
    expected = float(np.dot(m0.parameter_dict["attack"], vec))
    score = m0.decision_score("attack", m1, island)
    assert score == pytest.approx(expected)
    assert m0.decision("attack", m1, island) == (score > 0.5)
    assert m0.decision("attack", m1, island, threshold=score - 1e-3) is True
    assert m0.decision("attack", m1, island, threshold=score + 1e-3) is False
    with pytest.raises(ValueError, match="inner product"):
        m0.decision("attack", m1, island, backend="gpt3.5")


def test_deterministic_replay_same_seed():
    cfg1 = SimulationConfig(init_member_num=16, land_shape=(10, 10), rounds=15, random_seed=99)
    cfg2 = SimulationConfig(init_member_num=16, land_shape=(10, 10), rounds=15, random_seed=99)
    eng1 = Engine(config=cfg1)
    eng2 = Engine(config=cfg2)
    h1 = eng1.run()
    h2 = eng2.run()
    assert len(h1) == len(h2)
    for r1, r2 in zip(h1, h2):
        assert r1["population"] == r2["population"]
        assert r1["gini_wealth"] == pytest.approx(r2["gini_wealth"])
        assert r1["attack_total"] == pytest.approx(r2["attack_total"])
        assert r1["benefit_total"] == pytest.approx(r2["benefit_total"])
        assert r1["color_entropy"] == pytest.approx(r2["color_entropy"])
        assert r1["color_evenness"] == pytest.approx(r2["color_evenness"])
    assert eng1.island.current_member_num == eng2.island.current_member_num
    for a, b in zip(eng1.island.current_members, eng2.island.current_members):
        assert a.id == b.id
        assert np.allclose(a.genome_vector(), b.genome_vector())


def test_pure_evolution_does_not_apply_reward_gradient():
    island = Island(
        init_member_number=6,
        land_shape=(6, 6),
        random_seed=11,
        enable_learning=False,
        parameter_influence=0.0,
    )
    initial_genomes = {m.id: m.genome_vector().copy() for m in island.current_members}
    for _ in range(5):
        island.step(prob_reproduce=0.0)
    for member in island.current_members:
        assert np.allclose(member.genome_vector(), initial_genomes[member.id])


def test_cultural_transmission_and_coalition_color_mechanics():
    cfg = SimulationConfig(
        init_member_num=4,
        land_shape=(6, 6),
        random_seed=21,
        parameter_influence=0.25,
        color_adopt_prob=1.0,
    )
    island = Island(
        init_member_number=cfg.init_member_num,
        land_shape=cfg.land_shape,
        random_seed=cfg.random_seed,
        config=cfg,
    )
    giver, receiver = island.current_members[0], island.current_members[1]
    giver._color = np.array([240, 20, 20], dtype=int)
    giver._current_color = giver._color.copy()
    receiver._color = np.array([20, 20, 240], dtype=int)
    receiver._current_color = receiver._color.copy()
    giver.cargo = 80.0
    receiver.cargo = 20.0
    giver_gene_before = giver.parameter_dict["offer"].copy()
    recv_gene_before = receiver.parameter_dict["offer"].copy()
    island._offer(giver, receiver, parameter_influence=True)
    assert receiver.cargo > 20.0
    assert giver.cargo < 80.0
    expected_gene = 0.75 * recv_gene_before + 0.25 * giver_gene_before
    assert np.allclose(receiver.parameter_dict["offer"], expected_gene)
    assert np.array_equal(receiver._current_color, giver._current_color)
    assert receiver.coalition_id == giver.coalition_id

    receiver.vitality = 90.0
    giver.vitality = 80.0
    receiver._current_color = giver._current_color.copy()
    island._attack(receiver, giver)
    assert np.array_equal(receiver._current_color, receiver._color)


def test_reproduction_inherits_genes_and_lineage_safely():
    island = Island(init_member_number=4, land_shape=(8, 8), random_seed=33)
    p1, p2 = island.current_members[0], island.current_members[1]
    p1.age = 30
    p2.age = 30
    p1.vitality = 80.0
    p2.vitality = 80.0
    p1.cargo = 60.0
    p2.cargo = 60.0
    empty = [(r, c) for r in range(8) for c in range(8) if island.land[(r, c)] is None]
    for tile in empty[:3]:
        island._acquire_land(p1, tile)
    for tile in empty[3:6]:
        island._acquire_land(p2, tile)
    before_count = island.current_member_num
    child = island._bear(p1, p2)
    assert island.current_member_num == before_count + 1
    assert child.generation == 1
    assert child.parent_ids == [p1.id, p2.id]
    assert child.founder_id in (p1.founder_id, p2.founder_id)
    assert child.id in p1.children_ids and child.id in p2.children_ids
    assert child.land_num == 2 * Member._LAND_HERITAGE
    assert p1.land_num >= 1 and p2.land_num >= 1
    assert child.vitality > 0
    for name, bounds in Member._INITIAL_PARAMETER.items():
        vec = child.parameter_dict[name]
        assert vec.shape == (23,)
        assert np.all(vec >= bounds[:, 0] - 1e-9)
        assert np.all(vec <= bounds[:, 1] + 1e-9)


def test_passage_clearance_discovers_neighbors_through_cleared_land():
    island = Island(init_member_number=3, land_shape=(5, 5), random_seed=5, decision_threshold=-100.0)
    for m in island.current_members:
        for loc in list(m.owned_land):
            island._discard_land(m, loc)
    m0, m1, m2 = island.current_members
    island._acquire_land(m0, (2, 1))
    island._acquire_land(m1, (2, 2))
    island._acquire_land(m2, (2, 3))
    island.get_neighbors()
    assert m1.id in m0.current_clear_list
    assert m2.id in m0.current_clear_list


def test_opt_in_learning_mode_runs_and_tracks_profiles():
    # Pure reward-gradient learning (default learning_heuristics=False) has no strategy profiles
    cfg_pure = SimulationConfig(
        init_member_num=14,
        land_shape=(10, 10),
        rounds=6,
        random_seed=55,
        enable_learning=True,
    )
    eng_pure = Engine(config=cfg_pure)
    assert eng_pure.island.learning_mode == "baldwin"
    assert all(m.enable_learning is True for m in eng_pure.island.current_members)
    assert all(m.strategy_profile is None for m in eng_pure.island.current_members)
    assert len(eng_pure.run()) == 6

    # Opt-in heuristic overlay (learning_heuristics=True) assigns and tracks strategy profiles
    cfg = SimulationConfig(
        init_member_num=14,
        land_shape=(10, 10),
        rounds=12,
        random_seed=55,
        enable_learning=True,
        learning_heuristics=True,
    )
    engine = Engine(config=cfg)
    assert engine.island.learning_mode == "baldwin"
    assert all(m.enable_learning is True for m in engine.island.current_members)
    assert all(m.strategy_profile in Member._STRATEGY_PROFILES for m in engine.island.current_members)
    history = engine.run()
    df = engine.to_dataframe()
    assert len(history) == len(df)
    assert "gini_wealth" in df.columns
    assert "dominant_color_share" in df.columns
    assert "color_entropy" in df.columns
    assert "color_evenness" in df.columns


def test_analyzer_tracer_and_statistics_pipeline(tmp_path):
    cfg = SimulationConfig(
        init_member_num=12,
        land_shape=(8, 8),
        rounds=6,
        random_seed=77,
        record_path=str(tmp_path),
        save_period=2,
    )
    engine = Engine(config=cfg)
    engine.run()
    engine.island.record_statistics()
    assert engine.island.record_payoff_matrix.shape == (8, 64)
    analyzer = Analyzer(engine.island)
    expected_dim = len(Member._DECISION_NAMES) * len(Member._DECISION_INPUT_NAMES)
    assert expected_dim == 115
    assert len(analyzer.param_label_list) == expected_dim
    assert analyzer.monster_array.shape == (engine.island.current_member_num, expected_dim)
    variances = analyzer.gene_variance()
    assert set(variances.keys()) == set(Member._DECISION_NAMES)
    clusters = analyzer.color_clusters()
    assert clusters["num_groups"] >= 1
    assert 0.0 < clusters["largest_group_share"] <= 1.0
    info_df = analyzer.all_member_info()
    assert len(info_df) == engine.island.current_member_num
    assert "generation" in info_df.columns
    tracer = Tracer.load_from_pickle_folder(str(tmp_path))
    assert len(tracer.analyzer_list) >= 2
    summary_history = tracer.all_member_summary_history()
    assert "mean" in summary_history and "info" in summary_history


@pytest.mark.parametrize(
    "preset_name",
    ["modern", "silk_road", "tribal_wars", "mountain_divide", "classic"],
)
def test_simulation_config_presets(preset_name):
    cfg = SimulationConfig.preset(
        preset_name,
        init_member_num=10,
        land_shape=(8, 8),
        rounds=3,
        random_seed=17,
    )
    engine = Engine(config=cfg)
    history = engine.run()
    assert len(history) >= 1
    assert "color_entropy" in history[-1]
    assert "color_evenness" in history[-1]
    if preset_name == "classic":
        assert cfg.color_visible is False
        assert cfg.mutation_mode == "legacy_uniform"
        assert cfg.loot_efficiency == 0.0
        assert cfg.trade_synergy == 1.0
    elif preset_name == "mountain_divide":
        assert cfg.terrain_preset == "mountain_split"
        assert np.any(~engine.island.land.passable)
    elif preset_name == "modern":
        assert cfg.free_genome_bounds is True
        assert cfg.terrain_preset == "oases"


def test_simulation_config_unknown_preset_raises():
    with pytest.raises(ValueError):
        SimulationConfig.preset("nonexistent_preset_xyz")


def test_cli_default_preset_and_explicit_override():
    parser = build_parser()
    default = build_config_from_args(parser.parse_args(["--rounds", "3"]))
    assert default == SimulationConfig.preset("minimal", rounds=3)

    explicit = build_config_from_args(parser.parse_args(["--preset", "modern", "--members", "10"]))
    assert explicit == SimulationConfig.preset("modern", rounds=50, init_member_num=10)


def test_cli_json_output(capsys):
    rc = cli_main(["--members", "10", "--land", "8x8", "--rounds", "5", "--seed", "11", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["rounds_completed"] == 5
    assert "gene_variance" in payload
    assert "color_clusters" in payload

    rc_preset = cli_main(
        ["--preset", "modern", "--members", "10", "--land", "8x8", "--rounds", "3", "--seed", "11", "--json"]
    )
    assert rc_preset == 0
    payload_preset = json.loads(capsys.readouterr().out)
    assert payload_preset["rounds_completed"] == 3
    assert "color_entropy" in payload_preset["last_round"]
    assert "color_evenness" in payload_preset["last_round"]
