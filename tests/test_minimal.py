"""Checks for the minimal island and its passage controls."""

import numpy as np
import pytest

from evolutionary import Island, SimulationConfig


def island(n=2, **kwargs):
    return Island(config=SimulationConfig.preset(
        "minimal", init_member_num=n, land_shape=(9, 9), random_seed=19, **kwargs
    ))


def arrange(world, rows):
    for who in world.current_members:
        for loc in list(who.owned_land):
            world._discard_land(who, loc)
    for who, locs in zip(world.current_members, rows):
        for loc in locs:
            world._acquire_land(who, loc)
        who.age = 30
        who.vitality = who.cargo = 90
        who.parameter_dict["reproduce"][:] = 0.0
        who.parameter_dict["reproduce"][[1, 6]] = 1.0


@pytest.mark.parametrize("adjacent,permit,willing,births", [
    (True, 0, True, 1), (True, 0, False, 0), (False, 0, True, 0), (False, 1, True, 1),
])
def test_mating_at_a_closed_border(adjacent, permit, willing, births):
    world = island(adjacent_reproduction=adjacent, static_clear_prob=permit)
    a, b = world.current_members
    arrange(world, [[(r, c) for c in range(4)] for r in (2, 3)])
    if not willing:
        b.parameter_dict["reproduce"][:] = 0
    world.get_neighbors()
    world.reproduce()
    assert world.current_member_num == 2 + births
    if births:
        transfers = [e for e in world.round_events if e["type"] in {"offer", "offer_land"}]
        assert {e["type"] for e in transfers} == {"offer", "offer_land"}
        assert all(e["phase"] == "reproduce" for e in transfers)
        assert world.current_members[-1].coalition_id in (a.coalition_id, b.coalition_id)


def test_closed_middle_holding_still_blocks_distant_parents():
    world = island(3, static_clear_prob=0.0)
    arrange(world, [[(r, c) for c in range(4)] for r in (2, 3, 4)])
    world.current_members[1].parameter_dict["reproduce"][:] = 0
    world.get_neighbors()
    world.reproduce()
    assert world.current_member_num == 3


def test_giving_changes_food_and_memory_only():
    world = island()
    a, b = world.current_members
    a.cargo = 100.0
    total = a.cargo + b.cargo
    genes = {k: v.copy() for k, v in b.parameter_dict.items()}
    rgb = b._current_color.copy()
    given = world._offer(a, b)
    assert given > 0
    assert world.round_events[-1]["phase"] == "trade"
    assert a.cargo + b.cargo == pytest.approx(total)
    assert world.relationship_dict["benefit"][1, 0] == pytest.approx(given)
    assert all(np.array_equal(b.parameter_dict[k], v) for k, v in genes.items())
    assert np.array_equal(b._current_color, rgb)
    b._current_color = a._current_color.copy()
    world._attack(a, b)
    assert np.array_equal(a._current_color, b._current_color)
    assert not any(e["type"] == "schism" for e in world.round_events)


def test_all_three_scoring_paths_ignore_social_cues():
    world = island(12)
    a, *others = world.current_members
    hidden = world.config.inactive_input_indices()
    assert hidden == (4, 9, 10, 11, 12, 19, 20, 21)
    for b in others:
        b._current_color = a._current_color.copy()
        b.current_clear_list = [a.id]
        a.current_clear_list.append(b.id)
        a.record_interaction("benefit_received", b.id, 800)
        a.record_interaction("attack_received", b.id, 400)
        world.relationship_modify("benefit", a, b, 100)
        world.relationship_modify("victim", b, a, 50)
        world.relationship_modify("victim", others[0] if b is not others[0] else a, b, 10)
    assert not world.enable_learning
    assert world._overlap_cache is None
    for name in a._DECISION_NAMES:
        a.parameter_dict[name][list(hidden)] = 100
        actual = []
        for b in others:
            score, weights, inputs = a._fast_decision_inputs_and_score(name, b, world)
            assert all(inputs[i] == 0.0 for i in hidden)
            assert inputs[15] > 0 and inputs[14] > 0
            actual.append(score)
        np.testing.assert_allclose(world._batch_member_decision_scores(a, name, others), actual)
        if name == "clear":
            ctx = world._build_clear_fast_ctx()
            assert ctx["w4"][0] == ctx["w9"][0] == 0
            np.testing.assert_allclose(ctx["static_scores"][0, 1:], actual)


def test_shuffle_preserves_local_grants_per_owner_and_distant_decisions():
    world = island(9, shuffle_neighbor_permissions=True)
    arrange(world, [[(i // 3, i % 3)] for i in range(9)])
    graph = world.land.build_component_graph()
    scores = np.zeros((9, 9))
    for i, owner in enumerate(world.current_members):
        scores[i, world.land.member_borders(owner)[0]] = 2.0
    original = scores > 1.0
    rng = repr(world._rng.bit_generator.state)
    shuffled = world._shuffle_neighbor_permissions(graph, scores)
    assert repr(world._rng.bit_generator.state) == rng
    assert world.last_changed_permissions == np.count_nonzero(original != shuffled) > 0
    assert np.array_equal(shuffled.sum(axis=1), original.sum(axis=1))
    for i, owner in enumerate(world.current_members):
        changed = set(np.flatnonzero(original[i] != shuffled[i]))
        assert changed <= set(world.land.member_borders(owner))
    world.get_neighbors()
    assert world._static_clear_matrix is None
    world.config.static_clear_prob = 0.5
    with pytest.raises(ValueError, match="Shuffling"):
        world.get_neighbors()


def test_empty_world_passage_after_extinction():
    world = island(color_visible=True, shuffle_neighbor_permissions=True)
    arrange(world, [[], []])
    world.member_list_modify(drop=list(world.current_members))
    world.get_neighbors()
    assert world.current_member_num == 0 and world.last_changed_permissions == 0


def test_neutral_weights_do_not_change_display_or_analysis():
    from evolutionary import Analyzer

    world = island()
    a = world.current_members[0]
    before = Analyzer(world)
    bars = a.personality_bars()
    variance = before.gene_variance()
    for vec in a.parameter_dict.values():
        vec[list(world.config.inactive_input_indices())] = 1.0
    after = Analyzer(world)
    assert a.personality_bars() == bars
    assert a.genome_vector().size == 115
    assert after.monster_array.shape == (2, 75)
    np.testing.assert_array_equal(after.monster_array, before.monster_array)
    assert after.gene_variance() == variance


@pytest.mark.parametrize("quota", [0, 1, 2])
def test_one_permit_can_change_a_birth_between_two_other_residents(quota):
    def births(shuffle):
        world = Island(config=SimulationConfig.preset(
            "minimal", init_member_num=3, land_shape=(9, 9), random_seed=5,
            shuffle_neighbor_permissions=shuffle,
        ))
        a, b, c = world.current_members
        arrange(world, [[(r, col) for col in range(4)] for r in (2, 3, 4)])
        b.parameter_dict["reproduce"][:] = 0
        for who in (a, b, c):
            who.parameter_dict["clear"][:] = 0
        c.vitality = 70.0
        c.parameter_dict["clear"][[1, 22]] = 1
        if quota:
            # B's decision threshold distinguishes A (90) from C (70) at quota 1.
            b.parameter_dict["clear"][[6, 22]] = (1.0, 0.2 if quota == 1 else 1.0)
        world.get_neighbors()
        world.reproduce()
        return sum(e["type"] == "birth" for e in world.round_events)

    assert (births(False), births(True)) == [(0, 0), (1, 0), (1, 1)][quota]
