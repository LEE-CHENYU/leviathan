"""Comprehensive unit tests for Evolutionary Leviathan A-02 fixes, A-03 levers,
god-mode tools, Chronicle story sifter, and LVF1 binary frame protocol.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
from pathlib import Path
import struct

import numpy as np
import pytest

from evolutionary import (
    ARCHETYPES,
    Analyzer,
    Chronicle,
    Engine,
    Island,
    Member,
    SimulationConfig,
    inspect_member,
    make_archetype_params,
    pack_binary_frame,
    unpack_binary_frame,
)


# ── Helpers & Oracles ────────────────────────────────────────────────────────


def _exact_l1_overlap_oracle(island: Island, principal: Member, obj: Member) -> list[float]:
    """Independent reference implementation of L1-normalized Hellinger overlap."""
    i = principal.surviver_id
    j = obj.surviver_id
    results: list[float] = []
    for mat in island.relationship_dict.values():
        def _l1_norm(vec: np.ndarray) -> np.ndarray:
            arr = np.nan_to_num(vec.astype(float, copy=True), nan=0.0)
            arr[i] = 0.0
            arr[j] = 0.0
            denom = float(np.sum(np.abs(arr)))
            if denom <= 0.0:
                return np.zeros_like(arr)
            return arr / denom

        pr = _l1_norm(mat[i, :])
        pc = _l1_norm(mat[:, i])
        or_ = _l1_norm(mat[j, :])
        oc = _l1_norm(mat[:, j])

        val = (
            float(np.sum(np.sqrt(np.maximum(pr * or_, 0.0))))
            + float(np.sum(np.sqrt(np.maximum(pr * oc, 0.0))))
            + float(np.sum(np.sqrt(np.maximum(pc * or_, 0.0))))
            + float(np.sum(np.sqrt(np.maximum(pc * oc, 0.0))))
        ) / 4.0
        results.append(val)
    return results


def _rng_state_snapshot(island: Island) -> str:
    """Serialize numpy BitGenerator state deterministically for exact equality checks."""
    return json.dumps(island._rng.bit_generator.state, sort_keys=True)


def _make_repro_ready_parents(island: Island, p1: Member, p2: Member) -> None:
    p1.age = 30
    p2.age = 30
    p1.vitality = 85.0
    p2.vitality = 85.0
    p1.cargo = 80.0
    p2.cargo = 80.0
    empty = [
        (r, c)
        for r in range(island.land.shape[0])
        for c in range(island.land.shape[1])
        if island.land[(r, c)] is None and bool(island.land.passable[r, c])
    ]
    while p1.land_num < Member._LAND_HERITAGE + 2 and empty:
        island._acquire_land(p1, empty.pop(0))
    while p2.land_num < Member._LAND_HERITAGE + 2 and empty:
        island._acquire_land(p2, empty.pop(0))


# ── 1. Scale-Invariant L1 Relationship Overlap & BLAS Cache ──────────────────


@pytest.mark.parametrize("pop_size,shape", [(10, (6, 6)), (40, (10, 10))])
def test_overlap_of_relations_scale_invariant_and_parenthesized(pop_size, shape):
    island = Island(init_member_number=pop_size, land_shape=shape, random_seed=101)
    # Uniform all-positive off-diagonal matrix: exact L1 Hellinger must equal 1.0
    # regardless of N (catches both L2 sqrt(N) drift and missing `/ 4.0` parentheses!).
    for key in island.relationship_dict:
        mat = np.full((pop_size, pop_size), 12.5, dtype=float)
        np.fill_diagonal(mat, np.nan)
        island.relationship_dict[key] = mat
    island.invalidate_overlap_cache()

    m0, m1 = island.current_members[0], island.current_members[1]
    overlaps = island._overlap_of_relations(m0, m1, normalize=True)
    for val in overlaps:
        assert val == pytest.approx(1.0, abs=1e-9)

    # Now test with mixed signed random values (default initialization)
    island2 = Island(init_member_number=pop_size, land_shape=shape, random_seed=202)
    island2.invalidate_overlap_cache()
    for idx_b in range(1, min(pop_size, 8)):
        a, b = island2.current_members[0], island2.current_members[idx_b]
        got = island2._overlap_of_relations(a, b, normalize=True)
        expected = _exact_l1_overlap_oracle(island2, a, b)
        assert len(got) == len(expected)
        for g, e in zip(got, expected):
            assert 0.0 <= g <= 1.0 + 1e-12
            assert g == pytest.approx(e, abs=1e-9)


def test_overlap_cache_matches_exact_and_invalidates_on_mutations():
    island = Island(init_member_number=12, land_shape=(8, 8), random_seed=303)
    # Include an all-zero row/col edge case on member 2 to stress division-by-zero safety
    for key in island.relationship_dict:
        mat = island.relationship_dict[key]
        mat[2, :] = 0.0
        mat[:, 2] = 0.0
        np.fill_diagonal(mat, np.nan)

    island.invalidate_overlap_cache()
    uncached = {}
    for a in island.current_members:
        for b in island.current_members:
            if a is not b:
                uncached[(a.id, b.id)] = island._overlap_of_relations(a, b, normalize=True)

    island.refresh_overlap_cache()
    assert island._overlap_cache is not None
    for a in island.current_members:
        for b in island.current_members:
            if a is not b:
                cached = island._overlap_of_relations(a, b, normalize=True)
                oracle = _exact_l1_overlap_oracle(island, a, b)
                for c_val, u_val, o_val in zip(cached, uncached[(a.id, b.id)], oracle):
                    assert abs(c_val - u_val) < 1e-9
                    assert abs(c_val - o_val) < 1e-9

    # relationship_modify must invalidate the cache automatically
    m0, m1 = island.current_members[0], island.current_members[1]
    island.relationship_modify("benefit", m0, m1, 900.0)
    assert island._overlap_cache is None

    # member_list_modify (drop) must invalidate the cache automatically
    island.refresh_overlap_cache()
    assert island._overlap_cache is not None
    victim = island.current_members[-1]
    island.declare_dead(victim)
    assert island._overlap_cache is None

    # member_list_modify (append) must invalidate the cache automatically
    island.refresh_overlap_cache()
    assert island._overlap_cache is not None
    p1, p2 = island.current_members[0], island.current_members[1]
    _make_repro_ready_parents(island, p1, p2)
    island._bear(p1, p2)
    assert island._overlap_cache is None


# ── 2. Iterative Land.neighbors & Mountain Walls ─────────────────────────────


def test_iterative_neighbors_40x40_all_open_no_recursion_error():
    island = Island(
        init_member_number=4,
        land_shape=(40, 40),
        random_seed=19,
        decision_threshold=-1000.0,
    )
    for m in island.current_members:
        for loc in list(m.owned_land):
            island._discard_land(m, loc)

    m0, m1, m2, m3 = island.current_members
    island._acquire_land(m0, (0, 0))
    # Fill all remaining 1,599 tiles across m1, m2, m3 so traversal walks the full 40x40 grid
    others = [m1, m2, m3]
    for r in range(40):
        for c in range(40):
            if (r, c) == (0, 0):
                continue
            island._acquire_land(others[(r * 40 + c) % 3], (r, c))

    clear_list, self_blocked, nb_blocked, empty_locs = island.land.neighbors(m0, island)
    assert set(clear_list) == {m1.id, m2.id, m3.id}
    assert self_blocked == []
    assert nb_blocked == []
    assert empty_locs == []

    # Verify max_iter=1 limits depth cleanly without traversing the entire grid
    c_shallow, _, _, _ = island.land.neighbors(m0, island, max_iter=1)
    assert len(c_shallow) <= 3


def test_neighbors_and_adjacent_empty_tiles_respect_passable_walls():
    island = Island(
        init_member_number=3,
        land_shape=(8, 8),
        random_seed=23,
        decision_threshold=-1000.0,
    )
    for m in island.current_members:
        for loc in list(m.owned_land):
            island._discard_land(m, loc)

    # Seal off left hemisphere (cols 1..3) from right hemisphere (cols 5..7) on toroidal grid
    island.land.passable[:, 0] = False
    island.land.passable[:, 4] = False

    m_left, m_mid, m_right = island.current_members
    island._acquire_land(m_left, (4, 2))
    island._acquire_land(m_mid, (4, 3))
    island._acquire_land(m_right, (4, 5))

    # Also place a wall directly adjacent to m_left at (4, 1)
    island.land.passable[4, 1] = False

    adj_empty = island.land.adjacent_empty_tiles(m_left)
    assert (4, 1) not in adj_empty
    assert all(bool(island.land.passable[loc]) for loc in adj_empty)

    clear_list, self_blocked, nb_blocked, empty_locs = island.land.neighbors(m_left, island)
    assert m_mid.id in clear_list
    assert m_right.id not in clear_list
    assert m_right.id not in self_blocked
    assert all(bool(island.land.passable[loc]) for loc in empty_locs)


# ── 3. Causal same_color, bias & free_genome_bounds ──────────────────────────


def test_causal_same_color_and_bias_inputs():
    cfg = SimulationConfig(
        init_member_num=4,
        land_shape=(6, 6),
        random_seed=31,
        color_visible=True,
    )
    island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)
    m0, m1 = island.current_members[0], island.current_members[1]

    # Exact color match -> same_color == 1.0, bias == 1.0
    m0._current_color = np.array([220, 40, 60], dtype=int)
    m1._current_color = np.array([220, 40, 60], dtype=int)
    inputs_same = m0._generate_decision_inputs(m1, island)
    assert inputs_same["same_color"] == pytest.approx(1.0)
    assert inputs_same["bias"] == pytest.approx(1.0)

    # Maximally opposite colors -> same_color == 0.0
    m0._current_color = np.array([0, 0, 0], dtype=int)
    m1._current_color = np.array([255, 255, 255], dtype=int)
    inputs_opp = m0._generate_decision_inputs(m1, island)
    assert inputs_opp["same_color"] == pytest.approx(0.0, abs=1e-6)

    # Causal check: flipping color_visible=False zeroes same_color and shifts score by exact weight
    m1._current_color = m0._current_color.copy()
    w_same = -0.65
    m0.innate_params["attack"][21] = w_same
    m0.parameter_dict["attack"][21] = w_same

    island.config.color_visible = True
    score_visible = m0.decision_score("attack", m1, island)
    island.config.color_visible = False
    inputs_blind = m0._generate_decision_inputs(m1, island)
    assert inputs_blind["same_color"] == 0.0
    score_blind = m0.decision_score("attack", m1, island)
    assert score_visible - score_blind == pytest.approx(w_same, abs=1e-9)

    # Neighbor degree input is tanh-bounded: strictly in (0, 1) at moderate degree and <= 1.0 at extreme degree
    m0.current_clear_list = list(range(8))
    inputs_mid = m0._generate_decision_inputs(m1, island)
    assert inputs_mid["self_neighbor"] == pytest.approx(math.tanh(8.0 / Member._MAX_NEIGHBOR))
    assert 0.0 < inputs_mid["self_neighbor"] < 1.0

    m0.current_clear_list = list(range(100))
    inputs_crowded = m0._generate_decision_inputs(m1, island)
    assert inputs_crowded["self_neighbor"] == pytest.approx(math.tanh(100.0 / Member._MAX_NEIGHBOR))
    assert 0.0 <= inputs_crowded["self_neighbor"] <= 1.0


def test_free_genome_bounds_relaxes_bounds_and_breaks_cold_start():
    cfg = SimulationConfig(
        init_member_num=16,
        land_shape=(8, 8),
        random_seed=41,
        free_genome_bounds=True,
        decision_threshold=0.5,
    )
    island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)

    # Previously pinned [0, 0] entries in `clear` (indices 0..9) are now free in [-1, 1]
    clear_front = np.vstack([m.parameter_dict["clear"][:10] for m in island.current_members])
    assert np.any(clear_front > 0.1)
    assert np.any(clear_front < -0.1)
    assert np.all(clear_front >= -1.0 - 1e-9)
    assert np.all(clear_front <= 1.0 + 1e-9)

    # Newborn with zero relationship history can still grant `clear` via positive bias weight
    m0, m1 = island.current_members[0], island.current_members[1]
    for mat in island.relationship_dict.values():
        mat[m0.surviver_id, :] = 0.0
        mat[:, m0.surviver_id] = 0.0
        np.fill_diagonal(mat, np.nan)
    m0.innate_params["clear"][:] = 0.0
    m0.innate_params["clear"][22] = 0.9  # bias weight > decision_threshold (0.5)
    m0.parameter_dict["clear"] = m0.innate_params["clear"].copy()
    assert m0.decision("clear", m1, island) is True


# ── 4. Founder Fresh Schism Color ────────────────────────────────────────────


def test_founder_fresh_schism_color_and_event():
    cfg = SimulationConfig(
        init_member_num=6,
        land_shape=(8, 8),
        random_seed=51,
        fresh_schism_color=True,
        attack_cost=0.0,
        retaliation_rate=0.0,
    )
    island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)
    founder, teammate = island.current_members[0], island.current_members[1]
    founder.vitality = 90.0
    teammate.vitality = 90.0

    # Ensure founder currently holds its own original color and teammate shares it
    founder._current_color = founder._color.copy()
    teammate._current_color = founder._current_color.copy()
    teammate.coalition_id = founder.coalition_id

    orig_color = founder._current_color.copy()
    orig_coalition = founder.coalition_id

    island._attack(founder, teammate)

    assert not np.allclose(founder._current_color, orig_color)
    assert founder.coalition_id != orig_coalition
    schisms = [ev for ev in island.round_events if ev["type"] == "schism"]
    assert len(schisms) >= 1
    assert schisms[-1]["actor_id"] == founder.id
    assert schisms[-1]["same_color"] is True


def test_fresh_schism_color_disabled_retains_founder_color():
    cfg = SimulationConfig(
        init_member_num=6,
        land_shape=(8, 8),
        random_seed=52,
        fresh_schism_color=False,
        attack_cost=0.0,
        retaliation_rate=0.0,
    )
    island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)
    founder, teammate = island.current_members[0], island.current_members[1]
    founder.vitality = 90.0
    teammate.vitality = 90.0
    founder._current_color = founder._color.copy()
    teammate._current_color = founder._current_color.copy()

    orig_color = founder._color.copy()
    island._attack(founder, teammate)
    assert np.allclose(founder._current_color, orig_color)


# ── 5. Sparse Gaussian Mutation & Productivity Heritability ──────────────────


def test_sparse_gaussian_mutation_vs_legacy_uniform_and_heritability():
    # Identify mutable gene positions (where hi > lo)
    mutable_mask = np.concatenate(
        [
            (Member._INITIAL_PARAMETER[name][:, 1] - Member._INITIAL_PARAMETER[name][:, 0]) > 0
            for name in Member._DECISION_NAMES
        ]
    )

    def _sample_unchanged_fraction(mutation_mode: str) -> float:
        cfg = SimulationConfig(
            init_member_num=4,
            land_shape=(10, 10),
            random_seed=61,
            mutation_mode=mutation_mode,
            mutation_rate=0.20,
            mutation_sigma=0.08,
            productivity_heritability=0.85,
        )
        island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)
        p1, p2 = island.current_members[0], island.current_members[1]
        # Give both parents identical mid-range genomes so no clipping artefacts obscure sparsity
        for name, bounds in Member._INITIAL_PARAMETER.items():
            mid = 0.5 * (bounds[:, 0] + bounds[:, 1])
            p1.innate_params[name] = mid.copy()
            p1.parameter_dict[name] = mid.copy()
            p2.innate_params[name] = mid.copy()
            p2.parameter_dict[name] = mid.copy()
        parent_vec = p1.genome_vector().copy()

        fracs = []
        for idx in range(12):
            child = Member.born(
                p1,
                p2,
                f"C{idx}",
                100 + idx,
                100 + idx,
                island._rng,
                config=cfg,
            )
            diff = np.abs(child.genome_vector() - parent_vec)
            fracs.append(float(np.mean(diff[mutable_mask] < 1e-12)))
        return float(np.mean(fracs))

    sparse_unchanged = _sample_unchanged_fraction("sparse_gaussian")
    legacy_unchanged = _sample_unchanged_fraction("legacy_uniform")
    assert 0.55 < sparse_unchanged < 0.95
    assert legacy_unchanged < 0.25

    # Productivity heritability check
    cfg_herit = SimulationConfig(
        init_member_num=4,
        land_shape=(8, 8),
        random_seed=62,
        mutation_mode="sparse_gaussian",
        productivity_heritability=0.85,
    )
    island_h = Island(4, (8, 8), random_seed=62, config=cfg_herit)
    p_hi_1, p_hi_2, p_lo_1, p_lo_2 = island_h.current_members
    p_hi_1.productivity = p_hi_2.productivity = 19.8
    p_lo_1.productivity = p_lo_2.productivity = 15.2

    hi_prods = [
        Member.born(p_hi_1, p_hi_2, f"H{i}", 50 + i, 50 + i, island_h._rng, config=cfg_herit).productivity
        for i in range(20)
    ]
    lo_prods = [
        Member.born(p_lo_1, p_lo_2, f"L{i}", 80 + i, 80 + i, island_h._rng, config=cfg_herit).productivity
        for i in range(20)
    ]
    assert np.mean(hi_prods) - np.mean(lo_prods) > 2.0


# ── 6. Combat & Trade Payoffs ────────────────────────────────────────────────


def test_loot_efficiency_transfers_cargo_vs_scorched_earth():
    for loot_eff in (0.75, 0.0):
        cfg = SimulationConfig(
            init_member_num=4,
            land_shape=(6, 6),
            random_seed=71,
            loot_efficiency=loot_eff,
            attack_cost=0.0,
            retaliation_rate=0.0,
        )
        island = Island(4, (6, 6), random_seed=71, config=cfg)
        atk, dfd = island.current_members[0], island.current_members[1]
        atk.vitality, atk.cargo = 80.0, 10.0
        dfd.vitality, dfd.cargo = 90.0, 100.0

        island._attack(atk, dfd)
        stolen = 100.0 - dfd.cargo
        assert stolen > 0.0
        gained = atk.cargo - 10.0
        assert gained == pytest.approx(stolen * loot_eff, abs=1e-9)


def test_attack_cost_drains_attacker_and_handles_self_death():
    cfg = SimulationConfig(
        init_member_num=4,
        land_shape=(6, 6),
        random_seed=72,
        attack_cost=5.0,
        retaliation_rate=0.0,
        loot_efficiency=0.0,
    )
    island = Island(4, (6, 6), random_seed=72, config=cfg)
    atk, dfd = island.current_members[0], island.current_members[1]
    atk.vitality = 60.0
    dfd.vitality = 90.0
    island._attack(atk, dfd)
    assert atk.vitality == pytest.approx(55.0)

    # Edge case: attacker vitality <= attack_cost kills attacker cleanly without crash
    atk.vitality = 3.0
    dfd.vitality = 90.0
    island._attack(atk, dfd)
    assert atk.autopsy() is True
    assert atk not in island.current_members
    assert atk.land_num == 0


def test_retaliation_rate_only_when_defender_survives():
    cfg = SimulationConfig(
        init_member_num=4,
        land_shape=(6, 6),
        random_seed=73,
        attack_cost=0.0,
        retaliation_rate=0.5,
    )
    island = Island(4, (6, 6), random_seed=73, config=cfg)
    atk, dfd = island.current_members[0], island.current_members[1]
    atk.vitality = 80.0
    dfd.vitality = 95.0
    island._attack(atk, dfd)
    assert not dfd.autopsy()
    assert atk.vitality < 80.0

    # When defender is killed outright, zero retaliation is dealt
    atk2, dfd2 = island.current_members[2], island.current_members[3]
    atk2.vitality = 90.0
    dfd2.vitality = 1.0
    island._attack(atk2, dfd2)
    assert dfd2.autopsy() is True
    assert atk2.vitality == pytest.approx(90.0)


def test_immediate_conquest_claims_vacated_tile_on_kill():
    cfg = SimulationConfig(
        init_member_num=2,
        land_shape=(6, 6),
        random_seed=74,
        attack_cost=0.0,
        retaliation_rate=0.0,
        immediate_conquest=True,
    )
    island = Island(2, (6, 6), random_seed=74, config=cfg)
    atk, dfd = island.current_members[0], island.current_members[1]
    for m in (atk, dfd):
        for loc in list(m.owned_land):
            island._discard_land(m, loc)
    island._acquire_land(atk, (2, 2))
    island._acquire_land(dfd, (2, 3))
    atk.vitality = 90.0
    dfd.vitality = 1.0

    island._attack(atk, dfd)
    assert dfd.autopsy() is True
    assert island.land[(2, 3)] is atk
    assert (2, 3) in atk.owned_land


def test_trade_synergy_and_color_adopt_prob():
    cfg = SimulationConfig(
        init_member_num=4,
        land_shape=(6, 6),
        random_seed=75,
        trade_synergy=1.25,
        color_adopt_prob=0.0,
        parameter_influence=0.0,
    )
    island = Island(4, (6, 6), random_seed=75, config=cfg)
    giver, receiver = island.current_members[0], island.current_members[1]
    giver.cargo = 80.0
    receiver.cargo = 10.0
    giver._current_color = np.array([250, 10, 10], dtype=int)
    receiver._current_color = np.array([10, 10, 250], dtype=int)
    recv_color_before = receiver._current_color.copy()

    island._offer(giver, receiver, parameter_influence=False)
    spent = 80.0 - giver.cargo
    gained = receiver.cargo - 10.0
    assert spent > 0.0
    assert gained == pytest.approx(spent * 1.25, abs=1e-9)
    # With color_adopt_prob=0.0, color does not change
    assert np.array_equal(receiver._current_color, recv_color_before)


# ── 7. Spatial Ecology & Seasons ─────────────────────────────────────────────


@pytest.mark.parametrize("preset", ["oases", "mountain_split", "archipelago", "gradient"])
def test_terrain_presets_leave_island_rng_untouched(preset):
    cfg_flat = SimulationConfig(init_member_num=12, land_shape=(12, 12), random_seed=81, terrain_preset="flat")
    cfg_eco = SimulationConfig(init_member_num=12, land_shape=(12, 12), random_seed=81, terrain_preset=preset)
    isl_flat = Island(12, (12, 12), random_seed=81, config=cfg_flat)
    isl_eco = Island(12, (12, 12), random_seed=81, config=cfg_eco)

    assert _rng_state_snapshot(isl_eco) == _rng_state_snapshot(isl_flat)
    passable_share = float(np.mean(isl_eco.land.passable))
    assert passable_share >= 0.40
    # Every initial member must start on a passable tile
    for m in isl_eco.current_members:
        for loc in m.owned_land:
            assert bool(isl_eco.land.passable[loc]) is True

    if preset == "oases":
        assert float(np.max(isl_eco.land.fertility)) > float(np.min(isl_eco.land.fertility))
        assert float(np.max(isl_eco.land.fertility)) > 1.2
    if preset == "mountain_split":
        assert np.any(~isl_eco.land.passable)


def test_fertile_tiles_boost_production_and_mountains_block_colonization():
    island = Island(init_member_number=2, land_shape=(6, 6), random_seed=82)
    m_rich, m_poor = island.current_members[0], island.current_members[1]
    for m in (m_rich, m_poor):
        for loc in list(m.owned_land):
            island._discard_land(m, loc)

    m_rich.productivity = 18.0
    m_poor.productivity = 18.0
    island.land.fertility[1, 1] = 1.8
    island.land.fertility[4, 4] = 0.45
    island._acquire_land(m_rich, (1, 1))
    island._acquire_land(m_poor, (4, 4))

    assert m_rich.avg_tile_fertility == pytest.approx(1.8)
    assert m_poor.avg_tile_fertility == pytest.approx(0.45)
    assert m_rich.overall_productivity == pytest.approx(m_poor.overall_productivity * 4.0)

    # Surround m_poor with impassable mountains so colonize() cannot expand onto them
    for nb in island.land.orthogonal_neighbors((4, 4)):
        island.land.passable[nb] = False
    island.get_neighbors()
    island._expand(m_poor)
    assert m_poor.land_num == 1
    assert m_poor.owned_land == [(4, 4)]


def test_seasonal_amplitude_modulates_production():
    cfg = SimulationConfig(
        init_member_num=4,
        land_shape=(6, 6),
        random_seed=83,
        seasonal_amplitude=0.30,
        season_period=24,
    )
    island = Island(4, (6, 6), random_seed=83, config=cfg)

    # Peak of sine wave: round = 6 (sin(2*pi*6/24) = +1.0)
    island.current_round = 6
    before_peak = sum(m.cargo for m in island.current_members)
    island.produce()
    peak_prod = sum(m.cargo for m in island.current_members) - before_peak

    # Trough of sine wave: round = 18 (sin(2*pi*18/24) = -1.0)
    island.current_round = 18
    before_trough = sum(m.cargo for m in island.current_members)
    island.produce()
    trough_prod = sum(m.cargo for m in island.current_members) - before_trough

    assert peak_prod == pytest.approx(trough_prod * (1.30 / 0.70), rel=1e-6)


# ── 8. Clean learning_mode Split ("none" | "baldwin" | "lamarckian") ─────────


def test_learning_mode_none_baldwin_lamarckian():
    # 1) "none" mode never updates learned_params or parameter_dict
    cfg_none = SimulationConfig(init_member_num=4, land_shape=(8, 8), random_seed=91, learning_mode="none")
    isl_none = Island(4, (8, 8), random_seed=91, config=cfg_none)
    m_none = isl_none.current_members[0]
    before_none = m_none.parameter_dict["attack"].copy()
    m_none.apply_reward_update("attack", np.ones(23), reward=1.0)
    assert np.allclose(m_none.parameter_dict["attack"], before_none)
    assert np.allclose(m_none.learned_params["attack"], 0.0)

    # 2) "baldwin" updates learned_params & parameter_dict, leaves innate_params intact,
    #    and offspring inherit innate_params (NOT learned_params)
    cfg_baldwin = SimulationConfig(
        init_member_num=4,
        land_shape=(8, 8),
        random_seed=92,
        learning_mode="baldwin",
        mutation_mode="sparse_gaussian",
        mutation_rate=0.0,
        mutation_sigma=0.0,
        free_genome_bounds=True,
    )
    isl_b = Island(4, (8, 8), random_seed=92, config=cfg_baldwin)
    pb1, pb2 = isl_b.current_members[0], isl_b.current_members[1]
    for p in (pb1, pb2):
        p.innate_params["attack"][:] = 0.0
        p.learned_params["attack"][:] = 0.0
        p.parameter_dict["attack"][:] = 0.0
        p.strategy_state["reward_baseline"] = 0.0
        for _ in range(5):
            p.apply_reward_update("attack", np.ones(23), reward=1.0)
        assert np.allclose(p.innate_params["attack"], 0.0)
        assert np.mean(p.learned_params["attack"]) > 0.1
        assert np.mean(p.parameter_dict["attack"]) > 0.1

    child_b = Member.born(pb1, pb2, "BaldwinKid", 99, 99, isl_b._rng, config=cfg_baldwin)
    assert np.allclose(child_b.innate_params["attack"], 0.0, atol=1e-9)
    assert np.allclose(child_b.learned_params["attack"], 0.0, atol=1e-9)

    # 3) "lamarckian" passes learned weights directly into offspring innate_params
    cfg_lam = SimulationConfig(
        init_member_num=4,
        land_shape=(8, 8),
        random_seed=93,
        learning_mode="lamarckian",
        mutation_mode="sparse_gaussian",
        mutation_rate=0.0,
        mutation_sigma=0.0,
        free_genome_bounds=True,
    )
    isl_l = Island(4, (8, 8), random_seed=93, config=cfg_lam)
    pl1, pl2 = isl_l.current_members[0], isl_l.current_members[1]
    for p in (pl1, pl2):
        p.innate_params["attack"][:] = 0.0
        p.learned_params["attack"][:] = 0.0
        p.parameter_dict["attack"][:] = 0.0
        p.strategy_state["reward_baseline"] = 0.0
        for _ in range(5):
            p.apply_reward_update("attack", np.ones(23), reward=1.0)
    expected_lam = 0.5 * (pl1.parameter_dict["attack"] + pl2.parameter_dict["attack"])
    child_l = Member.born(pl1, pl2, "LamarckKid", 99, 99, isl_l._rng, config=cfg_lam)
    assert np.allclose(child_l.innate_params["attack"], expected_lam, atol=1e-9)
    assert np.mean(child_l.innate_params["attack"]) > 0.1

    # End-to-end Baldwin run with strip_global_context=True executes cleanly
    eng = Engine(
        config=SimulationConfig(
            init_member_num=10,
            land_shape=(8, 8),
            rounds=4,
            random_seed=94,
            learning_mode="baldwin",
            strip_global_context=True,
        )
    )
    hist = eng.run()
    assert len(hist) == 4


# ── 9. Color Entropy (H / log N) vs Color Evenness (H / log K) ───────────────


def test_color_entropy_and_evenness_metrics():
    island = Island(init_member_number=20, land_shape=(8, 8), random_seed=105)
    # Two equal empires of 10 each -> H = log(2), H/log(20) < 0.5, H/log(2) == 1.0
    red = np.array([220, 40, 40], dtype=int)
    blue = np.array([40, 80, 220], dtype=int)
    for idx, m in enumerate(island.current_members):
        m._current_color = red.copy() if idx < 10 else blue.copy()

    cm = island._compute_color_metrics()
    assert cm["color_groups"] == 2
    assert cm["dominant_color_share"] == pytest.approx(0.5)
    assert cm["color_entropy"] == pytest.approx(math.log(2) / math.log(20), abs=1e-9)
    assert cm["color_entropy"] < 0.5
    assert cm["color_evenness"] == pytest.approx(1.0, abs=1e-9)

    # Single empire -> both 0.0
    for m in island.current_members:
        m._current_color = red.copy()
    cm_one = island._compute_color_metrics()
    assert cm_one["color_groups"] == 1
    assert cm_one["color_entropy"] == 0.0
    assert cm_one["color_evenness"] == 0.0

    # N distinct colors -> both 1.0
    for idx, m in enumerate(island.current_members):
        m._current_color = np.array([(idx * 11) % 255, (idx * 37) % 255, (idx * 73) % 255], dtype=int)
    cm_all = island._compute_color_metrics()
    assert cm_all["color_groups"] == 20
    assert cm_all["color_entropy"] == pytest.approx(1.0, abs=1e-9)
    assert cm_all["color_evenness"] == pytest.approx(1.0, abs=1e-9)


# ── 10. Non-Mutating Analyzer.clear_graph() ──────────────────────────────────


def test_analyzer_clear_graph_preserves_island_rng():
    island = Island(init_member_number=8, land_shape=(8, 8), random_seed=111)
    island.get_neighbors()
    rng_before = _rng_state_snapshot(island)

    analyzer = Analyzer(island)
    adj = analyzer.clear_adjacency()
    assert _rng_state_snapshot(island) == rng_before
    assert isinstance(adj, dict)
    assert len(adj) == island.current_member_num

    if importlib.util.find_spec("networkx") is not None:
        graph = analyzer.clear_graph()
        assert _rng_state_snapshot(island) == rng_before
        assert graph.number_of_nodes() == island.current_member_num


# ── 11. God-Mode Methods ─────────────────────────────────────────────────────


def test_god_mode_brushes_and_last_tile_eviction():
    island = Island(init_member_number=6, land_shape=(10, 10), random_seed=121)

    # Evicting a member's last tile via "wall" kills it cleanly without crashing
    target = island.current_members[0]
    assert target.land_num == 1
    tr, tc = target.owned_land[0]
    res_wall = island.apply_brush("wall", tr, tc, radius=0.5)
    assert isinstance(res_wall, dict)
    assert bool(island.land.passable[tr, tc]) is False
    assert island.land.fertility[tr, tc] == pytest.approx(0.0)
    assert island.land[(tr, tc)] is None
    assert target not in island.current_members

    # "pass" restores passable & fertility >= 1.0
    island.apply_brush("pass", tr, tc, radius=0.5)
    assert bool(island.land.passable[tr, tc]) is True
    assert island.land.fertility[tr, tc] >= 1.0

    # "oasis" and "desert"
    island.apply_brush("oasis", 2, 2, radius=1.0)
    assert bool(island.land.passable[2, 2]) is True
    assert island.land.fertility[2, 2] == pytest.approx(1.8)

    island.apply_brush("desert", 2, 2, radius=1.0)
    assert bool(island.land.passable[2, 2]) is True
    assert island.land.fertility[2, 2] == pytest.approx(0.35)

    # "famine" reduces cargo and vitality of members in radius
    m_fam = island.current_members[0]
    fr, fc = m_fam.owned_land[0]
    m_fam.cargo = 60.0
    m_fam.vitality = 80.0
    island.apply_brush("famine", fr, fc, radius=0.5)
    assert m_fam.cargo == pytest.approx(30.0)
    assert m_fam.vitality == pytest.approx(52.0)

    # "clear_bridge" boosts mutual benefit & lowers victim
    m_a, m_b = island.current_members[0], island.current_members[1]
    for loc in list(m_a.owned_land):
        island._discard_land(m_a, loc)
    for loc in list(m_b.owned_land):
        island._discard_land(m_b, loc)
    for target_tile in ((5, 4), (5, 6)):
        island.land.passable[target_tile] = True
        existing = island.land[target_tile]
        if existing is not None:
            island._discard_land(existing, target_tile)
            if existing.land_num == 0 and existing not in (m_a, m_b):
                fallback = next(
                    (rr, cc)
                    for rr in range(10)
                    for cc in range(10)
                    if (rr, cc) not in ((5, 4), (5, 6))
                    and island.land[(rr, cc)] is None
                    and bool(island.land.passable[rr, cc])
                )
                island._acquire_land(existing, fallback)
    island._acquire_land(m_a, (5, 4))
    island._acquire_land(m_b, (5, 6))
    ben_before = float(island.relationship_dict["benefit"][m_a.surviver_id, m_b.surviver_id])
    vic_before = float(island.relationship_dict["victim"][m_a.surviver_id, m_b.surviver_id])
    island.apply_brush("clear_bridge", 5, 5, radius=2.0)
    assert float(island.relationship_dict["benefit"][m_a.surviver_id, m_b.surviver_id]) > ben_before
    assert float(island.relationship_dict["victim"][m_a.surviver_id, m_b.surviver_id]) < vic_before

    # "iron_curtain" increases mutual victim across (5, 5)
    vic_after_bridge = float(island.relationship_dict["victim"][m_a.surviver_id, m_b.surviver_id])
    island.apply_brush("iron_curtain", 5, 5, radius=2.0)
    assert float(island.relationship_dict["victim"][m_a.surviver_id, m_b.surviver_id]) > vic_after_bridge

    # "drop_archetype" spawns a new member for each archetype kind
    for kind in ("raider", "trader", "parochial_altruist", "trojan_betrayer", "builder"):
        params = make_archetype_params(kind, island._rng)
        assert set(params.keys()) == set(Member._DECISION_NAMES)
        assert all(v.shape == (23,) for v in params.values())
    assert set(ARCHETYPES) >= {"raider", "trader", "parochial_altruist", "trojan_betrayer", "builder"}

    pop_before = island.current_member_num
    island.apply_brush("drop_archetype", 0, 0, radius=1.0, archetype="raider")
    assert island.current_member_num == pop_before + 1


def test_god_mode_freeze_drop_splice_and_update_world_laws():
    cfg = SimulationConfig(
        init_member_num=6,
        land_shape=(8, 8),
        random_seed=122,
        free_genome_bounds=True,
    )
    island = Island(6, (8, 8), random_seed=122, config=cfg)
    m0 = island.current_members[0]

    # Splice a gene and confirm synchronization + clamping
    ok = island.splice_member_gene(m0.id, "attack", "same_color", -0.82)
    assert ok is True
    assert m0.innate_params["attack"][21] == pytest.approx(-0.82)
    assert m0.parameter_dict["attack"][21] == pytest.approx(-0.82)
    island.splice_member_gene(m0.id, "attack", "same_color", -99.0)
    assert m0.innate_params["attack"][21] == pytest.approx(-1.0)

    # Freeze specimen -> JSON serializable -> drop clone onto empty tile
    specimen = island.freeze_specimen(m0.id)
    serialized = json.dumps(specimen)
    reloaded = json.loads(serialized)
    for key in ("name", "rgb", "archetype_rgb", "productivity", "innate_params", "personality_bars"):
        assert key in reloaded

    empty = next(
        (r, c)
        for r in range(8)
        for c in range(8)
        if island.land[(r, c)] is None
    )
    pop_before = island.current_member_num
    clone = island.drop_specimen(reloaded, empty[0], empty[1])
    assert clone is not None
    assert island.current_member_num == pop_before + 1
    assert clone.productivity == pytest.approx(m0.productivity)
    assert np.allclose(clone.innate_params["attack"], m0.innate_params["attack"])

    # Live world law updates stay synced across config, island, and members
    laws = island.update_world_laws(
        loot_efficiency=0.45,
        attack_cost=3.25,
        parameter_influence=0.12,
        decision_threshold=0.75,
        learning_mode="baldwin",
        color_visible=False,
    )
    assert island.config.loot_efficiency == pytest.approx(0.45)
    assert island.config.attack_cost == pytest.approx(3.25)
    assert island.parameter_influence == pytest.approx(0.12)
    assert island.decision_threshold == pytest.approx(0.75)
    assert island.learning_mode == "baldwin"
    assert island.config.color_visible is False
    assert all(m.enable_learning is True for m in island.current_members)
    assert isinstance(laws, dict)


# ── 12. Chronicle Story Sifter, LVF1 Binary Protocol & Glass Brain ───────────


def test_chronicle_naming_story_sifter_and_replay_buffer():
    cfg = SimulationConfig.preset("modern", init_member_num=14, land_shape=(10, 10), random_seed=131)
    island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)
    chronicle = Chronicle()

    # Deterministic, non-duplicate naming of active coalitions
    names = [chronicle.name_for_coalition(m.coalition_id, m._current_color) for m in island.current_members]
    assert all(isinstance(n, str) and len(n) >= 3 for n in names)
    assert len(set(names)) == len(names)
    # Deterministic on repeat lookup
    assert (
        chronicle.name_for_coalition(island.current_members[0].coalition_id, island.current_members[0]._current_color)
        == names[0]
    )

    # Trigger a schism event and verify Story Sifter captures it
    founder, mate = island.current_members[0], island.current_members[1]
    founder.vitality = 90.0
    mate.vitality = 90.0
    founder._current_color = founder._color.copy()
    mate._current_color = founder._current_color.copy()
    mate.coalition_id = founder.coalition_id
    # Give the coalition enough members to look like a notable team
    for extra in island.current_members[2:5]:
        extra._current_color = founder._current_color.copy()
        extra.coalition_id = founder.coalition_id

    island._attack(founder, mate)
    island.last_round_events = list(island.round_events)
    chronicle.observe(island)
    assert any(entry["kind"] == "schism" for entry in chronicle.recent_events())

    # Verify Silk Road arc detection (long-range open-border gift)
    island.current_round += 1
    island.last_round_events = [
        {
            "type": "offer",
            "round": island.current_round,
            "actor_id": founder.id,
            "target_id": mate.id,
            "from_pos": [0, 0],
            "to_pos": [4, 4],
            "amount": 25.0,
            "actor_rgb": [220, 80, 60],
            "target_rgb": [60, 140, 220],
            "same_color": False,
            "coalition_id": founder.coalition_id,
        }
    ]
    chronicle.observe(island)
    assert any(entry["kind"] == "silk_road" for entry in chronicle.recent_events())

    # Verify Empire Rise arc detection (coalition crossing 35% share with >= 3 members)
    island.current_round += 1
    island.last_round_events = []
    empire_cid = 777
    empire_rgb = np.array([230, 50, 50], dtype=int)
    for m in island.current_members[:6]:
        m.coalition_id = empire_cid
        m._current_color = empire_rgb.copy()
    chronicle.observe(island)
    assert any(entry["kind"] == "empire_rise" for entry in chronicle.recent_events())

    # Replay ring buffer stores packed LVF1 frames and caps at 30 rounds
    for _ in range(35):
        island.step()
        frame_bytes = pack_binary_frame(island, chronicle)
        chronicle.observe(island, frame_bytes=frame_bytes)
    r_range = chronicle.replay_range()
    assert len(r_range) == 2
    assert len(chronicle.replay_rounds()) <= 30
    assert r_range[1] - r_range[0] <= 30
    frame = chronicle.get_replay_frame(r_range[1])
    assert frame is not None
    assert frame[:4] == b"LVF1"

    # Engine.step_snapshot returns structured snapshot metadata cleanly
    eng = Engine(config=cfg, chronicle=Chronicle())
    snap = eng.step_snapshot(include_details=True)
    assert snap["round"] == 1
    assert "metrics" in snap
    assert "summary" in snap
    assert "owner_id" in snap


def test_lvf1_binary_frame_exact_layout_and_roundtrip():
    cfg = SimulationConfig.preset("mountain_divide", init_member_num=12, land_shape=(10, 12), random_seed=141)
    island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)
    chronicle = Chronicle()
    island.step()
    chronicle.observe(island)

    raw = pack_binary_frame(island, chronicle, paused=True, fps=12.0)
    assert isinstance(raw, bytes)
    assert len(raw) >= 20

    magic, round_num, H, W, json_len, flags = struct.unpack("<4sIHHII", raw[:20])
    assert magic == b"LVF1"
    assert round_num == island.current_round
    assert (H, W) == (10, 12)
    assert (flags & 1) == 1

    n_tiles = H * W
    json_offset = 20 + 13 * n_tiles
    assert len(raw) == json_offset + json_len

    # Verify exact byte offsets of every packed array buffer
    owner_id = np.frombuffer(raw, dtype="<i4", count=n_tiles, offset=20).reshape(H, W)
    coalition_rgb = np.frombuffer(raw, dtype=np.uint8, count=n_tiles * 3, offset=20 + 4 * n_tiles).reshape(H, W, 3)
    gene_rgb = np.frombuffer(raw, dtype=np.uint8, count=n_tiles * 3, offset=20 + 7 * n_tiles).reshape(H, W, 3)
    fertility_u8 = np.frombuffer(raw, dtype=np.uint8, count=n_tiles, offset=20 + 10 * n_tiles).reshape(H, W)
    passable_u8 = np.frombuffer(raw, dtype=np.uint8, count=n_tiles, offset=20 + 11 * n_tiles).reshape(H, W)
    churn_u8 = np.frombuffer(raw, dtype=np.uint8, count=n_tiles, offset=20 + 12 * n_tiles).reshape(H, W)

    assert np.array_equal(owner_id, island.land.owner_id())
    assert np.array_equal(passable_u8.astype(bool), island.land.passable)
    expected_fert = np.clip(np.round(island.land.fertility / 2.0 * 255.0), 0, 255).astype(np.uint8)
    assert np.all(np.abs(fertility_u8.astype(int) - expected_fert.astype(int)) <= 1)
    assert coalition_rgb.shape == (H, W, 3)
    assert gene_rgb.shape == (H, W, 3)
    assert churn_u8.shape == (H, W)

    meta = json.loads(raw[json_offset : json_offset + json_len].decode("utf-8"))
    assert meta["round"] == island.current_round
    assert meta["paused"] is True
    assert meta["fps"] == pytest.approx(12.0)
    for key in ("metrics", "clear_edges", "events", "agents", "clade_shares", "chronicle", "laws"):
        assert key in meta

    # Verify unpack_binary_frame inverse round-trip
    unpacked = unpack_binary_frame(raw)
    assert unpacked["round"] == island.current_round
    assert (unpacked["H"], unpacked["W"]) == (H, W)
    assert np.array_equal(unpacked["owner_id"], owner_id)
    assert np.array_equal(unpacked["passable"], passable_u8)
    assert unpacked["metadata"]["round"] == meta["round"]


def test_inspect_member_glass_brain_payload():
    cfg = SimulationConfig.preset("modern", init_member_num=10, land_shape=(8, 8), random_seed=151)
    island = Island(cfg.init_member_num, cfg.land_shape, random_seed=cfg.random_seed, config=cfg)
    chronicle = Chronicle()
    island.step()
    chronicle.observe(island)

    m = island.current_members[0]
    payload = inspect_member(island, m.id, chronicle=chronicle)
    assert payload["id"] == m.id
    assert payload["alive"] is True
    assert isinstance(payload["coalition_name"], str) and payload["coalition_name"]
    assert set(payload["personality_bars"].keys()) == {
        "aggression",
        "generosity",
        "open_borders",
        "land_sharing",
        "family",
    }
    for bar_val in payload["personality_bars"].values():
        assert 0.0 <= bar_val <= 1.0
    assert "cleared" in payload["ego_links"]
    assert "grudges" in payload["ego_links"]
    assert len(payload["editable_genes"]) > 0
    assert json.dumps(payload)


# ── 13. Zero Web/LLM Imports Invariant in shared/ and evolutionary/ ──────────


def test_shared_and_evolutionary_have_no_web_or_llm_imports():
    forbidden = {"openai", "aisuite", "llm", "fastapi", "uvicorn", "starlette"}
    repo_root = Path(__file__).resolve().parent.parent
    for pkg in ("shared", "evolutionary"):
        pkg_dir = repo_root / pkg
        py_files = sorted(pkg_dir.glob("*.py"))
        assert len(py_files) > 0
        for path in py_files:
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden, f"{path} imports forbidden module {alias.name!r}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden, f"{path} imports forbidden module {alias.name!r}"


# ── 14. Team-Color Stability (Synchronous Diffusion, Inertia, Anti-Swap) ─────


def test_color_phase_is_single_hop_and_prevents_mutual_swap():
    cfg = SimulationConfig(
        init_member_num=3,
        land_shape=(6, 6),
        random_seed=201,
        color_adopt_prob=1.0,
        color_cooldown=5,
        color_inertia=1.5,
    )
    island = Island(3, (6, 6), random_seed=201, config=cfg)
    a, b, c = island.current_members
    for m in (a, b, c):
        m.cargo = 90.0
    a._current_color = np.array([230, 30, 30], dtype=int)
    b._current_color = np.array([30, 220, 40], dtype=int)
    c._current_color = np.array([30, 60, 230], dtype=int)
    a.coalition_id, b.coalition_id, c.coalition_id = 10, 20, 30

    # Single-hop synchronous trade phase: A->B and B->C in the same round must NOT teleport A's red onto C.
    island._begin_color_phase()
    island._offer(a, b, parameter_influence=False)
    island._offer(b, c, parameter_influence=False)
    island._commit_color_phase()

    assert b.coalition_id == 10
    assert np.array_equal(b._current_color, np.array([230, 30, 30]))
    assert c.coalition_id == 20  # Adopted B's pre-phase green, not A's red!
    assert np.array_equal(c._current_color, np.array([30, 220, 40]))

    # Mutual trade between two size-1 loners unites them into one team instead of swapping jerseys.
    island2 = Island(2, (6, 6), random_seed=202, config=SimulationConfig(init_member_num=2, land_shape=(6, 6), random_seed=202, color_adopt_prob=1.0))
    x, y = island2.current_members
    x.cargo = 80.0
    y.cargo = 80.0
    x._current_color = np.array([240, 40, 40], dtype=int)
    y._current_color = np.array([40, 60, 240], dtype=int)
    x.coalition_id, y.coalition_id = 1, 2

    island2._begin_color_phase()
    island2._offer(x, y, parameter_influence=False)
    island2._offer(y, x, parameter_influence=False)
    island2._commit_color_phase()

    assert x.coalition_id == y.coalition_id
    assert np.array_equal(x._current_color, y._current_color)


def test_color_inertia_and_post_schism_immunity_prevent_whiplash():
    cfg = SimulationConfig(
        init_member_num=6,
        land_shape=(8, 8),
        random_seed=203,
        color_adopt_prob=1.0,
        color_cooldown=5,
        color_inertia=1.5,
        attack_cost=0.0,
        retaliation_rate=0.0,
    )
    island = Island(6, (8, 8), random_seed=203, config=cfg)
    empire_rgb = np.array([30, 110, 240], dtype=int)
    rebel_rgb = np.array([240, 60, 40], dtype=int)

    # Members 0..4 form a 5-member loyal empire; member 5 is a 1-member outsider.
    for m in island.current_members[:5]:
        m._current_color = empire_rgb.copy()
        m.coalition_id = 100
        m.vitality = 90.0
        m.cargo = 80.0
    loyal_member = island.current_members[1]
    loyal_member.record_interaction("benefit_received", island.current_members[0].id, 60.0)

    outsider = island.current_members[5]
    outsider._current_color = rebel_rgb.copy()
    outsider.coalition_id = 200
    outsider.cargo = 80.0

    # A single gift from a lone outsider cannot flip an established loyal empire member.
    island._begin_color_phase()
    island._offer(outsider, loyal_member, parameter_influence=False)
    island._commit_color_phase()
    assert loyal_member.coalition_id == 100
    assert np.array_equal(loyal_member._current_color, empire_rgb)

    # After an insider betrayal (schism), same-round gifts neither re-paint the traitor back
    # into its old team nor pull the victim into the traitor's brand-new banner.
    traitor = island.current_members[0]
    victim = island.current_members[2]
    island._attack(traitor, victim)
    traitor_new_cid = traitor.coalition_id
    assert traitor_new_cid != 100

    island._begin_color_phase()
    island._offer(victim, traitor, parameter_influence=False)
    island._offer(traitor, victim, parameter_influence=False)
    island._commit_color_phase()
    assert traitor.coalition_id == traitor_new_cid
    assert victim.coalition_id == 100


def test_modern_preset_team_colors_stay_stable_without_map_flashes():
    cfg = SimulationConfig.preset("modern", rounds=30, random_seed=42)
    eng = Engine(config=cfg)
    island = eng.island
    prev_rgb = {m.id: tuple(int(c) for c in m._current_color) for m in island.current_members}
    tile_flips = []
    map_flashes = 0

    for _ in range(30):
        eng.step()
        if island.current_member_num == 0:
            break
        cur_rgb = {m.id: tuple(int(c) for c in m._current_color) for m in island.current_members}
        total_tiles = sum(m.land_num for m in island.current_members)
        flipped_tiles = sum(
            m.land_num
            for m in island.current_members
            if m.id in prev_rgb and cur_rgb[m.id] != prev_rgb[m.id]
        )
        frac = flipped_tiles / max(1, total_tiles)
        tile_flips.append(frac)
        if frac >= 0.40:
            map_flashes += 1
        prev_rgb = cur_rgb

    assert float(np.mean(tile_flips)) < 0.12
    assert map_flashes == 0
