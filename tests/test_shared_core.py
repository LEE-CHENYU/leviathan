"""Unit tests for the shared simulation core (`shared/`)."""

from pathlib import Path
import ast

import numpy as np
import pytest

from evolutionary import Island as EvoIsland, Land as EvoLand, Member as EvoMember
from llm.MetaIsland.base_island import Island as LLMIsland
from llm.MetaIsland.base_land import Land as LLMLand
from llm.MetaIsland.base_member import Member as LLMMember
from shared import (
    GridIslandBase,
    IslandBase,
    IslandMemberBase,
    Land,
    MemberBase,
    compute_gini,
    name_list,
    path_decorator,
)


def test_name_list_loaded():
    assert len(name_list) > 100


def test_compute_gini_edge_cases_and_bounds():
    assert compute_gini([]) == 0.0
    assert compute_gini([42.0]) == 0.0
    assert compute_gini([10.0, 10.0, 10.0, 10.0]) == pytest.approx(0.0)
    assert compute_gini([0.0, 0.0, 0.0]) == 0.0
    # Concentrated distribution approaches (n - 1) / n
    g = compute_gini([0.0, 0.0, 0.0, 100.0])
    assert g == pytest.approx(0.75)
    # Handles NaN and negative shift without raising
    g2 = compute_gini([-5.0, 0.0, 10.0, float("nan")])
    assert 0.0 <= g2 <= 1.0


def test_land_toroidal_geometry_and_borders():
    rng = np.random.default_rng(7)
    land = Land((6, 10))  # non-square grid
    assert land.shape == (6, 10)
    # Wrap-around distance across both axes: (0, 0) to (5, 9) is 1 step each -> sqrt(2)
    assert land.distance((0, 0), (5, 9)) == pytest.approx(np.sqrt(2.0))
    assert set(land.orthogonal_neighbors((0, 0))) == {(5, 0), (1, 0), (0, 9), (0, 1)}

    m0 = IslandMemberBase("A", id=0, surviver_id=0, rng=rng)
    m1 = IslandMemberBase("B", id=1, surviver_id=1, rng=rng)
    land.owner[0, 0] = m0
    m0.acquire_land((0, 0))
    land.owner[0, 1] = m1
    m1.acquire_land((0, 1))

    assert land.member_borders(m0) == [1]
    assert land.shared_border_tiles(m0, m1) == [(0, 1)]
    assert (1, 0) in land.adjacent_empty_tiles(m0)
    assert (0, 1) not in land.adjacent_empty_tiles(m0)
    owners = land.owner_id()
    assert owners[0, 0] == 0
    assert owners[0, 1] == 1
    assert owners[2, 2] == -1


def test_grid_island_headless_and_population_mutations(tmp_path):
    # Headless (save_path=None) should create no files on disk
    island = GridIslandBase(init_member_number=4, land_shape=(5, 8), save_path=None, random_seed=123)
    assert island._save_path is None
    assert island.current_member_num == 4
    assert island.land.shape == (5, 8)
    assert all(m.land_num == 1 for m in island.current_members)
    assert island.relationship_dict["victim"].shape == (4, 4)

    # Drop a member after clearing its land and verify surviver_id & matrix reindexing
    victim = island.current_members[1]
    island.declare_dead(victim)
    assert island.current_member_num == 3
    assert [m.surviver_id for m in island.current_members] == [0, 1, 2]
    assert island.relationship_dict["benefit"].shape == (3, 3)

    # Pickle round-trip
    pkl = tmp_path / "snap.island"
    island.save_to_pickle(str(pkl))
    loaded = GridIslandBase.load_from_pickle(str(pkl))
    assert loaded.current_member_num == 3
    assert loaded._random_seed == 123


def test_both_leviathans_share_common_base_classes():
    assert issubclass(EvoIsland, GridIslandBase)
    assert issubclass(EvoIsland, IslandBase)
    assert issubclass(LLMIsland, GridIslandBase)
    assert issubclass(LLMIsland, IslandBase)

    assert issubclass(EvoMember, IslandMemberBase)
    assert issubclass(EvoMember, MemberBase)
    assert issubclass(LLMMember, IslandMemberBase)
    assert issubclass(LLMMember, MemberBase)

    assert issubclass(EvoLand, Land)
    assert issubclass(LLMLand, Land)


def test_shared_and_evolutionary_have_zero_llm_imports():
    root = Path(__file__).resolve().parents[1]
    forbidden_roots = {"openai", "aisuite", "llm", "fastapi", "uvicorn"}
    for pkg in ("shared", "evolutionary"):
        for py_file in (root / pkg).rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        assert top not in forbidden_roots, f"{py_file} imports forbidden {top}"
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    assert top not in forbidden_roots, f"{py_file} imports forbidden {top}"


def test_path_decorator():
    assert path_decorator("/tmp/foo") == "/tmp/foo/"
    assert path_decorator("/tmp/foo/") == "/tmp/foo/"


def test_simulation_logs_are_isolated_by_run_directory(tmp_path):
    first = GridIslandBase(4, (6, 6), save_path=str(tmp_path / "first"), random_seed=1)
    second = GridIslandBase(4, (6, 6), save_path=str(tmp_path / "second"), random_seed=1)
    headless = GridIslandBase(4, (6, 6), random_seed=1)
    first._logger.info("first event")
    second._logger.info("second event")
    headless._logger.info("headless event")
    for own, other in (("first", "second"), ("second", "first")):
        text = (tmp_path / own / "log.txt").read_text()
        assert f"{own} event" in text
        assert f"{other} event" not in text
        assert "headless event" not in text
