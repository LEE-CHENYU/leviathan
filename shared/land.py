"""Shared 2D toroidal grid territory shared by evolutionary and LLM Leviathans."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, List, Optional, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    from shared.island import GridIslandBase
    from shared.member import IslandMemberBase


class Land:
    """2D periodic (toroidal) grid tracking tile ownership, borders, and neighbor search."""

    def __init__(self, shape: Tuple[int, int]) -> None:
        self.shape = (int(shape[0]), int(shape[1]))
        self.owner: np.ndarray = np.ndarray(self.shape, dtype=object)

    def __getitem__(self, key: Tuple[int, int]) -> Optional["IslandMemberBase"]:
        if isinstance(key, tuple):
            return self.owner[key]
        raise ValueError("土地目前只接受元组查询")

    def __str__(self) -> str:
        return self.owner.__str__()

    def __repr__(self) -> str:
        return self.owner.__repr__()

    def distance(self, loc_1: Tuple[int, int], loc_2: Tuple[int, int]) -> float:
        """Euclidean distance on the periodic (toroidal) 2D grid."""
        d0 = min((loc_1[0] - loc_2[0]) % self.shape[0], (loc_2[0] - loc_1[0]) % self.shape[0])
        d1 = min((loc_1[1] - loc_2[1]) % self.shape[1], (loc_2[1] - loc_1[1]) % self.shape[1])
        return float(np.linalg.norm([d0, d1]))

    def orthogonal_neighbors(self, coord: Tuple[int, int]) -> List[Tuple[int, int]]:
        r, c = int(coord[0]), int(coord[1])
        h, w = self.shape
        return [
            ((r - 1) % h, c),
            ((r + 1) % h, c),
            (r, (c - 1) % w),
            (r, (c + 1) % w),
        ]

    def adjacent_empty_tiles(self, member: "IslandMemberBase") -> List[Tuple[int, int]]:
        seen: Set[Tuple[int, int]] = set()
        out: List[Tuple[int, int]] = []
        for loc in member.owned_land:
            for nb in self.orthogonal_neighbors(loc):
                if nb not in seen and self[nb] is None:
                    seen.add(nb)
                    out.append(nb)
        out.sort()
        return out

    def shared_border_tiles(
        self,
        attacker: "IslandMemberBase",
        defender: "IslandMemberBase",
    ) -> List[Tuple[int, int]]:
        """Return defender-owned tiles 4-adjacent to any attacker-owned tile."""
        seen: Set[Tuple[int, int]] = set()
        out: List[Tuple[int, int]] = []
        for loc in attacker.owned_land:
            for nb in self.orthogonal_neighbors(loc):
                if nb not in seen and self[nb] is defender:
                    seen.add(nb)
                    out.append(nb)
        out.sort()
        return out

    def member_borders(self, member: "IslandMemberBase") -> List[int]:
        """Return sorted IDs of other living members sharing a 4-adjacent border."""
        ids: Set[int] = set()
        for loc in member.owned_land:
            for nb in self.orthogonal_neighbors(loc):
                other = self[nb]
                if other is not None and other.id != member.id:
                    ids.add(int(other.id))
        return sorted(ids)

    # ── Passage-aware neighbor graph traversal ───────────────────────────────

    def _allows_passage(
        self,
        member_to_pass: "IslandMemberBase",
        traveler: "IslandMemberBase",
        island: "GridIslandBase",
        backend: Optional[str] = None,
    ) -> bool:
        """Hook controlling whether `member_to_pass` grants passage to `traveler`.

        Default is False (direct borders only). The evolutionary Leviathan overrides
        this to evaluate `member_to_pass.decision("clear", traveler, island)`.
        """
        return False

    def _find_neighbors(
        self,
        clear_list: List[int],
        self_blocked_list: List[int],
        neighbor_blocked_list: List[Tuple[int, int]],
        empty_loc_list: List[Tuple[int, int]],
        location: Tuple[int, int],
        member: "IslandMemberBase",
        is_passed: np.ndarray,
        iteration_cnt: int,
        max_iter: float,
        island: "GridIslandBase",
        backend: Optional[str] = None,
    ) -> None:
        if iteration_cnt >= max_iter:
            return

        is_passed[location] = max_iter - iteration_cnt
        loc_0, loc_1 = location
        land_owner = self[location]
        in_owned_land = member == land_owner

        loc_to_pass = [
            [loc_0, (loc_1 + 1) % self.shape[1]],
            [(loc_0 + 1) % self.shape[0], loc_1],
            [loc_0, (loc_1 - 1) % self.shape[1]],
            [(loc_0 - 1) % self.shape[0], loc_1],
        ]
        island._rng.shuffle(loc_to_pass, axis=0)

        for direction_pair in loc_to_pass:
            direction = (int(direction_pair[0]), int(direction_pair[1]))
            if is_passed[direction[0], direction[1]] > 0:
                continue

            member_to_pass = self[direction]

            if member_to_pass is None:
                if direction not in empty_loc_list:
                    empty_loc_list.append(direction)
                continue

            if member_to_pass.id in self_blocked_list:
                continue
            if (land_owner.id, member_to_pass.id) in neighbor_blocked_list:
                if in_owned_land:
                    neighbor_blocked_list.remove((land_owner.id, member_to_pass.id))
                    self_blocked_list.append(member_to_pass.id)
                continue

            if member_to_pass.id in clear_list or member_to_pass == member:
                self._find_neighbors(
                    clear_list,
                    self_blocked_list,
                    neighbor_blocked_list,
                    empty_loc_list,
                    direction,
                    member,
                    is_passed,
                    iteration_cnt + 1,
                    max_iter,
                    island,
                    backend,
                )
                continue

            if self._allows_passage(member_to_pass, member, island, backend=backend):
                clear_list.append(member_to_pass.id)
                self._find_neighbors(
                    clear_list,
                    self_blocked_list,
                    neighbor_blocked_list,
                    empty_loc_list,
                    direction,
                    member,
                    is_passed,
                    iteration_cnt + 1,
                    max_iter,
                    island,
                    backend,
                )
            else:
                if in_owned_land:
                    self_blocked_list.append(member_to_pass.id)
                else:
                    neighbor_blocked_list.append((land_owner.id, member_to_pass.id))

    def neighbors(
        self,
        member: "IslandMemberBase",
        island: "GridIslandBase",
        max_iter: float = np.inf,
        backend: Optional[str] = None,
    ) -> Tuple[List[int], List[int], List[Tuple[int, int]], List[Tuple[int, int]]]:
        """Return (clear_list, self_blocked_list, neighbor_blocked_list, empty_loc_list)."""
        clear_list: List[int] = []
        self_blocked_list: List[int] = []
        neighbor_blocked_list: List[Tuple[int, int]] = []
        empty_loc_list: List[Tuple[int, int]] = []

        is_passed = np.zeros(self.shape)
        for loc in member.owned_land:
            self._find_neighbors(
                clear_list,
                self_blocked_list,
                neighbor_blocked_list,
                empty_loc_list,
                location=loc,
                member=member,
                is_passed=is_passed,
                iteration_cnt=0,
                max_iter=max_iter,
                island=island,
                backend=backend,
            )

        return (
            clear_list,
            self_blocked_list,
            neighbor_blocked_list,
            empty_loc_list,
        )

    # ── Rendering / export ───────────────────────────────────────────────────

    def owner_id(self) -> np.ndarray:
        data = np.full(self.shape, -1, dtype=int)
        for idx, _ in np.ndenumerate(data):
            owner = self[idx]
            if owner is not None:
                data[idx] = owner.id
        return data

    def _color_map(self, original_color: bool = True) -> np.ndarray:
        color_grid = np.zeros(self.shape + (3,), dtype=int)
        for idx in np.ndindex(self.shape):
            mem = self.owner[idx]
            if mem is not None:
                color_grid[idx] = mem._color if original_color else mem._current_color
            else:
                color_grid[idx] = [255, 255, 255]
        return color_grid

    def _plot_map(self, ax: Any, color_grid: np.ndarray, show_id: bool = True) -> None:
        ax.imshow(color_grid)
        if not show_id:
            return
        for (i, j), owner in np.ndenumerate(self.owner):
            if owner is not None:
                ax.text(j, i, f"{owner.id:d}", ha="center", va="center", c="white", fontsize=5)

    def plot(self, axs: Any = None, show_id: bool = True) -> Any:
        import matplotlib.pyplot as plt

        if axs is None:
            _, axs = plt.subplots(1, 2, figsize=np.array(self.shape)[::-1] * 0.3, dpi=150)

        self._plot_map(axs[0], self._color_map(original_color=True), show_id)
        self._plot_map(axs[1], self._color_map(original_color=False), show_id)
        return axs
