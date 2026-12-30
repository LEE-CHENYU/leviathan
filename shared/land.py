"""Shared 2D toroidal grid territory shared by evolutionary and LLM Leviathans."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any, List, Optional, Set, Tuple

import numpy as np

if TYPE_CHECKING:
    from shared.island import GridIslandBase
    from shared.member import IslandMemberBase


TERRAIN_PRESETS: Tuple[str, ...] = (
    "flat",
    "oases",
    "mountain_split",
    "archipelago",
    "gradient",
)


class Land:
    """2D periodic (toroidal) grid tracking tile ownership, borders, terrain, and neighbor search.

    Note: `self.terrain` and `self.landmarks` are intentionally NOT defined here so
    `llm/MetaIsland/base_land.py` can define them without shadowing conflicts.
    """

    def __init__(self, shape: Tuple[int, int]) -> None:
        self.shape: Tuple[int, int] = (int(shape[0]), int(shape[1]))
        self.owner: np.ndarray = np.ndarray(self.shape, dtype=object)
        self.fertility: np.ndarray = np.ones(self.shape, dtype=np.float32)
        self.passable: np.ndarray = np.ones(self.shape, dtype=bool)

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

    def tile_coords_in_radius(self, r: int, c: int, radius: float) -> List[Tuple[int, int]]:
        """Return toroidal tile coordinates within Euclidean distance <= radius of (r, c)."""
        rad = float(radius)
        if rad < 0.0:
            return []
        h, w = self.shape
        r0 = int(r) % h
        c0 = int(c) % w
        rad2 = rad * rad + 1e-9
        span_r = min(h // 2 + 1, int(math.ceil(rad)) + 1)
        span_c = min(w // 2 + 1, int(math.ceil(rad)) + 1)

        seen: Set[Tuple[int, int]] = set()
        results: List[Tuple[float, int, int]] = []
        for dr in range(-span_r, span_r + 1):
            rr = (r0 + dr) % h
            d0 = min((rr - r0) % h, (r0 - rr) % h)
            d0_sq = d0 * d0
            if d0_sq > rad2:
                continue
            for dc in range(-span_c, span_c + 1):
                cc = (c0 + dc) % w
                coord = (rr, cc)
                if coord in seen:
                    continue
                d1 = min((cc - c0) % w, (c0 - cc) % w)
                dist2 = float(d0_sq + d1 * d1)
                if dist2 <= rad2:
                    seen.add(coord)
                    results.append((dist2, rr, cc))

        results.sort()
        return [(rr, cc) for _, rr, cc in results]

    def apply_terrain_preset(self, preset: str, seed: int = 0) -> None:
        """Apply a spatial fertility & passability preset using an isolated RNG.

        Uses `np.random.default_rng(int(seed) + 104729)` so `island._rng` is never touched.
        Guarantees at least 40% of tiles remain passable.
        """
        name = str(preset).strip().lower()
        h, w = self.shape
        n_tiles = h * w
        rng = np.random.default_rng(int(seed) + 104729)

        fertility = np.ones((h, w), dtype=np.float32)
        passable = np.ones((h, w), dtype=bool)

        if name == "flat":
            pass
        elif name == "oases":
            fertility.fill(0.55)
            n_oases = max(2, min(6, n_tiles // 90 + 2))
            radius = max(1.8, min(h, w) * 0.20)
            rr_grid, cc_grid = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            for _ in range(n_oases):
                cr = int(rng.integers(0, h))
                cc = int(rng.integers(0, w))
                d0 = np.minimum((rr_grid - cr) % h, (cr - rr_grid) % h)
                d1 = np.minimum((cc_grid - cc) % w, (cc - cc_grid) % w)
                dist2 = d0 * d0 + d1 * d1
                bump = 1.30 * np.exp(-dist2 / (2.0 * radius * radius))
                fertility = np.maximum(fertility, (0.55 + bump).astype(np.float32))
            jitter = rng.uniform(-0.05, 0.05, size=(h, w)).astype(np.float32)
            fertility = np.clip(fertility + jitter, 0.35, 1.95).astype(np.float32)
        elif name == "mountain_split":
            fertility = rng.uniform(0.90, 1.20, size=(h, w)).astype(np.float32)
            mid_c = w // 2
            wall_cols = [mid_c]
            if w >= 14:
                wall_cols.append((mid_c - 1) % w)
            for col in wall_cols:
                passable[:, col] = False
                fertility[:, col] = 0.0
            # Carve 1-2 narrow passes so the halves can still interact through chokepoints
            pass_rows = [h // 4]
            if h >= 8:
                pass_rows.append((3 * h) // 4)
            for row in pass_rows:
                for col in wall_cols:
                    passable[row % h, col] = True
                    fertility[row % h, col] = 1.15
                if h >= 18:
                    for col in wall_cols:
                        passable[(row + 1) % h, col] = True
                        fertility[(row + 1) % h, col] = 1.10
        elif name == "archipelago":
            passable.fill(False)
            fertility.fill(0.0)
            n_islands = max(3, min(6, n_tiles // 100 + 3))
            radius = max(1.6, min(h, w) * 0.24)
            rr_grid, cc_grid = np.meshgrid(np.arange(h), np.arange(w), indexing="ij")
            centers: List[Tuple[int, int]] = []
            for _ in range(n_islands):
                cr = int(rng.integers(0, h))
                cc = int(rng.integers(0, w))
                centers.append((cr, cc))
                d0 = np.minimum((rr_grid - cr) % h, (cr - rr_grid) % h)
                d1 = np.minimum((cc_grid - cc) % w, (cc - cc_grid) % w)
                dist = np.sqrt(d0 * d0 + d1 * d1)
                mask = dist <= radius
                passable |= mask
                island_fert = np.clip(1.65 - 0.55 * (dist / max(radius, 1e-6)), 0.85, 1.75)
                fertility = np.where(mask, np.maximum(fertility, island_fert), fertility).astype(np.float32)
            # Connect neighboring islands with thin 1-tile shallow causeways
            for idx in range(len(centers)):
                r1, c1 = centers[idx]
                r2, c2 = centers[(idx + 1) % len(centers)]
                steps = max(abs(r2 - r1), abs(c2 - c1), 1)
                if steps <= max(h, w) // 2 + 1:
                    for s in range(steps + 1):
                        rr = int(round(r1 + (r2 - r1) * s / steps)) % h
                        cc = int(round(c1 + (c2 - c1) * s / steps)) % w
                        passable[rr, cc] = True
                        if fertility[rr, cc] <= 0.0:
                            fertility[rr, cc] = 0.85
        elif name == "gradient":
            if w > 1:
                col_vals = np.linspace(0.40, 1.75, w, dtype=np.float32)
            else:
                col_vals = np.array([1.0], dtype=np.float32)
            fertility = np.tile(col_vals[None, :], (h, 1)).astype(np.float32)
            jitter = rng.uniform(-0.04, 0.04, size=(h, w)).astype(np.float32)
            fertility = np.clip(fertility + jitter, 0.35, 1.85).astype(np.float32)
        else:
            raise ValueError(
                f"Unknown terrain preset: {preset!r}. Valid presets: {', '.join(TERRAIN_PRESETS)}"
            )

        # Hard guarantee: at least 40% of tiles must remain passable
        min_passable = max(1, int(math.ceil(0.40 * n_tiles)))
        current_passable = int(np.sum(passable))
        if current_passable < min_passable:
            blocked_coords = np.argwhere(~passable)
            need = min_passable - current_passable
            if len(blocked_coords) > 0:
                chosen_idx = rng.choice(len(blocked_coords), size=min(need, len(blocked_coords)), replace=False)
                for idx in chosen_idx:
                    rr, cc = int(blocked_coords[idx, 0]), int(blocked_coords[idx, 1])
                    passable[rr, cc] = True
                    if fertility[rr, cc] <= 0.0:
                        fertility[rr, cc] = 1.0

        self.fertility = fertility.astype(np.float32, copy=False)
        self.passable = passable.astype(bool, copy=False)

    def adjacent_empty_tiles(self, member: "IslandMemberBase") -> List[Tuple[int, int]]:
        seen: Set[Tuple[int, int]] = set()
        out: List[Tuple[int, int]] = []
        for loc in member.owned_land:
            for nb in self.orthogonal_neighbors(loc):
                if nb not in seen and self[nb] is None and bool(self.passable[nb]):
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

    # ── Passage-aware neighbor graph traversal (iterative, recursion-free) ───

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
        """Iterative DFS passage-aware neighbor traversal (safe on arbitrarily large grids)."""
        if iteration_cnt >= max_iter:
            return
        if not bool(self.passable[location[0], location[1]]):
            return

        h, w = self.shape
        clear_set: Set[int] = set(clear_list)
        self_blocked_set: Set[int] = set(self_blocked_list)
        neighbor_blocked_set: Set[Tuple[int, int]] = set(neighbor_blocked_list)
        empty_loc_set: Set[Tuple[int, int]] = set(empty_loc_list)

        def _make_frame(loc: Tuple[int, int], iter_cnt: int) -> List[Any]:
            is_passed[loc[0], loc[1]] = max_iter - iter_cnt
            loc_0, loc_1 = loc
            land_owner = self[loc]
            in_owned_land = member == land_owner
            loc_to_pass = [
                [loc_0, (loc_1 + 1) % w],
                [(loc_0 + 1) % h, loc_1],
                [loc_0, (loc_1 - 1) % w],
                [(loc_0 - 1) % h, loc_1],
            ]
            island._rng.shuffle(loc_to_pass, axis=0)
            return [loc, iter_cnt, land_owner, in_owned_land, loc_to_pass, 0]

        stack: List[List[Any]] = [_make_frame(location, iteration_cnt)]

        while stack:
            frame = stack[-1]
            idx = frame[5]
            loc_to_pass = frame[4]
            if idx >= len(loc_to_pass):
                stack.pop()
                continue
            frame[5] = idx + 1

            direction_pair = loc_to_pass[idx]
            direction = (int(direction_pair[0]), int(direction_pair[1]))

            if is_passed[direction[0], direction[1]] > 0:
                continue
            if not bool(self.passable[direction[0], direction[1]]):
                continue

            member_to_pass = self[direction]

            if member_to_pass is None:
                if direction not in empty_loc_set:
                    empty_loc_set.add(direction)
                    empty_loc_list.append(direction)
                continue

            target_id = member_to_pass.id
            if target_id in self_blocked_set:
                continue

            land_owner = frame[2]
            in_owned_land = frame[3]
            if land_owner is not None:
                nb_pair = (land_owner.id, target_id)
                if nb_pair in neighbor_blocked_set:
                    if in_owned_land:
                        neighbor_blocked_set.remove(nb_pair)
                        neighbor_blocked_list.remove(nb_pair)
                        if target_id not in self_blocked_set:
                            self_blocked_set.add(target_id)
                            self_blocked_list.append(target_id)
                    continue

            next_iter = frame[1] + 1
            if target_id in clear_set or member_to_pass == member:
                if next_iter < max_iter:
                    stack.append(_make_frame(direction, next_iter))
                continue

            if self._allows_passage(member_to_pass, member, island, backend=backend):
                clear_set.add(target_id)
                clear_list.append(target_id)
                if next_iter < max_iter:
                    stack.append(_make_frame(direction, next_iter))
            else:
                if in_owned_land:
                    if target_id not in self_blocked_set:
                        self_blocked_set.add(target_id)
                        self_blocked_list.append(target_id)
                elif land_owner is not None:
                    nb_pair = (land_owner.id, target_id)
                    if nb_pair not in neighbor_blocked_set:
                        neighbor_blocked_set.add(nb_pair)
                        neighbor_blocked_list.append(nb_pair)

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

        is_passed = np.zeros(self.shape, dtype=float)
        for loc in member.owned_land:
            if not bool(self.passable[loc[0], loc[1]]):
                continue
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
        data = np.full(self.shape, -1, dtype=np.int32)
        for idx, _ in np.ndenumerate(data):
            owner = self[idx]
            if owner is not None:
                data[idx] = np.int32(owner.id)
        return data

    def _color_map(self, original_color: bool = True) -> np.ndarray:
        color_grid = np.zeros(self.shape + (3,), dtype=int)
        for idx in np.ndindex(self.shape):
            mem = self.owner[idx]
            if mem is not None:
                color_grid[idx] = mem._color if original_color else mem._current_color
            elif not bool(self.passable[idx]):
                color_grid[idx] = [40, 44, 52]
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
