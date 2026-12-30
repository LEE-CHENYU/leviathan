from __future__ import annotations
import numpy as np
import matplotlib.pyplot as plt

import MetaIsland.base_member as Member
import MetaIsland.base_island as Island

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple, Union


TERRAIN_META: Dict[str, Dict[str, Any]] = {
    "F": {"name": "Fertile Grove", "fertility": 1.25},
    "P": {"name": "Plains", "fertility": 1.00},
}

LANDMARK_DEFS: List[Dict[str, Any]] = [
    {
        "kind": "oasis",
        "name": "Emerald Oasis",
        "bonus": "1.8x tile harvest",
        "prefer": ("F", "P"),
    },
    {
        "kind": "citadel",
        "name": "Stone Citadel",
        "bonus": "+25% raid defense",
        "prefer": ("P", "F"),
    },
    {
        "kind": "market",
        "name": "Golden Bazaar",
        "bonus": "+2.5 bilateral trade dividend",
        "prefer": ("P", "F"),
    },
]


class Land():
    def __init__(
        self,
        shape: Tuple[int, int],
    ):
        self.shape = shape
        self.owner: np.ndarray[Member.Member] = np.ndarray(shape, dtype=Member.Member)
        self.terrain: np.ndarray = np.full(shape, "P", dtype="<U1")
        self.landmarks: Dict[Tuple[int, int], Dict[str, Any]] = {}

    def generate_geography(
        self,
        seed: int,
        occupied: Optional[Set[Tuple[int, int]]] = None,
    ) -> None:
        """Deterministically generate clustered Fertile Groves and spaced Map Sites (Landmarks)."""
        geo_rng = np.random.default_rng(int(seed) + 100003)
        rows, cols = int(self.shape[0]), int(self.shape[1])
        total = rows * cols
        if total <= 0:
            return

        # Smooth multi-center toroidal fertility field for natural fertile pockets (no punishing barren traps)
        n_valleys = max(2, min(4, total // 48 + 1))
        valley_centers = [
            (float(geo_rng.uniform(0, rows)), float(geo_rng.uniform(0, cols)))
            for _ in range(n_valleys)
        ]

        sigma_v = max(1.6, min(rows, cols) * 0.22)
        scores = np.zeros((rows, cols), dtype=float)
        for r in range(rows):
            for c in range(cols):
                v_val = 0.0
                for vr, vc in valley_centers:
                    dr = min((r - vr) % rows, (vr - r) % rows)
                    dc = min((c - vc) % cols, (vc - c) % cols)
                    v_val += float(np.exp(-(dr * dr + dc * dc) / (2.0 * sigma_v * sigma_v)))
                scores[r, c] = v_val + float(geo_rng.uniform(-0.08, 0.08))

        flat_v = np.sort(scores.ravel())
        fertile_cut = float(flat_v[int(0.75 * (total - 1))])

        self.terrain = np.full((rows, cols), "P", dtype="<U1")
        for r in range(rows):
            for c in range(cols):
                if scores[r, c] >= fertile_cut:
                    self.terrain[r, c] = "F"

        # Place well-spaced unclaimed Map Sites (2..3 depending on map area)
        self.landmarks = {}
        occ = set(occupied or set())
        if total < 25:
            target_count = 0
        elif total < 64:
            target_count = 2
        else:
            target_count = len(LANDMARK_DEFS)

        min_dist = max(2.2, min(rows, cols) / 3.2)
        placed_coords: List[Tuple[int, int]] = []
        for idx, ldef in enumerate(LANDMARK_DEFS[:target_count]):
            candidates: List[Tuple[int, float, Tuple[int, int]]] = []
            for r in range(rows):
                for c in range(cols):
                    coord = (r, c)
                    if coord in occ or coord in self.landmarks:
                        continue
                    if placed_coords and min(self.distance(coord, p) for p in placed_coords) < min_dist:
                        continue
                    tcode = str(self.terrain[r, c])
                    pref_rank = ldef["prefer"].index(tcode) if tcode in ldef["prefer"] else len(ldef["prefer"])
                    min_spawn_d = min((self.distance(coord, s) for s in occ), default=3.0)
                    tie = float(geo_rng.uniform(0.0, 0.25))
                    candidates.append((pref_rank, -min(4.0, min_spawn_d) + tie, coord))
            if not candidates and min_dist > 1.5:
                for r in range(rows):
                    for c in range(cols):
                        coord = (r, c)
                        if coord in occ or coord in self.landmarks:
                            continue
                        candidates.append((0, float(geo_rng.uniform(0.0, 1.0)), coord))
            if not candidates:
                continue
            candidates.sort(key=lambda item: (item[0], item[1], item[2]))
            chosen = candidates[0][2]
            placed_coords.append(chosen)
            if ldef["kind"] == "oasis":
                self.terrain[chosen[0], chosen[1]] = "F"
            self.landmarks[chosen] = {
                "id": f"lm_{idx}_{ldef['kind']}",
                "kind": ldef["kind"],
                "name": ldef["name"],
                "bonus": ldef["bonus"],
                "coord": [int(chosen[0]), int(chosen[1])],
            }

    def terrain_grid(self) -> List[List[str]]:
        return [[str(self.terrain[r, c]) for c in range(self.shape[1])] for r in range(self.shape[0])]

    def tile_fertility(self, coord: Tuple[int, int]) -> float:
        lm = self.landmarks.get(coord)
        if lm and lm.get("kind") == "oasis":
            return 1.80
        code = str(self.terrain[coord[0], coord[1]])
        return float(TERRAIN_META.get(code, TERRAIN_META["P"])["fertility"])

    def orthogonal_neighbors(self, coord: Tuple[int, int]) -> List[Tuple[int, int]]:
        r, c = int(coord[0]), int(coord[1])
        h, w = int(self.shape[0]), int(self.shape[1])
        return [
            ((r - 1) % h, c),
            ((r + 1) % h, c),
            (r, (c - 1) % w),
            (r, (c + 1) % w),
        ]

    def adjacent_empty_tiles(self, member: Member.Member) -> List[Tuple[int, int]]:
        seen: Set[Tuple[int, int]] = set()
        out: List[Tuple[int, int]] = []
        for loc in member.owned_land:
            for nb in self.orthogonal_neighbors(loc):
                if nb not in seen and self[nb] is None:
                    seen.add(nb)
                    out.append(nb)
        out.sort()
        return out

    def shared_border_tiles(self, attacker: Member.Member, defender: Member.Member) -> List[Tuple[int, int]]:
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

    def member_borders(self, member: Member.Member) -> List[int]:
        """Return sorted IDs of other living members sharing a 4-adjacent border."""
        ids: Set[int] = set()
        for loc in member.owned_land:
            for nb in self.orthogonal_neighbors(loc):
                other = self[nb]
                if other is not None and other.id != member.id:
                    ids.add(int(other.id))
        return sorted(ids)

    def member_landmarks(self, member: Member.Member) -> List[Dict[str, Any]]:
        owned = set(member.owned_land)
        return [
            dict(lm, owner_id=int(member.id))
            for coord, lm in self.landmarks.items()
            if coord in owned
        ]

    def serialize_landmarks(self) -> List[Dict[str, Any]]:
        out: List[Dict[str, Any]] = []
        for coord in sorted(self.landmarks.keys()):
            lm = self.landmarks[coord]
            owner = self[coord]
            out.append({
                **lm,
                "owner_id": int(owner.id) if owner is not None else None,
            })
        return out

    def __getitem__(self, key) -> Member.Member:
        if isinstance(key, tuple):
            return self.owner[key]
        else:
            raise ValueError("土地目前只接受元组查询")

    def __str__(self):
        """重载print函数表示"""
        return self.owner.__str__()

    def __repr__(self):
        """重载其他print形式的表示"""
        return self.owner.__repr__()

    def distance(self, loc_1: Tuple[int, int], loc_2: Tuple[int, int]) -> float:
        dis_in_period = lambda x1, x2, period: np.min([
            (x1 - x2) % period,
            (x2 - x1) % period,
        ])
        direction = [
            dis_in_period(loc_1[0], loc_2[0], self.shape[0]),
            dis_in_period(loc_1[1], loc_2[1], self.shape[1]),
        ]
        distance = np.linalg.norm(direction)
        return distance

    def _find_neighbors(
        self, 
        clear_list: List[int],
        self_blocked_list: List[int],
        neighbor_blocked_list: List[Tuple[int, int]],
        empty_loc_list: List[Tuple[int, int]],
        location: Tuple[int, int], 
        member: Member.Member, 
        is_passed: np.ndarray,
        iteration_cnt: int,
        max_iter: int,
        island: Island.Island,
        # decision_threshold: int = 1,
        backend: Optional[str] = None,
    ) -> None:

        if iteration_cnt >= max_iter:
            return

        # 走到这个格子时候剩余的步数
        is_passed[location] = max_iter - iteration_cnt

        # print(f"In inter = {iteration_cnt}, ispassed: ")
        # print("\t", is_passed)

        loc_0, loc_1 = location
        land_owner = self[location]
        in_owned_land = (member == land_owner)

        loc_to_pass = [
            [loc_0, (loc_1 + 1) % self.shape[1]],
            [(loc_0 + 1) % self.shape[0], loc_1],
            [loc_0, (loc_1 - 1) % self.shape[1]],
            [(loc_0 - 1) % self.shape[0], loc_1],
        ]
        island._rng.shuffle(loc_to_pass, axis=0)

        # 遍历四个方向
        for direction in loc_to_pass:
            direction = tuple(direction)

            # print(f"\t Now in pos: {direction}, {is_passed[direction[0], direction[1]]}, {max_iter - iteration_cnt - 1}")

            # 如果之前曾经走到过下一个地点，并且当时的剩余步数比现在多，就不用继续探索了
            # if is_passed[direction[0], direction[1]] > (max_iter - iteration_cnt - 1): 

            if is_passed[direction[0], direction[1]] > 0: 
                continue

            member_to_pass = self[direction]

            # 如果是边界，记录，并继续遍历
            if member_to_pass is None:
                if direction not in empty_loc_list:
                    empty_loc_list.append(direction)
                continue

            # 如果成员曾经阻拦
            if member_to_pass.id in self_blocked_list:
                continue
            if (land_owner.id, member_to_pass.id) in neighbor_blocked_list:
                if in_owned_land:
                    neighbor_blocked_list.remove((land_owner.id, member_to_pass.id))
                    self_blocked_list.append(member_to_pass.id)
                continue

            # 如果成员曾经放行，或遇到自己领地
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

        return 

    def neighbors(
        self, 
        member: Member.Member, 
        island: Island, 
        max_iter: int = np.inf, 
        # decision_threshold: int = 1,
        backend: Optional[str] = None,
    ):
        """
        返回四个列表：
        - clear_list: 允许通行
        - self_blocked_list: 与member直接接壤
        - neighbor_blocked_list: 与member间接接壤的成员以及作为桥梁的地主，存储格式为（地主，间接接壤成员）
        - empty_loc_list: 闲置土地
        """
        clear_list = []
        self_blocked_list = []
        neighbor_blocked_list = []
        empty_loc_list = []

        is_passed = np.zeros(self.shape)

        for land in member.owned_land:
            # if is_passed[land]:
            #     continue
            self._find_neighbors(
                clear_list,
                self_blocked_list,
                neighbor_blocked_list,
                empty_loc_list,
                location = land,
                member = member,
                is_passed = is_passed,
                iteration_cnt = 0,
                max_iter = max_iter,
                island = island,
                # decision_threshold = decision_threshold,
                backend = backend,
            )

        return (
            clear_list, 
            self_blocked_list,
            neighbor_blocked_list,
            empty_loc_list
        )

    def owner_id(
        self,
    ) -> np.ndarray:
        data = np.zeros(self.shape, dtype=int)
        for idx, _ in np.ndenumerate(data):
            if self[idx] is not None:
                data[idx] = self[idx].id
            else:
                data[idx] = -1

        return data

    def _color_map(
        self, 
        original_color = True,
        ):
        map = np.zeros(self.shape + (3,), dtype=int)
        for idx in np.ndindex(self.shape):
            mem: Member.Member = self.owner[idx]
            if mem is not None:
                if original_color:
                    map[idx] = mem._color
                else:
                    map[idx] = mem._current_color
            else:
                map[idx] = [255, 255, 255]

        return map

    def _plot_map(
        self,
        ax,
        map,
        show_id = True,
    ):
        ax.imshow(map)

        if not show_id:
            return

        for (i, j), owner in np.ndenumerate(self.owner):
            if owner is not None:
                ax.text(j, i, f"{owner.id:d}", ha='center', va='center', c="white", fontsize=5)

    def plot(
        self,
        axs = None,
        show_id = True,
    ):
        if axs is None: 
            fig, axs = plt.subplots(1, 2, figsize=np.array(self.shape)[::-1]*0.3, dpi=150)

        ax = axs[0]
        original_map = self._color_map(original_color=True)
        self._plot_map(ax, original_map, show_id)

        ax = axs[1]
        current_map = self._color_map(original_color=False)
        self._plot_map(ax, current_map, show_id)

