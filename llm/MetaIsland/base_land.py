"""LLM-based Leviathan Land extending shared Land with terrain biomes and Map Sites."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Optional, Set, Tuple

import numpy as np

from shared.land import Land as SharedLand

if TYPE_CHECKING:
    from llm.MetaIsland.base_member import Member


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


class Land(SharedLand):
    """2D toroidal grid extended with clustered Fertile Groves and World Landmarks."""

    def __init__(self, shape: Tuple[int, int]) -> None:
        super().__init__(shape)
        self.terrain: np.ndarray = np.full(self.shape, "P", dtype="<U1")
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

        # Smooth multi-center toroidal fertility field for natural fertile pockets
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

    def member_landmarks(self, member: "Member") -> List[Dict[str, Any]]:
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
