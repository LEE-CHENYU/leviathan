"""Shared member base classes for evolutionary and LLM-based Leviathans."""

from __future__ import annotations

from collections import defaultdict
from typing import TYPE_CHECKING, Dict, List, Optional, Tuple

import numpy as np
import pandas as pd

if TYPE_CHECKING:
    from shared.land import Land


def colored(rgb, text: str) -> str:
    """Format member display text (color hook preserved for terminal rendering)."""
    return text


class MemberBase:
    """Minimal member identity shared by all Leviathan variants."""

    def __init__(
        self,
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator,
    ) -> None:
        self._rng = rng
        self.name = name
        self.id = id
        self.surviver_id = surviver_id  # Index in Island.current_members

        # Member RGB color (sufficiently saturated so lineages/coalitions stay visually distinct)
        self._color = [0, 0, 0]
        while np.std(self._color) < 100:
            self._color = np.round(self._rng.uniform(0, 255, size=3)).astype(int)
        self._current_color = self._color.copy()

    def __str__(self) -> str:
        return colored(self._current_color, f"{self.name}({self.id})")

    def __repr__(self) -> str:
        return self.__str__()


class IslandMemberBase(MemberBase):
    """Spatial grid-island member with resources, territory, aging, and interaction memory.

    Subclasses (evolutionary vs. LLM) override class constants and economic hooks
    (`produce`, `consume`, `recover`, `consumption`, `overall_productivity`, `born`)
    without duplicating core identity, land ownership, or memory mechanics.
    """

    # Production
    _MIN_PRODUCTIVITY: float = 15
    _MAX_PRODUCTIVITY: float = 20
    _PRODUCE_ELASTICITY: float = 0.5
    _STD_LAND: float = 4
    _MAX_VITALITY: float = 100

    # Normalization / relationship scales
    _CARGO_SCALE: float = 0.02
    _RELATION_SCALES: List[float] = [0.01, 0.01, 0.25]
    _MAX_NEIGHBOR: int = 4

    # Initial state ranges
    _INIT_MIN_VIT: float = 10
    _INIT_MAX_VIT: float = 90
    _INIT_MIN_CARGO: float = 0
    _INIT_MAX_CARGO: float = 100
    _INIT_MIN_AGE: int = 10
    _INIT_MAX_AGE: int = 99
    _CHILD_VITALITY: float = 50

    # Consumption & aging
    _CONSUMPTION_BASE: float = 15
    _MAX_AGE: int = 99
    _COMSUMPTION_CLIMBING_AGE: int = int(0.5 * 99)

    # Action magnitudes
    _MIN_STRENGTH: float = 0.1
    _MAX_STRENGTH: float = 0.3
    _MIN_STEAL: float = 0.1
    _MAX_STEAL: float = 0.3
    _MIN_OFFER_PERCENTAGE: float = 0.1
    _MAX_OFFER_PERCENTAGE: float = 0.3
    _MIN_OFFER: float = 5

    # Reproduction
    _MIN_REPRODUCE_AGE: int = int(0.18 * 99)
    _LAND_HERITAGE: int = int(np.ceil(_STD_LAND / 2))

    # Interaction memory decay
    _INTERACTION_DECAY: float = 0.9

    @classmethod
    def _aging_exponent(cls) -> float:
        return float(
            np.log(cls._MAX_VITALITY - cls._CONSUMPTION_BASE)
            / (cls._MAX_AGE - cls._COMSUMPTION_CLIMBING_AGE)
        )

    def __init__(
        self,
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator,
    ) -> None:
        super().__init__(name, id, surviver_id, rng)
        cls = type(self)

        # Territory & cached neighbor lists
        self.owned_land: List[Tuple[int, int]] = []
        self.land_num: int = 0
        self.current_clear_list: List[int] = []
        self.current_self_blocked_list: List[int] = []
        self.current_neighbor_blocked_list: List[Tuple[int, int]] = []
        self.current_empty_loc_list: List[Tuple[int, int]] = []

        # Core state (RNG draw order preserved for deterministic seeds)
        self.productivity: float = float(
            self._rng.uniform(cls._MIN_PRODUCTIVITY, cls._MAX_PRODUCTIVITY)
        )
        self.vitality: float = float(
            self._rng.uniform(cls._INIT_MIN_VIT, cls._INIT_MAX_VIT)
        )
        self.cargo: float = float(
            self._rng.uniform(cls._INIT_MIN_CARGO, cls._INIT_MAX_CARGO)
        )
        self.age: int = int(
            self._rng.uniform(cls._INIT_MIN_AGE, cls._INIT_MAX_AGE)
        )

        # Per-round action summary
        self.last_round_actions: Dict[str, int] = {
            "expand": 0,
            "attack": 0,
            "offer": 0,
            "offer_land": 0,
        }
        self.last_round_attacks_made: Dict[int, float] = {}
        self.last_round_attacks_received: Dict[int, float] = {}
        self.last_round_offers_made: Dict[int, float] = {}
        self.last_round_offers_received: Dict[int, float] = {}

        # Cumulative decay-weighted interaction memory
        self.interaction_memory: Dict[str, Dict[int, float]] = {
            "attack_received": defaultdict(float),
            "attack_made": defaultdict(float),
            "benefit_received": defaultdict(float),
            "benefit_given": defaultdict(float),
            "land_received": defaultdict(float),
            "land_given": defaultdict(float),
        }

    # ── Interaction memory ───────────────────────────────────────────────────

    def record_interaction(self, kind: str, other_id: int, value: float) -> None:
        if kind in self.interaction_memory:
            self.interaction_memory[kind][other_id] += value

    def decay_interaction_memory(
        self,
        factor: Optional[float] = None,
        threshold: float = 1e-6,
    ) -> None:
        decay = type(self)._INTERACTION_DECAY if factor is None else factor
        for mapping in self.interaction_memory.values():
            for other_id in list(mapping.keys()):
                nv = float(mapping[other_id]) * decay
                if abs(nv) < threshold:
                    del mapping[other_id]
                else:
                    mapping[other_id] = nv

    # ── State properties ─────────────────────────────────────────────────────

    @property
    def strength(self) -> float:
        """Combat damage per attack."""
        cls = type(self)
        return float(
            self._rng.uniform(cls._MIN_STRENGTH, cls._MAX_STRENGTH) * self.vitality
        )

    @property
    def steal(self) -> float:
        """Cargo raided per attack."""
        cls = type(self)
        return float(
            self._rng.uniform(cls._MIN_STEAL, cls._MAX_STEAL) * self.vitality
        )

    @property
    def offer(self) -> float:
        """Cargo offered per gift/trade."""
        cls = type(self)
        return float(
            self._rng.uniform(cls._MIN_OFFER_PERCENTAGE, cls._MAX_OFFER_PERCENTAGE)
            * self.cargo
        )

    @property
    def consumption(self) -> float:
        """Base per-round metabolic consumption with exponential aging."""
        cls = type(self)
        return float(
            cls._CONSUMPTION_BASE
            + np.exp(cls._aging_exponent() * (self.age - cls._COMSUMPTION_CLIMBING_AGE))
        )

    @property
    def overall_productivity(self) -> float:
        """Total cargo yield from owned land."""
        cls = type(self)
        if self.land_num <= 0:
            return 0.0
        return float(
            self.productivity * ((self.land_num / cls._STD_LAND) ** cls._PRODUCE_ELASTICITY)
        )

    def autopsy(self) -> bool:
        """Settle death check: clamp non-positive vitality to 0 and return True if dead."""
        if self.vitality <= 0:
            self.vitality = 0
            return True
        return False

    @property
    def is_qualified_to_reproduce(self) -> bool:
        cls = type(self)
        return (
            self.age >= cls._MIN_REPRODUCE_AGE
            and self.land_num >= cls._LAND_HERITAGE + 1
        )

    def center_of_land(self, land: "Land") -> np.ndarray:
        """Approximate centroid tile minimizing summed squared toroidal distance."""
        dis_mat = np.zeros((self.land_num, self.land_num))
        for idx_1, land_1 in enumerate(self.owned_land):
            for idx_2, land_2 in enumerate(self.owned_land):
                if idx_1 < idx_2:
                    d2 = land.distance(land_1, land_2) ** 2
                    dis_mat[idx_1, idx_2] = d2
                    dis_mat[idx_2, idx_1] = d2

        total_dis = np.sum(dis_mat, axis=0)
        approxed_center_id = int(np.argmin(total_dis))
        return np.array(self.owned_land[approxed_center_id])

    # ── Territory & resource actions ─────────────────────────────────────────

    def acquire_land(self, land_location: Tuple[int, int]) -> None:
        self.owned_land.append(land_location)
        self.land_num += 1

    def discard_land(self, land_location: Tuple[int, int]) -> None:
        assert land_location in self.owned_land, "只能丢弃拥有的土地"
        self.owned_land.remove(land_location)
        self.land_num -= 1

    def produce(self) -> float:
        """Produce cargo based on current land holdings."""
        yield_amount = float(self.overall_productivity)
        self.cargo += yield_amount
        return yield_amount

    def consume(self) -> float:
        """Classic consumption: deduct consumption directly from vitality."""
        consumption = self.consumption
        if self.vitality > consumption:
            self.vitality -= consumption
        else:
            consumption = self.vitality
            self.vitality = 0
        return float(consumption)

    def recover(self) -> None:
        """Classic recovery: convert available cargo to restore vitality up to max."""
        cls = type(self)
        amount = float(min(self.cargo, cls._MAX_VITALITY - self.vitality))
        if amount > 0:
            self.vitality += amount
            self.cargo -= amount

    # ── Serialization ────────────────────────────────────────────────────────

    def save_to_row(self) -> pd.DataFrame:
        info_df = pd.DataFrame(
            {
                "name": [self.name],
                "surviver_id": [self.surviver_id],
                "productivity": [self.productivity],
                "vitality": [self.vitality],
                "cargo": [self.cargo],
                "age": [self.age],
                "land_num": [self.land_num],
                "color_R": [self._color[0]],
                "color_G": [self._color[1]],
                "color_B": [self._color[2]],
                "current_R": [self._current_color[0]],
                "current_G": [self._current_color[1]],
                "current_B": [self._current_color[2]],
            },
            index=[self.id],
        )

        land_x = "".join(f"{x:d} " for x, _ in self.owned_land)
        land_y = "".join(f"{y:d} " for _, y in self.owned_land)
        info_df["land_x"] = [land_x]
        info_df["land_y"] = [land_y]
        return info_df
