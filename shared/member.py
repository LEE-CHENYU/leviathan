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

    # Initial state ranges (legacy wide vs balanced young-adult founders)
    _INIT_MIN_VIT: float = 10
    _INIT_MAX_VIT: float = 90
    _INIT_MIN_CARGO: float = 0
    _INIT_MAX_CARGO: float = 100
    _INIT_MIN_AGE: int = 10
    _INIT_MAX_AGE: int = 99
    _BALANCED_INIT_MIN_VIT: float = 60
    _BALANCED_INIT_MAX_VIT: float = 95
    _BALANCED_INIT_MIN_CARGO: float = 30
    _BALANCED_INIT_MAX_CARGO: float = 80
    _BALANCED_INIT_MIN_AGE: int = 18
    _BALANCED_INIT_MAX_AGE: int = 45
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
        *,
        init_demographics_mode: str = "balanced",
    ) -> None:
        super().__init__(name, id, surviver_id, rng)
        cls = type(self)

        # Territory & cached neighbor lists
        self.owned_land: List[Tuple[int, int]] = []
        self.land_num: int = 0
        self._cached_land_center: Optional[np.ndarray] = None
        self._cached_land_center_shape: Optional[Tuple[int, int]] = None
        self.current_clear_list: List[int] = []
        self.current_self_blocked_list: List[int] = []
        self.current_neighbor_blocked_list: List[Tuple[int, int]] = []
        self.current_empty_loc_list: List[Tuple[int, int]] = []

        # Core state (RNG draw order preserved for deterministic seeds)
        use_legacy_demo = str(init_demographics_mode).strip().lower() == "legacy_wide"
        min_vit = cls._INIT_MIN_VIT if use_legacy_demo else cls._BALANCED_INIT_MIN_VIT
        max_vit = cls._INIT_MAX_VIT if use_legacy_demo else cls._BALANCED_INIT_MAX_VIT
        min_cargo = cls._INIT_MIN_CARGO if use_legacy_demo else cls._BALANCED_INIT_MIN_CARGO
        max_cargo = cls._INIT_MAX_CARGO if use_legacy_demo else cls._BALANCED_INIT_MAX_CARGO
        min_age = cls._INIT_MIN_AGE if use_legacy_demo else cls._BALANCED_INIT_MIN_AGE
        max_age = cls._INIT_MAX_AGE if use_legacy_demo else cls._BALANCED_INIT_MAX_AGE

        self.productivity: float = float(
            self._rng.uniform(cls._MIN_PRODUCTIVITY, cls._MAX_PRODUCTIVITY)
        )
        self.vitality: float = float(
            self._rng.uniform(min_vit, max_vit)
        )
        self.cargo: float = float(
            self._rng.uniform(min_cargo, max_cargo)
        )
        self.age: int = int(
            self._rng.uniform(min_age, max_age)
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
        """Approximate centroid tile minimizing summed squared toroidal distance (cached)."""
        n = self.land_num
        if n <= 0:
            return np.array([0, 0])
        if n == 1:
            return np.array(self.owned_land[0])

        shape = land.shape
        cached = getattr(self, "_cached_land_center", None)
        if cached is not None and getattr(self, "_cached_land_center_shape", None) == shape:
            return cached.copy()

        h, w = int(shape[0]), int(shape[1])
        coords = np.asarray(self.owned_land, dtype=np.int64)
        rs = coords[:, 0]
        cs = coords[:, 1]
        dr = (rs[:, None] - rs[None, :]) % h
        dr = np.minimum(dr, h - dr)
        dc = (cs[:, None] - cs[None, :]) % w
        dc = np.minimum(dc, w - dc)
        total_dis = np.sum(dr * dr + dc * dc, axis=0)
        approxed_center_id = int(np.argmin(total_dis))
        center = np.array(self.owned_land[approxed_center_id])
        self._cached_land_center = center
        self._cached_land_center_shape = shape
        return center.copy()

    # ── Territory & resource actions ─────────────────────────────────────────

    def acquire_land(self, land_location: Tuple[int, int]) -> None:
        self.owned_land.append(land_location)
        self.land_num += 1
        self._cached_land_center = None

    def discard_land(self, land_location: Tuple[int, int]) -> None:
        assert land_location in self.owned_land, "只能丢弃拥有的土地"
        self.owned_land.remove(land_location)
        self.land_num -= 1
        self._cached_land_center = None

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
