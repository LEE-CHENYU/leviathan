"""LLM-based Leviathan member extending shared IslandMemberBase with strategic economy rules."""

from __future__ import annotations

from typing import List, Optional

import numpy as np

from shared.member import IslandMemberBase, colored


class Member(IslandMemberBase):
    """Strategic member used by MetaIsland and WorldKernel.

    Inherits identity, RNG, territory, interaction memory, and serialization from
    `shared.member.IslandMemberBase`, overriding economic parameters (granary spoilage,
    land upkeep, bounded recovery, fertility scaling) and lineage tracking.
    """

    # Production (at 4 tiles: 15-19/round; at 1 tile: 8.4-10.6/round)
    _MIN_PRODUCTIVITY, _MAX_PRODUCTIVITY = 15, 19
    _PRODUCE_ELASTICITY = 0.42
    _STD_LAND = 4
    _MAX_VITALITY = 100
    _MAX_RECOVERY_PER_ROUND = 8.0
    _GRANARY_SAFE_CARGO = 45.0
    _CARGO_SPOILAGE_RATE = 0.14
    _LAND_UPKEEP_FREE_TILES = 4
    _LAND_UPKEEP_PER_TILE = 0.60

    # Normalization / relationship scales
    _CARGO_SCALE = 0.02
    _RELATION_SCALES = [0.01, 0.01, 0.25]
    _MAX_NEIGHBOR = 4
    _DECISION_BACKEND = "gpt3.5"

    # Initial state (young/prime founders with safe opening buffer)
    _INIT_MIN_VIT, _INIT_MAX_VIT = 60, 88
    _INIT_MIN_CARGO, _INIT_MAX_CARGO = 30, 58
    _INIT_MIN_AGE, _INIT_MAX_AGE = 12, 28
    _CHILD_VITALITY = 46

    # Consumption & aging (base 11.5 requires ~3 tiles to break even; aging ramps from 62 to 125)
    _CONSUMPTION_BASE = 11.5
    _MAX_AGE = 125
    _COMSUMPTION_CLIMBING_AGE = int(0.5 * _MAX_AGE)

    # Action scales
    _MIN_STRENGTH, _MAX_STRENGTH = 0.12, 0.24
    _MIN_STEAL, _MAX_STEAL = 0.12, 0.26
    _MIN_OFFER_PERCENTAGE, _MAX_OFFER_PERCENTAGE = 0.12, 0.22
    _MIN_OFFER = 5

    # Reproduction
    _MIN_REPRODUCE_AGE = 20
    _LAND_HERITAGE = int(np.ceil(_STD_LAND / 2))

    _DECISION_INPUT_NAMES = [
        "self_productivity",
        "self_vitality",
        "self_cargo",
        "self_age",
        "self_neighbor",
        "obj_productivity",
        "obj_vitality",
        "obj_cargo",
        "obj_age",
        "obj_neighbor",
        "victim_overlap",
        "benefit_overlap",
        "benefit_land_overlap",
        "victim_passive",
        "victim_active",
        "benefit_passive",
        "benefit_active",
        "benefit_land_passive",
        "benefit_land_active",
    ]

    @classmethod
    def born(
        cls,
        parent_1: "Member",
        parent_2: "Member",
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator,
    ) -> "Member":
        child = cls(name, id, surviver_id, rng)
        child.parent_ids = [int(parent_1.id), int(parent_2.id)]
        child.generation = (
            max(int(getattr(parent_1, "generation", 0)), int(getattr(parent_2, "generation", 0))) + 1
        )
        parent_1.children_ids.append(int(child.id))
        parent_2.children_ids.append(int(child.id))

        # Inherit productivity from both parents with slight genetic mutation
        avg_prod = 0.5 * (float(parent_1.productivity) + float(parent_2.productivity))
        mutated = avg_prod + float(rng.normal(0.0, 0.8))
        child.productivity = float(np.clip(mutated, cls._MIN_PRODUCTIVITY, cls._MAX_PRODUCTIVITY))

        child.vitality = 0
        child.cargo = 0
        child.age = 0
        return child

    def __init__(
        self,
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator,
    ) -> None:
        super().__init__(name, id, surviver_id, rng)

        # Lineage (serializable IDs — avoids deep-copy circular reference issues)
        self.parent_ids: List[int] = []
        self.children_ids: List[int] = []
        self.generation: int = 0
        self.last_reproduce_round: int = -100

        # Terrain fertility mirror
        self.avg_tile_fertility: float = 1.0

        # Strategic snapshot mirrors (kept in sync by Island for direct mechanism/canary access)
        self.allies: List[int] = []
        self.borders: List[int] = []
        self.landmarks: List[str] = []
        self.power_score: float = 0.0

    @property
    def land(self) -> int:
        """Convenience alias for land_num (matches MemberProxy)."""
        return self.land_num

    @property
    def vit(self) -> float:
        """Convenience alias for vitality (matches MemberProxy)."""
        return self.vitality

    @vit.setter
    def vit(self, value: float) -> None:
        self.vitality = float(value)

    def decay_interaction_memory(self, factor: float = 0.96, threshold: float = 0.25) -> None:
        """Gently decay cumulative interaction memory so earned alliances persist for ~15-25 rounds."""
        super().decay_interaction_memory(factor=factor, threshold=threshold)

    @property
    def consumption(self) -> float:
        """Per-round upkeep: base + territory governance overhead + imperial overstretch + aging."""
        cls = type(self)
        excess_tiles = max(0, int(self.land_num) - cls._LAND_UPKEEP_FREE_TILES)
        overstretch = max(0, int(self.land_num) - 12)
        land_upkeep = cls._LAND_UPKEEP_PER_TILE * excess_tiles + 0.06 * (overstretch ** 2)
        amount = (
            cls._CONSUMPTION_BASE
            + land_upkeep
            + np.exp(cls._aging_exponent() * (self.age - cls._COMSUMPTION_CLIMBING_AGE))
        )
        return float(amount)

    @property
    def overall_productivity(self) -> float:
        """Total cargo yield accounting for land holdings and average tile fertility."""
        cls = type(self)
        if self.land_num <= 0:
            return 0.0
        fert = float(getattr(self, "avg_tile_fertility", 1.0))
        return float(
            self.productivity * ((self.land_num / cls._STD_LAND) ** cls._PRODUCE_ELASTICITY) * fert
        )

    def produce(self, season_multiplier: float = 1.0) -> float:
        """Produce seasonal cargo yield."""
        yield_amount = float(self.overall_productivity) * float(season_multiplier)
        self.cargo += yield_amount
        return yield_amount

    def spoil_surplus(self, safe_cap: Optional[float] = None) -> float:
        """Perishable surplus food above granary capacity decays gently each round."""
        cls = type(self)
        cap = float(cls._GRANARY_SAFE_CARGO if safe_cap is None else safe_cap)
        excess = float(self.cargo) - cap
        if excess <= 0:
            return 0.0
        lost = excess * cls._CARGO_SPOILAGE_RATE
        self.cargo = max(cap, float(self.cargo) - lost)
        return lost

    def consume(self) -> float:
        """Cover round upkeep from cargo first; any shortfall drains vitality."""
        needed = float(self.consumption)
        eaten = min(float(self.cargo), needed)
        self.cargo = max(0.0, float(self.cargo) - eaten)
        shortfall = needed - eaten
        if shortfall > 0:
            if self.vitality > shortfall:
                self.vitality -= shortfall
            else:
                consumed_total = eaten + self.vitality
                self.vitality = 0
                return consumed_total
        return needed

    def recover(self) -> None:
        """Recover vitality from cargo, capped at _MAX_RECOVERY_PER_ROUND per round."""
        cls = type(self)
        amount = min(
            float(self.cargo),
            float(cls._MAX_VITALITY - self.vitality),
            float(cls._MAX_RECOVERY_PER_ROUND),
        )
        if amount > 0:
            self.vitality += amount
            self.cargo -= amount


__all__ = ["Member", "colored"]
