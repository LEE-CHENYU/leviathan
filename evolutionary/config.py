"""Configuration dataclass and world-law presets for the Evolutionary Leviathan."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, ClassVar, Dict, Optional, Tuple

VALID_MUTATION_MODES: Tuple[str, ...] = ("sparse_gaussian", "legacy_uniform")
VALID_LEARNING_MODES: Tuple[str, ...] = ("none", "baldwin", "lamarckian")
VALID_LEARNING_REWARD_MODES: Tuple[str, ...] = ("myopic", "kin_inclusive", "multi_round")
VALID_INIT_RELATION_MODES: Tuple[str, ...] = ("zero", "legacy_random")
VALID_INIT_DEMOGRAPHICS_MODES: Tuple[str, ...] = ("balanced", "legacy_wide")
VALID_COLOR_SIMILARITY_MODES: Tuple[str, ...] = ("exact", "legacy_rgb")
VALID_BIRTH_COLOR_MODES: Tuple[str, ...] = ("random_parent", "majority_parent")
VALID_TERRAIN_PRESETS: Tuple[str, ...] = (
    "flat",
    "oases",
    "mountain_split",
    "archipelago",
    "gradient",
)

DEFAULT_PRESET = "minimal"
PRESET_NAMES: Tuple[str, ...] = (
    DEFAULT_PRESET,
    "modern",
    "silk_road",
    "tribal_wars",
    "mountain_divide",
    "classic",
)

PRESET_METADATA: Dict[str, Dict[str, str]] = {
    "minimal": {
        "name": "minimal",
        "label": "Minimal Island",
        "description": "Neighbors remember past encounters. Gifts simply change hands and colors show ancestry.",
    },
    "modern": {
        "name": "modern",
        "label": "Modern Balanced",
        "description": "Fertile oases, balanced raid risks, trade bonuses, and gentle seasons.",
    },
    "silk_road": {
        "name": "silk_road",
        "label": "Silk Roads",
        "description": "Lower border barriers and stronger trade bonuses encourage wide open-border networks.",
    },
    "tribal_wars": {
        "name": "tribal_wars",
        "label": "Tribal Wars",
        "description": "Stronger gift persuasion, richer raids, and sharper team-color rivalry and schisms.",
    },
    "mountain_divide": {
        "name": "mountain_divide",
        "label": "Mountain Divide",
        "description": "A central mountain range splits the island with narrow passes between two worlds.",
    },
    "classic": {
        "name": "classic",
        "label": "Legacy Classic",
        "description": "Original flat-map rules without team-color sight, raid loot, or trade bonuses.",
    },
}

_PRESET_KWARGS: Dict[str, Dict[str, Any]] = {
    "minimal": {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "terrain_preset": "oases",
        "free_genome_bounds": True,
        "direct_memory_only": True,
        "adjacent_reproduction": True,
        "color_visible": False,
        "color_adopt_prob": 0.0,
        "color_schisms": False,
        "parameter_influence": 0.0,
        "trade_synergy": 1.0,
    },
    "modern": {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "terrain_preset": "oases",
        "free_genome_bounds": True,
        "loot_efficiency": 0.75,
        "attack_cost": 2.0,
        "retaliation_rate": 0.25,
        "trade_synergy": 1.15,
        "seasonal_amplitude": 0.15,
    },
    "silk_road": {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "decision_threshold": 0.65,
        "trade_synergy": 1.25,
        "parameter_influence": 0.05,
        "free_genome_bounds": True,
    },
    "tribal_wars": {
        "land_shape": (24, 24),
        "init_member_num": 40,
        "parameter_influence": 0.08,
        "color_adopt_prob": 0.85,
        "loot_efficiency": 0.85,
        "attack_cost": 1.5,
        "retaliation_rate": 0.30,
        "free_genome_bounds": True,
    },
    "mountain_divide": {
        "land_shape": (24, 24),
        "init_member_num": 36,
        "terrain_preset": "mountain_split",
        "free_genome_bounds": True,
        "seasonal_amplitude": 0.10,
    },
    "classic": {
        "mutation_mode": "legacy_uniform",
        "color_visible": False,
        "fresh_schism_color": False,
        "free_genome_bounds": False,
        "loot_efficiency": 0.0,
        "attack_cost": 0.0,
        "retaliation_rate": 0.0,
        "immediate_conquest": False,
        "trade_synergy": 1.0,
        "granary_cap": 100.0,
        "cargo_spoilage_rate": 0.0,
        "max_trade_synergy_volume": 0.0,
        "max_trade_targets": 0,
        "terrain_preset": "flat",
        "seasonal_amplitude": 0.0,
        "init_relation_mode": "legacy_random",
        "init_demographics_mode": "legacy_wide",
        "recover_before_upkeep": False,
        "color_similarity_mode": "legacy_rgb",
        "birth_color_mode": "majority_parent",
        "learning_heuristics": False,
    },
}


@dataclass
class SimulationConfig:
    """Configuration for a programmatic Evolutionary Leviathan run."""

    # Core topology & run params (existing names preserved)
    init_member_num: int = 30
    land_shape: Tuple[int, int] = (15, 15)
    rounds: int = 100
    random_seed: Optional[int] = 42
    enable_learning: bool = False
    parameter_influence: Optional[float] = None
    decision_threshold: float = 1.0
    prob_fight: float = 1.0
    prob_trade: float = 1.0
    prob_land: float = 1.0
    prob_reproduce: float = 1.0
    colonize: bool = True
    record_path: Optional[str] = None
    save_period: int = 0
    stop_on_extinction: bool = True

    # Lever 1: Scale-invariant physics & gentle sparse mutation
    mutation_mode: str = "sparse_gaussian"  # "sparse_gaussian" | "legacy_uniform"
    mutation_rate: float = 0.20             # per-gene prob in sparse_gaussian
    mutation_sigma: float = 0.08            # Gaussian std in sparse_gaussian
    productivity_heritability: float = 0.85 # parental inheritance weight (0..1)
    use_overlap_cache: bool = True

    # Lever 2: Causal coalition color & founder schism
    color_visible: bool = True              # False zeroes same_color input (BT-001 ablation)
    color_adopt_prob: float = 1.0           # prob gift receiver adopts giver's color
    color_cooldown: int = 5                 # min rounds before another gift can flip a banner (0 disables)
    color_inertia: float = 1.5              # hysteresis multiplier over own-team support (0.0 disables)
    fresh_schism_color: bool = True         # founder betraying own color gets fresh distinct RGB
    color_similarity_mode: str = "exact"    # "exact" (1.0 same banner, 0.0 distinct) | "legacy_rgb"
    birth_color_mode: str = "random_parent" # "random_parent" (unbiased 50/50) | "majority_parent"

    # Lever 3: Sign-free genome & learnable bias
    free_genome_bounds: bool = False        # True relaxes all 23 inputs to [-1, 1]

    # Lever 4: Parameterized combat, upkeep & trade payoffs
    loot_efficiency: float = 0.75           # fraction of steal_1 gained by attacker (0 = scorched earth)
    attack_cost: float = 2.0                # attacker vitality spent per raid
    retaliation_rate: float = 0.25          # defender counter-damage fraction if defender survives
    immediate_conquest: bool = True         # attacker claims vacated tile right away on kill
    recover_before_upkeep: bool = True      # True lets members eat stored cargo before upkeep death check
    trade_synergy: float = 1.15             # multiplier on cargo received via offer (>= 1.0)
    max_trade_synergy_volume: float = 40.0  # per-giver/round cargo volume eligible for synergy bonus (<=0 disables cap)
    max_trade_targets: int = 6              # max neighbors a creature can gift food to per round (<=0 disables cap)
    granary_cap: float = 100.0              # safe food storage threshold before perishable surplus spoils
    cargo_spoilage_rate: float = 0.15       # fraction of food above granary_cap that spoils each round (0 disables)

    # Lever 5: Spatial ecology, seasons & organic initial conditions
    terrain_preset: str = "flat"            # "flat" | "oases" | "mountain_split" | "archipelago" | "gradient"
    seasonal_amplitude: float = 0.0         # harvest modulation amplitude (0..0.45)
    season_period: int = 24                 # rounds per seasonal cycle
    init_relation_mode: str = "zero"        # "zero" (organic blank slate) | "legacy_random" (U[-500,1000])
    init_demographics_mode: str = "balanced" # "balanced" (young healthy adults) | "legacy_wide" (age 10..99)

    # Lever 6: Clean learning mode split
    learning_mode: Optional[str] = None     # None -> "baldwin" if enable_learning else "none"; else "none"|"baldwin"|"lamarckian"
    strip_global_context: bool = True       # remove global island entropy leaks from local adaptive learning
    learning_heuristics: bool = False       # False = pure reward-gradient learning; True = legacy strategy-profile/adaptive-scale overlay
    learning_reward_mode: str = "myopic"    # "myopic" (A-02 default) | "kin_inclusive" | "multi_round"
    learning_rate: float = 0.05             # within-lifetime reward-gradient step size
    learning_trace_decay: float = 0.65      # eligibility-trace decay when learning_reward_mode == "multi_round"

    # Lever 7: Controlled experimental probes (opt-in; None/False preserves exact A-02 defaults)
    static_clear_prob: Optional[float] = None  # Fixed Bernoulli(p) passage control for Q-01 percolation
    init_clear_bias: Optional[float] = None    # Uniform founder clear-bias init for Q-01 hysteresis tests
    monomorphic_init: bool = False             # True clones founder 0 genome across all founders (Q-03)

    # Minimal island. Keep the v2 storage layout and explicit legacy presets reproducible.
    direct_memory_only: bool = False  # omit reach counts, third-party overlap and recent duplicate cues
    adjacent_reproduction: bool = False  # allow immediate neighbors even without a travel permit
    color_schisms: bool = True  # when off, attacks never reassign a banner
    shuffle_neighbor_permissions: bool = False  # experimental control, direct neighbors only

    PRESET_NAMES: ClassVar[Tuple[str, ...]] = PRESET_NAMES
    PRESET_METADATA: ClassVar[Dict[str, Dict[str, str]]] = PRESET_METADATA

    def inactive_input_indices(self) -> Tuple[int, ...]:
        """Inactive positions in Member._DECISION_INPUT_NAMES for this ruleset."""
        hidden = (4, 9, 10, 11, 12, 19, 20) if self.direct_memory_only else ()
        return hidden if self.color_visible else hidden + (21,)

    def resolved_learning_mode(self) -> str:
        """Resolve effective learning mode: 'none', 'baldwin', or 'lamarckian'."""
        if self.learning_mode is None:
            return "baldwin" if self.enable_learning else "none"
        mode = str(self.learning_mode).strip().lower()
        if mode not in VALID_LEARNING_MODES:
            raise ValueError(
                f"Unknown learning_mode: {self.learning_mode!r}. "
                f"Valid modes: {', '.join(VALID_LEARNING_MODES)}"
            )
        return mode

    def to_laws_dict(self, default_parameter_influence: float = 0.01) -> Dict[str, Any]:
        """Export live-tunable World Laws in wire-protocol format."""
        p_inf = (
            float(default_parameter_influence)
            if self.parameter_influence is None
            else float(self.parameter_influence)
        )
        return {
            "direct_memory_only": self.direct_memory_only,
            "adjacent_reproduction": self.adjacent_reproduction,
            "color_schisms": self.color_schisms,
            "color_visible": bool(self.color_visible),
            "loot_efficiency": float(self.loot_efficiency),
            "attack_cost": float(self.attack_cost),
            "retaliation_rate": float(self.retaliation_rate),
            "trade_synergy": float(self.trade_synergy),
            "parameter_influence": p_inf,
            "mutation_sigma": float(self.mutation_sigma),
            "color_adopt_prob": float(self.color_adopt_prob),
            "color_cooldown": int(self.color_cooldown),
            "color_inertia": float(self.color_inertia),
            "learning_mode": self.resolved_learning_mode(),
            "learning_heuristics": bool(self.learning_heuristics),
            "free_genome_bounds": bool(self.free_genome_bounds),
            "seasonal_amplitude": float(self.seasonal_amplitude),
            "decision_threshold": float(self.decision_threshold),
            "immediate_conquest": bool(self.immediate_conquest),
            "recover_before_upkeep": bool(self.recover_before_upkeep),
            "fresh_schism_color": bool(self.fresh_schism_color),
            "color_similarity_mode": str(self.color_similarity_mode),
            "birth_color_mode": str(self.birth_color_mode),
        }

    @classmethod
    def preset(cls, name: str, **overrides: Any) -> "SimulationConfig":
        """Construct a SimulationConfig from a named world-law preset with optional overrides."""
        key = str(name).strip().lower()
        if key not in _PRESET_KWARGS:
            raise ValueError(
                f"Unknown preset: {name!r}. Valid presets: {', '.join(PRESET_NAMES)}"
            )
        kwargs: Dict[str, Any] = dict(_PRESET_KWARGS[key])
        kwargs.update(overrides)
        return cls(**kwargs)


__all__ = [
    "DEFAULT_PRESET",
    "PRESET_METADATA",
    "PRESET_NAMES",
    "SimulationConfig",
    "VALID_BIRTH_COLOR_MODES",
    "VALID_COLOR_SIMILARITY_MODES",
    "VALID_INIT_DEMOGRAPHICS_MODES",
    "VALID_INIT_RELATION_MODES",
    "VALID_LEARNING_MODES",
    "VALID_LEARNING_REWARD_MODES",
    "VALID_MUTATION_MODES",
    "VALID_TERRAIN_PRESETS",
]
