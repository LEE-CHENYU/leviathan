"""Parametric-gene evolutionary member (non-LLM programmatic decision model)."""

from __future__ import annotations

from collections import deque
import logging
import math
from typing import TYPE_CHECKING, Any, Deque, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

from shared.member import IslandMemberBase, colored

if TYPE_CHECKING:
    from evolutionary.config import SimulationConfig
    from evolutionary.island import Island


ARCHETYPES: Tuple[str, ...] = (
    "raider",
    "trader",
    "parochial_altruist",
    "trojan_betrayer",
    "builder",
)

# Canonical neutral-encounter reference inputs (length 23) for personality propensity bars
_PERSONALITY_REF_INPUTS = np.array(
    [
        0.70, 0.60, 0.50, 0.40, 0.50,   # self state (5)
        0.70, 0.60, 0.50, 0.40, 0.50,   # obj state (5)
        0.30, 0.30, 0.20,               # overlaps (3)
        0.15, 0.10, 0.20, 0.15, 0.10, 0.10,  # pairwise relations (6)
        0.15, 0.10,                     # recent help/harm (2)
        0.30,                           # same_color
        1.00,                           # bias
    ],
    dtype=float,
)


def _sigmoid(x: float) -> float:
    clamped = max(-30.0, min(30.0, float(x)))
    return 1.0 / (1.0 + math.exp(-clamped))


class Member(IslandMemberBase):
    """Non-LLM evolutionary agent whose decisions are linear inner products over gene vectors.

    By default (`enable_learning=False`), decisions use pure evolutionary parameters:
        score = dot(parameter_dict[decision_name], normalized_inputs)
        action = score > threshold

    Parameters evolve across generations via reproduction (`born` + sparse Gaussian or
    legacy uniform mutation) and culturally via resource/land offers (`parameter_absorb`
    + coalition color propagation). Setting `learning_mode` to `"baldwin"` or `"lamarckian"`
    activates within-lifetime reward-gradient updates and strategy-profile switching.
    """

    # Production (classic evolutionary balance)
    _MIN_PRODUCTIVITY = 15
    _MAX_PRODUCTIVITY = 20
    _PRODUCE_ELASTICITY = 0.5
    _STD_LAND = 4
    _MAX_VITALITY = 100

    # Decision function defaults (pure programmatic inner product, no LLM)
    _CARGO_SCALE = 0.02
    _RELATION_SCALES = [0.01, 0.01, 0.25]
    _MAX_NEIGHBOR = 4
    _DECISION_BACKEND = "inner product"

    # Initial state
    _INIT_MIN_VIT, _INIT_MAX_VIT = 10, 90
    _INIT_MIN_CARGO, _INIT_MAX_CARGO = 0, 100
    _INIT_MIN_AGE, _INIT_MAX_AGE = 10, 99
    _CHILD_VITALITY = 50

    # Consumption & aging
    _CONSUMPTION_BASE = 15
    _MAX_AGE = _INIT_MAX_AGE
    _COMSUMPTION_CLIMBING_AGE = int(0.5 * _MAX_AGE)

    # Action magnitudes
    _MIN_STRENGTH, _MAX_STRENGTH = 0.1, 0.3
    _MIN_STEAL, _MAX_STEAL = 0.1, 0.3
    _MIN_OFFER_PERCENTAGE, _MAX_OFFER_PERCENTAGE = 0.1, 0.3
    _MIN_OFFER = 5

    # Reproduction & cultural transmission
    _MIN_REPRODUCE_AGE = int(0.18 * _MAX_AGE)
    _PARAMETER_FLUCTUATION = 0.4
    _LAND_HERITAGE = int(np.ceil(_STD_LAND / 2))
    _PARAMETER_INFLUENCE = 0.01

    # Opt-in within-lifetime adaptive learning parameters
    _MEMORY_WINDOW = 8
    _INTERACTION_DECAY = 0.9
    _LEARNING_RATE = 0.05
    _REWARD_SCALE = 50.0
    _REWARD_WEIGHTS = (1.0, 0.35, 2.0)  # vitality, cargo, land
    _DECISION_SCALE_RANGE = (0.6, 1.4)
    _TARGET_SCALE_RANGE = (0.7, 1.3)
    _RELATION_SCORE_SCALE = 50.0
    _ACTION_MEMORY_DECAY = 0.85
    _ACTION_DIVERSITY_WEIGHT = 0.12
    _ACTION_DIVERSITY_CLAMP = (0.9, 1.1)
    _ACTION_EFFICACY_DECAY = 0.85
    _ACTION_EFFICACY_WEIGHT = 0.12
    _ACTION_EFFICACY_CLAMP = (0.85, 1.15)
    _POPULATION_DIVERSITY_WEIGHT = 0.08
    _POPULATION_DIVERSITY_CLAMP = (0.9, 1.1)
    _STRATEGY_PROFILES = {
        "aggressive": {"attack": 1.2, "offer": 0.85, "reproduce": 0.9, "clear": 1.1, "offer_land": 0.85},
        "cooperative": {"attack": 0.85, "offer": 1.2, "reproduce": 1.05, "clear": 1.0, "offer_land": 1.15},
        "expansionist": {"attack": 1.0, "offer": 0.9, "reproduce": 0.9, "clear": 1.25, "offer_land": 0.85},
        "builder": {"attack": 0.9, "offer": 1.1, "reproduce": 1.2, "clear": 1.1, "offer_land": 1.0},
    }
    _PROFILE_SCORE_DECAY = 0.9
    _PROFILE_REWARD_WEIGHT = 0.8
    _PROFILE_SWITCH_RATE = 0.12
    _PROFILE_SWITCH_RATE_CAP = 0.3
    _PROFILE_MIN_TENURE = 3
    _PROFILE_TEMPERATURE = 0.7
    _PROFILE_DIVERSITY_WEIGHT = 0.35
    _PROFILE_DOMINANCE_SWITCH_BOOST = 0.4
    _PROFILE_RARITY_SWITCH_REDUCTION = 0.25
    _PROFILE_NEGATIVE_THRESHOLD = -0.05
    _PROFILE_POSITIVE_THRESHOLD = 0.08

    # Decision input features (23 normalized inputs per action gene vector)
    _DECISION_INPUT_NAMES: List[str] = [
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
        "recent_help_received",
        "recent_harm_received",
        "same_color",
        "bias",
    ]
    _DECISION_NAMES: List[str] = [
        "attack",
        "offer",
        "reproduce",
        "clear",
        "offer_land",
    ]
    _parameter_name_dict: Dict[str, List[str]] = {}
    for _decision_key in _DECISION_NAMES:
        _names: List[str] = []
        for _input_name in _DECISION_INPUT_NAMES:
            _names.append(f"{_decision_key}_{_input_name}")
        _parameter_name_dict[_decision_key] = _names
    del _decision_key, _input_name, _names

    # Gene parameter bounds [min, max] per decision type (shape: 23 x 2)
    _INITIAL_PARAMETER: Dict[str, np.ndarray] = {
        "attack": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [-1, 1],
            [0, 0], [-1, 0], [0, 1], [0, 0], [-1, 0],
            [-1, 0], [-1, 1], [-1, 1],
            [0, 1], [0, 0], [-1, 0], [0, 0], [-1, 0], [0, 0],
            [-1, 0], [0, 1],
            [-1, 1], [-1, 1],
        ], dtype=float),
        "offer": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [-1, 0], [-1, 0], [-1, 0], [0, 0], [-1, 0],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [0, 0], [0, 1], [0, 0], [0, 1], [0, 0],
            [0, 1], [-1, 0],
            [-1, 1], [-1, 1],
        ], dtype=float),
        "reproduce": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [-1, 0], [0, 1], [0, 1], [0, 1], [0, 1],
            [0, 1], [-1, 0],
            [-1, 1], [-1, 1],
        ], dtype=float),
        "clear": np.array([
            [0, 0], [0, 0], [0, 0], [0, 0], [0, 0],
            [0, 0], [0, 0], [0, 0], [0, 0], [0, 0],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [-1, 0], [0, 1], [0, 1], [0, 1], [0, 1],
            [0, 1], [-1, 0],
            [-1, 1], [-1, 1],
        ], dtype=float),
        "offer_land": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [-1, 0], [-1, 0], [-1, 0], [0, 0], [-1, 0],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [0, 0], [0, 1], [0, 0], [0, 1], [0, 0],
            [0, 1], [-1, 0],
            [-1, 1], [-1, 1],
        ], dtype=float),
    }
    _FREE_PARAMETER_BOUNDS: np.ndarray = np.tile(
        np.array([[-1.0, 1.0]], dtype=float),
        (len(_DECISION_INPUT_NAMES), 1),
    )
    # Legacy spelling alias for backwards compatibility with notebooks
    _INITIAL_PRAMETER = _INITIAL_PARAMETER

    @classmethod
    def _inherited_parameter_w_fluctuation(
        cls,
        parameter_1: float,
        parameter_2: float,
        min_range: float,
        max_range: float,
        rng: np.random.Generator,
    ) -> float:
        new_parameter = rng.uniform(min_range, max_range)
        new_parameter += (
            ((parameter_1 + parameter_2) / 2.0 - (min_range + max_range) / 2.0)
            * rng.uniform(0, cls._PARAMETER_FLUCTUATION)
        )
        return float(np.clip(new_parameter, min_range, max_range))

    @classmethod
    def _inherited_productivity_heritable(
        cls,
        parameter_1: float,
        parameter_2: float,
        min_range: float,
        max_range: float,
        rng: np.random.Generator,
        *,
        heritability: float = 0.85,
        mutation_sigma: float = 0.08,
    ) -> float:
        h = float(np.clip(heritability, 0.0, 1.0))
        parental_mid = 0.5 * (float(parameter_1) + float(parameter_2))
        prior_draw = float(rng.uniform(min_range, max_range))
        noise_std = max(0.0, float(mutation_sigma)) * (max_range - min_range) * 0.5
        noise = float(rng.normal(0.0, noise_std)) if noise_std > 0.0 else 0.0
        val = h * parental_mid + (1.0 - h) * prior_draw + noise
        return float(np.clip(val, min_range, max_range))

    @classmethod
    def born(
        cls,
        parent_1: "Member",
        parent_2: "Member",
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator,
        enable_learning: Optional[bool] = None,
        *,
        config: Optional["SimulationConfig"] = None,
        learning_mode: Optional[str] = None,
    ) -> "Member":
        if learning_mode is not None:
            resolved_mode = str(learning_mode).strip().lower()
        elif config is not None:
            resolved_mode = config.resolved_learning_mode()
        elif enable_learning is not None:
            resolved_mode = "baldwin" if enable_learning else "none"
        else:
            resolved_mode = "baldwin" if parent_1.enable_learning else "none"

        use_learning = resolved_mode != "none"
        use_heuristics = (
            bool(config.learning_heuristics)
            if config is not None
            else bool(getattr(parent_1, "use_learning_heuristics", False))
        )
        use_free_bounds = (
            bool(config.free_genome_bounds)
            if config is not None
            else bool(parent_1.free_genome_bounds)
        )
        lr = (
            float(config.learning_rate)
            if config is not None
            else float(getattr(parent_1, "learning_rate", cls._LEARNING_RATE))
        )

        child = cls(
            name,
            id,
            surviver_id,
            rng,
            enable_learning=use_learning,
            free_genome_bounds=use_free_bounds,
            use_learning_heuristics=use_heuristics,
            learning_rate=lr,
        )
        child._display_config = config
        child.parent_ids = [int(parent_1.id), int(parent_2.id)]
        child.generation = max(parent_1.generation, parent_2.generation) + 1
        child.founder_id = (
            int(parent_1.founder_id)
            if float(rng.uniform(0.0, 1.0)) < 0.5
            else int(parent_2.founder_id)
        )
        parent_1.children_ids.append(int(child.id))
        parent_2.children_ids.append(int(child.id))

        mutation_mode = config.mutation_mode if config is not None else "sparse_gaussian"
        mutation_rate = float(config.mutation_rate) if config is not None else 0.20
        mutation_sigma = float(config.mutation_sigma) if config is not None else 0.08
        prod_heritability = float(config.productivity_heritability) if config is not None else 0.85

        if mutation_mode == "legacy_uniform":
            child.productivity = cls._inherited_parameter_w_fluctuation(
                parent_1.productivity,
                parent_2.productivity,
                cls._MIN_PRODUCTIVITY,
                cls._MAX_PRODUCTIVITY,
                rng,
            )
        else:
            child.productivity = cls._inherited_productivity_heritable(
                parent_1.productivity,
                parent_2.productivity,
                cls._MIN_PRODUCTIVITY,
                cls._MAX_PRODUCTIVITY,
                rng,
                heritability=prod_heritability,
                mutation_sigma=mutation_sigma,
            )

        # In Baldwin mode, offspring inherit ONLY innate_params (learned_params never leak).
        # In Lamarckian mode, offspring inherit live parameter_dict (including learned weights).
        use_innate = resolved_mode == "baldwin"
        child.parameter_absorb(
            [parent_1, parent_2],
            fluctuation_amplitude=cls._PARAMETER_FLUCTUATION,
            mutation_mode=mutation_mode,
            mutation_rate=mutation_rate,
            mutation_sigma=mutation_sigma,
            use_innate=use_innate,
        )
        child.vitality = 0.0
        child.cargo = 0.0
        child.age = 0
        return child

    def __init__(
        self,
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator,
        enable_learning: bool = False,
        free_genome_bounds: bool = False,
        *,
        use_learning_heuristics: bool = False,
        init_demographics_mode: str = "balanced",
        learning_rate: Optional[float] = None,
    ) -> None:
        super().__init__(
            name,
            id,
            surviver_id,
            rng,
            init_demographics_mode=init_demographics_mode,
        )
        cls = type(self)

        # Lineage, coalition, and ecology tracking
        self.parent_ids: List[int] = []
        self.children_ids: List[int] = []
        self.generation: int = 0
        self.founder_id: int = int(id)
        self.coalition_id: int = int(id)
        self.last_color_change_round: int = -999
        self._schism_blocked_coalitions: Dict[int, int] = {}
        self.avg_tile_fertility: float = 1.0
        self.free_genome_bounds: bool = bool(free_genome_bounds)
        self.last_decisions: Dict[str, Dict[str, Any]] = {}
        self.death_record: Optional[Dict[str, Any]] = None
        self.round_history: Deque[Dict[str, Any]] = deque(maxlen=40)

        # Evolutionary gene vectors: innate genome + zero-initialized within-lifetime delta
        n_inputs = len(cls._DECISION_INPUT_NAMES)
        self.innate_params: Dict[str, np.ndarray] = {}
        self.learned_params: Dict[str, np.ndarray] = {}
        self.parameter_dict: Dict[str, np.ndarray] = {}
        for des_name in cls._DECISION_NAMES:
            para_range = self.get_parameter_bounds(des_name)
            vec = (
                self._rng.uniform(0, 1, size=n_inputs)
                * (para_range[:, 1] - para_range[:, 0])
                + para_range[:, 0]
            )
            self.innate_params[des_name] = vec.copy()
            self.learned_params[des_name] = np.zeros(n_inputs, dtype=float)
            self.parameter_dict[des_name] = vec.copy()

        # Optional within-lifetime adaptive learning state.
        # Pure reward-gradient learning (`use_learning_heuristics=False`) never consumes
        # extra RNG draws or injects strategy-profile / adaptive-scale multipliers at birth.
        self.enable_learning: bool = bool(enable_learning)
        self.use_learning_heuristics: bool = bool(use_learning_heuristics)
        self.learning_rate: float = (
            cls._LEARNING_RATE if learning_rate is None else float(learning_rate)
        )
        self._learning_traces: Dict[str, np.ndarray] = {}
        self.strategy_profile: Optional[str] = (
            str(self._rng.choice(list(cls._STRATEGY_PROFILES.keys())))
            if (self.enable_learning and self.use_learning_heuristics)
            else None
        )
        self.strategy_state: Dict[str, object] = {
            "decision_scale": {},
            "adaptive_scale": {name: 1.0 for name in cls._DECISION_NAMES},
            "recent_rewards": deque(maxlen=cls._MEMORY_WINDOW),
            "recent_vitality": deque(maxlen=cls._MEMORY_WINDOW),
            "recent_cargo": deque(maxlen=cls._MEMORY_WINDOW),
            "recent_land": deque(maxlen=cls._MEMORY_WINDOW),
            "reward_baseline": 0.0,
            "profile_scale_applied": False,
            "profile_scores": {name: 0.0 for name in cls._STRATEGY_PROFILES},
            "profile_tenure": 0,
            "action_memory": {name: 0.0 for name in cls._DECISION_NAMES},
            "action_efficacy": {name: 0.0 for name in cls._DECISION_NAMES},
        }
        if self.enable_learning and self.use_learning_heuristics:
            self._apply_profile_scaling()

    # ── Ecology & production overrides ───────────────────────────────────────

    @property
    def overall_productivity(self) -> float:
        """Total cargo yield from owned land, modulated by average tile fertility."""
        cls = type(self)
        if self.land_num <= 0:
            return 0.0
        return float(
            self.productivity
            * ((self.land_num / cls._STD_LAND) ** cls._PRODUCE_ELASTICITY)
            * float(self.avg_tile_fertility)
        )

    def produce(self, season_multiplier: float = 1.0) -> float:
        """Produce cargo based on current land holdings, tile fertility, and season."""
        yield_amount = float(self.overall_productivity) * float(season_multiplier)
        self.cargo += yield_amount
        return yield_amount

    def spoil_surplus(self, safe_cap: float = 100.0, rate: float = 0.15) -> float:
        """Perishable surplus food above granary capacity decays gently each round."""
        r = float(rate)
        if r <= 0.0:
            return 0.0
        cap = max(0.0, float(safe_cap))
        excess = float(self.cargo) - cap
        if excess <= 0.0:
            return 0.0
        lost = excess * min(1.0, r)
        self.cargo = max(cap, float(self.cargo) - lost)
        return float(lost)

    # ── Gene utilities & bounds ──────────────────────────────────────────────

    def get_parameter_bounds(
        self,
        decision_name: str,
        free_bounds: Optional[bool] = None,
    ) -> np.ndarray:
        cls = type(self)
        use_free = self.free_genome_bounds if free_bounds is None else bool(free_bounds)
        if use_free:
            return cls._FREE_PARAMETER_BOUNDS
        return cls._INITIAL_PARAMETER[decision_name]

    def _clip_parameters(
        self,
        decision_name: str,
        params: np.ndarray,
        free_bounds: Optional[bool] = None,
    ) -> np.ndarray:
        ranges = self.get_parameter_bounds(decision_name, free_bounds=free_bounds)
        return np.minimum(np.maximum(params, ranges[:, 0]), ranges[:, 1])

    def _ensure_vector_length(
        self,
        store: Dict[str, np.ndarray],
        decision_name: str,
        *,
        clip: bool = True,
    ) -> np.ndarray:
        target_len = len(type(self)._DECISION_INPUT_NAMES)
        params = store.get(decision_name)
        if params is None:
            params = np.zeros(target_len, dtype=float)
            store[decision_name] = params
            return params
        current_len = params.shape[0]
        if current_len == target_len:
            return params
        if current_len < target_len:
            pad = np.zeros(target_len - current_len, dtype=float)
            params = np.concatenate([params, pad])
        else:
            params = params[:target_len]
        if clip:
            params = self._clip_parameters(decision_name, params)
        store[decision_name] = params
        return params

    def _ensure_parameter_length(
        self,
        decision_name: str,
        source: str = "effective",
    ) -> np.ndarray:
        if source == "innate":
            if not hasattr(self, "innate_params"):
                self.innate_params = {k: v.copy() for k, v in self.parameter_dict.items()}
            return self._ensure_vector_length(self.innate_params, decision_name, clip=True)
        if source == "learned":
            if not hasattr(self, "learned_params"):
                n_in = len(type(self)._DECISION_INPUT_NAMES)
                self.learned_params = {k: np.zeros(n_in, dtype=float) for k in type(self)._DECISION_NAMES}
            return self._ensure_vector_length(self.learned_params, decision_name, clip=False)
        return self._ensure_vector_length(self.parameter_dict, decision_name, clip=True)

    def sync_parameter_dict(self) -> None:
        """Synchronize live working `parameter_dict` from `innate_params` + `learned_params`."""
        for key in type(self)._DECISION_NAMES:
            innate = self._ensure_parameter_length(key, source="innate")
            if self.enable_learning:
                learned = self._ensure_parameter_length(key, source="learned")
                eff = self._clip_parameters(key, innate + learned)
                self.learned_params[key] = eff - innate
                self.parameter_dict[key] = eff
            else:
                self.parameter_dict[key] = self._clip_parameters(key, innate.copy())

    @property
    def concat_param_dict(self) -> Dict[str, Dict[str, float]]:
        return {
            key: dict(zip(self._DECISION_INPUT_NAMES, values))
            for key, values in self.parameter_dict.items()
        }

    def genome_vector(self) -> np.ndarray:
        """Flatten all decision gene vectors into a single 1D numpy vector."""
        return np.concatenate(
            [self._ensure_parameter_length(name) for name in type(self)._DECISION_NAMES]
        )

    def personality_bars(self) -> Dict[str, float]:
        """Return 5 normalized 0..1 plain-English personality propensities."""
        mapping = (
            ("aggression", "attack"),
            ("generosity", "offer"),
            ("open_borders", "clear"),
            ("land_sharing", "offer_land"),
            ("family", "reproduce"),
        )
        ref = _PERSONALITY_REF_INPUTS
        cfg = getattr(self, "_display_config", None)
        if cfg is not None and cfg.direct_memory_only:
            ref = ref.copy()
            ref[list(cfg.inactive_input_indices())] = 0.0
        out: Dict[str, float] = {}
        for label, decision_name in mapping:
            vec = self._ensure_parameter_length(decision_name)
            raw_score = float(np.dot(vec, ref))
            out[label] = round(_sigmoid(raw_score / 1.5), 4)
        return out

    def gene_archetype_rgb(self) -> Tuple[int, int, int]:
        """Map (attack, offer, clear) propensities smoothly to (R, G, B) in 0..255."""
        bars = self.personality_bars()
        r = int(np.clip(round(bars["aggression"] * 255.0), 0, 255))
        g = int(np.clip(round(bars["generosity"] * 255.0), 0, 255))
        b = int(np.clip(round(bars["open_borders"] * 255.0), 0, 255))
        return (r, g, b)

    def parameter_absorb(
        self,
        contributor_list: Sequence["Member"] = (),
        weight_list: Sequence[float] = (),
        fluctuation_amplitude: float = 0.0,
        *,
        mutation_mode: str = "legacy_uniform",
        mutation_rate: float = 0.20,
        mutation_sigma: float = 0.08,
        use_innate: bool = False,
    ) -> None:
        """Set gene vectors to a weighted average of contributors, with optional mutation noise."""
        contr_num = len(contributor_list)
        if contr_num == 0:
            return
        weights = (
            np.ones(contr_num, dtype=float) / contr_num
            if len(weight_list) == 0
            else np.asarray(weight_list, dtype=float)
        )
        src = "innate" if use_innate else "effective"

        new_dict: Dict[str, np.ndarray] = {
            key: contributor_list[0]._ensure_parameter_length(key, source=src).copy() * weights[0]
            for key in type(self)._DECISION_NAMES
        }
        for idx in range(1, contr_num):
            contributor = contributor_list[idx]
            for key in new_dict.keys():
                new_dict[key] += contributor._ensure_parameter_length(key, source=src) * weights[idx]

        if fluctuation_amplitude > 0.0:
            for key in new_dict.keys():
                if mutation_mode == "sparse_gaussian":
                    if mutation_rate > 0.0 and mutation_sigma > 0.0:
                        mask = self._rng.uniform(0.0, 1.0, size=new_dict[key].size) < float(mutation_rate)
                        noise = self._rng.normal(0.0, float(mutation_sigma), size=new_dict[key].size)
                        new_dict[key] = new_dict[key] + np.where(mask, noise, 0.0)
                else:
                    new_dict[key] += self._rng.uniform(
                        -fluctuation_amplitude,
                        +fluctuation_amplitude,
                        size=new_dict[key].size,
                    )

        for key in new_dict.keys():
            new_dict[key] = self._clip_parameters(key, new_dict[key])

        self.innate_params = {k: v.copy() for k, v in new_dict.items()}
        if self.enable_learning:
            self.sync_parameter_dict()
        else:
            self.parameter_dict = {k: v.copy() for k, v in new_dict.items()}

    # ── Programmatic inner-product decision engine ───────────────────────────

    def _fast_decision_inputs_and_score(
        self,
        decision_name: str,
        object: Optional["Member"],
        island: "Island",
    ) -> Tuple[float, np.ndarray, Tuple[float, ...]]:
        """Fast scalar evaluation of the 23 decision inputs and inner product."""
        cls = type(self)
        inv_max_prod = 1.0 / cls._MAX_PRODUCTIVITY
        inv_max_vit = 1.0 / cls._MAX_VITALITY
        cargo_scale = cls._CARGO_SCALE
        inv_max_age = 1.0 / cls._MAX_AGE
        inv_max_nb = 1.0 / cls._MAX_NEIGHBOR
        tanh = math.tanh

        cfg = getattr(island, "config", None)
        direct = cfg is not None and cfg.direct_memory_only
        v0 = self.overall_productivity * inv_max_prod
        v1 = self.vitality * inv_max_vit
        v2 = tanh(self.cargo * cargo_scale)
        v3 = self.age * inv_max_age
        v4 = 0.0 if direct else tanh(len(self.current_clear_list) * inv_max_nb)

        if object is None:
            vals = (
                v0, v1, v2, v3, v4,
                0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 0.0, 0.0, 0.0,
                0.0, 0.0,
                0.0, 1.0,
            )
            w = self._effective_parameters(decision_name, island, None)
            score = (
                float(w[0]) * v0 + float(w[1]) * v1 + float(w[2]) * v2
                + float(w[3]) * v3 + float(w[4]) * v4 + float(w[22])
            )
            return score, w, vals

        assert self is not object, "决策函数中主体和对象不能相同"

        v5 = object.overall_productivity * inv_max_prod
        v6 = object.vitality * inv_max_vit
        v7 = tanh(object.cargo * cargo_scale)
        v8 = object.age * inv_max_age
        v9 = 0.0 if direct else tanh(len(object.current_clear_list) * inv_max_nb)

        pi = self.surviver_id
        oi = object.surviver_id
        cache = getattr(island, "_overlap_cache", None)
        rel_dict = island.relationship_dict
        if direct:
            v10 = v11 = v12 = 0.0
        elif (
            cache is not None
            and pi is not None
            and oi is not None
            and pi != oi
            and len(cache) == 3
        ):
            m_v = cache.get("victim")
            m_b = cache.get("benefit")
            m_l = cache.get("benefit_land")
            if (
                m_v is not None
                and m_b is not None
                and m_l is not None
                and pi < m_v.shape[0]
                and oi < m_v.shape[1]
            ):
                v10 = float(m_v[pi, oi])
                v11 = float(m_b[pi, oi])
                v12 = float(m_l[pi, oi])
            else:
                v10, v11, v12 = island._overlap_of_relations(self, object)
        else:
            v10, v11, v12 = island._overlap_of_relations(self, object)

        if pi is not None and oi is not None and len(rel_dict) == 3:
            s0, s1, s2 = cls._RELATION_SCALES
            r_v = rel_dict["victim"]
            r_b = rel_dict["benefit"]
            r_l = rel_dict["benefit_land"]
            v13 = tanh(float(r_v[pi, oi]) * s0)
            v14 = tanh(float(r_v[oi, pi]) * s0)
            v15 = tanh(float(r_b[pi, oi]) * s1)
            v16 = tanh(float(r_b[oi, pi]) * s1)
            v17 = tanh(float(r_l[pi, oi]) * s2)
            v18 = tanh(float(r_l[oi, pi]) * s2)
        else:
            rels = island._relations_w_normalize(self, object)
            v13, v14, v15, v16, v17, v18 = (
                float(rels[0]), float(rels[1]), float(rels[2]),
                float(rels[3]), float(rels[4]), float(rels[5]),
            )

        if direct:
            v19 = v20 = 0.0
        else:
            oid = object.id
            mem = self.interaction_memory
            recent_help = mem["benefit_received"].get(oid, 0.0) + 2.0 * mem["land_received"].get(oid, 0.0)
            recent_harm = mem["attack_received"].get(oid, 0.0)
            inv_rel_scale = 1.0 / cls._RELATION_SCORE_SCALE
            v19 = tanh(recent_help * inv_rel_scale)
            v20 = tanh(recent_harm * inv_rel_scale)

        if cfg is None or cfg.color_visible:
            c1 = self._current_color
            c2 = object._current_color
            dr = float(c1[0]) - float(c2[0])
            dg = float(c1[1]) - float(c2[1])
            db = float(c1[2]) - float(c2[2])
            if abs(dr) <= 1e-5 and abs(dg) <= 1e-5 and abs(db) <= 1e-5:
                v21 = 1.0
            elif cfg is not None and getattr(cfg, "color_similarity_mode", "exact") == "legacy_rgb":
                sc = 1.0 - math.sqrt(dr * dr + dg * dg + db * db) / 441.6729559
                v21 = sc if sc > 0.0 else 0.0
            else:
                v21 = 0.0
        else:
            v21 = 0.0

        vals = (
            v0, v1, v2, v3, v4,
            v5, v6, v7, v8, v9,
            v10, v11, v12,
            v13, v14, v15, v16, v17, v18,
            v19, v20,
            v21, 1.0,
        )

        if not (self.enable_learning and getattr(self, "use_learning_heuristics", False)):
            w = self.parameter_dict.get(decision_name)
            if w is None or w.shape[0] != 23:
                w = self._ensure_parameter_length(decision_name)
        else:
            w = self._effective_parameters(decision_name, island, object)

        wl = w.tolist()
        score = (
            wl[0] * v0 + wl[1] * v1 + wl[2] * v2 + wl[3] * v3 + wl[4] * v4
            + wl[5] * v5 + wl[6] * v6 + wl[7] * v7 + wl[8] * v8 + wl[9] * v9
            + wl[10] * v10 + wl[11] * v11 + wl[12] * v12
            + wl[13] * v13 + wl[14] * v14 + wl[15] * v15 + wl[16] * v16 + wl[17] * v17 + wl[18] * v18
            + wl[19] * v19 + wl[20] * v20
            + wl[21] * v21 + wl[22]
        )
        return score, w, vals

    def _build_decision_input_vector(
        self,
        object: Optional["Member"],
        island: "Island",
    ) -> np.ndarray:
        """Build the 23-element normalized decision input vector."""
        _, _, vals = self._fast_decision_inputs_and_score("attack", object, island)
        return np.array(vals, dtype=float)

    def _generate_decision_inputs(
        self,
        object: Optional["Member"],
        island: "Island",
    ) -> Dict[str, float]:
        _, _, vals = self._fast_decision_inputs_and_score("attack", object, island)
        return dict(zip(type(self)._DECISION_INPUT_NAMES, vals))

    def _effective_parameters(
        self,
        decision_name: str,
        island: "Island",
        other: Optional["Member"] = None,
    ) -> np.ndarray:
        base = self._ensure_parameter_length(decision_name)
        if not (self.enable_learning and getattr(self, "use_learning_heuristics", False)):
            return base

        cls = type(self)
        profile_scale_applied = self.strategy_state.get("profile_scale_applied")
        if profile_scale_applied is None:
            profile_scale_applied = True
        decision_scale = (
            1.0
            if profile_scale_applied
            else self.strategy_state.get("decision_scale", {}).get(decision_name, 1.0)
        )
        scale = (
            decision_scale
            * self.strategy_state["adaptive_scale"].get(decision_name, 1.0)
            * self._target_scale(decision_name, other)
        )
        scale = float(np.clip(scale, *cls._DECISION_SCALE_RANGE))
        return self._clip_parameters(decision_name, base * scale)

    def _evaluate_decision(
        self,
        decision_name: str,
        object: Optional["Member"],
        island: "Island",
        *,
        compute_contributions: bool = True,
    ) -> Tuple[float, np.ndarray, np.ndarray, Optional[np.ndarray]]:
        if object is None and decision_name != "clear":
            raise ValueError("决策需要目标成员，除非是clear动作。")
        score, effective_params, vals = self._fast_decision_inputs_and_score(
            decision_name, object, island
        )
        input_vector = np.array(vals, dtype=float)
        contributions = (effective_params * input_vector) if compute_contributions else None

        if (
            getattr(island, "learning_mode", "none") != "none"
            and hasattr(island, "_record_decision_input")
        ):
            target_key = int(object.id) if object is not None else -1
            island._record_decision_input(self.id, decision_name, target_key, input_vector)

        return score, input_vector, effective_params, contributions

    def decision_score(
        self,
        decision_name: str,
        object: Optional["Member"],
        island: "Island",
    ) -> float:
        """Compute the raw inner-product decision score for (decision_name, object)."""
        if object is None and decision_name != "clear":
            raise ValueError("决策需要目标成员，除非是clear动作。")
        score, _, vals = self._fast_decision_inputs_and_score(decision_name, object, island)
        if (
            getattr(island, "learning_mode", "none") != "none"
            and hasattr(island, "_record_decision_input")
        ):
            target_key = int(object.id) if object is not None else -1
            island._record_decision_input(
                self.id, decision_name, target_key, np.array(vals, dtype=float)
            )
        return score

    def decision(
        self,
        decision_name: str,
        object: Optional["Member"],
        island: "Island",
        threshold: Optional[float] = None,
        backend: Optional[str] = None,
        logger=None,
    ) -> bool:
        """Evaluate a programmatic inner-product decision against threshold."""
        chosen_backend = self._DECISION_BACKEND if backend is None else backend
        if chosen_backend != "inner product":
            raise ValueError(
                f"Evolutionary Member only supports programmatic 'inner product' backend, got: {chosen_backend!r}"
            )

        if object is None and decision_name != "clear":
            raise ValueError("决策需要目标成员，除非是clear动作。")

        if threshold is None:
            threshold = float(getattr(island, "decision_threshold", 1.0))

        score, effective_params, vals = self._fast_decision_inputs_and_score(
            decision_name, object, island
        )
        result = bool(score > threshold)

        if (
            getattr(island, "learning_mode", "none") != "none"
            and hasattr(island, "_record_decision_input")
        ):
            target_key = int(object.id) if object is not None else -1
            island._record_decision_input(
                self.id, decision_name, target_key, np.array(vals, dtype=float)
            )

        cur_round = int(getattr(island, "current_round", 0))
        prev = self.last_decisions.get(decision_name)
        if prev is None or prev.get("round") != cur_round:
            should_store = True
        elif result:
            should_store = (not prev.get("fired", False)) or (score >= prev.get("score", -1e9))
        else:
            should_store = (not prev.get("fired", False)) and (score > prev.get("score", -1e9))

        if should_store:
            wl = effective_params.tolist()
            self.last_decisions[decision_name] = {
                "round": cur_round,
                "target_id": int(object.id) if object is not None else None,
                "score": float(score),
                "threshold": float(threshold),
                "fired": bool(result),
                "inputs": list(vals),
                "weights": wl,
                "contributions": [w * v for w, v in zip(wl, vals)],
            }

        if logger is not None and logger.isEnabledFor(logging.DEBUG):
            neg = "" if result else "不"
            logger.debug(
                f"{self}{neg}决定对{object}：{decision_name} (score={score:.3f}, threshold={threshold:.3f})"
            )
        return result

    # ── Opt-in within-lifetime adaptive learning ─────────────────────────────

    def _apply_profile_scaling(self) -> None:
        cls = type(self)
        profile = cls._STRATEGY_PROFILES.get(self.strategy_profile)
        if not profile:
            profile = {name: 1.0 for name in cls._DECISION_NAMES}
        self.strategy_state["decision_scale"] = profile.copy()
        self.strategy_state["profile_scale_applied"] = False

    def update_round_memory(
        self,
        delta_vitality: float,
        delta_cargo: float,
        delta_land: float,
        island_context: Optional[Dict[str, float]] = None,
        action_counts: Optional[Dict[str, float]] = None,
    ) -> float:
        cls = type(self)
        recent_rewards = self.strategy_state["recent_rewards"]
        baseline = float(np.mean(recent_rewards)) if len(recent_rewards) > 0 else 0.0
        self.strategy_state["reward_baseline"] = baseline
        reward = (
            delta_vitality * cls._REWARD_WEIGHTS[0]
            + delta_cargo * cls._REWARD_WEIGHTS[1]
            + delta_land * cls._REWARD_WEIGHTS[2]
        )
        scaled_reward = float(np.tanh(reward / cls._REWARD_SCALE))
        self.strategy_state["recent_rewards"].append(scaled_reward)
        self.strategy_state["recent_vitality"].append(delta_vitality)
        self.strategy_state["recent_cargo"].append(delta_cargo)
        self.strategy_state["recent_land"].append(delta_land)
        if action_counts is not None:
            self.update_action_efficacy(action_counts, scaled_reward)
        if self.enable_learning and getattr(self, "use_learning_heuristics", False):
            self._update_adaptive_scales(island_context)
            self.update_profile_preferences(scaled_reward, island_context)
        return scaled_reward

    def update_action_memory(self, action_counts: Dict[str, float]) -> None:
        cls = type(self)
        action_memory = self.strategy_state.get("action_memory")
        if not action_memory:
            return
        for key in action_memory.keys():
            action_memory[key] *= cls._ACTION_MEMORY_DECAY
        for action, count in action_counts.items():
            if action in action_memory:
                action_memory[action] += float(count)

    def update_action_efficacy(self, action_counts: Dict[str, float], reward: float) -> None:
        cls = type(self)
        efficacy = self.strategy_state.get("action_efficacy")
        if not efficacy:
            return
        for key in efficacy.keys():
            efficacy[key] *= cls._ACTION_EFFICACY_DECAY
        for action, count in action_counts.items():
            if action not in efficacy:
                continue
            participation = min(1.0, float(count))
            efficacy[action] += (1.0 - cls._ACTION_EFFICACY_DECAY) * reward * participation

    def _update_adaptive_scales(self, island_context: Optional[Dict[str, float]] = None) -> None:
        cls = type(self)
        scales = {name: 1.0 for name in cls._DECISION_NAMES}

        if self.vitality < 0.4 * cls._MAX_VITALITY or self.cargo < cls._MIN_OFFER:
            scales["attack"] *= 1.15
            scales["clear"] *= 1.1
            scales["offer"] *= 0.9
            scales["offer_land"] *= 0.9

        land_goal = cls._LAND_HERITAGE + 1
        if self.land_num < land_goal:
            scales["clear"] *= 1.2
            scales["offer_land"] *= 0.85
            scales["reproduce"] *= 0.9
        else:
            scales["offer_land"] *= 1.05
            if self.is_qualified_to_reproduce and self.cargo > cls._MIN_OFFER:
                scales["reproduce"] *= 1.1

        if len(self.strategy_state["recent_rewards"]) > 0:
            avg_reward = float(np.mean(self.strategy_state["recent_rewards"]))
            if avg_reward < -0.05:
                scales["attack"] *= 1.1
                scales["clear"] *= 1.05
                scales["offer"] *= 0.9
            elif avg_reward > 0.05:
                scales["offer"] *= 1.05
                scales["reproduce"] *= 1.05

        if island_context:
            if island_context.get("attack_rate", 0) > 0.5:
                scales["offer"] *= 1.05
                scales["attack"] *= 1.05
            if island_context.get("land_scarcity", 0) > 0.7:
                scales["clear"] *= 1.1
                scales["offer_land"] *= 0.9
            resource_pressure = island_context.get("resource_pressure", 0.0)
            if resource_pressure > 0.2:
                scales["offer"] *= 1.05
                scales["clear"] *= 1.05
                scales["attack"] *= 0.95
                scales["offer_land"] *= 0.95
            elif resource_pressure < -0.2:
                scales["reproduce"] *= 1.05
                scales["offer_land"] *= 1.05

        action_memory = self.strategy_state.get("action_memory")
        if action_memory:
            total = float(sum(action_memory.values()))
            if total > 0:
                expected = 1.0 / len(action_memory)
                for action_name, count in action_memory.items():
                    if action_name == "reproduce" and not self.is_qualified_to_reproduce:
                        continue
                    if action_name == "offer_land" and self.land_num <= 0:
                        continue
                    share = count / total
                    diversity_bias = (expected - share) / max(expected, 1e-6)
                    adjust = float(np.clip(1.0 + cls._ACTION_DIVERSITY_WEIGHT * diversity_bias, *cls._ACTION_DIVERSITY_CLAMP))
                    scales[action_name] *= adjust

        if island_context:
            population_shares = island_context.get("action_shares")
            population_entropy = island_context.get("action_entropy")
            if isinstance(population_shares, dict) and population_shares:
                expected = 1.0 / len(population_shares)
                diversity_pressure = (
                    1.0 - float(population_entropy) if population_entropy is not None else 1.0
                )
                diversity_weight = cls._POPULATION_DIVERSITY_WEIGHT * float(np.clip(diversity_pressure, 0.0, 1.0))
                if diversity_weight > 0:
                    for action_name, share in population_shares.items():
                        if action_name == "reproduce" and not self.is_qualified_to_reproduce:
                            continue
                        if action_name == "offer_land" and self.land_num <= 0:
                            continue
                        profile_scale = self.strategy_state.get("decision_scale", {}).get(action_name, 1.0)
                        profile_weight = 1.0 / max(0.5, float(profile_scale))
                        diversity_bias = (expected - float(share)) / max(expected, 1e-6)
                        adjust = float(
                            np.clip(1.0 + diversity_weight * diversity_bias * profile_weight, *cls._POPULATION_DIVERSITY_CLAMP)
                        )
                        scales[action_name] *= adjust

        action_efficacy = self.strategy_state.get("action_efficacy")
        if action_efficacy:
            for action_name, value in action_efficacy.items():
                if action_name == "reproduce" and not self.is_qualified_to_reproduce:
                    continue
                if action_name == "offer_land" and self.land_num <= 0:
                    continue
                adjust = float(np.clip(1.0 + cls._ACTION_EFFICACY_WEIGHT * float(value), *cls._ACTION_EFFICACY_CLAMP))
                scales[action_name] *= adjust

        for key, value in scales.items():
            scales[key] = float(np.clip(value, *cls._DECISION_SCALE_RANGE))
        self.strategy_state["adaptive_scale"] = scales

    def _ensure_profile_state(self) -> None:
        cls = type(self)
        state = self.strategy_state
        if not state.get("profile_scores"):
            state["profile_scores"] = {name: 0.0 for name in cls._STRATEGY_PROFILES}
        if "profile_tenure" not in state:
            state["profile_tenure"] = 0

    def update_profile_preferences(
        self,
        reward: float,
        island_context: Optional[Dict[str, float]] = None,
    ) -> None:
        cls = type(self)
        self._ensure_profile_state()
        state = self.strategy_state
        scores = state["profile_scores"]

        for key in list(scores.keys()):
            scores[key] *= cls._PROFILE_SCORE_DECAY
        if self.strategy_profile is not None:
            scores[self.strategy_profile] = scores.get(self.strategy_profile, 0.0) + (
                cls._PROFILE_REWARD_WEIGHT * reward
            )

        state["profile_tenure"] = int(state.get("profile_tenure", 0)) + 1
        if state["profile_tenure"] < cls._PROFILE_MIN_TENURE:
            return

        switch_prob = cls._PROFILE_SWITCH_RATE
        if reward < cls._PROFILE_NEGATIVE_THRESHOLD:
            switch_prob *= 1.5
        elif reward > cls._PROFILE_POSITIVE_THRESHOLD:
            switch_prob *= 0.6

        if island_context:
            profile_shares = island_context.get("profile_shares")
            if isinstance(profile_shares, dict) and profile_shares and self.strategy_profile is not None:
                expected = 1.0 / len(profile_shares)
                current_share = float(profile_shares.get(self.strategy_profile, 0.0))
                if current_share > expected:
                    dominance = (current_share - expected) / max(expected, 1e-6)
                    switch_prob *= 1.0 + cls._PROFILE_DOMINANCE_SWITCH_BOOST * dominance
                elif current_share < expected:
                    rarity = (expected - current_share) / max(expected, 1e-6)
                    switch_prob *= max(0.0, 1.0 - cls._PROFILE_RARITY_SWITCH_REDUCTION * rarity)

        switch_prob = float(np.clip(switch_prob, 0.0, cls._PROFILE_SWITCH_RATE_CAP))
        if self._rng.uniform(0, 1) > switch_prob:
            return

        profiles = list(cls._STRATEGY_PROFILES.keys())
        logits = np.array([scores.get(name, 0.0) for name in profiles], dtype=float)
        if island_context:
            profile_shares = island_context.get("profile_shares")
            profile_entropy = island_context.get("profile_entropy")
            if isinstance(profile_shares, dict) and profile_shares:
                expected = 1.0 / len(profile_shares)
                diversity_weight = cls._PROFILE_DIVERSITY_WEIGHT
                if profile_entropy is not None:
                    diversity_weight *= float(np.clip(1.0 - profile_entropy, 0.0, 1.0))
                for idx, name in enumerate(profiles):
                    share = float(profile_shares.get(name, 0.0))
                    rarity = (expected - share) / max(expected, 1e-6)
                    logits[idx] += diversity_weight * rarity

        logits = logits - np.max(logits)
        temperature = max(cls._PROFILE_TEMPERATURE, 1e-6)
        weights = np.exp(logits / temperature)
        total = float(np.sum(weights))
        probs = np.ones(len(profiles)) / len(profiles) if total <= 0 else weights / total

        new_profile = str(self._rng.choice(profiles, p=probs))
        if new_profile != self.strategy_profile:
            self.strategy_profile = new_profile
            self._apply_profile_scaling()
            state["profile_tenure"] = 0

    def _interaction_alignment(self, other: "Member") -> float:
        cls = type(self)
        benefit = (
            self.interaction_memory["benefit_received"].get(other.id, 0.0)
            + 2.0 * self.interaction_memory["land_received"].get(other.id, 0.0)
        )
        harm = self.interaction_memory["attack_received"].get(other.id, 0.0)
        base_score = float(np.tanh((benefit - harm) / cls._RELATION_SCORE_SCALE))
        color_score = (
            0.2 if np.linalg.norm(np.array(self._current_color) - np.array(other._current_color)) < 30 else 0.0
        )
        return base_score + color_score

    def _target_scale(self, decision_name: str, other: Optional["Member"]) -> float:
        if other is None:
            return 1.0
        alignment = self._interaction_alignment(other)
        if decision_name == "attack":
            scale = 1.0 - 0.3 * alignment
        elif decision_name in ("offer", "offer_land", "reproduce", "clear"):
            scale = 1.0 + 0.3 * alignment
        else:
            scale = 1.0
        return float(np.clip(scale, *type(self)._TARGET_SCALE_RANGE))

    def apply_reward_update(
        self,
        decision_name: str,
        input_vector: Sequence[float],
        reward: float,
    ) -> None:
        """Update within-lifetime `learned_params` (keeping `innate_params` strictly intact)."""
        if not self.enable_learning:
            return
        cls = type(self)
        innate = self._ensure_parameter_length(decision_name, source="innate")
        learned = self._ensure_parameter_length(decision_name, source="learned")
        baseline = float(self.strategy_state.get("reward_baseline", 0.0))
        advantage = float(reward) - baseline
        lr = float(getattr(self, "learning_rate", cls._LEARNING_RATE))
        update = lr * advantage * np.asarray(input_vector, dtype=float)
        new_eff = self._clip_parameters(decision_name, innate + learned + update)
        self.learned_params[decision_name] = new_eff - innate
        self.parameter_dict[decision_name] = new_eff

    # ── Serialization ────────────────────────────────────────────────────────

    def save_to_row(self) -> pd.DataFrame:
        info_df = super().save_to_row()
        info_df["generation"] = [self.generation]
        info_df["founder_id"] = [self.founder_id]
        info_df["coalition_id"] = [self.coalition_id]
        cls = type(self)
        for key in cls._DECISION_NAMES:
            paras = self._ensure_parameter_length(key)
            parameters = pd.DataFrame(
                dict(zip(cls._parameter_name_dict[key], paras.reshape(-1, 1))),
                index=[self.id],
            )
            info_df = pd.concat([info_df, parameters], axis=1)
        return info_df


def make_archetype_params(
    kind: str,
    rng: Optional[np.random.Generator] = None,
    *,
    free_genome_bounds: bool = True,
) -> Dict[str, np.ndarray]:
    """Generate a 5x23 parameter dict for a curated behavioral archetype.

    Supported kinds: 'raider', 'trader', 'parochial_altruist', 'trojan_betrayer', 'builder'.
    """
    archetype = str(kind).strip().lower()
    if archetype not in ARCHETYPES:
        raise ValueError(
            f"Unknown archetype: {kind!r}. Valid archetypes: {', '.join(ARCHETYPES)}"
        )

    idx = {name: i for i, name in enumerate(Member._DECISION_INPUT_NAMES)}
    n_in = len(Member._DECISION_INPUT_NAMES)
    params: Dict[str, np.ndarray] = {
        action: np.zeros(n_in, dtype=float) for action in Member._DECISION_NAMES
    }

    def _set(action: str, **weights: float) -> None:
        vec = params[action]
        for feat, val in weights.items():
            vec[idx[feat]] = float(val)

    if archetype == "raider":
        _set(
            "attack",
            self_vitality=0.80,
            self_cargo=0.25,
            obj_vitality=-0.70,
            obj_cargo=0.85,
            victim_passive=0.65,
            recent_harm_received=0.60,
            same_color=-0.20,
            bias=0.85,
        )
        _set("offer", self_cargo=0.10, benefit_passive=0.15, bias=-0.85)
        _set("clear", benefit_passive=0.20, victim_passive=-0.70, bias=-0.45)
        _set("offer_land", bias=-0.85)
        _set("reproduce", self_vitality=0.55, self_cargo=0.55, same_color=0.30, bias=0.35)

    elif archetype == "trader":
        _set("attack", victim_passive=0.35, benefit_passive=-0.85, same_color=-0.65, bias=-0.80)
        _set(
            "offer",
            self_productivity=0.45,
            self_vitality=0.45,
            self_cargo=0.80,
            obj_cargo=-0.45,
            benefit_overlap=0.55,
            benefit_passive=0.75,
            recent_help_received=0.75,
            same_color=0.35,
            bias=0.80,
        )
        _set(
            "clear",
            benefit_overlap=0.65,
            benefit_passive=0.75,
            benefit_active=0.60,
            recent_help_received=0.65,
            victim_passive=-0.50,
            same_color=0.50,
            bias=0.85,
        )
        _set("offer_land", self_cargo=0.35, benefit_passive=0.55, same_color=0.30, bias=0.20)
        _set("reproduce", self_vitality=0.55, self_cargo=0.55, benefit_passive=0.65, bias=0.50)

    elif archetype == "parochial_altruist":
        _set(
            "attack",
            self_vitality=0.55,
            obj_cargo=0.50,
            obj_vitality=-0.45,
            victim_passive=0.80,
            recent_harm_received=0.70,
            same_color=-0.95,
            bias=0.50,
        )
        _set(
            "offer",
            self_cargo=0.65,
            self_vitality=0.45,
            benefit_passive=0.55,
            recent_help_received=0.50,
            same_color=0.95,
            bias=0.20,
        )
        _set(
            "clear",
            benefit_overlap=0.55,
            benefit_passive=0.60,
            victim_passive=-0.80,
            same_color=0.95,
            bias=-0.10,
        )
        _set("offer_land", benefit_passive=0.45, same_color=0.85, bias=-0.20)
        _set("reproduce", self_vitality=0.55, self_cargo=0.55, same_color=0.85, bias=0.30)

    elif archetype == "trojan_betrayer":
        _set(
            "attack",
            self_vitality=0.60,
            obj_cargo=0.75,
            benefit_passive=0.50,
            same_color=0.85,
            bias=0.70,
        )
        _set("offer", same_color=0.20, bias=-0.55)
        _set("clear", benefit_passive=0.45, same_color=0.70, bias=0.40)
        _set("offer_land", bias=-0.85)
        _set("reproduce", self_vitality=0.50, self_cargo=0.50, bias=0.35)

    elif archetype == "builder":
        _set("attack", victim_passive=0.75, recent_harm_received=0.65, same_color=-0.60, bias=-0.65)
        _set("offer", self_cargo=0.60, self_vitality=0.40, benefit_passive=0.45, same_color=0.50, bias=0.30)
        _set("clear", benefit_passive=0.60, benefit_overlap=0.50, same_color=0.60, victim_passive=-0.60, bias=0.35)
        _set("offer_land", self_cargo=0.40, same_color=0.50, bias=0.25)
        _set(
            "reproduce",
            self_productivity=0.65,
            self_vitality=0.75,
            self_cargo=0.75,
            obj_productivity=0.55,
            obj_vitality=0.55,
            same_color=0.45,
            bias=0.85,
        )

    if rng is not None:
        for action in Member._DECISION_NAMES:
            params[action] = params[action] + rng.normal(0.0, 0.025, size=n_in)

    for action in Member._DECISION_NAMES:
        bounds = (
            Member._FREE_PARAMETER_BOUNDS
            if free_genome_bounds
            else Member._INITIAL_PARAMETER[action]
        )
        params[action] = np.clip(params[action], bounds[:, 0], bounds[:, 1])

    return params


__all__ = ["ARCHETYPES", "Member", "colored", "make_archetype_params"]
