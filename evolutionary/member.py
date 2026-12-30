"""Parametric-gene evolutionary member (non-LLM programmatic decision model)."""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence

import numpy as np
import pandas as pd

from shared.member import IslandMemberBase, colored

if TYPE_CHECKING:
    from evolutionary.island import Island


class Member(IslandMemberBase):
    """Non-LLM evolutionary agent whose decisions are linear inner products over gene vectors.

    By default (`enable_learning=False`), decisions use pure evolutionary parameters:
        score = dot(parameter_dict[decision_name], normalized_inputs)
        action = score > threshold

    Parameters evolve across generations via reproduction (`born` + mutation) and
    culturally via resource/land offers (`parameter_absorb` + color propagation).
    Setting `enable_learning=True` activates within-lifetime reward-gradient updates
    and strategy-profile switching.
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

    # Decision input features (21 normalized inputs per action gene vector)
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

    # Gene parameter bounds [min, max] per decision type (shape: 21 x 2)
    _INITIAL_PARAMETER: Dict[str, np.ndarray] = {
        "attack": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [-1, 1],
            [0, 0], [-1, 0], [0, 1], [0, 0], [-1, 0],
            [-1, 0], [-1, 1], [-1, 1],
            [0, 1], [0, 0], [-1, 0], [0, 0], [-1, 0], [0, 0],
            [-1, 0], [0, 1],
        ], dtype=float),
        "offer": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [-1, 0], [-1, 0], [-1, 0], [0, 0], [-1, 0],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [0, 0], [0, 1], [0, 0], [0, 1], [0, 0],
            [0, 1], [-1, 0],
        ], dtype=float),
        "reproduce": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [-1, 0], [0, 1], [0, 1], [0, 1], [0, 1],
            [0, 1], [-1, 0],
        ], dtype=float),
        "clear": np.array([
            [0, 0], [0, 0], [0, 0], [0, 0], [0, 0],
            [0, 0], [0, 0], [0, 0], [0, 0], [0, 0],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [-1, 0], [0, 1], [0, 1], [0, 1], [0, 1],
            [0, 1], [-1, 0],
        ], dtype=float),
        "offer_land": np.array([
            [0, 1], [0, 1], [0, 1], [0, 0], [0, 1],
            [-1, 0], [-1, 0], [-1, 0], [0, 0], [-1, 0],
            [0, 1], [0, 1], [0, 1],
            [-1, 0], [0, 0], [0, 1], [0, 0], [0, 1], [0, 0],
            [0, 1], [-1, 0],
        ], dtype=float),
    }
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
    def born(
        cls,
        parent_1: "Member",
        parent_2: "Member",
        name: str,
        id: int,
        surviver_id: int,
        rng: np.random.Generator,
        enable_learning: Optional[bool] = None,
    ) -> "Member":
        use_learning = parent_1.enable_learning if enable_learning is None else bool(enable_learning)
        child = cls(name, id, surviver_id, rng, enable_learning=use_learning)
        child.parent_ids = [int(parent_1.id), int(parent_2.id)]
        child.generation = max(parent_1.generation, parent_2.generation) + 1
        parent_1.children_ids.append(int(child.id))
        parent_2.children_ids.append(int(child.id))

        child.productivity = cls._inherited_parameter_w_fluctuation(
            parent_1.productivity,
            parent_2.productivity,
            cls._MIN_PRODUCTIVITY,
            cls._MAX_PRODUCTIVITY,
            rng,
        )
        child.parameter_absorb(
            [parent_1, parent_2],
            fluctuation_amplitude=cls._PARAMETER_FLUCTUATION,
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
    ) -> None:
        super().__init__(name, id, surviver_id, rng)
        cls = type(self)

        # Lineage tracking
        self.parent_ids: List[int] = []
        self.children_ids: List[int] = []
        self.generation: int = 0

        # Evolutionary gene vectors
        self.parameter_dict: Dict[str, np.ndarray] = {}
        for des_name in cls._DECISION_NAMES:
            para_range = cls._INITIAL_PARAMETER[des_name]
            self.parameter_dict[des_name] = (
                self._rng.uniform(0, 1, size=len(cls._DECISION_INPUT_NAMES))
                * (para_range[:, 1] - para_range[:, 0])
                + para_range[:, 0]
            )

        # Optional within-lifetime adaptive learning state
        self.enable_learning: bool = bool(enable_learning)
        self.strategy_profile: Optional[str] = (
            str(self._rng.choice(list(cls._STRATEGY_PROFILES.keys())))
            if self.enable_learning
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
        if self.enable_learning:
            self._apply_profile_scaling()

    # ── Gene utilities ───────────────────────────────────────────────────────

    def _clip_parameters(self, decision_name: str, params: np.ndarray) -> np.ndarray:
        ranges = type(self)._INITIAL_PARAMETER[decision_name]
        return np.minimum(np.maximum(params, ranges[:, 0]), ranges[:, 1])

    def _ensure_parameter_length(self, decision_name: str) -> np.ndarray:
        params = self.parameter_dict[decision_name]
        target_len = len(type(self)._DECISION_INPUT_NAMES)
        current_len = params.shape[0]
        if current_len == target_len:
            return params
        if current_len < target_len:
            pad = np.zeros(target_len - current_len, dtype=float)
            params = np.concatenate([params, pad])
        else:
            params = params[:target_len]
        params = self._clip_parameters(decision_name, params)
        self.parameter_dict[decision_name] = params
        return params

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

    def parameter_absorb(
        self,
        contributor_list: Sequence["Member"] = (),
        weight_list: Sequence[float] = (),
        fluctuation_amplitude: float = 0.0,
    ) -> None:
        """Set gene vectors to a weighted average of contributors, with optional mutation noise."""
        contr_num = len(contributor_list)
        if contr_num == 0:
            return
        weights = np.ones(contr_num) / contr_num if len(weight_list) == 0 else np.asarray(weight_list, dtype=float)

        new_dict: Dict[str, np.ndarray] = {
            key: contributor_list[0]._ensure_parameter_length(key).copy() * weights[0]
            for key in contributor_list[0].parameter_dict.keys()
        }
        for idx in range(1, contr_num):
            contributor = contributor_list[idx]
            for key in new_dict.keys():
                new_dict[key] += contributor._ensure_parameter_length(key) * weights[idx]

        if fluctuation_amplitude > 0:
            for key in new_dict.keys():
                new_dict[key] += self._rng.uniform(
                    -fluctuation_amplitude,
                    +fluctuation_amplitude,
                    size=new_dict[key].size,
                )
                new_dict[key] = self._clip_parameters(key, new_dict[key])

        self.parameter_dict = new_dict

    # ── Programmatic inner-product decision engine ───────────────────────────

    def _generate_decision_inputs(
        self,
        object: Optional["Member"],
        island: "Island",
    ) -> Dict[str, float]:
        cls = type(self)
        input_dict: Dict[str, float] = {
            "self_productivity": self.overall_productivity / cls._MAX_PRODUCTIVITY,
            "self_vitality": self.vitality / cls._MAX_VITALITY,
            "self_cargo": float(np.tanh(self.cargo * cls._CARGO_SCALE)),
            "self_age": self.age / cls._MAX_AGE,
            "self_neighbor": len(self.current_clear_list) / cls._MAX_NEIGHBOR,
        }

        if object is None:
            for name in cls._DECISION_INPUT_NAMES[5:]:
                input_dict[name] = 0.0
            return input_dict

        assert self is not object, "决策函数中主体和对象不能相同"

        input_dict["obj_productivity"] = object.overall_productivity / cls._MAX_PRODUCTIVITY
        input_dict["obj_vitality"] = object.vitality / cls._MAX_VITALITY
        input_dict["obj_cargo"] = float(np.tanh(object.cargo * cls._CARGO_SCALE))
        input_dict["obj_age"] = object.age / cls._MAX_AGE
        input_dict["obj_neighbor"] = len(object.current_clear_list) / cls._MAX_NEIGHBOR

        (
            input_dict["victim_overlap"],
            input_dict["benefit_overlap"],
            input_dict["benefit_land_overlap"],
        ) = island._overlap_of_relations(self, object)

        (
            input_dict["victim_passive"],
            input_dict["victim_active"],
            input_dict["benefit_passive"],
            input_dict["benefit_active"],
            input_dict["benefit_land_passive"],
            input_dict["benefit_land_active"],
        ) = island._relations_w_normalize(self, object)

        recent_help = (
            self.interaction_memory["benefit_received"].get(object.id, 0.0)
            + 2.0 * self.interaction_memory["land_received"].get(object.id, 0.0)
        )
        recent_harm = self.interaction_memory["attack_received"].get(object.id, 0.0)
        input_dict["recent_help_received"] = float(np.tanh(recent_help / cls._RELATION_SCORE_SCALE))
        input_dict["recent_harm_received"] = float(np.tanh(recent_harm / cls._RELATION_SCORE_SCALE))
        return input_dict

    def _effective_parameters(
        self,
        decision_name: str,
        island: "Island",
        other: Optional["Member"] = None,
    ) -> np.ndarray:
        base = self._ensure_parameter_length(decision_name)
        if not self.enable_learning:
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

    def decision_score(
        self,
        decision_name: str,
        object: Optional["Member"],
        island: "Island",
    ) -> float:
        """Compute the raw inner-product decision score for (decision_name, object)."""
        if object is None and decision_name != "clear":
            raise ValueError("决策需要目标成员，除非是clear动作。")
        input_dict = self._generate_decision_inputs(object, island)
        input_vector = np.array(
            [input_dict[para_name] for para_name in type(self)._DECISION_INPUT_NAMES],
            dtype=float,
        )
        effective_params = self._effective_parameters(decision_name, island, object)
        return float(np.dot(effective_params, input_vector))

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

        if threshold is None:
            threshold = float(getattr(island, "decision_threshold", 1.0))

        score = self.decision_score(decision_name, object, island)
        result = bool(score > threshold)

        if logger is not None:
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
        if self.enable_learning:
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

    def apply_reward_update(self, decision_name: str, input_vector: Sequence[float], reward: float) -> None:
        if not self.enable_learning:
            return
        cls = type(self)
        params = self._ensure_parameter_length(decision_name)
        baseline = float(self.strategy_state.get("reward_baseline", 0.0))
        advantage = reward - baseline
        update = cls._LEARNING_RATE * advantage * np.asarray(input_vector, dtype=float)
        self.parameter_dict[decision_name] = self._clip_parameters(decision_name, params + update)

    # ── Serialization ────────────────────────────────────────────────────────

    def save_to_row(self) -> pd.DataFrame:
        info_df = super().save_to_row()
        info_df["generation"] = [self.generation]
        cls = type(self)
        for key, paras in self.parameter_dict.items():
            parameters = pd.DataFrame(
                dict(zip(cls._parameter_name_dict[key], paras.reshape(-1, 1))),
                index=[self.id],
            )
            info_df = pd.concat([info_df, parameters], axis=1)
        return info_df


__all__ = ["Member", "colored"]
