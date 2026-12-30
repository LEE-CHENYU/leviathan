"""Spatial parametric-gene evolutionary Leviathan Island (non-LLM)."""

from __future__ import annotations

from collections import Counter, defaultdict
import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np

from evolutionary.land import Land
from evolutionary.member import Member
from shared.island import GridIslandBase
from shared.metrics import compute_gini


def _requirement_for_reproduction(member_1: Member, member_2: Member) -> bool:
    return (
        (member_1.vitality + member_1.cargo + member_2.vitality + member_2.cargo)
        >= Island._REPRODUCE_REQUIREMENT
        and member_1.is_qualified_to_reproduce
        and member_2.is_qualified_to_reproduce
    )


def _requirement_for_offer(member_1: Member, member_2: Member) -> bool:
    return member_1.cargo * Member._MIN_OFFER_PERCENTAGE >= Member._MIN_OFFER


def _requirement_for_offer_land(member_1: Member, member_2: Member) -> bool:
    return member_1.land_num > 1


class Island(GridIslandBase):
    """Non-LLM evolutionary game theory simulation on a 2D toroidal grid.

    Agents act solely via linear inner-product gene decisions (`Member.decision`).
    By default (`enable_learning=False`), evolution happens purely through survival,
    reproduction with mutation, and cultural parameter/color absorption on offers.
    """

    _MEMBER_CLS = Member
    _LAND_CLS = Land
    _ACTION_RECORD_KEYS = ("attack", "benefit", "benefit_land", "reproduce", "clear")

    _REPRODUCE_REQUIREMENT: float = 100
    assert _REPRODUCE_REQUIREMENT > Member._CHILD_VITALITY

    def __init__(
        self,
        init_member_number: int,
        land_shape: Tuple[int, int],
        save_path: Optional[str] = None,
        random_seed: Optional[int] = None,
        *,
        enable_learning: bool = False,
        parameter_influence: Optional[float] = None,
        decision_threshold: float = 1.0,
    ) -> None:
        self.enable_learning = bool(enable_learning)
        self.parameter_influence = (
            Member._PARAMETER_INFLUENCE if parameter_influence is None else float(parameter_influence)
        )
        self.decision_threshold = float(decision_threshold)

        super().__init__(
            init_member_number=init_member_number,
            land_shape=land_shape,
            save_path=save_path,
            random_seed=random_seed,
        )

        # Propagate learning toggle onto initial members
        if self.enable_learning:
            for member in self.init_members:
                member.enable_learning = True
                member.strategy_profile = str(
                    member._rng.choice(list(Member._STRATEGY_PROFILES.keys()))
                )
                member._apply_profile_scaling()

        # Per-round tracking (reset every round)
        self.round_action_dict: Dict[str, Dict[Tuple[int, int], float]] = {
            k: {} for k in self._ACTION_RECORD_KEYS
        }
        self.round_total_dict: Dict[str, float] = {k: 0.0 for k in self._ACTION_RECORD_KEYS}
        self.round_total_production: float = 0.0
        self.round_total_consumption: float = 0.0

        # Macro statistics & emergent-order history
        self.record_historic_ratio_list = np.array([(0.0, 0.0, 0.0, 0.0)])
        self.record_historic_ranking_list: List[Tuple[float, float, float]] = [(0.0, 0.0, 0.0)]
        self.record_payoff_matrix = np.zeros((8, 64))
        self.record_land = [self.land.owner_id]
        self.previous_vitalities: Dict[int, float] = {}
        self.vitality_diff: Dict[int, Dict[int, float]] = {}

        self.round_context: Dict[str, Any] = {}
        self._round_snapshot: Dict[int, Tuple[float, float, int]] = {
            member.id: (member.vitality, member.cargo, member.land_num)
            for member in self.current_members
        }

    # ── Target selection (programmatic inner-product decisions) ──────────────

    def _find_targets(
        self,
        member: Member,
        target_list: List[Any],
        decision_name: str,
        prob_of_action: float = 1.0,
        other_requirements: Optional[Callable[[Member, Member], bool]] = None,
        bilateral: bool = False,
        land_owner_decision: str = "",
        backend: Optional[str] = None,
    ) -> List[Member]:
        if not target_list:
            return []

        selected_target: List[Member] = []
        for tgt in target_list:
            if self._rng.uniform(0, 1) > prob_of_action:
                continue

            if isinstance(tgt, tuple):
                land_owner, obj = tgt
            elif isinstance(tgt, Member):
                obj = tgt
                land_owner = None
            else:
                raise ValueError("请在列表中输入正确的目标：成员、或（土地主人，成员）")

            if obj in selected_target or obj is member or obj.autopsy():
                continue

            if other_requirements is not None and not other_requirements(member, obj):
                continue

            if not member.decision(
                decision_name,
                obj,
                self,
                backend=backend,
                logger=self._logger,
            ):
                continue

            if bilateral:
                if not obj.decision(
                    decision_name,
                    member,
                    self,
                    backend=backend,
                    logger=self._logger,
                ):
                    continue

            if land_owner_decision and land_owner is not None:
                if not land_owner.decision(
                    land_owner_decision,
                    obj,
                    self,
                    backend=backend,
                ):
                    continue

            selected_target.append(obj)

        return list(dict.fromkeys(selected_target))

    # ── Action recording ─────────────────────────────────────────────────────

    def _record_actions(
        self,
        record_name: str,
        member_1: Member,
        member_2: Member,
        value_1: float,
        value_2: Optional[float] = None,
    ) -> None:
        super()._record_actions(record_name, member_1, member_2, value_1, value_2)
        round_dict = self.round_action_dict[record_name]
        round_dict[(member_1.id, member_2.id)] = (
            round_dict.get((member_1.id, member_2.id), 0.0) + value_1
        )
        if value_2 is not None:
            round_dict[(member_2.id, member_1.id)] = (
                round_dict.get((member_2.id, member_1.id), 0.0) + value_2
            )
            self.round_total_dict[record_name] += value_1 + value_2
        else:
            self.round_total_dict[record_name] += value_1

    def _record_single_action(
        self,
        record_name: str,
        member: Member,
        value: float = 1.0,
    ) -> None:
        key = (member.id, -1)
        for target_dict in (self.record_action_dict[record_name], self.round_action_dict[record_name]):
            target_dict[key] = target_dict.get(key, 0.0) + value
        self.record_total_dict[record_name][-1] += value
        self.round_total_dict[record_name] += value

    def _reset_round_records(self) -> None:
        for key in self.round_action_dict.keys():
            self.round_action_dict[key] = {}
        for key in self.round_total_dict.keys():
            self.round_total_dict[key] = 0.0
        self.round_total_production = 0.0
        self.round_total_consumption = 0.0

    # ── Core evolutionary simulation phases ──────────────────────────────────

    def produce(self) -> None:
        """Increase each member's cargo based on productivity and land holdings."""
        for member in self.current_members:
            produced = member.produce()
            self.record_total_production[-1] += produced
            self.round_total_production += produced

    def _attack(self, member_1: Member, member_2: Member) -> None:
        if member_1 is member_2 or member_1.autopsy() or member_2.autopsy():
            return
        if member_1 not in self.current_members or member_2 not in self.current_members:
            return

        strength_1 = member_1.strength
        steal_1 = min(member_1.steal, member_2.cargo)

        member_2.vitality -= strength_1
        member_2.cargo -= steal_1

        self.relationship_modify("victim", member_2, member_1, strength_1 + steal_1)
        self._record_actions("attack", member_1, member_2, strength_1 + steal_1)

        if member_2.autopsy():
            self.declare_dead(member_2)
            self._expand(member_1)

        # Attacking a member of the same color group breaks coalition alignment
        if np.allclose(member_1._current_color, member_2._current_color):
            member_1._current_color = member_1._color.copy()

    def fight(self, prob_to_fight: float = 1.0) -> None:
        """Execute combat decisions among reachable neighbors."""
        for member in self.shuffled_members:
            if member.autopsy() or member not in self.current_members:
                continue
            self._maintain_neighbor_list(member)
            target_list = self._convert_id_list_to_member_list(
                member.current_clear_list
                + member.current_self_blocked_list
                + member.current_neighbor_blocked_list
            )
            attack_list = self._find_targets(
                member=member,
                target_list=target_list,
                decision_name="attack",
                prob_of_action=prob_to_fight,
                other_requirements=None,
                bilateral=False,
                land_owner_decision="attack",
            )
            for target in attack_list:
                self._attack(member, target)

    def _offer(
        self,
        member_1: Member,
        member_2: Member,
        parameter_influence: bool = True,
    ) -> None:
        """Transfer cargo from member_1 to member_2; optionally propagate genes & coalition color."""
        if member_1 is member_2 or member_1.autopsy() or member_2.autopsy():
            return
        amount = member_1.offer
        if amount < 1.0:
            return

        member_2.cargo += amount
        member_1.cargo -= amount

        self.relationship_modify("benefit", member_2, member_1, amount)
        if amount > 1e-15:
            self._record_actions("benefit", member_1, member_2, amount, None)

        if parameter_influence and self.parameter_influence > 0:
            member_2.parameter_absorb(
                [member_2, member_1],
                [1.0 - self.parameter_influence, self.parameter_influence],
                0.0,
            )

        member_2._current_color = member_1._current_color.copy()

    def trade(self, prob_to_trade: float = 1.0) -> None:
        """Execute resource-offering / cultural-exchange decisions."""
        for member in self.shuffled_members:
            if member.autopsy() or member not in self.current_members:
                continue
            self._maintain_neighbor_list(member)
            trade_list = self._find_targets(
                member=member,
                target_list=self._convert_id_list_to_member_list(
                    member.current_clear_list
                    + member.current_self_blocked_list
                    + member.current_neighbor_blocked_list
                ),
                decision_name="offer",
                prob_of_action=prob_to_trade,
                other_requirements=_requirement_for_offer,
                bilateral=False,
                land_owner_decision="offer",
            )
            self._rng.shuffle(trade_list)
            for target in trade_list:
                self._offer(member, target, parameter_influence=True)

    def _expand(self, member: Member) -> None:
        """Claim an adjacent/reachable empty tile."""
        self._maintain_neighbor_list(member)
        if len(member.current_empty_loc_list) > 0:
            self._acquire_land(member, member.current_empty_loc_list[0])
            self._record_single_action("clear", member, 1.0)

    def colonize(self) -> None:
        """Each member claims one reachable empty tile if available."""
        for member in self.shuffled_members:
            if member.autopsy() or member not in self.current_members:
                continue
            self._expand(member)

    def consume(self) -> None:
        """Deduct age-dependent metabolic consumption, settle deaths, and recover from cargo."""
        for member in list(self.current_members):
            consumption = member.consume()
            self.record_total_consumption[-1] += consumption
            self.round_total_consumption += consumption
            if member.autopsy():
                self.declare_dead(member)

        for member in self.current_members:
            member.recover()

    def _offer_land(
        self,
        member_1: Member,
        member_2: Member,
        parameter_influence: bool = True,
        assigned_pos: Optional[np.ndarray] = None,
    ) -> None:
        """Transfer member_1's tile farthest from self and closest to member_2 (or assigned_pos)."""
        if member_1.land_num == 0:
            raise RuntimeError("给予土地的人应该拥有至少一块土地")
        if member_2.land_num == 0 and assigned_pos is None:
            raise RuntimeError("在没有指定位置的情况下，接受土地的人应该拥有至少一块土地")

        pos_1 = member_1.center_of_land(self.land)
        pos_2 = member_2.center_of_land(self.land) if assigned_pos is None else assigned_pos

        farthest_distance = -np.inf
        farthest_pos = member_1.owned_land[0]
        for tile in member_1.owned_land:
            dist = self.land.distance(pos_1, tile) - self.land.distance(pos_2, tile)
            if dist > farthest_distance:
                farthest_distance = dist
                farthest_pos = tile

        self._discard_land(member_1, farthest_pos)
        self._acquire_land(member_2, farthest_pos)
        self.relationship_modify("benefit_land", member_2, member_1, 1)
        self._record_actions("benefit_land", member_1, member_2, 1, None)

        if parameter_influence and self.parameter_influence > 0:
            member_2.parameter_absorb(
                [member_2, member_1],
                [1.0 - self.parameter_influence, self.parameter_influence],
                0.0,
            )

        member_2._current_color = member_1._current_color.copy()

    def land_distribute(self, prob_to_distr: float = 1.0) -> None:
        """Execute land-gifting decisions among reachable neighbors."""
        for member in self.shuffled_members:
            if member.autopsy() or member not in self.current_members:
                continue
            self._maintain_neighbor_list(member)
            distr_list = self._find_targets(
                member=member,
                target_list=self._convert_id_list_to_member_list(
                    member.current_clear_list
                    + member.current_self_blocked_list
                    + member.current_neighbor_blocked_list
                ),
                decision_name="offer_land",
                prob_of_action=prob_to_distr,
                other_requirements=_requirement_for_offer_land,
                bilateral=False,
                land_owner_decision="offer_land",
            )
            if distr_list:
                target_idx = int(self._rng.integers(0, len(distr_list)))
                self._offer_land(member, distr_list[target_idx], parameter_influence=True)

    def _bear(self, member_1: Member, member_2: Member) -> Member:
        """Create a child inheriting mutated genes, productivity, cargo, and land from both parents."""
        child_id = len(self.all_members)
        child_sur_id = self.current_member_num

        child = Member.born(
            member_1,
            member_2,
            self._NAME_LIST[child_id % len(self._NAME_LIST)],
            child_id,
            child_sur_id,
            self._rng,
            enable_learning=self.enable_learning,
        )
        self.member_list_modify(
            append=[child],
            appended_rela_columns=np.zeros((self.current_member_num, 1)),
            appended_rela_rows=np.zeros((1, self.current_member_num)),
        )

        vitality_base = float(Member._CHILD_VITALITY)
        member_1_total = member_1.cargo + member_1.vitality
        member_2_total = member_2.cargo + member_2.vitality
        total = max(1e-9, member_1_total + member_2_total)
        member_1_give = vitality_base * member_1_total / total
        member_2_give = vitality_base * member_2_total / total

        for parent, give in ((member_1, member_1_give), (member_2, member_2_give)):
            if parent.cargo >= give:
                parent.cargo -= give
            else:
                parent.vitality -= (give - parent.cargo)
                parent.cargo = 0.0

        child.vitality = vitality_base
        self.relationship_modify("benefit", child, member_1, member_1_give)
        self.relationship_modify("benefit", child, member_2, member_2_give)

        self._offer(member_1, child, parameter_influence=False)
        self._offer(member_2, child, parameter_influence=False)

        center_pos = (member_1.center_of_land(self.land) + member_2.center_of_land(self.land)) / 2
        for _ in range(Member._LAND_HERITAGE):
            if member_1.land_num > 1:
                self._offer_land(member_1, child, parameter_influence=False, assigned_pos=center_pos)
            if member_2.land_num > 1:
                self._offer_land(member_2, child, parameter_influence=False, assigned_pos=center_pos)

        child.recover()
        self._logger.info(f"\t{member_1} 和 {member_2} 生育了 {child}")
        self._record_actions("reproduce", member_1, member_2, 1, 1)
        return child

    def reproduce(self, prob_of_reproduce: float = 1.0) -> None:
        """Execute bilateral reproduction decisions among mutually cleared neighbors."""
        for member in self.shuffled_members:
            if member.autopsy() or member not in self.current_members:
                continue
            self._maintain_neighbor_list(member)
            partner_list = self._find_targets(
                member=member,
                target_list=self._convert_id_list_to_member_list(member.current_clear_list),
                decision_name="reproduce",
                prob_of_action=prob_of_reproduce,
                other_requirements=_requirement_for_reproduction,
                bilateral=True,
                land_owner_decision="",
            )
            if partner_list:
                target_idx = int(self._rng.integers(0, len(partner_list)))
                self._bear(member, partner_list[target_idx])

    # ── Emergent-order metrics & round lifecycle ─────────────────────────────

    def _compute_color_metrics(self) -> Dict[str, Any]:
        """Measure coalition consolidation from current member colors."""
        if not self.current_members:
            return {"color_groups": 0, "color_entropy": 0.0, "dominant_color_share": 0.0}
        counts = Counter(tuple(int(c) for c in m._current_color) for m in self.current_members)
        n_groups = len(counts)
        total = float(len(self.current_members))
        shares = [c / total for c in counts.values()]
        dominant = max(shares)
        if n_groups <= 1:
            entropy = 0.0
        else:
            entropy = -sum(p * math.log(p) for p in shares if p > 0) / math.log(n_groups)
        return {
            "color_groups": n_groups,
            "color_entropy": float(entropy),
            "dominant_color_share": float(dominant),
        }

    def _compute_round_context(self) -> Dict[str, Any]:
        total_land = float(np.prod(self.land.shape))
        empty_land = float(np.sum(self.land.owner == None))  # noqa: E711
        land_scarcity = 1.0 - (empty_land / total_land) if total_land > 0 else 0.0

        pop = max(1, self.current_member_num)
        attack_rate = self.round_total_dict.get("attack", 0.0) / pop
        benefit_rate = self.round_total_dict.get("benefit", 0.0) / pop
        benefit_land_rate = self.round_total_dict.get("benefit_land", 0.0) / pop

        production = self.round_total_production
        consumption = self.round_total_consumption
        resource_pressure = 0.0 if production <= 0 else (consumption - production) / production

        vitality_vals = [float(m.vitality) for m in self.current_members]
        cargo_vals = [float(m.cargo) for m in self.current_members]
        land_vals = [float(m.land_num) for m in self.current_members]
        gen_vals = [float(m.generation) for m in self.current_members]

        action_map = {
            "attack": "attack",
            "benefit": "offer",
            "benefit_land": "offer_land",
            "reproduce": "reproduce",
            "clear": "clear",
        }
        action_counts = {name: 0.0 for name in action_map.values()}
        for action_name, decision_name in action_map.items():
            action_counts[decision_name] += float(len(self.round_action_dict.get(action_name, {})))
        total_actions = float(sum(action_counts.values()))
        if total_actions > 0:
            action_shares = {name: count / total_actions for name, count in action_counts.items()}
            probs = [s for s in action_shares.values() if s > 0.0]
            entropy = -sum(p * math.log(p) for p in probs) / math.log(len(action_shares))
            dominant_share = max(action_shares.values())
        else:
            action_shares = {name: 0.0 for name in action_counts.keys()}
            entropy = 0.0
            dominant_share = 0.0

        profile_counts = {name: 0 for name in Member._STRATEGY_PROFILES}
        for member in self.current_members:
            profile = getattr(member, "strategy_profile", None)
            if profile is not None:
                profile_counts[profile] = profile_counts.get(profile, 0) + 1
        total_profiles = float(sum(profile_counts.values()))
        if total_profiles > 0:
            profile_shares = {name: count / total_profiles for name, count in profile_counts.items()}
            probs = [s for s in profile_shares.values() if s > 0.0]
            denom = math.log(len(profile_shares)) if len(profile_shares) > 1 else 0.0
            profile_entropy = -sum(p * math.log(p) for p in probs) / denom if denom > 0 else 0.0
            dominant_profile_share = max(profile_shares.values())
        else:
            profile_shares = {name: 0.0 for name in profile_counts.keys()}
            profile_entropy = 0.0
            dominant_profile_share = 0.0

        color_metrics = self._compute_color_metrics()

        return {
            "round": self.current_round,
            "population": self.current_member_num,
            "births": len(self.record_born),
            "deaths": len(self.record_death),
            "mean_generation": float(np.mean(gen_vals)) if gen_vals else 0.0,
            "max_generation": int(max(gen_vals)) if gen_vals else 0,
            "attack_total": float(self.round_total_dict.get("attack", 0.0)),
            "benefit_total": float(self.round_total_dict.get("benefit", 0.0)),
            "benefit_land_total": float(self.round_total_dict.get("benefit_land", 0.0)),
            "production_total": float(production),
            "consumption_total": float(consumption),
            "attack_rate": attack_rate,
            "benefit_rate": benefit_rate,
            "benefit_land_rate": benefit_land_rate,
            "land_scarcity": land_scarcity,
            "resource_pressure": resource_pressure,
            "avg_vitality": float(np.mean(vitality_vals)) if vitality_vals else 0.0,
            "avg_cargo": float(np.mean(cargo_vals)) if cargo_vals else 0.0,
            "vitality_std": float(np.std(vitality_vals)) if vitality_vals else 0.0,
            "cargo_std": float(np.std(cargo_vals)) if cargo_vals else 0.0,
            "land_std": float(np.std(land_vals)) if land_vals else 0.0,
            "vitality_median": float(np.median(vitality_vals)) if vitality_vals else 0.0,
            "cargo_median": float(np.median(cargo_vals)) if cargo_vals else 0.0,
            "land_median": float(np.median(land_vals)) if land_vals else 0.0,
            "gini_vitality": compute_gini(vitality_vals),
            "gini_cargo": compute_gini(cargo_vals),
            "gini_land": compute_gini(land_vals),
            "gini_wealth": compute_gini([c + l for c, l in zip(cargo_vals, land_vals)]),
            "action_shares": action_shares,
            "action_entropy": float(entropy),
            "dominant_action_share": float(dominant_share),
            "profile_shares": profile_shares,
            "profile_entropy": float(profile_entropy),
            "dominant_profile_share": float(dominant_profile_share),
            **color_metrics,
        }

    def _update_member_learning_and_memory(self) -> None:
        self.round_context = self._compute_round_context()
        rewards: Dict[int, float] = {}

        action_map = {
            "attack": "attack",
            "benefit": "offer",
            "benefit_land": "offer_land",
            "reproduce": "reproduce",
            "clear": "clear",
        }
        action_counts = {
            member.id: {name: 0.0 for name in Member._DECISION_NAMES}
            for member in self.current_members
        }
        for action_name, decision_name in action_map.items():
            for (member_1, _) in self.round_action_dict.get(action_name, {}).keys():
                if member_1 in action_counts:
                    action_counts[member_1][decision_name] += 1.0

        for member in self.current_members:
            prev = self._round_snapshot.get(member.id, (member.vitality, member.cargo, member.land_num))
            delta_vitality = member.vitality - prev[0]
            delta_cargo = member.cargo - prev[1]
            delta_land = member.land_num - prev[2]
            member.decay_interaction_memory()
            member.update_action_memory(action_counts.get(member.id, {}))
            rewards[member.id] = member.update_round_memory(
                delta_vitality,
                delta_cargo,
                delta_land,
                self.round_context,
                action_counts=action_counts.get(member.id, {}),
            )

        for (member_1, member_2), value in self.round_action_dict.get("attack", {}).items():
            self.all_members[member_1].record_interaction("attack_made", member_2, value)
            self.all_members[member_2].record_interaction("attack_received", member_1, value)

        for (member_1, member_2), value in self.round_action_dict.get("benefit", {}).items():
            self.all_members[member_1].record_interaction("benefit_given", member_2, value)
            self.all_members[member_2].record_interaction("benefit_received", member_1, value)

        for (member_1, member_2), value in self.round_action_dict.get("benefit_land", {}).items():
            self.all_members[member_1].record_interaction("land_given", member_2, value)
            self.all_members[member_2].record_interaction("land_received", member_1, value)

        for (member_1, member_2), value in self.round_action_dict.get("reproduce", {}).items():
            self.all_members[member_1].record_interaction("benefit_given", member_2, value * 0.5)
            self.all_members[member_2].record_interaction("benefit_given", member_1, value * 0.5)

        if self.enable_learning:
            def _apply_update(action_name: str, decision_name: str) -> None:
                for (member_1, member_2) in self.round_action_dict.get(action_name, {}).keys():
                    if member_1 not in rewards:
                        continue
                    actor = self.all_members[member_1]
                    if not actor.enable_learning or actor.autopsy():
                        continue
                    try:
                        target = None if member_2 == -1 else self.all_members[member_2]
                        if target is not None and target.autopsy():
                            continue
                        inputs = actor._generate_decision_inputs(target, self)
                        input_vector = [inputs[name] for name in Member._DECISION_INPUT_NAMES]
                        actor.apply_reward_update(decision_name, input_vector, rewards[member_1])
                    except Exception:
                        continue

            for action_name, decision_name in action_map.items():
                _apply_update(action_name, decision_name)

        living_ids = {m.id for m in self.current_members}
        for member in self.current_members:
            counts = action_counts.get(member.id, {})
            member.last_round_actions = {
                "expand": int(counts.get("clear", 0)),
                "attack": int(counts.get("attack", 0)),
                "offer": int(counts.get("offer", 0)),
                "offer_land": int(counts.get("offer_land", 0)),
            }
            member.last_round_attacks_made = {}
            member.last_round_attacks_received = {}
            member.last_round_offers_made = {}
            member.last_round_offers_received = {}

        for (m1, m2), val in self.round_action_dict.get("attack", {}).items():
            if m1 in living_ids:
                self.all_members[m1].last_round_attacks_made[m2] = round(float(val), 2)
            if m2 in living_ids:
                self.all_members[m2].last_round_attacks_received[m1] = round(float(val), 2)

        for (m1, m2), val in self.round_action_dict.get("benefit", {}).items():
            if m1 in living_ids:
                self.all_members[m1].last_round_offers_made[m2] = round(float(val), 2)
            if m2 in living_ids:
                self.all_members[m2].last_round_offers_received[m1] = round(float(val), 2)

        self._round_snapshot = {
            member.id: (member.vitality, member.cargo, member.land_num)
            for member in self.current_members
        }

    def new_round(self, save_file: bool = False, log_status: bool = False) -> Dict[str, Any]:
        """Finalize the current round, update memories/metrics, advance round counter & ages."""
        self._update_member_learning_and_memory()
        summary = dict(self.round_context)
        self._reset_round_records()

        if self.current_round % type(self)._RECORD_PERIOD == 0:
            if save_file and self._save_path:
                self.save_to_pickle(self._save_path + f"{self.current_round:d}.island")
            if log_status:
                self.log_status()
            self._record_init_per_period()

        self.current_round += 1
        for member in self.current_members:
            member.age += 1

        return summary

    def step(
        self,
        *,
        prob_fight: float = 1.0,
        prob_trade: float = 1.0,
        prob_land: float = 1.0,
        prob_reproduce: float = 1.0,
        colonize: bool = True,
        save_file: bool = False,
        log_status: bool = False,
    ) -> Dict[str, Any]:
        """Run one complete evolutionary round and return its macro summary dict."""
        self.get_neighbors()
        self.produce()
        self.fight(prob_to_fight=prob_fight)
        self.consume()
        self.trade(prob_to_trade=prob_trade)
        if colonize:
            self.colonize()
        self.land_distribute(prob_to_distr=prob_land)
        self.reproduce(prob_of_reproduce=prob_reproduce)
        return self.new_round(save_file=save_file, log_status=log_status)

    # ── Historical statistics helpers (preserved from original Leviathan) ────

    def generate_decision_history(self) -> None:
        if not hasattr(self, "decision_history"):
            self.decision_history: Dict[int, Dict[int, Tuple[int, int, int]]] = {}
        for member_1 in self.all_members:
            self.decision_history.setdefault(member_1.id, {})
            self.decision_history[member_1.id][self.current_round] = (0, 0, 0)
        for (member_1, _) in self.round_action_dict["attack"]:
            prev = self.decision_history[member_1][self.current_round]
            self.decision_history[member_1][self.current_round] = (1, prev[1], prev[2])
        for (member_1, _) in self.round_action_dict["benefit"]:
            prev = self.decision_history[member_1][self.current_round]
            self.decision_history[member_1][self.current_round] = (prev[0], 1, prev[2])
        for (member_1, _) in self.round_action_dict["benefit_land"]:
            prev = self.decision_history[member_1][self.current_round]
            self.decision_history[member_1][self.current_round] = (prev[0], prev[1], 1)

    def record_historic_ratio(self) -> None:
        if self.current_member_num <= 0:
            return
        current_attack_ratio = self.record_total_dict["attack"][-1] / self.current_member_num
        current_benefit_ratio = self.record_total_dict["benefit"][-1] / self.current_member_num
        current_benefit_land_ratio = self.record_total_dict["benefit_land"][-1] / self.current_member_num
        self.record_historic_ratio_list = np.append(
            self.record_historic_ratio_list,
            [[current_attack_ratio, current_benefit_ratio, current_benefit_land_ratio, 0.0]],
            axis=0,
        )

    def record_historic_ranking(self) -> None:
        atk_col = list(self.record_historic_ratio_list[:, 0])
        ben_col = list(self.record_historic_ratio_list[:, 1])
        land_col = list(self.record_historic_ratio_list[:, 2])
        n = len(atk_col)
        self.record_historic_ranking_list.append((
            (sorted(atk_col).index(atk_col[-1]) + 1) / n,
            (sorted(ben_col).index(ben_col[-1]) + 1) / n,
            (sorted(land_col).index(land_col[-1]) + 1) / n,
        ))

    def calculate_histoic_quartile(self) -> None:
        flattened = sorted(val for t in self.record_historic_ranking_list for val in t)
        q1 = flattened[len(flattened) // 4]
        q2 = flattened[len(flattened) // 2]
        q3 = flattened[3 * len(flattened) // 4]

        def _quartile(value: float) -> int:
            if value <= q1:
                return 1
            if value <= q2:
                return 2
            if value <= q3:
                return 3
            return 4

        self.record_historic_quartile_dict = {
            r: (_quartile(v1), _quartile(v2), _quartile(v3))
            for r, (v1, v2, v3) in enumerate(self.record_historic_ranking_list)
        }

    def generate_collective_actions_transition_matrix(self) -> None:
        events = self.record_historic_quartile_dict
        all_states = [(i, j, k) for i in range(1, 5) for j in range(1, 5) for k in range(1, 5)]
        transitions: Dict[Tuple[int, int, int], Dict[Tuple[int, int, int], float]] = defaultdict(
            lambda: defaultdict(int)
        )
        for i in range(len(events) - 1):
            transitions[events[i]][events[i + 1]] += 1
        for current_state, next_states in transitions.items():
            total = sum(next_states.values())
            for next_state, count in next_states.items():
                transitions[current_state][next_state] = count / total
        self.collective_actions_transition_matrix = [
            [transitions[s1].get(s2, 0.0) for s2 in all_states]
            for s1 in all_states
        ]

    def compute_vitality_difference(self) -> None:
        round_diff: Dict[int, float] = {}
        for member in self.current_members:
            prev = self.previous_vitalities.get(member.id, member.vitality)
            round_diff[member.id] = member.vitality - prev
            self.previous_vitalities[member.id] = member.vitality
        self.vitality_diff[self.current_round] = round_diff

    def compute_payoff_matrix(self) -> None:
        action_combinations = [(i, j, k) for i in (0, 1) for j in (0, 1) for k in (0, 1)]
        tuple_states = list(self.record_historic_quartile_dict.values())
        payoff_matrix = np.zeros((8, 64))
        quartile_combinations = list(itertools.product(range(1, 5), repeat=3))

        for idx_a, action_a in enumerate(action_combinations):
            for tuple_state in tuple_states:
                combination_index = quartile_combinations.index(tuple_state)
                total_vitality_change = 0.0
                count = 0
                for member in self.current_members:
                    decisions = getattr(self, "decision_history", {}).get(member.id, {})
                    for round_num, decision in decisions.items():
                        if decision == action_a and tuple_state == self.record_historic_quartile_dict.get(round_num):
                            if round_num > 4:
                                total_vitality_change += (
                                    self.vitality_diff.get(round_num - 1, {}).get(member.id, 0.0)
                                    + self.vitality_diff.get(round_num - 2, {}).get(member.id, 0.0)
                                    + self.vitality_diff.get(round_num - 3, {}).get(member.id, 0.0)
                                )
                            count += 1
                payoff_matrix[idx_a][combination_index] = (
                    total_vitality_change / count if count > 0 else 0.0
                )
        self.record_payoff_matrix = payoff_matrix

    def record_statistics(self) -> None:
        if self.current_member_num > 0:
            self.record_historic_ratio()
            self.record_historic_ranking()
            self.calculate_histoic_quartile()
            self.generate_collective_actions_transition_matrix()
            self.generate_decision_history()
            self.compute_vitality_difference()
            self.compute_payoff_matrix()
