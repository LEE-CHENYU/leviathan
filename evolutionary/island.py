"""Spatial parametric-gene evolutionary Leviathan Island (non-LLM)."""

from __future__ import annotations

from collections import Counter, defaultdict, deque
from dataclasses import replace
import itertools
import math
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import numpy as np

from evolutionary.config import (
    SimulationConfig,
    VALID_LEARNING_MODES,
    VALID_MUTATION_MODES,
)
from evolutionary.land import Land
from evolutionary.member import Member, make_archetype_params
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
    Supports parameterized combat/trade payoffs, spatial terrain & seasons,
    causal coalition color & founder schisms, clean Baldwin/Lamarckian learning split,
    structured event emission, and interactive god-mode manipulation.
    """

    _MEMBER_CLS = Member
    _LAND_CLS = Land
    _ACTION_RECORD_KEYS = ("attack", "benefit", "benefit_land", "reproduce", "clear")

    _REPRODUCE_REQUIREMENT: float = 100
    assert _REPRODUCE_REQUIREMENT > Member._CHILD_VITALITY

    def __init__(
        self,
        init_member_number: int = 30,
        land_shape: Tuple[int, int] = (15, 15),
        save_path: Optional[str] = None,
        random_seed: Optional[int] = None,
        *,
        config: Optional[SimulationConfig] = None,
        enable_learning: Optional[bool] = None,
        parameter_influence: Optional[float] = None,
        decision_threshold: Optional[float] = None,
    ) -> None:
        if config is None:
            cfg = SimulationConfig(
                init_member_num=int(init_member_number),
                land_shape=(int(land_shape[0]), int(land_shape[1])),
                random_seed=random_seed,
                record_path=save_path,
                enable_learning=False if enable_learning is None else bool(enable_learning),
                parameter_influence=parameter_influence,
                decision_threshold=1.0 if decision_threshold is None else float(decision_threshold),
            )
        else:
            overrides: Dict[str, Any] = {}
            if save_path is not None:
                overrides["record_path"] = save_path
            if random_seed is not None:
                overrides["random_seed"] = random_seed
            if enable_learning is not None:
                overrides["enable_learning"] = bool(enable_learning)
            if parameter_influence is not None:
                overrides["parameter_influence"] = float(parameter_influence)
            if decision_threshold is not None:
                overrides["decision_threshold"] = float(decision_threshold)
            cfg = replace(config, **overrides) if overrides else replace(config)

        self.config: SimulationConfig = cfg
        self.learning_mode: str = self.config.resolved_learning_mode()
        self.enable_learning: bool = self.learning_mode != "none"
        self.parameter_influence: float = (
            Member._PARAMETER_INFLUENCE
            if self.config.parameter_influence is None
            else float(self.config.parameter_influence)
        )
        self.decision_threshold: float = float(self.config.decision_threshold)
        self._initialized: bool = False

        super().__init__(
            init_member_number=self.config.init_member_num,
            land_shape=self.config.land_shape,
            save_path=self.config.record_path,
            random_seed=self.config.random_seed,
        )

        self._next_coalition_seq: int = max(len(self.all_members), 1)
        self._color_rng = np.random.default_rng(int(self._random_seed) + 31337)

        # Apply free genome bounds to founders when requested
        if self.config.free_genome_bounds:
            n_in = len(Member._DECISION_INPUT_NAMES)
            for member in self.init_members:
                member.free_genome_bounds = True
                for des_name in Member._DECISION_NAMES:
                    vec = member._rng.uniform(-1.0, 1.0, size=n_in)
                    member.innate_params[des_name] = vec.copy()
                    member.learned_params[des_name] = np.zeros(n_in, dtype=float)
                    member.parameter_dict[des_name] = vec.copy()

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

        # Spatial telemetry & structured event stream
        self.tile_churn: np.ndarray = np.zeros(self.land.shape, dtype=np.float32)
        self.round_events: List[Dict[str, Any]] = []
        self.last_round_events: List[Dict[str, Any]] = []
        self._round_decision_inputs: Dict[int, Dict[Tuple[str, int], np.ndarray]] = {}
        self._round_attack_pairs: Set[Tuple[int, int]] = set()
        self._color_phase_buffer: Optional[Dict[str, Any]] = None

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
        self._initialized = True

    def _after_initial_land_allocation(self, loc_list: List[Tuple[int, int]]) -> None:
        """Apply terrain preset with isolated RNG and ensure starting tiles are passable."""
        self.land.apply_terrain_preset(self.config.terrain_preset, seed=self._random_seed)
        for loc in loc_list:
            self.land.passable[loc] = True
            if float(self.land.fertility[loc]) <= 0.0:
                self.land.fertility[loc] = np.float32(1.0)
        for member in self.all_members:
            self._refresh_member_fertility(member)

    # ── Territory fertility, churn, colors & event helpers ───────────────────

    def _refresh_member_fertility(self, member: Member) -> None:
        if not member.owned_land:
            member.avg_tile_fertility = 1.0
            return
        vals = [float(self.land.fertility[loc]) for loc in member.owned_land]
        member.avg_tile_fertility = float(sum(vals) / len(vals))

    def _bump_tile_churn(self, location: Tuple[int, int], amount: float = 0.35) -> None:
        if hasattr(self, "tile_churn"):
            self.tile_churn[location] = np.float32(
                min(1.0, float(self.tile_churn[location]) + float(amount))
            )

    def _acquire_land(self, member: Member, location: Tuple[int, int]) -> None:
        super()._acquire_land(member, location)
        self._refresh_member_fertility(member)
        if getattr(self, "_initialized", False):
            self._bump_tile_churn(location, 0.35)

    def _discard_land(self, member: Member, location: Tuple[int, int]) -> None:
        super()._discard_land(member, location)
        self._refresh_member_fertility(member)
        if getattr(self, "_initialized", False):
            self._bump_tile_churn(location, 0.35)

    def _next_coalition_id(self) -> int:
        cid = int(self._next_coalition_seq)
        self._next_coalition_seq += 1
        return cid

    def _fresh_distinct_color(
        self,
        avoid_colors: Optional[List[np.ndarray]] = None,
    ) -> np.ndarray:
        """Draw a vivid high-saturation RGB color maximally distinct from active coalition colors."""
        existing: List[np.ndarray] = [
            np.asarray(m._current_color, dtype=float) for m in self.current_members
        ]
        if avoid_colors:
            existing.extend(np.asarray(c, dtype=float) for c in avoid_colors)

        best_color: Optional[np.ndarray] = None
        best_min_dist = -1.0
        for _ in range(28):
            cand = np.round(self._color_rng.uniform(25, 245, size=3)).astype(int)
            if float(np.std(cand)) < 65.0:
                # Boost saturation by pushing max up and min down
                hi = int(np.argmax(cand))
                lo = int(np.argmin(cand))
                cand[hi] = int(min(250, max(cand[hi], 215)))
                cand[lo] = int(max(15, min(cand[lo], 55)))
            if not existing:
                return cand
            cand_f = cand.astype(float)
            min_dist = min(float(np.linalg.norm(cand_f - ref)) for ref in existing)
            if min_dist > best_min_dist:
                best_min_dist = min_dist
                best_color = cand

        return best_color if best_color is not None else np.array([235, 65, 95], dtype=int)

    def _coalition_sizes(self) -> Dict[int, int]:
        counts: Dict[int, int] = {}
        for m in self.current_members:
            cid = int(m.coalition_id)
            counts[cid] = counts.get(cid, 0) + 1
        return counts

    def _net_coalition_support(
        self,
        member: Member,
        coalition_id: int,
        extra_pulls: Optional[Dict[int, float]] = None,
    ) -> float:
        """Compute net recent patronage minus hostility between `member` and living members of `coalition_id`."""
        mem = member.interaction_memory
        ben_rec = mem.get("benefit_received", {})
        lnd_rec = mem.get("land_received", {})
        atk_rec = mem.get("attack_received", {})
        atk_mde = mem.get("attack_made", {})

        total = 0.0
        for other in self.current_members:
            if other is member:
                continue
            if int(other.coalition_id) == coalition_id:
                oid = other.id
                total += (
                    float(ben_rec.get(oid, 0.0))
                    + 20.0 * float(lnd_rec.get(oid, 0.0))
                    - 1.5 * (float(atk_rec.get(oid, 0.0)) + float(atk_mde.get(oid, 0.0)))
                )
        if extra_pulls is not None:
            total += float(extra_pulls.get(coalition_id, 0.0))
        return total

    def _record_schism_immunity(
        self,
        traitor: Member,
        old_coalition_id: int,
        victim: Member,
    ) -> None:
        """Prevent immediate same-round or back-to-back reconversion right after an insider betrayal."""
        cur_round = int(self.current_round)
        block_until = cur_round + max(int(self.config.color_cooldown), 6)
        traitor.last_color_change_round = cur_round
        if not hasattr(traitor, "_schism_blocked_coalitions"):
            traitor._schism_blocked_coalitions = {}
        traitor._schism_blocked_coalitions[int(old_coalition_id)] = block_until
        if not hasattr(victim, "_schism_blocked_coalitions"):
            victim._schism_blocked_coalitions = {}
        victim._schism_blocked_coalitions[int(traitor.coalition_id)] = block_until

    def _resolve_color_adoption(
        self,
        receiver: Member,
        pulls_by_cid: Dict[int, float],
        color_by_cid: Dict[int, np.ndarray],
        sizes_snapshot: Dict[int, int],
        pair_pulls: Optional[Dict[Tuple[int, int], float]] = None,
    ) -> bool:
        """Evaluate buffered or direct coalition color pulls with cooldown, inertia, and anti-swap tie-breaking."""
        if not pulls_by_cid or receiver.autopsy() or receiver not in self.current_members:
            return False

        base_prob = float(np.clip(self.config.color_adopt_prob, 0.0, 1.0))
        if base_prob <= 0.0:
            return False

        cur_round = int(self.current_round)
        cooldown = max(0, int(self.config.color_cooldown))
        last_chg = int(getattr(receiver, "last_color_change_round", -999))
        if cooldown > 0 and (cur_round - last_chg) < cooldown:
            return False

        cur_cid = int(receiver.coalition_id)
        cur_size = int(sizes_snapshot.get(cur_cid, 1))
        blocked = getattr(receiver, "_schism_blocked_coalitions", None)
        if blocked:
            expired = [cid for cid, until in blocked.items() if until <= cur_round]
            for cid in expired:
                del blocked[cid]

        inertia = max(0.0, float(self.config.color_inertia))
        best_cid: Optional[int] = None
        best_score = 0.0  # Challenger must have strictly positive net patronage (not net-hostile)

        for cid, weight in pulls_by_cid.items():
            if cid == cur_cid or weight <= 0.0:
                continue
            if blocked and blocked.get(cid, -1) > cur_round:
                continue

            challenger_size = int(sizes_snapshot.get(cid, 1))
            # Prevent mutual trade between two teams from simply swapping jerseys in the same phase
            if pair_pulls is not None:
                out_flow = float(pair_pulls.get((cur_cid, cid), 0.0))
                in_flow = float(pair_pulls.get((cid, cur_cid), 0.0))
                if out_flow > 0.0 and in_flow > 0.0:
                    if (cur_size, out_flow, -cur_cid) > (challenger_size, in_flow, -cid):
                        continue

            support = self._net_coalition_support(receiver, cid, pulls_by_cid)
            if support > best_score:
                best_score = support
                best_cid = cid

        if best_cid is None:
            return False

        challenger_size = int(sizes_snapshot.get(best_cid, 1))
        if inertia > 0.0 and cur_size >= 2:
            own_support = max(0.0, self._net_coalition_support(receiver, cur_cid, pulls_by_cid))
            effective_own = own_support + 10.0 * math.sqrt(cur_size - 1)
            if best_score <= inertia * effective_own:
                return False

        if cur_size <= 1 or inertia <= 0.0:
            prob = base_prob
        else:
            gravity = challenger_size / float(challenger_size + cur_size - 1)
            prob = base_prob * gravity

        if prob >= 1.0 or float(self._rng.uniform(0.0, 1.0)) < prob:
            receiver._current_color = np.asarray(color_by_cid[best_cid], dtype=int).copy()
            receiver.coalition_id = int(best_cid)
            receiver.last_color_change_round = cur_round
            return True
        return False

    def _queue_color_pull(self, giver: Member, receiver: Member, weight: float) -> None:
        """Buffer a cultural color pull during synchronous trade/land phases, or resolve immediately."""
        if float(self.config.color_adopt_prob) <= 0.0 or weight <= 0.0:
            return
        if (int(giver.id), int(receiver.id)) in self._round_attack_pairs:
            return

        buf = self._color_phase_buffer
        if buf is not None:
            snap_colors: Dict[int, np.ndarray] = buf["colors"]
            snap_cids: Dict[int, int] = buf["cids"]
            pulls: Dict[int, Dict[int, float]] = buf["pulls"]
            cid_rgb: Dict[int, np.ndarray] = buf["cid_rgb"]
            pair_pulls: Dict[Tuple[int, int], float] = buf["pair_pulls"]

            g_cid = snap_cids.get(giver.id, int(giver.coalition_id))
            r_cid = snap_cids.get(receiver.id, int(receiver.coalition_id))
            g_rgb = snap_colors.get(giver.id, giver._current_color.copy())
            rec_pulls = pulls.setdefault(receiver.id, {})
            rec_pulls[g_cid] = rec_pulls.get(g_cid, 0.0) + float(weight)
            cid_rgb[g_cid] = g_rgb
            if g_cid != r_cid:
                key = (g_cid, r_cid)
                pair_pulls[key] = pair_pulls.get(key, 0.0) + float(weight)
            return

        g_cid = int(giver.coalition_id)
        self._resolve_color_adoption(
            receiver,
            {g_cid: float(weight)},
            {g_cid: giver._current_color.copy()},
            self._coalition_sizes(),
        )

    def _begin_color_phase(self) -> None:
        """Snapshot pre-phase coalition state so cultural color diffusion moves at most 1 hop per phase."""
        snap_colors: Dict[int, np.ndarray] = {}
        snap_cids: Dict[int, int] = {}
        sizes: Dict[int, int] = {}
        for m in self.current_members:
            cid = int(m.coalition_id)
            snap_colors[m.id] = m._current_color.copy()
            snap_cids[m.id] = cid
            sizes[cid] = sizes.get(cid, 0) + 1
        self._color_phase_buffer = {
            "colors": snap_colors,
            "cids": snap_cids,
            "sizes": sizes,
            "pulls": {},
            "cid_rgb": {},
            "pair_pulls": {},
        }

    def _commit_color_phase(self) -> None:
        """Resolve all buffered color pulls against pre-phase coalition sizes and colors."""
        buf = self._color_phase_buffer
        self._color_phase_buffer = None
        if buf is None:
            return
        pulls: Dict[int, Dict[int, float]] = buf["pulls"]
        if not pulls:
            return
        cid_rgb: Dict[int, np.ndarray] = buf["cid_rgb"]
        sizes: Dict[int, int] = buf["sizes"]
        pair_pulls: Dict[Tuple[int, int], float] = buf["pair_pulls"]
        for m in self.current_members:
            rec_pulls = pulls.get(m.id)
            if rec_pulls:
                self._resolve_color_adoption(m, rec_pulls, cid_rgb, sizes, pair_pulls=pair_pulls)

    def _member_anchor_pos(
        self,
        member: Optional[Member],
        fallback: Optional[Tuple[int, int]] = None,
    ) -> List[int]:
        if member is not None and member.owned_land:
            if member.land_num == 1:
                loc = member.owned_land[0]
                return [int(loc[0]), int(loc[1])]
            center = member.center_of_land(self.land)
            return [int(center[0]), int(center[1])]
        if fallback is not None:
            return [int(fallback[0]), int(fallback[1])]
        return [0, 0]

    def _emit_event(
        self,
        event_type: str,
        actor_id: int,
        target_id: Optional[int],
        from_pos: List[int],
        to_pos: List[int],
        amount: float,
        actor_rgb: List[int],
        target_rgb: List[int],
        same_color: bool,
        coalition_id: int,
    ) -> None:
        self.round_events.append(
            {
                "type": str(event_type),
                "round": int(self.current_round),
                "actor_id": int(actor_id),
                "target_id": int(target_id) if target_id is not None else None,
                "from_pos": [int(from_pos[0]), int(from_pos[1])],
                "to_pos": [int(to_pos[0]), int(to_pos[1])],
                "amount": float(amount),
                "actor_rgb": [int(c) for c in actor_rgb],
                "target_rgb": [int(c) for c in target_rgb],
                "same_color": bool(same_color),
                "coalition_id": int(coalition_id),
            }
        )

    def _record_decision_input(
        self,
        member_id: int,
        decision_name: str,
        target_id: int,
        input_vector: np.ndarray,
    ) -> None:
        bucket = self._round_decision_inputs.get(member_id)
        if bucket is None:
            bucket = {}
            self._round_decision_inputs[member_id] = bucket
        bucket[(decision_name, target_id)] = input_vector.copy()

    @property
    def season_multiplier(self) -> float:
        """Seasonal harvest multiplier for the current round."""
        amp = float(self.config.seasonal_amplitude)
        if amp <= 0.0:
            return 1.0
        period = max(1, int(self.config.season_period))
        mult = 1.0 + amp * math.sin(2.0 * math.pi * float(self.current_round) / float(period))
        return float(max(0.1, mult))

    # ── Overlap cache & neighbor discovery ───────────────────────────────────

    def _ensure_overlap_cache(self) -> None:
        if self.config.use_overlap_cache and self._overlap_cache is None and self.current_member_num > 2:
            self.refresh_overlap_cache()

    def get_neighbors(self) -> None:
        self._ensure_overlap_cache()
        super().get_neighbors()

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

        self._ensure_overlap_cache()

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
        """Increase each member's cargo based on productivity, land fertility, and season."""
        mult = self.season_multiplier
        for member in self.current_members:
            produced = member.produce(season_multiplier=mult)
            self.record_total_production[-1] += produced
            self.round_total_production += produced

    def _attack(self, member_1: Member, member_2: Member) -> None:
        if member_1 is member_2 or member_1.autopsy() or member_2.autopsy():
            return
        if member_1 not in self.current_members or member_2 not in self.current_members:
            return

        self._round_attack_pairs.add((int(member_1.id), int(member_2.id)))
        self._round_attack_pairs.add((int(member_2.id), int(member_1.id)))

        from_pos = self._member_anchor_pos(member_1)
        to_pos = self._member_anchor_pos(member_2)
        actor_rgb_before = [int(c) for c in member_1._current_color]
        target_rgb_before = [int(c) for c in member_2._current_color]
        same_color = bool(np.allclose(member_1._current_color, member_2._current_color))
        was_founder_color = bool(np.allclose(member_1._current_color, member_1._color))
        coalition_id_before = int(member_1.coalition_id)
        coalition_size_before = sum(
            1
            for m in self.current_members
            if np.allclose(m._current_color, member_1._current_color)
        )

        strength_1 = float(member_1.strength)
        steal_1 = float(min(member_1.steal, member_2.cargo))

        # Attacker pays raid energy cost
        attack_cost = max(0.0, float(self.config.attack_cost))
        if attack_cost > 0.0:
            member_1.vitality = max(0.0, float(member_1.vitality) - attack_cost)

        # Apply combat damage & loot transfer
        member_2.vitality -= strength_1
        member_2.cargo = max(0.0, float(member_2.cargo) - steal_1)
        loot_eff = max(0.0, float(self.config.loot_efficiency))
        if loot_eff > 0.0 and steal_1 > 0.0:
            member_1.cargo += steal_1 * loot_eff

        defender_dead = member_2.autopsy()

        # Surviving defender retaliates
        retaliation_rate = max(0.0, float(self.config.retaliation_rate))
        if not defender_dead and retaliation_rate > 0.0:
            retaliation = float(member_2.strength) * retaliation_rate
            member_1.vitality = max(0.0, float(member_1.vitality) - retaliation)

        self.relationship_modify("victim", member_2, member_1, strength_1 + steal_1)
        self._record_actions("attack", member_1, member_2, strength_1 + steal_1)
        self._emit_event(
            "attack",
            member_1.id,
            member_2.id,
            from_pos,
            to_pos,
            strength_1 + steal_1,
            actor_rgb_before,
            target_rgb_before,
            same_color,
            coalition_id_before,
        )

        attacker_dead = member_1.autopsy()

        if defender_dead:
            vacated_tiles = list(member_2.owned_land)
            self._emit_event(
                "kill",
                member_1.id,
                member_2.id,
                from_pos,
                to_pos,
                strength_1 + steal_1,
                actor_rgb_before,
                target_rgb_before,
                same_color,
                coalition_id_before,
            )
            self._emit_event(
                "death",
                member_2.id,
                member_1.id,
                to_pos,
                to_pos,
                0.0,
                target_rgb_before,
                actor_rgb_before,
                same_color,
                int(member_2.coalition_id),
            )
            self.declare_dead(member_2)

            if not attacker_dead and member_1 in self.current_members:
                if self.config.immediate_conquest and vacated_tiles:
                    candidates = [
                        loc
                        for loc in vacated_tiles
                        if self.land[loc] is None and bool(self.land.passable[loc])
                    ]
                    chosen: Optional[Tuple[int, int]] = None
                    if candidates:
                        adj_set: Set[Tuple[int, int]] = set()
                        for owned in member_1.owned_land:
                            for nb in self.land.orthogonal_neighbors(owned):
                                adj_set.add(nb)
                        adj_candidates = [loc for loc in candidates if loc in adj_set]
                        if adj_candidates:
                            chosen = adj_candidates[0]
                        elif member_1.owned_land:
                            m1_center = member_1.center_of_land(self.land)
                            chosen = min(
                                candidates,
                                key=lambda loc: (self.land.distance(m1_center, loc), loc),
                            )
                        else:
                            chosen = candidates[0]
                    if chosen is not None:
                        self._acquire_land(member_1, chosen)
                        self._record_single_action("clear", member_1, 1.0)
                    else:
                        self._expand(member_1)
                else:
                    self._expand(member_1)

        if attacker_dead and member_1 in self.current_members:
            self._emit_event(
                "death",
                member_1.id,
                member_2.id,
                from_pos,
                from_pos,
                0.0,
                actor_rgb_before,
                target_rgb_before,
                same_color,
                coalition_id_before,
            )
            self.declare_dead(member_1)
            return

        # Attacking a member of the same color group breaks coalition alignment / triggers schism
        if same_color:
            if was_founder_color:
                if self.config.fresh_schism_color:
                    member_1._current_color = self._fresh_distinct_color(
                        avoid_colors=[member_1._current_color, member_2._current_color]
                    )
                    member_1.coalition_id = self._next_coalition_id()
                    self._record_schism_immunity(member_1, coalition_id_before, member_2)
                    self._emit_event(
                        "schism",
                        member_1.id,
                        member_2.id,
                        from_pos,
                        to_pos,
                        strength_1 + steal_1,
                        [int(c) for c in member_1._current_color],
                        target_rgb_before,
                        True,
                        coalition_id_before,
                    )
                else:
                    member_1._current_color = member_1._color.copy()
            else:
                revert_rgb = member_1._color.copy()
                if self.config.fresh_schism_color and any(
                    other is not member_1 and np.allclose(other._current_color, revert_rgb)
                    for other in self.current_members
                ):
                    revert_rgb = self._fresh_distinct_color(
                        avoid_colors=[member_1._current_color, member_2._current_color, revert_rgb]
                    )
                member_1._current_color = revert_rgb
                member_1.coalition_id = self._next_coalition_id()
                self._record_schism_immunity(member_1, coalition_id_before, member_2)
                if coalition_size_before >= 2:
                    self._emit_event(
                        "schism",
                        member_1.id,
                        member_2.id,
                        from_pos,
                        to_pos,
                        strength_1 + steal_1,
                        [int(c) for c in member_1._current_color],
                        target_rgb_before,
                        True,
                        coalition_id_before,
                    )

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
                if member.autopsy() or member not in self.current_members:
                    break
                self._attack(member, target)

    def _offer(
        self,
        member_1: Member,
        member_2: Member,
        parameter_influence: bool = True,
        propagate_color: bool = True,
    ) -> None:
        """Transfer cargo from member_1 to member_2; optionally propagate genes & coalition color."""
        if member_1 is member_2 or member_1.autopsy() or member_2.autopsy():
            return
        if member_1 not in self.current_members or member_2 not in self.current_members:
            return
        amount = float(member_1.offer)
        if amount < 1.0:
            return

        from_pos = self._member_anchor_pos(member_1)
        to_pos = self._member_anchor_pos(member_2)
        actor_rgb = [int(c) for c in member_1._current_color]
        target_rgb = [int(c) for c in member_2._current_color]
        same_color = bool(np.allclose(member_1._current_color, member_2._current_color))

        synergy = max(0.0, float(self.config.trade_synergy))
        gained = amount * synergy
        member_2.cargo += gained
        member_1.cargo -= amount

        self.relationship_modify("benefit", member_2, member_1, amount)
        if amount > 1e-15:
            self._record_actions("benefit", member_1, member_2, amount, None)
            self._emit_event(
                "offer",
                member_1.id,
                member_2.id,
                from_pos,
                to_pos,
                amount,
                actor_rgb,
                target_rgb,
                same_color,
                int(member_1.coalition_id),
            )

        if parameter_influence and self.parameter_influence > 0.0:
            alpha = float(np.clip(self.parameter_influence, 0.0, 1.0))
            member_2.parameter_absorb(
                [member_2, member_1],
                [1.0 - alpha, alpha],
                0.0,
                use_innate=(self.learning_mode == "baldwin"),
            )

        if propagate_color and gained > 0.0:
            self._queue_color_pull(member_1, member_2, gained)

    def trade(self, prob_to_trade: float = 1.0) -> None:
        """Execute resource-offering / cultural-exchange decisions with synchronous color commit."""
        self._begin_color_phase()
        try:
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
        finally:
            self._commit_color_phase()

    def _expand(self, member: Member) -> None:
        """Claim an adjacent/reachable passable empty tile."""
        self._maintain_neighbor_list(member)
        if len(member.current_empty_loc_list) > 0:
            loc = member.current_empty_loc_list[0]
            if self.land[loc] is None and bool(self.land.passable[loc]):
                self._acquire_land(member, loc)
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
                pos = self._member_anchor_pos(member)
                rgb = [int(c) for c in member._current_color]
                self._emit_event(
                    "death",
                    member.id,
                    None,
                    pos,
                    pos,
                    0.0,
                    rgb,
                    rgb,
                    False,
                    int(member.coalition_id),
                )
                self.declare_dead(member)

        for member in self.current_members:
            member.recover()

    def _offer_land(
        self,
        member_1: Member,
        member_2: Member,
        parameter_influence: bool = True,
        assigned_pos: Optional[np.ndarray] = None,
        propagate_color: bool = True,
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

        actor_rgb = [int(c) for c in member_1._current_color]
        target_rgb = [int(c) for c in member_2._current_color]
        same_color = bool(np.allclose(member_1._current_color, member_2._current_color))

        self._discard_land(member_1, farthest_pos)
        self._acquire_land(member_2, farthest_pos)
        self.relationship_modify("benefit_land", member_2, member_1, 1)
        self._record_actions("benefit_land", member_1, member_2, 1, None)
        self._emit_event(
            "offer_land",
            member_1.id,
            member_2.id,
            [int(farthest_pos[0]), int(farthest_pos[1])],
            self._member_anchor_pos(member_2, fallback=farthest_pos),
            1.0,
            actor_rgb,
            target_rgb,
            same_color,
            int(member_1.coalition_id),
        )

        if parameter_influence and self.parameter_influence > 0.0:
            alpha = float(np.clip(self.parameter_influence, 0.0, 1.0))
            member_2.parameter_absorb(
                [member_2, member_1],
                [1.0 - alpha, alpha],
                0.0,
                use_innate=(self.learning_mode == "baldwin"),
            )

        if propagate_color:
            self._queue_color_pull(member_1, member_2, 10.0)

    def land_distribute(self, prob_to_distr: float = 1.0) -> None:
        """Execute land-gifting decisions among reachable neighbors with synchronous color commit."""
        self._begin_color_phase()
        try:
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
        finally:
            self._commit_color_phase()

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
            config=self.config,
            learning_mode=self.learning_mode,
        )
        child.coalition_id = self._next_coalition_id()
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

        self._offer(member_1, child, parameter_influence=False, propagate_color=False)
        self._offer(member_2, child, parameter_influence=False, propagate_color=False)

        center_pos = (member_1.center_of_land(self.land) + member_2.center_of_land(self.land)) / 2
        for _ in range(Member._LAND_HERITAGE):
            if member_1.land_num > 1:
                self._offer_land(
                    member_1, child, parameter_influence=False, assigned_pos=center_pos, propagate_color=False
                )
            if member_2.land_num > 1:
                self._offer_land(
                    member_2, child, parameter_influence=False, assigned_pos=center_pos, propagate_color=False
                )

        if float(self.config.color_adopt_prob) > 0.0:
            if int(member_1.coalition_id) == int(member_2.coalition_id):
                color_parent = member_1
            else:
                sizes = self._coalition_sizes()
                s1 = sizes.get(int(member_1.coalition_id), 1)
                s2 = sizes.get(int(member_2.coalition_id), 1)
                if s1 > s2:
                    color_parent = member_1
                elif s2 > s1:
                    color_parent = member_2
                else:
                    color_parent = member_1 if float(self._rng.uniform(0.0, 1.0)) < 0.5 else member_2
            child._current_color = color_parent._current_color.copy()
            child.coalition_id = int(color_parent.coalition_id)
            child.last_color_change_round = int(self.current_round)

        child.recover()
        self._logger.info(f"\t{member_1} 和 {member_2} 生育了 {child}")
        self._record_actions("reproduce", member_1, member_2, 1, 1)

        from_pos = self._member_anchor_pos(member_1)
        to_pos = self._member_anchor_pos(child, fallback=(int(center_pos[0]), int(center_pos[1])))
        self._emit_event(
            "birth",
            child.id,
            member_1.id,
            from_pos,
            to_pos,
            float(child.generation),
            [int(c) for c in child._current_color],
            [int(c) for c in member_1._current_color],
            bool(np.allclose(child._current_color, member_1._current_color)),
            int(child.coalition_id),
        )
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

    def _compute_clear_graph_metrics(self) -> Tuple[float, float]:
        """Compute (clear_density, giant_clear_component_share) without mutating RNG."""
        n = len(self.current_members)
        if n == 0:
            return 0.0, 0.0
        if n == 1:
            return 0.0, 1.0

        living_ids = {int(m.id) for m in self.current_members}
        undirected: Dict[int, Set[int]] = {mid: set() for mid in living_ids}
        directed_edges = 0

        for m in self.current_members:
            uid = int(m.id)
            seen_targets: Set[int] = set()
            for vid in m.current_clear_list:
                iv = int(vid)
                if iv != uid and iv in living_ids and iv not in seen_targets:
                    seen_targets.add(iv)
                    directed_edges += 1
                    undirected[uid].add(iv)
                    undirected[iv].add(uid)

        clear_density = float(directed_edges) / float(max(1, n * (n - 1)))

        visited: Set[int] = set()
        largest = 0
        for start in living_ids:
            if start in visited:
                continue
            size = 0
            queue: deque[int] = deque([start])
            visited.add(start)
            while queue:
                cur = queue.popleft()
                size += 1
                for nb in undirected[cur]:
                    if nb not in visited:
                        visited.add(nb)
                        queue.append(nb)
            if size > largest:
                largest = size

        giant_share = float(largest) / float(n)
        return clear_density, giant_share

    def _compute_color_metrics(
        self,
        events: Optional[List[Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Measure coalition consolidation, clearance connectivity, clades, and schisms."""
        events_src = (
            (self.round_events if self.round_events else self.last_round_events)
            if events is None
            else events
        )
        schism_count = sum(1 for ev in events_src if ev.get("type") == "schism")

        n = len(self.current_members)
        if n == 0:
            return {
                "color_groups": 0,
                "color_entropy": 0.0,
                "color_evenness": 0.0,
                "dominant_color_share": 0.0,
                "clear_density": 0.0,
                "giant_clear_component_share": 0.0,
                "schism_count": int(schism_count),
                "clade_count": 0,
            }

        counts = Counter(tuple(int(c) for c in m._current_color) for m in self.current_members)
        n_groups = len(counts)
        total = float(n)
        shares = [c / total for c in counts.values()]
        dominant = max(shares)
        shannon_h = -sum(p * math.log(p) for p in shares if p > 0.0)

        color_entropy = 0.0 if (n <= 1 or n_groups <= 1) else (shannon_h / math.log(n))
        color_evenness = 0.0 if n_groups <= 1 else (shannon_h / math.log(n_groups))

        clear_density, giant_share = self._compute_clear_graph_metrics()
        clade_count = len({int(m.founder_id) for m in self.current_members})

        return {
            "color_groups": int(n_groups),
            "color_entropy": float(color_entropy),
            "color_evenness": float(color_evenness),
            "dominant_color_share": float(dominant),
            "clear_density": float(clear_density),
            "giant_clear_component_share": float(giant_share),
            "schism_count": int(schism_count),
            "clade_count": int(clade_count),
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

        color_metrics = self._compute_color_metrics(events=self.round_events)

        return {
            "round": int(self.current_round),
            "population": int(self.current_member_num),
            "births": len(self.record_born),
            "deaths": len(self.record_death),
            "mean_generation": float(np.mean(gen_vals)) if gen_vals else 0.0,
            "max_generation": int(max(gen_vals)) if gen_vals else 0,
            "attack_total": float(self.round_total_dict.get("attack", 0.0)),
            "benefit_total": float(self.round_total_dict.get("benefit", 0.0)),
            "benefit_land_total": float(self.round_total_dict.get("benefit_land", 0.0)),
            "production_total": float(production),
            "consumption_total": float(consumption),
            "attack_rate": float(attack_rate),
            "benefit_rate": float(benefit_rate),
            "benefit_land_rate": float(benefit_land_rate),
            "land_scarcity": float(land_scarcity),
            "resource_pressure": float(resource_pressure),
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
            "season_multiplier": float(self.season_multiplier),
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

        local_context = None if self.config.strip_global_context else self.round_context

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
                local_context,
                action_counts=action_counts.get(member.id, {}),
            )

        for (member_1, member_2), value in self.round_action_dict.get("attack", {}).items():
            if 0 <= member_1 < len(self.all_members) and 0 <= member_2 < len(self.all_members):
                self.all_members[member_1].record_interaction("attack_made", member_2, value)
                self.all_members[member_2].record_interaction("attack_received", member_1, value)

        for (member_1, member_2), value in self.round_action_dict.get("benefit", {}).items():
            if 0 <= member_1 < len(self.all_members) and 0 <= member_2 < len(self.all_members):
                self.all_members[member_1].record_interaction("benefit_given", member_2, value)
                self.all_members[member_2].record_interaction("benefit_received", member_1, value)

        for (member_1, member_2), value in self.round_action_dict.get("benefit_land", {}).items():
            if 0 <= member_1 < len(self.all_members) and 0 <= member_2 < len(self.all_members):
                self.all_members[member_1].record_interaction("land_given", member_2, value)
                self.all_members[member_2].record_interaction("land_received", member_1, value)

        for (member_1, member_2), value in self.round_action_dict.get("reproduce", {}).items():
            if 0 <= member_1 < len(self.all_members) and 0 <= member_2 < len(self.all_members):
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
                    cached_vec = self._round_decision_inputs.get(member_1, {}).get(
                        (decision_name, member_2)
                    )
                    if cached_vec is not None:
                        actor.apply_reward_update(decision_name, cached_vec, rewards[member_1])
                        continue
                    try:
                        target = None if member_2 == -1 else self.all_members[member_2]
                        if target is not None and (target.autopsy() or target.surviver_id is None):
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
        """Finalize the current round, update memories/metrics, rotate events, advance round & ages."""
        self._update_member_learning_and_memory()
        summary = dict(self.round_context)

        self.last_round_events = list(self.round_events)
        self.round_events = []
        self._round_decision_inputs.clear()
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
        prob_fight: Optional[float] = None,
        prob_trade: Optional[float] = None,
        prob_land: Optional[float] = None,
        prob_reproduce: Optional[float] = None,
        colonize: Optional[bool] = None,
        save_file: bool = False,
        log_status: bool = False,
    ) -> Dict[str, Any]:
        """Run one complete evolutionary round and return its macro summary dict."""
        p_fight = self.config.prob_fight if prob_fight is None else float(prob_fight)
        p_trade = self.config.prob_trade if prob_trade is None else float(prob_trade)
        p_land = self.config.prob_land if prob_land is None else float(prob_land)
        p_repro = self.config.prob_reproduce if prob_reproduce is None else float(prob_reproduce)
        do_colonize = self.config.colonize if colonize is None else bool(colonize)

        self.tile_churn *= np.float32(0.85)
        self._round_decision_inputs.clear()
        self._round_attack_pairs.clear()

        if self.current_member_num > 0:
            self.get_neighbors()
            self.produce()
            self.fight(prob_to_fight=p_fight)
            self.consume()
            self.trade(prob_to_trade=p_trade)
            if do_colonize:
                self.colonize()
            self.land_distribute(prob_to_distr=p_land)
            self.reproduce(prob_of_reproduce=p_repro)

        return self.new_round(save_file=save_file, log_status=log_status)

    # ── God-mode controls, brushes, specimens, and gene splicing ─────────────

    def get_world_laws(self) -> Dict[str, Any]:
        """Return the active live-tunable World Laws dictionary."""
        return self.config.to_laws_dict(default_parameter_influence=self.parameter_influence)

    def update_world_laws(self, **kwargs: Any) -> Dict[str, Any]:
        """Live-update safe World Laws on `self.config` and synchronize island & members."""
        cfg = self.config
        float_clamps: Dict[str, Tuple[float, float]] = {
            "loot_efficiency": (0.0, 2.0),
            "attack_cost": (0.0, 50.0),
            "retaliation_rate": (0.0, 2.0),
            "trade_synergy": (0.5, 3.0),
            "parameter_influence": (0.0, 1.0),
            "mutation_sigma": (0.0, 1.0),
            "mutation_rate": (0.0, 1.0),
            "productivity_heritability": (0.0, 1.0),
            "color_adopt_prob": (0.0, 1.0),
            "color_inertia": (0.0, 4.0),
            "seasonal_amplitude": (0.0, 0.45),
            "decision_threshold": (-5.0, 5.0),
            "prob_fight": (0.0, 1.0),
            "prob_trade": (0.0, 1.0),
            "prob_land": (0.0, 1.0),
            "prob_reproduce": (0.0, 1.0),
        }
        bool_fields = {
            "color_visible",
            "free_genome_bounds",
            "immediate_conquest",
            "fresh_schism_color",
            "use_overlap_cache",
            "colonize",
            "strip_global_context",
        }

        for key, raw_val in kwargs.items():
            if raw_val is None:
                continue
            if key in float_clamps:
                lo, hi = float_clamps[key]
                val = float(np.clip(float(raw_val), lo, hi))
                setattr(cfg, key, val)
                if key == "parameter_influence":
                    self.parameter_influence = val
                elif key == "decision_threshold":
                    self.decision_threshold = val
            elif key in bool_fields:
                bval = bool(raw_val)
                setattr(cfg, key, bval)
                if key == "free_genome_bounds":
                    for m in self.current_members:
                        m.free_genome_bounds = bval
                        if not bval:
                            for act in Member._DECISION_NAMES:
                                m.innate_params[act] = m._clip_parameters(act, m.innate_params[act])
                            m.sync_parameter_dict()
                elif key == "use_overlap_cache" and not bval:
                    self.invalidate_overlap_cache()
            elif key == "season_period":
                cfg.season_period = max(4, int(raw_val))
            elif key == "color_cooldown":
                cfg.color_cooldown = int(np.clip(int(round(float(raw_val))), 0, 20))
            elif key == "mutation_mode":
                mode = str(raw_val).strip().lower()
                if mode not in VALID_MUTATION_MODES:
                    raise ValueError(f"Unknown mutation_mode: {raw_val!r}")
                cfg.mutation_mode = mode
            elif key == "learning_mode":
                mode = str(raw_val).strip().lower()
                if mode not in VALID_LEARNING_MODES:
                    raise ValueError(f"Unknown learning_mode: {raw_val!r}")
                cfg.learning_mode = mode
                cfg.enable_learning = mode != "none"
                self.learning_mode = mode
                self.enable_learning = mode != "none"
                for m in self.current_members:
                    m.enable_learning = self.enable_learning
                    if self.enable_learning and m.strategy_profile is None:
                        m.strategy_profile = str(
                            m._rng.choice(list(Member._STRATEGY_PROFILES.keys()))
                        )
                        m._apply_profile_scaling()
                    elif not self.enable_learning:
                        m.strategy_profile = None
                    m.sync_parameter_dict()
            elif key == "enable_learning":
                bval = bool(raw_val)
                cfg.enable_learning = bval
                cfg.learning_mode = "baldwin" if bval else "none"
                self.learning_mode = cfg.learning_mode
                self.enable_learning = bval
                for m in self.current_members:
                    m.enable_learning = bval
                    if bval and m.strategy_profile is None:
                        m.strategy_profile = str(
                            m._rng.choice(list(Member._STRATEGY_PROFILES.keys()))
                        )
                        m._apply_profile_scaling()
                    elif not bval:
                        m.strategy_profile = None
                    m.sync_parameter_dict()

        return self.get_world_laws()

    def _spawn_member_at(
        self,
        r: int,
        c: int,
        params: Dict[str, np.ndarray],
        *,
        rgb: Optional[List[int]] = None,
        productivity: Optional[float] = None,
        name: Optional[str] = None,
        generation: int = 0,
    ) -> Optional[Member]:
        """Spawn a new living member with custom gene params at or near (r, c)."""
        h, w = self.land.shape
        target_loc = (int(r) % h, int(c) % w)
        self.land.passable[target_loc] = True
        if float(self.land.fertility[target_loc]) <= 0.0:
            self.land.fertility[target_loc] = np.float32(1.0)

        spawn_loc: Optional[Tuple[int, int]] = None
        existing_owner = self.land[target_loc]
        if existing_owner is None:
            spawn_loc = target_loc
        elif existing_owner.land_num > 1:
            self._discard_land(existing_owner, target_loc)
            spawn_loc = target_loc
        else:
            # Prefer an adjacent empty passable tile so we don't kill a 1-tile resident unnecessarily
            for nb in self.land.orthogonal_neighbors(target_loc):
                if self.land[nb] is None and bool(self.land.passable[nb]):
                    spawn_loc = nb
                    break
            if spawn_loc is None:
                # Evict the 1-tile resident cleanly
                self._discard_land(existing_owner, target_loc)
                if existing_owner.land_num <= 0 and existing_owner in self.current_members:
                    existing_owner.vitality = 0.0
                    self.declare_dead(existing_owner)
                spawn_loc = target_loc

        member_id = len(self.all_members)
        sur_id = self.current_member_num
        chosen_name = str(name) if name else str(self._NAME_LIST[member_id % len(self._NAME_LIST)])

        member = Member(
            chosen_name,
            id=member_id,
            surviver_id=sur_id,
            rng=self._rng,
            enable_learning=self.enable_learning,
            free_genome_bounds=self.config.free_genome_bounds,
        )
        n_in = len(Member._DECISION_INPUT_NAMES)
        for act in Member._DECISION_NAMES:
            raw_vec = np.asarray(params.get(act, np.zeros(n_in, dtype=float)), dtype=float).copy()
            if raw_vec.shape[0] < n_in:
                raw_vec = np.concatenate([raw_vec, np.zeros(n_in - raw_vec.shape[0], dtype=float)])
            elif raw_vec.shape[0] > n_in:
                raw_vec = raw_vec[:n_in]
            member.innate_params[act] = member._clip_parameters(act, raw_vec)
            member.learned_params[act] = np.zeros(n_in, dtype=float)
        member.sync_parameter_dict()

        member.vitality = 80.0
        member.cargo = 50.0
        member.age = max(int(Member._MIN_REPRODUCE_AGE), 20)
        member.generation = int(generation)
        member.founder_id = int(member.id)
        member.coalition_id = self._next_coalition_id()
        if productivity is not None:
            member.productivity = float(
                np.clip(float(productivity), Member._MIN_PRODUCTIVITY, Member._MAX_PRODUCTIVITY)
            )
        if rgb is not None and len(rgb) == 3:
            arr_rgb = np.clip(np.round(np.asarray(rgb, dtype=float)), 0, 255).astype(int)
            member._color = arr_rgb.copy()
            member._current_color = arr_rgb.copy()

        self.member_list_modify(
            append=[member],
            appended_rela_columns=np.zeros((self.current_member_num, 1)),
            appended_rela_rows=np.zeros((1, self.current_member_num)),
        )
        self._acquire_land(member, spawn_loc)
        self._round_snapshot[member.id] = (member.vitality, member.cargo, member.land_num)

        rgb_list = [int(x) for x in member._current_color]
        self._emit_event(
            "birth",
            member.id,
            None,
            [int(spawn_loc[0]), int(spawn_loc[1])],
            [int(spawn_loc[0]), int(spawn_loc[1])],
            float(member.generation),
            rgb_list,
            rgb_list,
            False,
            int(member.coalition_id),
        )
        return member

    def apply_brush(
        self,
        kind: str,
        r: int,
        c: int,
        radius: float = 1.5,
        archetype: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Apply an interactive god-mode map brush at toroidal coordinates (r, c)."""
        brush = str(kind).strip().lower()
        h, w = self.land.shape
        r0 = int(r) % h
        c0 = int(c) % w
        rad = max(0.0, float(radius))
        coords = self.land.tile_coords_in_radius(r0, c0, rad)
        if not coords:
            coords = [(r0, c0)]

        if brush == "wall":
            evicted: List[Member] = []
            seen_ids: Set[int] = set()
            for loc in coords:
                owner = self.land[loc]
                if owner is not None:
                    self._discard_land(owner, loc)
                    if owner.id not in seen_ids:
                        seen_ids.add(owner.id)
                        evicted.append(owner)
                self.land.passable[loc] = False
                self.land.fertility[loc] = np.float32(0.0)
            for m in evicted:
                if m.land_num <= 0 and m in self.current_members:
                    m.vitality = 0.0
                    rgb = [int(x) for x in m._current_color]
                    self._emit_event(
                        "death", m.id, None, [r0, c0], [r0, c0], 0.0, rgb, rgb, False, int(m.coalition_id)
                    )
                    self.declare_dead(m)
            for m in self.current_members:
                self._maintain_neighbor_list(m)
            return {"ok": True, "kind": brush, "affected": len(coords)}

        if brush == "pass":
            for loc in coords:
                self.land.passable[loc] = True
                if float(self.land.fertility[loc]) < 1.0:
                    self.land.fertility[loc] = np.float32(1.0)
                owner = self.land[loc]
                if owner is not None:
                    self._refresh_member_fertility(owner)
            return {"ok": True, "kind": brush, "affected": len(coords)}

        if brush == "oasis":
            for loc in coords:
                self.land.passable[loc] = True
                self.land.fertility[loc] = np.float32(1.8)
                owner = self.land[loc]
                if owner is not None:
                    self._refresh_member_fertility(owner)
            return {"ok": True, "kind": brush, "affected": len(coords)}

        if brush == "desert":
            for loc in coords:
                self.land.passable[loc] = True
                self.land.fertility[loc] = np.float32(0.35)
                owner = self.land[loc]
                if owner is not None:
                    self._refresh_member_fertility(owner)
            return {"ok": True, "kind": brush, "affected": len(coords)}

        if brush == "famine":
            owners: List[Member] = []
            seen_ids = set()
            for loc in coords:
                self._bump_tile_churn(loc, 0.25)
                owner = self.land[loc]
                if owner is not None and owner.id not in seen_ids and owner in self.current_members:
                    seen_ids.add(owner.id)
                    owners.append(owner)
            for m in owners:
                m.cargo = float(m.cargo) * 0.5
                m.vitality = float(m.vitality) * 0.65
                if m.vitality <= 1e-6:
                    m.vitality = 0.0
                if m.autopsy() and m in self.current_members:
                    pos = self._member_anchor_pos(m)
                    rgb = [int(x) for x in m._current_color]
                    self._emit_event(
                        "death", m.id, None, pos, pos, 0.0, rgb, rgb, False, int(m.coalition_id)
                    )
                    self.declare_dead(m)
            return {"ok": True, "kind": brush, "affected": len(owners)}

        if brush == "clear_bridge":
            owners = []
            seen_ids = set()
            for loc in coords:
                owner = self.land[loc]
                if owner is not None and owner.id not in seen_ids and owner in self.current_members:
                    seen_ids.add(owner.id)
                    owners.append(owner)
            pairs = 0
            for i in range(len(owners)):
                for j in range(i + 1, len(owners)):
                    m1, m2 = owners[i], owners[j]
                    self.relationship_modify("benefit", m1, m2, 120.0)
                    self.relationship_modify("benefit", m2, m1, 120.0)
                    self.relationship_modify("victim", m1, m2, -60.0)
                    self.relationship_modify("victim", m2, m1, -60.0)
                    m1.record_interaction("benefit_received", m2.id, 60.0)
                    m2.record_interaction("benefit_received", m1.id, 60.0)
                    if m2.id not in m1.current_clear_list:
                        m1.current_clear_list.append(m2.id)
                    if m1.id not in m2.current_clear_list:
                        m2.current_clear_list.append(m1.id)
                    pairs += 1
            return {"ok": True, "kind": brush, "affected": pairs if pairs > 0 else len(owners)}

        if brush == "iron_curtain":
            owners = []
            seen_ids = set()
            for loc in coords:
                self._bump_tile_churn(loc, 0.30)
                owner = self.land[loc]
                if owner is not None and owner.id not in seen_ids and owner in self.current_members:
                    seen_ids.add(owner.id)
                    owners.append(owner)
            if len(owners) < 2:
                return {"ok": True, "kind": brush, "affected": len(owners)}

            left: List[Member] = []
            right: List[Member] = []
            for m in owners:
                pos = self._member_anchor_pos(m)
                dc = ((pos[1] - c0 + w // 2) % w) - (w // 2)
                if dc < 0:
                    left.append(m)
                else:
                    right.append(m)
            if not left or not right:
                left, right = [], []
                for m in owners:
                    pos = self._member_anchor_pos(m)
                    dr = ((pos[0] - r0 + h // 2) % h) - (h // 2)
                    if dr < 0:
                        left.append(m)
                    else:
                        right.append(m)
            if not left or not right:
                mid = len(owners) // 2
                left = owners[:mid]
                right = owners[mid:]

            pairs = 0
            for a in left:
                for b in right:
                    self.relationship_modify("victim", a, b, 150.0)
                    self.relationship_modify("victim", b, a, 150.0)
                    a.record_interaction("attack_received", b.id, 80.0)
                    b.record_interaction("attack_received", a.id, 80.0)
                    if b.id in a.current_clear_list:
                        a.current_clear_list.remove(b.id)
                    if a.id in b.current_clear_list:
                        b.current_clear_list.remove(a.id)
                    pairs += 1
            return {"ok": True, "kind": brush, "affected": pairs}

        if brush == "drop_archetype":
            params = make_archetype_params(
                archetype or "raider",
                rng=self._rng,
                free_genome_bounds=self.config.free_genome_bounds,
            )
            spawned = self._spawn_member_at(r0, c0, params)
            return {
                "ok": spawned is not None,
                "kind": brush,
                "affected": 1 if spawned is not None else 0,
                "member_id": int(spawned.id) if spawned is not None else None,
            }

        raise ValueError(f"Unknown brush kind: {kind!r}")

    def freeze_specimen(self, member_id: int) -> Dict[str, Any]:
        """Serialize a member's innate genome and profile into a JSON-safe specimen dict."""
        member = self.get_member_by_id(member_id)
        if member is None:
            idx = int(member_id)
            if 0 <= idx < len(self.all_members):
                member = self.all_members[idx]
        if member is None:
            raise KeyError(f"Member {member_id} not found")

        return {
            "member_id": int(member.id),
            "name": str(member.name),
            "rgb": [int(c) for c in member._current_color],
            "innate_rgb": [int(c) for c in member._color],
            "archetype_rgb": list(member.gene_archetype_rgb()),
            "productivity": float(member.productivity),
            "innate_params": {
                act: [float(v) for v in member._ensure_parameter_length(act, source="innate")]
                for act in Member._DECISION_NAMES
            },
            "personality_bars": member.personality_bars(),
            "generation": int(member.generation),
            "origin_round": int(self.current_round),
            "land_num": int(member.land_num),
        }

    def drop_specimen(self, specimen: Dict[str, Any], r: int, c: int) -> Optional[Member]:
        """Spawn a live clone of a frozen specimen at toroidal coordinates (r, c)."""
        raw_params = specimen.get("innate_params", {})
        params: Dict[str, np.ndarray] = {
            act: np.asarray(raw_params.get(act, np.zeros(len(Member._DECISION_INPUT_NAMES))), dtype=float)
            for act in Member._DECISION_NAMES
        }
        return self._spawn_member_at(
            r,
            c,
            params,
            rgb=specimen.get("rgb"),
            productivity=specimen.get("productivity"),
            name=specimen.get("name"),
            generation=int(specimen.get("generation", 0)),
        )

    def splice_member_gene(
        self,
        member_id: int,
        action: str,
        input_name: str,
        value: float,
    ) -> bool:
        """Directly edit one gene weight on a living member, clipped to active bounds."""
        member = self.get_member_by_id(member_id)
        if member is None:
            return False
        if action not in Member._DECISION_NAMES or input_name not in Member._DECISION_INPUT_NAMES:
            return False

        idx = Member._DECISION_INPUT_NAMES.index(input_name)
        innate = member._ensure_parameter_length(action, source="innate")
        learned = member._ensure_parameter_length(action, source="learned")
        bounds = member.get_parameter_bounds(action)
        clipped = float(np.clip(float(value), float(bounds[idx, 0]), float(bounds[idx, 1])))
        innate[idx] = clipped
        learned[idx] = 0.0
        member.sync_parameter_dict()
        return True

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
