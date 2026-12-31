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
    VALID_BIRTH_COLOR_MODES,
    VALID_COLOR_SIMILARITY_MODES,
    VALID_LEARNING_MODES,
    VALID_MUTATION_MODES,
)
from evolutionary.land import Land
from evolutionary.member import Member, make_archetype_params
from shared.island import GridIslandBase
from shared.metrics import compute_gini


def _same_rgb(c1: Any, c2: Any) -> bool:
    """Fast 3-channel RGB equality check replacing expensive np.allclose on small color arrays."""
    return (
        abs(float(c1[0]) - float(c2[0])) <= 1e-5
        and abs(float(c1[1]) - float(c2[1])) <= 1e-5
        and abs(float(c1[2]) - float(c2[2])) <= 1e-5
    )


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
    _ACTION_RECORD_KEYS = ("attack", "benefit", "benefit_land", "reproduce", "clear", "expand")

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
            init_relation_mode=self.config.init_relation_mode,
            init_demographics_mode=self.config.init_demographics_mode,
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

        # Optional monomorphic founder genome initialization (Q-03 branching probe)
        if bool(self.config.monomorphic_init) and len(self.init_members) > 1:
            ref_member = self.init_members[0]
            for member in self.init_members[1:]:
                for des_name in Member._DECISION_NAMES:
                    vec = ref_member.innate_params[des_name].copy()
                    member.innate_params[des_name] = vec.copy()
                    member.learned_params[des_name] = np.zeros_like(vec)
                    member.parameter_dict[des_name] = vec.copy()

        # Optional uniform founder clear-bias initialization (Q-01 convergence probe)
        if self.config.init_clear_bias is not None:
            bias_val = float(self.config.init_clear_bias)
            for member in self.init_members:
                for store in (member.innate_params, member.parameter_dict):
                    vec = store["clear"].copy()
                    vec[-1] = bias_val
                    store["clear"] = member._clip_parameters("clear", vec)

        # Propagate learning & optional heuristic-overlay toggles onto initial members
        use_heuristics = bool(self.config.learning_heuristics)
        lr = float(self.config.learning_rate)
        for member in self.init_members:
            member._display_config = self.config
            member.use_learning_heuristics = use_heuristics
            member.learning_rate = lr
        if self.enable_learning:
            for member in self.init_members:
                member.enable_learning = True
                if use_heuristics:
                    member.strategy_profile = str(
                        member._rng.choice(list(Member._STRATEGY_PROFILES.keys()))
                    )
                    member._apply_profile_scaling()
                else:
                    member.strategy_profile = None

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
        self._in_step: bool = False
        self._round_member_ledger: Dict[int, Dict[str, Any]] = {}
        self.last_round_ledger: List[Dict[str, Any]] = []
        self._round_decision_inputs: Dict[int, Dict[Tuple[str, int], np.ndarray]] = {}
        self._round_attack_pairs: Set[Tuple[int, int]] = set()
        self._round_synergy_volume: Dict[int, float] = {}
        self._round_parental_credit: Dict[int, List[float]] = {}
        self._static_clear_matrix: Optional[np.ndarray] = None
        self.last_changed_permissions = 0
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

    def _make_initial_member(self, name: str, id: int, surviver_id: int) -> Member:
        """Instantiate a founder Member honoring `config.init_demographics_mode`."""
        return type(self)._MEMBER_CLS(
            name,
            id=id,
            surviver_id=surviver_id,
            rng=self._rng,
            init_demographics_mode=self.config.init_demographics_mode,
        )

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
            old_rgb = [int(c) for c in receiver._current_color]
            new_rgb = [int(c) for c in np.asarray(color_by_cid[best_cid], dtype=int)]
            receiver._current_color = np.asarray(color_by_cid[best_cid], dtype=int).copy()
            receiver.coalition_id = int(best_cid)
            receiver.last_color_change_round = cur_round
            pos = self._member_anchor_pos(receiver)
            self._emit_event(
                "color_change",
                receiver.id,
                None,
                pos,
                pos,
                round(float(best_score), 2),
                new_rgb,
                old_rgb,
                False,
                int(best_cid),
                extra={
                    "phase": "trade",
                    "actor_name": str(receiver.name),
                    "old_coalition_id": int(cur_cid),
                    "new_coalition_id": int(best_cid),
                    "old_rgb": old_rgb,
                    "new_rgb": new_rgb,
                    "summary": f"{receiver.name} switched team banner from patronage",
                },
            )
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

    def _new_ledger_entry(self, member: Member, *, born: bool = False) -> Dict[str, Any]:
        rgb = [int(c) for c in member._current_color]
        vit = float(member.vitality)
        return {
            "id": int(member.id),
            "name": str(member.name),
            "age": int(member.age),
            "generation": int(member.generation),
            "rgb": rgb,
            "rgb_after": list(rgb),
            "coalition_before": int(member.coalition_id),
            "coalition_after": int(member.coalition_id),
            "pos": self._member_anchor_pos(member),
            "vit_start": 0.0 if born else vit,
            "min_vit": vit,
            "vit_before_upkeep": vit,
            "vit_end": vit,
            "cargo_start": 0.0 if born else float(member.cargo),
            "cargo_end": float(member.cargo),
            "land_start": 0 if born else int(member.land_num),
            "land_end": int(member.land_num),
            "harvested": 0.0,
            "combat_taken": 0.0,
            "raid_self_damage": 0.0,
            "steal_lost": 0.0,
            "loot_gained": 0.0,
            "upkeep": float(member.consumption),
            "recovered": 0.0,
            "spoiled": 0.0,
            "raids_made": 0,
            "raids_received": 0,
            "gifts_sent": 0,
            "gifts_received": 0,
            "gift_food_sent": 0.0,
            "gift_food_received": 0.0,
            "land_claimed": 0,
            "land_given": 0,
            "land_received": 0,
            "attackers": [],
            "born": bool(born),
            "died": False,
            "death_cause": None,
            "death_detail": None,
        }

    def _begin_round_ledger(self) -> None:
        self._round_member_ledger = {
            int(m.id): self._new_ledger_entry(m, born=False)
            for m in self.current_members
        }

    def _ledger_for(self, member: Member, *, born: bool = False) -> Dict[str, Any]:
        mid = int(member.id)
        entry = self._round_member_ledger.get(mid)
        if entry is None:
            entry = self._new_ledger_entry(member, born=born)
            self._round_member_ledger[mid] = entry
        return entry

    def _display_round_now(self) -> int:
        return int(self.current_round) + (1 if self._in_step else 0)

    def _record_death_event(
        self,
        victim: Member,
        *,
        phase: str,
        cause: str,
        cause_label: str,
        detail: str,
        pos: List[int],
        killer: Optional[Member] = None,
        same_color: bool = False,
        land_lost: Optional[int] = None,
        cargo_left: Optional[float] = None,
        vit_before_upkeep: Optional[float] = None,
        upkeep: Optional[float] = None,
        live_only: bool = False,
    ) -> Dict[str, Any]:
        entry = self._ledger_for(victim)
        l_lost = int(victim.land_num if land_lost is None else land_lost)
        c_left = float(victim.cargo if cargo_left is None else cargo_left)
        age_now = int(victim.age)
        upk = float(victim.consumption if upkeep is None else upkeep)
        v_pre = float(entry["vit_before_upkeep"] if vit_before_upkeep is None else vit_before_upkeep)
        v_start = float(entry["vit_start"])
        c_taken = float(entry["combat_taken"])
        r_self = float(entry["raid_self_damage"])
        attackers = [dict(a) for a in entry.get("attackers", ())]
        d_round = self._display_round_now()

        record: Dict[str, Any] = {
            "round": d_round,
            "cause": str(cause),
            "cause_label": str(cause_label),
            "detail": str(detail),
            "killer_id": int(killer.id) if killer is not None else None,
            "killer_name": str(killer.name) if killer is not None else None,
            "pos": [int(pos[0]), int(pos[1])],
            "age": age_now,
            "upkeep": round(upk, 2),
            "vit_start": round(v_start, 2),
            "combat_damage_taken": round(c_taken, 2),
            "raid_self_damage": round(r_self, 2),
            "vit_before_upkeep": round(v_pre, 2),
            "cargo_left": round(c_left, 2),
            "land_lost": l_lost,
            "attackers": attackers,
        }
        victim.death_record = record

        entry["died"] = True
        entry["death_cause"] = str(cause)
        entry["death_detail"] = str(detail)
        entry["vit_end"] = 0.0
        entry["min_vit"] = 0.0
        entry["land_end"] = 0
        entry["cargo_end"] = c_left
        entry["pos"] = [int(pos[0]), int(pos[1])]

        v_rgb = [int(c) for c in victim._current_color]
        k_rgb = [int(c) for c in killer._current_color] if killer is not None else v_rgb
        self._emit_event(
            "death",
            victim.id,
            killer.id if killer is not None else None,
            pos,
            pos,
            0.0,
            v_rgb,
            k_rgb,
            same_color,
            int(victim.coalition_id),
            extra={
                "phase": str(phase),
                "actor_name": str(victim.name),
                "target_name": str(killer.name) if killer is not None else None,
                "cause": str(cause),
                "cause_label": str(cause_label),
                "summary": str(detail),
                "age": age_now,
                "upkeep": round(upk, 2),
                "vit_start": round(v_start, 2),
                "combat_damage_taken": round(c_taken, 2),
                "raid_self_damage": round(r_self, 2),
                "vit_before_upkeep": round(v_pre, 2),
                "cargo_left": round(c_left, 2),
                "land_lost": l_lost,
                "attackers": attackers,
            },
            live_only=live_only,
        )
        return record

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
        *,
        extra: Optional[Dict[str, Any]] = None,
        live_only: bool = False,
    ) -> None:
        target_list = self.last_round_events if (live_only and not self._in_step) else self.round_events
        ev: Dict[str, Any] = {
            "seq": len(target_list),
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
        if extra:
            for k, v in extra.items():
                if v is not None:
                    ev[k] = v
        target_list.append(ev)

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

    # ── Overlap cache, vectorized scoring & neighbor discovery ───────────────

    def _ensure_overlap_cache(self) -> None:
        if (not self.config.direct_memory_only and self.config.use_overlap_cache
                and self._overlap_cache is None and self.current_member_num > 2):
            self.refresh_overlap_cache()

    def _build_clear_fast_ctx(self) -> Optional[Dict[str, Any]]:
        """Precompute exact vectorized (N, N) static part of `clear` decision scores for get_neighbors()."""
        members = self.current_members
        n = len(members)
        direct = self.config.direct_memory_only
        if not direct and (n < 8 or not self.config.use_overlap_cache):
            return None
        if self.enable_learning and bool(self.config.learning_heuristics):
            return None
        self._ensure_overlap_cache()
        cache = self._overlap_cache
        rel = self.relationship_dict
        if (not direct and (cache is None or len(cache) != 3)) or len(rel) != 3:
            return None

        inv_prod = 1.0 / Member._MAX_PRODUCTIVITY
        inv_vit = 1.0 / Member._MAX_VITALITY
        cargo_scale = Member._CARGO_SCALE
        inv_age = 1.0 / Member._MAX_AGE
        inv_nb = 1.0 / Member._MAX_NEIGHBOR
        inv_rel_score = 1.0 / Member._RELATION_SCORE_SCALE
        s0, s1, s2 = Member._RELATION_SCALES

        # Per-member invariant features (0..3) and live neighbor count (4)
        s_mat = np.empty((n, 4), dtype=np.float64)
        nb_feat = np.empty(n, dtype=np.float64)
        W = np.empty((n, 23), dtype=np.float64)
        id_to_idx: Dict[int, int] = {}
        for i, m in enumerate(members):
            id_to_idx[m.id] = i
            s_mat[i, 0] = m.overall_productivity * inv_prod
            s_mat[i, 1] = m.vitality * inv_vit
            s_mat[i, 2] = math.tanh(m.cargo * cargo_scale)
            s_mat[i, 3] = m.age * inv_age
            nb_feat[i] = math.tanh(len(m.current_clear_list) * inv_nb)
            w = m.parameter_dict.get("clear")
            if w is None or w.shape[0] != 23:
                w = m._ensure_parameter_length("clear")
            W[i, :] = w
        if direct:
            W[:, self.config.inactive_input_indices()] = 0.0

        # Self terms (0..3 + bias 22) and target state terms (5..8)
        self_term = np.sum(W[:, 0:4] * s_mat, axis=1) + W[:, 22]  # (N,)
        scores = self_term[:, None] + (W[:, 5:9] @ s_mat.T)       # (N, N)

        # Pairwise overlaps (10..12)
        if not direct:
            scores += W[:, 10:11] * cache["victim"]
            scores += W[:, 11:12] * cache["benefit"]
            scores += W[:, 12:13] * cache["benefit_land"]

        # Pairwise cumulative relationships (13..18)
        rv = np.tanh(np.nan_to_num(rel["victim"], nan=0.0) * s0)
        rb = np.tanh(np.nan_to_num(rel["benefit"], nan=0.0) * s1)
        rl = np.tanh(np.nan_to_num(rel["benefit_land"], nan=0.0) * s2)
        scores += W[:, 13:14] * rv + W[:, 14:15] * rv.T
        scores += W[:, 15:16] * rb + W[:, 16:17] * rb.T
        scores += W[:, 17:18] * rl + W[:, 18:19] * rl.T

        # Sparse recent interaction memory (19..20)
        if not direct:
            r_help = np.zeros((n, n), dtype=np.float64)
            r_harm = np.zeros((n, n), dtype=np.float64)
            for i, m in enumerate(members):
                mem = m.interaction_memory
                br = mem["benefit_received"]
                lr = mem["land_received"]
                ar = mem["attack_received"]
                if br:
                    for oid, val in br.items():
                        j = id_to_idx.get(oid)
                        if j is not None:
                            r_help[i, j] += float(val)
                if lr:
                    for oid, val in lr.items():
                        j = id_to_idx.get(oid)
                        if j is not None:
                            r_help[i, j] += 2.0 * float(val)
                if ar:
                    for oid, val in ar.items():
                        j = id_to_idx.get(oid)
                        if j is not None:
                            r_harm[i, j] = float(val)
            scores += W[:, 19:20] * np.tanh(r_help * inv_rel_score)
            scores += W[:, 20:21] * np.tanh(r_harm * inv_rel_score)

        # Team color similarity (21)
        if self.config.color_visible:
            colors = np.array([m._current_color for m in members], dtype=np.float64)
            diff = np.abs(colors[:, None, :] - colors[None, :, :])
            exact = np.all(diff <= 1e-5, axis=2)
            if getattr(self.config, "color_similarity_mode", "exact") == "legacy_rgb":
                dists = np.sqrt(np.sum(diff * diff, axis=2))
                c_sim = np.where(exact, 1.0, np.clip(1.0 - dists / 441.6729559, 0.0, 1.0))
            else:
                c_sim = exact.astype(np.float64)
            scores += W[:, 21:22] * c_sim

        return {
            "static_scores": scores,
            "w4": W[:, 4].copy(),
            "w9": W[:, 9].copy(),
            "nb_feat": nb_feat,
            "threshold": float(self.decision_threshold),
            "record_inputs": self.learning_mode != "none",
        }

    def _batch_member_decision_scores(
        self,
        member: Member,
        decision_name: str,
        objs: List[Member],
    ) -> np.ndarray:
        """Vectorized exact evaluation of `member.decision_score(decision_name, obj)` for many targets."""
        k = len(objs)
        pi = member.surviver_id
        cache = self._overlap_cache
        rel = self.relationship_dict
        w = member.parameter_dict.get(decision_name)
        if w is None or w.shape[0] != 23:
            w = member._ensure_parameter_length(decision_name)

        inv_prod = 1.0 / Member._MAX_PRODUCTIVITY
        inv_vit = 1.0 / Member._MAX_VITALITY
        cargo_scale = Member._CARGO_SCALE
        inv_age = 1.0 / Member._MAX_AGE
        inv_nb = 1.0 / Member._MAX_NEIGHBOR
        inv_rel_score = 1.0 / Member._RELATION_SCORE_SCALE
        s0, s1, s2 = Member._RELATION_SCALES

        v0 = member.overall_productivity * inv_prod
        v1 = member.vitality * inv_vit
        v2 = math.tanh(member.cargo * cargo_scale)
        v3 = member.age * inv_age
        direct = self.config.direct_memory_only
        v4 = 0.0 if direct else math.tanh(len(member.current_clear_list) * inv_nb)
        self_bias = (
            float(w[0]) * v0 + float(w[1]) * v1 + float(w[2]) * v2
            + float(w[3]) * v3 + float(w[4]) * v4 + float(w[22])
        )

        oi_arr = np.empty(k, dtype=np.intp)
        v5 = np.empty(k, dtype=np.float64)
        v6 = np.empty(k, dtype=np.float64)
        v7 = np.empty(k, dtype=np.float64)
        v8 = np.empty(k, dtype=np.float64)
        v9 = np.empty(k, dtype=np.float64)
        v19 = np.empty(k, dtype=np.float64)
        v20 = np.empty(k, dtype=np.float64)

        mem = member.interaction_memory
        br = mem["benefit_received"]
        lr = mem["land_received"]
        ar = mem["attack_received"]
        tanh = math.tanh
        for idx, o in enumerate(objs):
            oi_arr[idx] = o.surviver_id
            v5[idx] = o.overall_productivity * inv_prod
            v6[idx] = o.vitality * inv_vit
            v7[idx] = tanh(o.cargo * cargo_scale)
            v8[idx] = o.age * inv_age
            if direct:
                v9[idx] = v19[idx] = v20[idx] = 0.0
                continue
            v9[idx] = tanh(len(o.current_clear_list) * inv_nb)
            oid = o.id
            rh = br.get(oid, 0.0) + 2.0 * lr.get(oid, 0.0)
            v19[idx] = tanh(rh * inv_rel_score) if rh != 0.0 else 0.0
            ra = ar.get(oid, 0.0)
            v20[idx] = tanh(ra * inv_rel_score) if ra != 0.0 else 0.0

        scores = (
            self_bias
            + float(w[5]) * v5 + float(w[6]) * v6 + float(w[7]) * v7
            + float(w[8]) * v8 + float(w[9]) * v9
            + float(w[19]) * v19 + float(w[20]) * v20
        )

        if not direct:
            scores += float(w[10]) * cache["victim"][pi, oi_arr]
            scores += float(w[11]) * cache["benefit"][pi, oi_arr]
            scores += float(w[12]) * cache["benefit_land"][pi, oi_arr]

        r_v = rel["victim"]
        r_b = rel["benefit"]
        r_l = rel["benefit_land"]
        scores += float(w[13]) * np.tanh(r_v[pi, oi_arr] * s0)
        scores += float(w[14]) * np.tanh(r_v[oi_arr, pi] * s0)
        scores += float(w[15]) * np.tanh(r_b[pi, oi_arr] * s1)
        scores += float(w[16]) * np.tanh(r_b[oi_arr, pi] * s1)
        scores += float(w[17]) * np.tanh(r_l[pi, oi_arr] * s2)
        scores += float(w[18]) * np.tanh(r_l[oi_arr, pi] * s2)

        if self.config.color_visible and float(w[21]) != 0.0:
            c1 = member._current_color
            c1r, c1g, c1b = float(c1[0]), float(c1[1]), float(c1[2])
            if getattr(self.config, "color_similarity_mode", "exact") == "legacy_rgb":
                v21 = np.empty(k, dtype=np.float64)
                for idx, o in enumerate(objs):
                    c2 = o._current_color
                    dr = c1r - float(c2[0])
                    dg = c1g - float(c2[1])
                    db = c1b - float(c2[2])
                    if abs(dr) <= 1e-5 and abs(dg) <= 1e-5 and abs(db) <= 1e-5:
                        v21[idx] = 1.0
                    else:
                        sc = 1.0 - math.sqrt(dr * dr + dg * dg + db * db) / 441.6729559
                        v21[idx] = sc if sc > 0.0 else 0.0
                scores += float(w[21]) * v21
            else:
                w21 = float(w[21])
                for idx, o in enumerate(objs):
                    c2 = o._current_color
                    if (
                        abs(c1r - float(c2[0])) <= 1e-5
                        and abs(c1g - float(c2[1])) <= 1e-5
                        and abs(c1b - float(c2[2])) <= 1e-5
                    ):
                        scores[idx] += w21

        return scores

    def _shuffle_neighbor_permissions(self, graph: Dict[str, Any], scores: np.ndarray) -> np.ndarray:
        """Randomize whom each owner admits across shared borders, preserving that owner's count.

        Keep decisions about distant travelers intact. The set of people who
        ultimately reach a destination may change, even with identical quotas.
        """
        permits = scores > self.decision_threshold
        rng = np.random.default_rng([int(self._random_seed), self.current_round, 937])
        owners = graph["comp_owner"]
        self.last_changed_permissions = 0
        for owner in self.current_members:
            adjacent = sorted({
                owners[nb].surviver_id
                for cid in graph["member_comps"].get(owner.id, ())
                for nb in graph["comp_adj_comps"][cid]
                if owners[nb] is not owner
            })
            if len(adjacent) < 2:
                continue
            row = permits[owner.surviver_id]
            original = row[adjacent]
            shuffled = rng.permutation(original)
            self.last_changed_permissions += int(np.count_nonzero(original != shuffled))
            row[adjacent] = shuffled
        return permits

    def get_neighbors(self) -> None:
        self.last_changed_permissions = 0
        if not self.current_members:
            return
        self._ensure_overlap_cache()
        comp_graph = self.land.build_component_graph()
        static_p = self.config.static_clear_prob
        if self.config.shuffle_neighbor_permissions:
            if not self.config.direct_memory_only or static_p is not None or self.enable_learning:
                raise ValueError("Shuffling requires direct memory, inherited decisions and no static override")
            # With no reach-count cues these scores are fixed throughout the search.
            ctx = self._build_clear_fast_ctx()
            self._static_clear_matrix = self._shuffle_neighbor_permissions(comp_graph, ctx["static_scores"])
            fast_ctx = None
        elif static_p is not None:
            n = len(self.current_members)
            p_clamped = float(np.clip(float(static_p), 0.0, 1.0))
            if p_clamped <= 0.0:
                mat = np.zeros((n, n), dtype=bool)
            elif p_clamped >= 1.0:
                mat = np.ones((n, n), dtype=bool)
            else:
                mat = self._rng.uniform(0.0, 1.0, size=(n, n)) < p_clamped
            np.fill_diagonal(mat, True)
            self._static_clear_matrix = mat
            fast_ctx = None
        else:
            self._static_clear_matrix = None
            fast_ctx = self._build_clear_fast_ctx()
        self._clear_fast_ctx = fast_ctx
        inv_nb = 1.0 / Member._MAX_NEIGHBOR
        try:
            for member in self.current_members:
                self._get_neighbors(member, backend="inner product", component_graph=comp_graph)
                if fast_ctx is not None and member.surviver_id is not None:
                    fast_ctx["nb_feat"][member.surviver_id] = math.tanh(
                        len(member.current_clear_list) * inv_nb
                    )
        finally:
            self._clear_fast_ctx = None
            self._static_clear_matrix = None

    # ── Target selection (programmatic inner-product decisions) ──────────────

    def _is_living(self, member: Member) -> bool:
        sid = member.surviver_id
        return (
            sid is not None
            and 0 <= sid < len(self.current_members)
            and self.current_members[sid] is member
        )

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
        *,
        max_results: Optional[int] = None,
        shuffle_candidates: bool = False,
    ) -> List[Member]:
        if not target_list:
            return []

        self._ensure_overlap_cache()

        candidates = list(target_list) if shuffle_candidates else target_list
        if shuffle_candidates and len(candidates) > 1:
            self._rng.shuffle(candidates)

        selected_target: List[Member] = []
        selected_ids: Set[int] = set()
        member_dec_cache: Dict[int, bool] = {}
        bilateral_dec_cache: Dict[int, bool] = {}
        check_prob = prob_of_action < 1.0
        limit = None if (max_results is None or max_results <= 0) else int(max_results)

        # Vectorized fast-path when scoring many candidates for a non-heuristic member
        use_batch = (
            len(candidates) >= 8
            and (backend is None or backend == "inner product")
            and not (member.enable_learning and getattr(member, "use_learning_heuristics", False))
            and (self.config.direct_memory_only
                 or (self._overlap_cache is not None and len(self._overlap_cache) == 3))
            and len(self.relationship_dict) == 3
            and member.surviver_id is not None
        )
        if use_batch:
            threshold = float(self.decision_threshold)
            # Filter unique eligible candidates first (preserving order) so batch scoring only touches valid targets
            filtered: List[Tuple[Optional[Member], Member]] = []
            unique_objs: List[Member] = []
            seen_u: Set[int] = set()
            for tgt in candidates:
                if check_prob and self._rng.uniform(0, 1) > prob_of_action:
                    continue
                if isinstance(tgt, tuple):
                    land_owner, obj = tgt
                elif isinstance(tgt, Member):
                    obj = tgt
                    land_owner = None
                else:
                    raise ValueError("请在列表中输入正确的目标：成员、或（土地主人，成员）")
                oid = obj.id
                if obj is member or obj.autopsy() or obj.surviver_id is None:
                    continue
                if other_requirements is not None and not other_requirements(member, obj):
                    continue
                filtered.append((land_owner, obj))
                if oid not in seen_u:
                    seen_u.add(oid)
                    unique_objs.append(obj)

            if not unique_objs:
                return []

            scores = self._batch_member_decision_scores(member, decision_name, unique_objs)
            score_by_id: Dict[int, float] = {
                o.id: float(scores[i]) for i, o in enumerate(unique_objs)
            }
            best_obj: Optional[Member] = None
            best_fired = False
            best_score = -1e18

            for land_owner, obj in filtered:
                oid = obj.id
                if oid in selected_ids:
                    continue
                sc = score_by_id[oid]
                dec_ok = sc > threshold
                if dec_ok:
                    if (not best_fired) or (sc >= best_score):
                        best_fired = True
                        best_score = sc
                        best_obj = obj
                elif (not best_fired) and (sc > best_score):
                    best_score = sc
                    best_obj = obj

                if not dec_ok:
                    continue

                if bilateral:
                    bi_ok = bilateral_dec_cache.get(oid)
                    if bi_ok is None:
                        bi_ok = obj.decision(
                            decision_name,
                            member,
                            self,
                            backend=backend,
                            logger=self._logger,
                        )
                        bilateral_dec_cache[oid] = bi_ok
                    if not bi_ok:
                        continue

                if land_owner_decision and land_owner is not None:
                    if not land_owner.decision(
                        land_owner_decision,
                        obj,
                        self,
                        backend=backend,
                    ):
                        continue

                if self.learning_mode != "none":
                    # Record exact decision-time input vector for fired actions
                    member.decision(decision_name, obj, self, backend=backend, logger=self._logger)

                selected_ids.add(oid)
                selected_target.append(obj)
                if limit is not None and len(selected_target) >= limit:
                    break

            # Keep Glass Brain `last_decisions` populated on the top candidate without scalar spam
            if best_obj is not None and self.learning_mode == "none":
                member.decision(decision_name, best_obj, self, backend=backend, logger=self._logger)

            return selected_target

        for tgt in candidates:
            if check_prob and self._rng.uniform(0, 1) > prob_of_action:
                continue

            if isinstance(tgt, tuple):
                land_owner, obj = tgt
            elif isinstance(tgt, Member):
                obj = tgt
                land_owner = None
            else:
                raise ValueError("请在列表中输入正确的目标：成员、或（土地主人，成员）")

            oid = obj.id
            if oid in selected_ids or obj is member or obj.autopsy():
                continue

            if other_requirements is not None and not other_requirements(member, obj):
                continue

            dec_ok = member_dec_cache.get(oid)
            if dec_ok is None:
                dec_ok = member.decision(
                    decision_name,
                    obj,
                    self,
                    backend=backend,
                    logger=self._logger,
                )
                member_dec_cache[oid] = dec_ok
            if not dec_ok:
                continue

            if bilateral:
                bi_ok = bilateral_dec_cache.get(oid)
                if bi_ok is None:
                    bi_ok = obj.decision(
                        decision_name,
                        member,
                        self,
                        backend=backend,
                        logger=self._logger,
                    )
                    bilateral_dec_cache[oid] = bi_ok
                if not bi_ok:
                    continue

            if land_owner_decision and land_owner is not None:
                if not land_owner.decision(
                    land_owner_decision,
                    obj,
                    self,
                    backend=backend,
                ):
                    continue

            selected_ids.add(oid)
            selected_target.append(obj)
            if limit is not None and len(selected_target) >= limit:
                break

        return selected_target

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
        self._round_synergy_volume.clear()

    # ── Core evolutionary simulation phases ──────────────────────────────────

    def produce(self) -> None:
        """Increase each member's cargo based on productivity, land fertility, and season."""
        mult = self.season_multiplier
        for member in self.current_members:
            produced = member.produce(season_multiplier=mult)
            self.record_total_production[-1] += produced
            self.round_total_production += produced
            if self._in_step:
                self._ledger_for(member)["harvested"] += float(produced)

    def _attack(self, member_1: Member, member_2: Member) -> None:
        if member_1 is member_2 or member_1.autopsy() or member_2.autopsy():
            return
        if not self._is_living(member_1) or not self._is_living(member_2):
            return

        self._round_attack_pairs.add((int(member_1.id), int(member_2.id)))
        self._round_attack_pairs.add((int(member_2.id), int(member_1.id)))

        from_pos = self._member_anchor_pos(member_1)
        to_pos = self._member_anchor_pos(member_2)
        actor_rgb_before = [int(c) for c in member_1._current_color]
        target_rgb_before = [int(c) for c in member_2._current_color]
        same_color = _same_rgb(member_1._current_color, member_2._current_color)
        was_founder_color = _same_rgb(member_1._current_color, member_1._color)
        coalition_id_before = int(member_1.coalition_id)
        c1_rgb = member_1._current_color
        coalition_size_before = sum(
            1
            for m in self.current_members
            if _same_rgb(m._current_color, c1_rgb)
        )

        vit1_before = float(member_1.vitality)
        vit2_before = float(member_2.vitality)
        land1_before = int(member_1.land_num)
        land2_before = int(member_2.land_num)

        strength_1 = float(member_1.strength)
        steal_1 = float(min(member_1.steal, member_2.cargo))

        # Attacker pays raid energy cost
        attack_cost = max(0.0, float(self.config.attack_cost))
        attack_cost_paid = 0.0
        if attack_cost > 0.0:
            new_vit1 = max(0.0, float(member_1.vitality) - attack_cost)
            attack_cost_paid = float(member_1.vitality) - new_vit1
            member_1.vitality = new_vit1

        # Apply combat damage & loot transfer
        member_2.vitality -= strength_1
        member_2.cargo = max(0.0, float(member_2.cargo) - steal_1)
        loot_eff = max(0.0, float(self.config.loot_efficiency))
        loot_gained = 0.0
        if loot_eff > 0.0 and steal_1 > 0.0:
            loot_gained = steal_1 * loot_eff
            member_1.cargo += loot_gained

        defender_dead = member_2.autopsy()

        # Surviving defender retaliates
        retaliation_rate = max(0.0, float(self.config.retaliation_rate))
        retaliation_dmg = 0.0
        if not defender_dead and retaliation_rate > 0.0:
            retaliation = float(member_2.strength) * retaliation_rate
            prev_v1 = float(member_1.vitality)
            member_1.vitality = max(0.0, prev_v1 - retaliation)
            retaliation_dmg = prev_v1 - float(member_1.vitality)

        vit1_after = float(member_1.vitality)
        vit2_after = float(member_2.vitality)
        recoil_total = max(0.0, vit1_before - vit1_after)

        e1 = self._ledger_for(member_1)
        e2 = self._ledger_for(member_2)
        e1["raids_made"] += 1
        e1["raid_self_damage"] += recoil_total
        e1["loot_gained"] += loot_gained
        e1["min_vit"] = min(float(e1["min_vit"]), vit1_after)

        e2["raids_received"] += 1
        e2["combat_taken"] += strength_1
        e2["steal_lost"] += steal_1
        e2["min_vit"] = min(float(e2["min_vit"]), vit2_after)
        e2["attackers"].append(
            {
                "id": int(member_1.id),
                "name": str(member_1.name),
                "damage": round(strength_1, 2),
                "steal": round(steal_1, 2),
            }
        )

        self.relationship_modify("victim", member_2, member_1, strength_1 + steal_1)
        self._record_actions("attack", member_1, member_2, strength_1 + steal_1)

        attacker_dead = member_1.autopsy()

        recoil_note = f"; recoil -{recoil_total:.1f} HP" if recoil_total > 0.05 else ""
        atk_summary = (
            f"{member_1.name} raided {member_2.name} "
            f"(-{strength_1:.1f} HP, stole {steal_1:.1f} food{recoil_note})"
        )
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
            extra={
                "phase": "fight",
                "actor_name": str(member_1.name),
                "target_name": str(member_2.name),
                "damage": round(strength_1, 2),
                "steal": round(steal_1, 2),
                "loot_gained": round(loot_gained, 2),
                "attack_cost": round(attack_cost_paid, 2),
                "retaliation": round(retaliation_dmg, 2),
                "actor_vit_before": round(vit1_before, 2),
                "actor_vit_after": round(vit1_after, 2),
                "target_vit_before": round(vit2_before, 2),
                "target_vit_after": round(vit2_after, 2),
                "defender_died": bool(defender_dead),
                "attacker_died": bool(attacker_dead),
                "summary": atk_summary,
            },
        )

        if defender_dead:
            vacated_tiles = list(member_2.owned_land)
            kill_detail = (
                f"{member_2.name} (age {member_2.age}) was slain by {member_1.name}'s raid "
                f"(-{strength_1:.1f} HP from {vit2_before:.1f} HP; {land2_before} tiles vacated, "
                f"{member_2.cargo:.0f} food left)."
            )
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
                extra={
                    "phase": "fight",
                    "actor_name": str(member_1.name),
                    "target_name": str(member_2.name),
                    "damage": round(strength_1, 2),
                    "land_lost": land2_before,
                    "summary": f"{member_1.name} defeated {member_2.name} in combat (-{strength_1:.1f} HP)",
                },
            )
            self._record_death_event(
                member_2,
                phase="fight",
                cause="combat_killed",
                cause_label=f"Slain by {member_1.name}",
                detail=kill_detail,
                pos=to_pos,
                killer=member_1,
                same_color=same_color,
                land_lost=land2_before,
                cargo_left=float(member_2.cargo),
                vit_before_upkeep=0.0,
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
                        self._record_single_action("expand", member_1, 1.0)
                        e1["land_claimed"] += 1
                        self._emit_event(
                            "colonize",
                            member_1.id,
                            member_2.id,
                            from_pos,
                            [int(chosen[0]), int(chosen[1])],
                            round(float(self.land.fertility[chosen]), 2),
                            actor_rgb_before,
                            target_rgb_before,
                            same_color,
                            coalition_id_before,
                            extra={
                                "phase": "fight",
                                "actor_name": str(member_1.name),
                                "target_name": str(member_2.name),
                                "conquest": True,
                                "summary": f"{member_1.name} seized tile ({chosen[0]}, {chosen[1]}) from fallen {member_2.name}",
                            },
                        )
                    else:
                        self._expand(member_1)
                else:
                    self._expand(member_1)

        if attacker_dead and member_1 in self.current_members:
            recoil_detail = (
                f"{member_1.name} (age {member_1.age}) died from raid energy & fight-back "
                f"(-{recoil_total:.1f} HP from {vit1_before:.1f} HP) while raiding {member_2.name} "
                f"({land1_before} tiles vacated, {member_1.cargo:.0f} food left)."
            )
            self._record_death_event(
                member_1,
                phase="fight",
                cause="combat_recoil",
                cause_label=f"Died raiding {member_2.name}",
                detail=recoil_detail,
                pos=from_pos,
                killer=member_2,
                same_color=same_color,
                land_lost=land1_before,
                cargo_left=float(member_1.cargo),
                vit_before_upkeep=0.0,
            )
            self.declare_dead(member_1)
            return

        # Attacking a member of the same color group breaks coalition alignment / triggers schism
        if self.config.color_schisms and same_color:
            if was_founder_color:
                if self.config.fresh_schism_color:
                    member_1._current_color = self._fresh_distinct_color(
                        avoid_colors=[member_1._current_color, member_2._current_color]
                    )
                    member_1.coalition_id = self._next_coalition_id()
                    self._record_schism_immunity(member_1, coalition_id_before, member_2)
                    new_rgb = [int(c) for c in member_1._current_color]
                    self._emit_event(
                        "schism",
                        member_1.id,
                        member_2.id,
                        from_pos,
                        to_pos,
                        strength_1 + steal_1,
                        new_rgb,
                        target_rgb_before,
                        True,
                        coalition_id_before,
                        extra={
                            "phase": "fight",
                            "actor_name": str(member_1.name),
                            "target_name": str(member_2.name),
                            "old_coalition_id": coalition_id_before,
                            "new_coalition_id": int(member_1.coalition_id),
                            "old_rgb": actor_rgb_before,
                            "new_rgb": new_rgb,
                            "summary": f"{member_1.name} betrayed teammate {member_2.name} and broke into a new team",
                        },
                    )
                else:
                    member_1._current_color = member_1._color.copy()
            else:
                revert_rgb = member_1._color.copy()
                if self.config.fresh_schism_color and any(
                    other is not member_1 and _same_rgb(other._current_color, revert_rgb)
                    for other in self.current_members
                ):
                    revert_rgb = self._fresh_distinct_color(
                        avoid_colors=[member_1._current_color, member_2._current_color, revert_rgb]
                    )
                member_1._current_color = revert_rgb
                member_1.coalition_id = self._next_coalition_id()
                self._record_schism_immunity(member_1, coalition_id_before, member_2)
                if coalition_size_before >= 2:
                    new_rgb = [int(c) for c in member_1._current_color]
                    self._emit_event(
                        "schism",
                        member_1.id,
                        member_2.id,
                        from_pos,
                        to_pos,
                        strength_1 + steal_1,
                        new_rgb,
                        target_rgb_before,
                        True,
                        coalition_id_before,
                        extra={
                            "phase": "fight",
                            "actor_name": str(member_1.name),
                            "target_name": str(member_2.name),
                            "old_coalition_id": coalition_id_before,
                            "new_coalition_id": int(member_1.coalition_id),
                            "old_rgb": actor_rgb_before,
                            "new_rgb": new_rgb,
                            "summary": f"{member_1.name} betrayed teammate {member_2.name} and split away",
                        },
                    )

    def fight(self, prob_to_fight: float = 1.0) -> None:
        """Execute combat decisions among reachable neighbors."""
        for member in self.shuffled_members:
            if member.autopsy() or not self._is_living(member):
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
                if member.autopsy() or not self._is_living(member):
                    break
                self._attack(member, target)

    def _offer(
        self,
        member_1: Member,
        member_2: Member,
        parameter_influence: bool = True,
        propagate_color: bool = True,
        *,
        apply_synergy: bool = True,
        spend_cap: Optional[float] = None,
        endowment: bool = False,
    ) -> float:
        """Transfer cargo from member_1 to member_2; optionally propagate genes & coalition color."""
        if member_1 is member_2 or member_1.autopsy() or member_2.autopsy():
            return 0.0
        if not self._is_living(member_1) or not self._is_living(member_2):
            return 0.0
        raw_amount = float(member_1.offer)
        if spend_cap is not None:
            raw_amount = min(raw_amount, max(0.0, float(spend_cap)))
        amount = min(raw_amount, max(0.0, float(member_1.cargo)))
        if amount < 1.0:
            return 0.0

        from_pos = self._member_anchor_pos(member_1)
        to_pos = self._member_anchor_pos(member_2)
        actor_rgb = [int(c) for c in member_1._current_color]
        target_rgb = [int(c) for c in member_2._current_color]
        same_color = _same_rgb(member_1._current_color, member_2._current_color)

        synergy = max(0.0, float(self.config.trade_synergy)) if apply_synergy else 1.0
        if synergy > 1.0:
            max_vol = float(getattr(self.config, "max_trade_synergy_volume", 0.0))
            if max_vol > 0.0:
                syn_map = getattr(self, "_round_synergy_volume", None)
                if syn_map is None:
                    syn_map = {}
                    self._round_synergy_volume = syn_map
                used = syn_map.get(member_1.id, 0.0)
                eligible = min(amount, max(0.0, max_vol - used))
                syn_map[member_1.id] = used + eligible
                gained = amount + eligible * (synergy - 1.0)
            else:
                gained = amount * synergy
        else:
            gained = amount * synergy

        member_2.cargo += gained
        member_1.cargo -= amount

        self.relationship_modify("benefit", member_2, member_1, amount)
        if amount > 1e-15:
            e1 = self._ledger_for(member_1)
            e2 = self._ledger_for(member_2)
            e1["gifts_sent"] += 1
            e1["gift_food_sent"] += amount
            e2["gifts_received"] += 1
            e2["gift_food_received"] += gained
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
                extra={
                    "phase": "reproduce" if endowment else "trade",
                    "actor_name": str(member_1.name),
                    "target_name": str(member_2.name),
                    "gained": round(gained, 2),
                    "synergy_bonus": round(gained - amount, 2),
                    "summary": f"{member_1.name} gifted {amount:.1f} food to {member_2.name} (+{gained:.1f} received)",
                },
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
        return amount

    def trade(self, prob_to_trade: float = 1.0) -> None:
        """Execute resource-offering / cultural-exchange decisions with synchronous cargo & color budgets."""
        pre_trade_cargo: Dict[int, float] = {m.id: float(m.cargo) for m in self.current_members}
        spent_in_trade: Dict[int, float] = {}
        max_targets = int(getattr(self.config, "max_trade_targets", 0))

        self._begin_color_phase()
        try:
            for member in self.shuffled_members:
                if member.autopsy() or not self._is_living(member):
                    continue
                if pre_trade_cargo.get(member.id, 0.0) * Member._MIN_OFFER_PERCENTAGE < Member._MIN_OFFER:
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
                    max_results=(max_targets if max_targets > 0 else None),
                    shuffle_candidates=True,
                )
                for target in trade_list:
                    remaining_budget = pre_trade_cargo.get(member.id, 0.0) - spent_in_trade.get(member.id, 0.0)
                    if remaining_budget < 1.0:
                        break
                    sent = self._offer(
                        member,
                        target,
                        parameter_influence=True,
                        apply_synergy=True,
                        spend_cap=remaining_budget,
                    )
                    if sent > 0.0:
                        spent_in_trade[member.id] = spent_in_trade.get(member.id, 0.0) + sent
        finally:
            self._commit_color_phase()

    def _expand(self, member: Member) -> None:
        """Claim an adjacent/reachable passable empty tile."""
        self._maintain_neighbor_list(member)
        if len(member.current_empty_loc_list) > 0:
            loc = member.current_empty_loc_list[0]
            if self.land[loc] is None and bool(self.land.passable[loc]):
                from_pos = self._member_anchor_pos(member)
                self._acquire_land(member, loc)
                self._record_single_action("expand", member, 1.0)
                self._ledger_for(member)["land_claimed"] += 1
                rgb = [int(c) for c in member._current_color]
                fert = float(self.land.fertility[loc])
                self._emit_event(
                    "colonize",
                    member.id,
                    None,
                    from_pos,
                    [int(loc[0]), int(loc[1])],
                    round(fert, 2),
                    rgb,
                    rgb,
                    False,
                    int(member.coalition_id),
                    extra={
                        "phase": "colonize",
                        "actor_name": str(member.name),
                        "summary": f"{member.name} expanded to tile ({loc[0]}, {loc[1]}) ({fert:.1f}× soil)",
                    },
                )

    def colonize(self) -> None:
        """Each member claims one reachable empty tile if available."""
        for member in self.shuffled_members:
            if member.autopsy() or not self._is_living(member):
                continue
            self._expand(member)

    def consume(self) -> None:
        """Optionally heal from stored cargo, deduct metabolic upkeep, settle deaths, then recover & spoil."""
        recover_first = bool(getattr(self.config, "recover_before_upkeep", True))
        for member in list(self.current_members):
            entry = self._ledger_for(member)
            if recover_first:
                vit_pre_heal = float(member.vitality)
                member.recover()
                entry["recovered"] += max(0.0, float(member.vitality) - vit_pre_heal)

            vit_before = float(member.vitality)
            upkeep_due = float(member.consumption)
            consumption = member.consume()
            self.record_total_consumption[-1] += consumption
            self.round_total_consumption += consumption

            entry["vit_before_upkeep"] = vit_before
            entry["upkeep"] = upkeep_due
            entry["min_vit"] = min(float(entry["min_vit"]), float(member.vitality))

            if member.autopsy():
                pos = self._member_anchor_pos(member)
                age_now = int(member.age)
                cargo_left = float(member.cargo)
                land_lost = int(member.land_num)
                combat_taken = float(entry["combat_taken"])
                raid_self = float(entry["raid_self_damage"])

                if (combat_taken + raid_self) > 0.01:
                    cause = "upkeep_after_combat"
                    cause_label = f"Age-{age_now} upkeep after combat"
                    parts = [f"{member.name} entered at {entry['vit_start']:.1f} HP"]
                    if combat_taken > 0.01:
                        atk_names = ", ".join(
                            dict.fromkeys(str(a["name"]) for a in entry.get("attackers", ()))
                        )
                        by_str = f" ({atk_names})" if atk_names else ""
                        parts.append(f"took -{combat_taken:.1f} HP from raids{by_str}")
                    if raid_self > 0.01:
                        parts.append(f"lost -{raid_self:.1f} HP in own raid recoil")
                    detail = (
                        f"{', '.join(parts)} → {vit_before:.1f} HP left, then age-{age_now} upkeep "
                        f"(-{upkeep_due:.1f} HP) killed them ({cargo_left:.0f} food left, "
                        f"{land_lost} tiles vacated)."
                    )
                elif upkeep_due >= float(type(member)._MAX_VITALITY) or (
                    vit_before >= 99.0 and upkeep_due >= vit_before
                ):
                    cause = "old_age"
                    cause_label = f"Old age (Age {age_now})"
                    detail = (
                        f"{member.name} reached age {age_now}: mandatory upkeep (-{upkeep_due:.1f} HP) "
                        f"exceeded remaining health ({vit_before:.1f} HP); {land_lost} tiles vacated "
                        f"({cargo_left:.0f} food left)."
                    )
                else:
                    cause = "starvation"
                    cause_label = "Starvation / upkeep"
                    detail = (
                        f"{member.name} (age {age_now}, {vit_before:.1f} HP) could not pay -{upkeep_due:.1f} HP "
                        f"upkeep ({cargo_left:.0f} food left, {land_lost} tiles vacated)."
                    )

                self._record_death_event(
                    member,
                    phase="consume",
                    cause=cause,
                    cause_label=cause_label,
                    detail=detail,
                    pos=pos,
                    killer=None,
                    same_color=False,
                    land_lost=land_lost,
                    cargo_left=cargo_left,
                    vit_before_upkeep=vit_before,
                    upkeep=upkeep_due,
                )
                self.declare_dead(member)

        granary_cap = float(getattr(self.config, "granary_cap", 100.0))
        spoilage_rate = float(getattr(self.config, "cargo_spoilage_rate", 0.0))
        for member in self.current_members:
            vit_pre_rec = float(member.vitality)
            member.recover()
            rec = max(0.0, float(member.vitality) - vit_pre_rec)
            entry = self._ledger_for(member)
            entry["recovered"] += rec
            if spoilage_rate > 0.0:
                spoiled = member.spoil_surplus(safe_cap=granary_cap, rate=spoilage_rate)
                if spoiled > 0.0:
                    entry["spoiled"] += spoiled

    def _offer_land(
        self,
        member_1: Member,
        member_2: Member,
        parameter_influence: bool = True,
        assigned_pos: Optional[np.ndarray] = None,
        propagate_color: bool = True,
        *,
        endowment: bool = False,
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
        same_color = _same_rgb(member_1._current_color, member_2._current_color)

        self._discard_land(member_1, farthest_pos)
        self._acquire_land(member_2, farthest_pos)
        self._ledger_for(member_1)["land_given"] += 1
        self._ledger_for(member_2)["land_received"] += 1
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
            extra={
                "phase": "reproduce" if endowment else "land",
                "actor_name": str(member_1.name),
                "target_name": str(member_2.name),
                "summary": f"{member_1.name} shared tile ({farthest_pos[0]}, {farthest_pos[1]}) with {member_2.name}",
            },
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
                if member.autopsy() or not self._is_living(member):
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
                    max_results=1,
                    shuffle_candidates=True,
                )
                if distr_list:
                    self._offer_land(member, distr_list[0], parameter_influence=True)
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

        c1_gift = self._offer(member_1, child, parameter_influence=False, propagate_color=False, apply_synergy=False, endowment=True)
        c2_gift = self._offer(member_2, child, parameter_influence=False, propagate_color=False, apply_synergy=False, endowment=True)

        center_pos = (member_1.center_of_land(self.land) + member_2.center_of_land(self.land)) / 2
        land_given_1 = 0
        land_given_2 = 0
        for _ in range(Member._LAND_HERITAGE):
            if member_1.land_num > 1:
                before = member_1.land_num
                self._offer_land(
                    member_1, child, parameter_influence=False, assigned_pos=center_pos, propagate_color=False, endowment=True
                )
                land_given_1 += max(0, before - member_1.land_num)
            if member_2.land_num > 1:
                before = member_2.land_num
                self._offer_land(
                    member_2, child, parameter_influence=False, assigned_pos=center_pos, propagate_color=False, endowment=True
                )
                land_given_2 += max(0, before - member_2.land_num)

        # Track Hamilton r=0.5 inclusive kin-endowment credit for opt-in kin_inclusive/multi_round learning
        child_vit_credit = 0.5 * float(vitality_base)
        child_cargo_credit = 0.5 * float(c1_gift + c2_gift)
        child_land_credit = 0.5 * float(land_given_1 + land_given_2)
        for parent in (member_1, member_2):
            acc = self._round_parental_credit.setdefault(parent.id, [0.0, 0.0, 0.0])
            acc[0] += child_vit_credit
            acc[1] += child_cargo_credit
            acc[2] += child_land_credit

        if not self.config.color_schisms and self.config.color_adopt_prob == 0.0:
            # The map can follow one parent's line without consuming a behavioral draw.
            parent = member_1 if self._color_rng.integers(2) == 0 else member_2
            child._current_color = parent._current_color.copy()
            child.coalition_id = int(parent.coalition_id)
        elif float(self.config.color_adopt_prob) > 0.0:
            if int(member_1.coalition_id) == int(member_2.coalition_id):
                color_parent = member_1
            elif getattr(self.config, "birth_color_mode", "random_parent") == "majority_parent":
                sizes = self._coalition_sizes()
                s1 = sizes.get(int(member_1.coalition_id), 1)
                s2 = sizes.get(int(member_2.coalition_id), 1)
                if s1 > s2:
                    color_parent = member_1
                elif s2 > s1:
                    color_parent = member_2
                else:
                    color_parent = member_1 if float(self._rng.uniform(0.0, 1.0)) < 0.5 else member_2
            else:
                color_parent = member_1 if float(self._rng.uniform(0.0, 1.0)) < 0.5 else member_2
            child._current_color = color_parent._current_color.copy()
            child.coalition_id = int(color_parent.coalition_id)
            child.last_color_change_round = int(self.current_round)

        child.recover()
        self._ledger_for(child, born=True)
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
            _same_rgb(child._current_color, member_1._current_color),
            int(child.coalition_id),
            extra={
                "phase": "reproduce",
                "actor_name": str(child.name),
                "target_name": str(member_1.name),
                "parent_ids": [int(member_1.id), int(member_2.id)],
                "parent_names": [str(member_1.name), str(member_2.name)],
                "summary": f"{member_1.name} & {member_2.name} had child {child.name} (Gen {child.generation})",
            },
        )
        return child

    def reproduce(self, prob_of_reproduce: float = 1.0) -> None:
        """Use the same start-of-round contact snapshot as raids and gifts."""
        for member in self.shuffled_members:
            if member.autopsy() or not self._is_living(member):
                continue
            self._maintain_neighbor_list(member)
            partner_ids = member.current_clear_list
            if self.config.adjacent_reproduction:
                # Direct refusals still share a border. Never cross a refused intermediate tile.
                partner_ids = partner_ids + member.current_self_blocked_list
            partner_list = self._find_targets(
                member=member,
                target_list=self._convert_id_list_to_member_list(partner_ids),
                decision_name="reproduce",
                prob_of_action=prob_of_reproduce,
                other_requirements=_requirement_for_reproduction,
                bilateral=True,
                land_owner_decision="",
                max_results=1,
                shuffle_candidates=True,
            )
            if partner_list:
                self._bear(member, partner_list[0])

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
        reward_mode = str(getattr(self.config, "learning_reward_mode", "myopic")).strip().lower()
        use_kin_credit = reward_mode in ("kin_inclusive", "multi_round")
        use_multi_round_trace = reward_mode == "multi_round"
        trace_decay = float(np.clip(getattr(self.config, "learning_trace_decay", 0.65), 0.0, 0.95))

        for member in self.current_members:
            prev = self._round_snapshot.get(member.id, (member.vitality, member.cargo, member.land_num))
            delta_vitality = member.vitality - prev[0]
            delta_cargo = member.cargo - prev[1]
            delta_land = member.land_num - prev[2]
            if use_kin_credit:
                credit = self._round_parental_credit.get(member.id)
                if credit is not None:
                    delta_vitality += credit[0]
                    delta_cargo += credit[1]
                    delta_land += credit[2]
            member.decay_interaction_memory()
            member.update_action_memory(action_counts.get(member.id, {}))
            rewards[member.id] = member.update_round_memory(
                delta_vitality,
                delta_cargo,
                delta_land,
                local_context,
                action_counts=action_counts.get(member.id, {}),
            )
        self._round_parental_credit = {}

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
                # Aggregate decision input vectors per actor so each active decision
                # receives ONE normalized reward-gradient step per round regardless of
                # target fan-out (and never trains on synthetic target_id < 0 sentinels).
                per_actor_vecs: Dict[int, List[np.ndarray]] = {}
                for (member_1, member_2) in self.round_action_dict.get(action_name, {}).keys():
                    if member_2 < 0 or member_1 not in rewards:
                        continue
                    actor = self.all_members[member_1]
                    if not actor.enable_learning or actor.autopsy():
                        continue
                    cached_vec = self._round_decision_inputs.get(member_1, {}).get(
                        (decision_name, member_2)
                    )
                    if cached_vec is not None:
                        per_actor_vecs.setdefault(member_1, []).append(cached_vec)
                        continue
                    try:
                        target = self.all_members[member_2]
                        if target.autopsy() or target.surviver_id is None:
                            continue
                        inputs = actor._generate_decision_inputs(target, self)
                        vec = np.array(
                            [inputs[name] for name in Member._DECISION_INPUT_NAMES],
                            dtype=float,
                        )
                        per_actor_vecs.setdefault(member_1, []).append(vec)
                    except Exception:
                        continue

                if use_multi_round_trace:
                    # Decay existing eligibility traces and reinforce active + recently active actions
                    for actor in self.current_members:
                        if not actor.enable_learning or actor.autopsy() or actor.id not in rewards:
                            continue
                        prev_tr = actor._learning_traces.get(decision_name)
                        vecs = per_actor_vecs.get(actor.id)
                        cur_vec = None
                        if vecs:
                            cur_vec = vecs[0] if len(vecs) == 1 else np.mean(vecs, axis=0)
                        if prev_tr is None and cur_vec is None:
                            continue
                        if prev_tr is None:
                            new_tr = cur_vec.copy()
                        elif cur_vec is None:
                            new_tr = prev_tr * trace_decay
                        else:
                            new_tr = prev_tr * trace_decay + cur_vec
                        if float(np.linalg.norm(new_tr)) < 1e-4:
                            actor._learning_traces.pop(decision_name, None)
                            continue
                        actor._learning_traces[decision_name] = new_tr
                        actor.apply_reward_update(decision_name, new_tr, rewards[actor.id])
                else:
                    for member_1, vecs in per_actor_vecs.items():
                        if not vecs:
                            continue
                        actor = self.all_members[member_1]
                        mean_vec = vecs[0] if len(vecs) == 1 else np.mean(vecs, axis=0)
                        actor.apply_reward_update(decision_name, mean_vec, rewards[member_1])

            for action_name, decision_name in action_map.items():
                _apply_update(action_name, decision_name)

        expand_counts: Dict[int, int] = {}
        for (member_1, _), val in self.round_action_dict.get("expand", {}).items():
            expand_counts[member_1] = expand_counts.get(member_1, 0) + int(round(float(val)))

        living_ids = {m.id for m in self.current_members}
        for member in self.current_members:
            counts = action_counts.get(member.id, {})
            member.last_round_actions = {
                "expand": int(expand_counts.get(member.id, 0)),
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

    def _finalize_round_ledger(self, completed_round: int) -> None:
        living_by_id = {int(m.id): m for m in self.current_members}
        finalized: List[Dict[str, Any]] = []
        for mid, raw in self._round_member_ledger.items():
            m = living_by_id.get(mid)
            if m is None and 0 <= mid < len(self.all_members):
                m = self.all_members[mid]
            if m is not None and not raw["died"]:
                raw["vit_end"] = float(m.vitality)
                raw["cargo_end"] = float(m.cargo)
                raw["land_end"] = int(m.land_num)
                raw["coalition_after"] = int(m.coalition_id)
                raw["rgb_after"] = [int(c) for c in m._current_color]
                raw["pos"] = self._member_anchor_pos(m)
            rec: Dict[str, Any] = {
                "round": int(completed_round),
                "id": int(raw["id"]),
                "name": str(raw["name"]),
                "age": int(raw["age"]),
                "generation": int(raw["generation"]),
                "rgb": list(raw["rgb_after"]),
                "coalition_before": int(raw["coalition_before"]),
                "coalition_after": int(raw["coalition_after"]),
                "pos": list(raw["pos"]),
                "vit_start": round(float(raw["vit_start"]), 2),
                "min_vit": round(float(raw["min_vit"]), 2),
                "vit_before_upkeep": round(float(raw["vit_before_upkeep"]), 2),
                "vit_end": round(float(raw["vit_end"]), 2),
                "cargo_start": round(float(raw["cargo_start"]), 1),
                "cargo_end": round(float(raw["cargo_end"]), 1),
                "land_start": int(raw["land_start"]),
                "land_end": int(raw["land_end"]),
                "harvested": round(float(raw["harvested"]), 1),
                "combat_taken": round(float(raw["combat_taken"]), 2),
                "raid_self_damage": round(float(raw["raid_self_damage"]), 2),
                "steal_lost": round(float(raw["steal_lost"]), 1),
                "loot_gained": round(float(raw["loot_gained"]), 1),
                "upkeep": round(float(raw["upkeep"]), 2),
                "recovered": round(float(raw["recovered"]), 2),
                "spoiled": round(float(raw.get("spoiled", 0.0)), 2),
                "raids_made": int(raw["raids_made"]),
                "raids_received": int(raw["raids_received"]),
                "gifts_sent": int(raw["gifts_sent"]),
                "gifts_received": int(raw["gifts_received"]),
                "gift_food_sent": round(float(raw["gift_food_sent"]), 1),
                "gift_food_received": round(float(raw["gift_food_received"]), 1),
                "land_claimed": int(raw["land_claimed"]),
                "land_given": int(raw["land_given"]),
                "land_received": int(raw["land_received"]),
                "born": bool(raw["born"]),
                "died": bool(raw["died"]),
                "death_cause": raw["death_cause"],
                "death_detail": raw["death_detail"],
            }
            finalized.append(rec)
            if m is not None and hasattr(m, "round_history"):
                m.round_history.append(rec)
        # Sort so dead & heavily affected creatures surface naturally
        finalized.sort(key=lambda r: (0 if r["died"] else 1, -r["combat_taken"] - r["raid_self_damage"], -r["land_end"], r["id"]))
        self.last_round_ledger = finalized
        self._round_member_ledger = {}

    def new_round(self, save_file: bool = False, log_status: bool = False) -> Dict[str, Any]:
        """Finalize the current round, update memories/metrics, rotate events, advance round & ages."""
        completed_round = int(self.current_round) + 1
        self._finalize_round_ledger(completed_round)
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

        self._in_step = True
        try:
            self.tile_churn *= np.float32(0.85)
            self._round_decision_inputs.clear()
            self._round_attack_pairs.clear()
            self._round_synergy_volume.clear()
            self._begin_round_ledger()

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
        finally:
            self._in_step = False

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
            "max_trade_synergy_volume": (0.0, 500.0),
            "granary_cap": (0.0, 2000.0),
            "cargo_spoilage_rate": (0.0, 0.9),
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
            "recover_before_upkeep",
            "fresh_schism_color",
            "direct_memory_only",
            "adjacent_reproduction",
            "color_schisms",
            "use_overlap_cache",
            "colonize",
            "strip_global_context",
            "learning_heuristics",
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
                elif key == "learning_heuristics":
                    for m in self.current_members:
                        m.use_learning_heuristics = bval
                        if bval and self.enable_learning and m.strategy_profile is None:
                            m.strategy_profile = str(
                                m._rng.choice(list(Member._STRATEGY_PROFILES.keys()))
                            )
                            m._apply_profile_scaling()
                        elif not bval:
                            m.strategy_profile = None
            elif key == "color_similarity_mode":
                mode = str(raw_val).strip().lower()
                if mode not in VALID_COLOR_SIMILARITY_MODES:
                    raise ValueError(f"Unknown color_similarity_mode: {raw_val!r}")
                cfg.color_similarity_mode = mode
            elif key == "birth_color_mode":
                mode = str(raw_val).strip().lower()
                if mode not in VALID_BIRTH_COLOR_MODES:
                    raise ValueError(f"Unknown birth_color_mode: {raw_val!r}")
                cfg.birth_color_mode = mode
            elif key == "season_period":
                cfg.season_period = max(4, int(raw_val))
            elif key == "color_cooldown":
                cfg.color_cooldown = int(np.clip(int(round(float(raw_val))), 0, 20))
            elif key == "max_trade_targets":
                cfg.max_trade_targets = max(0, int(round(float(raw_val))))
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
                use_h = bool(cfg.learning_heuristics)
                for m in self.current_members:
                    m.enable_learning = self.enable_learning
                    m.use_learning_heuristics = use_h
                    if self.enable_learning and use_h and m.strategy_profile is None:
                        m.strategy_profile = str(
                            m._rng.choice(list(Member._STRATEGY_PROFILES.keys()))
                        )
                        m._apply_profile_scaling()
                    elif not (self.enable_learning and use_h):
                        m.strategy_profile = None
                    m.sync_parameter_dict()
            elif key == "enable_learning":
                bval = bool(raw_val)
                cfg.enable_learning = bval
                cfg.learning_mode = "baldwin" if bval else "none"
                self.learning_mode = cfg.learning_mode
                self.enable_learning = bval
                use_h = bool(cfg.learning_heuristics)
                for m in self.current_members:
                    m.enable_learning = bval
                    m.use_learning_heuristics = use_h
                    if bval and use_h and m.strategy_profile is None:
                        m.strategy_profile = str(
                            m._rng.choice(list(Member._STRATEGY_PROFILES.keys()))
                        )
                        m._apply_profile_scaling()
                    elif not (bval and use_h):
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
                evict_cargo = float(existing_owner.cargo)
                self._discard_land(existing_owner, target_loc)
                if existing_owner.land_num <= 0 and existing_owner in self.current_members:
                    existing_owner.vitality = 0.0
                    self._record_death_event(
                        existing_owner,
                        phase="god_mode",
                        cause="evicted",
                        cause_label="Evicted by spawn",
                        detail=f"{existing_owner.name} lost their last tile when a new creature was dropped at ({target_loc[0]}, {target_loc[1]}).",
                        pos=[int(target_loc[0]), int(target_loc[1])],
                        land_lost=1,
                        cargo_left=evict_cargo,
                        vit_before_upkeep=0.0,
                        live_only=True,
                    )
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
            use_learning_heuristics=bool(self.config.learning_heuristics),
            init_demographics_mode=self.config.init_demographics_mode,
        )
        member._display_config = self.config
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
            extra={
                "phase": "god_mode",
                "actor_name": str(member.name),
                "summary": f"{member.name} was dropped onto tile ({spawn_loc[0]}, {spawn_loc[1]})",
            },
            live_only=True,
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
            evicted_tiles: Dict[int, int] = {}
            seen_ids: Set[int] = set()
            for loc in coords:
                owner = self.land[loc]
                if owner is not None:
                    evicted_tiles[owner.id] = evicted_tiles.get(owner.id, 0) + 1
                    self._discard_land(owner, loc)
                    if owner.id not in seen_ids:
                        seen_ids.add(owner.id)
                        evicted.append(owner)
                self.land.passable[loc] = False
                self.land.fertility[loc] = np.float32(0.0)
            for m in evicted:
                if m.land_num <= 0 and m in self.current_members:
                    m.vitality = 0.0
                    lost_n = evicted_tiles.get(m.id, 1)
                    self._record_death_event(
                        m,
                        phase="god_mode",
                        cause="god_wall",
                        cause_label="Buried by mountain wall",
                        detail=f"{m.name} lost all {lost_n} tile(s) to a Mountain Wall brush at ({r0}, {c0}).",
                        pos=[r0, c0],
                        land_lost=lost_n,
                        cargo_left=float(m.cargo),
                        vit_before_upkeep=0.0,
                        live_only=True,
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
                    self._record_death_event(
                        m,
                        phase="god_mode",
                        cause="god_famine",
                        cause_label="Wiped out by Famine brush",
                        detail=f"{m.name} succumbed to a Famine brush at ({r0}, {c0}) ({m.land_num} tiles vacated).",
                        pos=pos,
                        land_lost=int(m.land_num),
                        cargo_left=float(m.cargo),
                        vit_before_upkeep=0.0,
                        live_only=True,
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
