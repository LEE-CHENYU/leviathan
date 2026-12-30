"""LLM-based Leviathan Island extending shared GridIslandBase with strategic world mechanics."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from llm.MetaIsland.base_land import Land
from llm.MetaIsland.base_member import Member, colored
from shared.island import GridIslandBase


class Island(GridIslandBase):
    """Strategic island environment used by MetaIsland and WorldKernel.

    Inherits RNG, member lifecycle, relationship matrices, grid ownership,
    persistence, and logging from `shared.island.GridIslandBase`, adding:
    - Deterministic terrain biomes & World Landmarks
    - Seasonal harvest cycles
    - Border raids, citadel & mutual-ally defense, border conquest
    - Capped bilateral trade dividends & Golden Bazaar bonuses
    - Consensual kin-guarded multi-generation reproduction
    - Structured per-round events and strategic snapshot mirrors
    """

    _MEMBER_CLS = Member
    _LAND_CLS = Land
    _ACTION_RECORD_KEYS = ("attack", "benefit", "benefit_land")

    _REPRODUCE_REQUIREMENT = 75
    _REPRODUCE_COOLDOWN = 8
    assert _REPRODUCE_REQUIREMENT > Member._CHILD_VITALITY

    def __init__(
        self,
        init_member_number: int,
        land_shape: Tuple[int, int],
        save_path: str,
        random_seed: Optional[int] = None,
    ) -> None:
        self.max_population = max(10, int(init_member_number) * 2)
        super().__init__(
            init_member_number=init_member_number,
            land_shape=land_shape,
            save_path=save_path,
            random_seed=random_seed,
        )

        # Strategic per-round trackers
        self._expand_counts: Dict[int, int] = {}
        self._round_dividend_pairs: set = set()
        self._round_dividends_by_member: Dict[int, int] = {}
        self.round_events: List[Dict[str, Any]] = []
        self.last_round_events: List[Dict[str, Any]] = []

    def _after_initial_land_allocation(self, loc_list: List[Tuple[int, int]]) -> None:
        """Generate deterministic terrain biomes & unclaimed World Landmarks."""
        self.land.generate_geography(self._random_seed, occupied=set(loc_list))
        for m in self.all_members:
            self._refresh_member_fertility(m)

    @property
    def members(self) -> List[Member]:
        """Convenience alias for current_members (matches EngineProxy)."""
        return self.current_members

    # ── Territory fertility sync ─────────────────────────────────────────────

    def _refresh_member_fertility(self, member: Member) -> None:
        if not member.owned_land:
            member.avg_tile_fertility = 1.0
            return
        vals = [self.land.tile_fertility(loc) for loc in member.owned_land]
        member.avg_tile_fertility = float(sum(vals) / len(vals))

    def _acquire_land(self, member: Member, location: Tuple[int, int]) -> None:
        super()._acquire_land(member, location)
        self._refresh_member_fertility(member)

    def _discard_land(self, member: Member, location: Tuple[int, int]) -> None:
        super()._discard_land(member, location)
        self._refresh_member_fertility(member)

    # ── Per-round recording & member action stamping ─────────────────────────

    def _record_init_per_period(self) -> None:
        """Reset per-period records and rotate round event buffers."""
        super()._record_init_per_period()
        self._round_dividend_pairs = set()
        self._round_dividends_by_member = {}
        self.last_round_events = list(getattr(self, "round_events", []))
        self.round_events = []

    def _stamp_member_action_summaries(self) -> None:
        """Stamp per-member action data from record_action_dict onto members.

        Called at the start of new_round() BEFORE records are cleared, so data
        from the previous round persists on members for mechanism code to read.
        """
        action_counts: Dict[int, Dict[str, int]] = {
            m.id: {"attack": 0, "offer": 0, "offer_land": 0, "expand": 0}
            for m in self.current_members
        }
        action_map = {"attack": "attack", "benefit": "offer", "benefit_land": "offer_land"}
        for action_name, count_key in action_map.items():
            for (m1, _) in self.record_action_dict.get(action_name, {}):
                if m1 in action_counts:
                    action_counts[m1][count_key] += 1

        expand_counts = getattr(self, "_expand_counts", {})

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

        by_id = {m.id: m for m in self.current_members}

        for (m1, m2), val in self.record_action_dict.get("attack", {}).items():
            if m1 in by_id:
                by_id[m1].last_round_attacks_made[m2] = round(float(val), 2)
            if m2 in by_id:
                by_id[m2].last_round_attacks_received[m1] = round(float(val), 2)

        for (m1, m2), val in self.record_action_dict.get("benefit", {}).items():
            if m1 in by_id:
                by_id[m1].last_round_offers_made[m2] = round(float(val), 2)
            if m2 in by_id:
                by_id[m2].last_round_offers_received[m1] = round(float(val), 2)

        for (m1, m2), value in self.record_action_dict.get("attack", {}).items():
            if m1 in by_id:
                by_id[m1].record_interaction("attack_made", m2, value)
            if m2 in by_id:
                by_id[m2].record_interaction("attack_received", m1, value)

        for (m1, m2), value in self.record_action_dict.get("benefit", {}).items():
            if m1 in by_id:
                by_id[m1].record_interaction("benefit_given", m2, value)
            if m2 in by_id:
                by_id[m2].record_interaction("benefit_received", m1, value)

        for (m1, m2), value in self.record_action_dict.get("benefit_land", {}).items():
            if m1 in by_id:
                by_id[m1].record_interaction("land_given", m2, value)
            if m2 in by_id:
                by_id[m2].record_interaction("land_received", m1, value)

        self._expand_counts = {}

    # ── Seasons, power scores, coalitions, contested borders ─────────────────

    @property
    def season(self) -> str:
        """Current season name ('Spring', 'Summer', 'Autumn', or 'Winter')."""
        return self.current_season()[0]

    @property
    def season_multiplier(self) -> float:
        """Current seasonal harvest multiplier."""
        return self.current_season()[1]

    def sync_member_strategic_fields(self) -> None:
        """Mirror strategic geography/alliance attributes onto live Member objects."""
        power = self.compute_power_scores()
        for m in self.current_members:
            m.allies = self._count_mutual_allies(m, exclude_id=-1)
            m.borders = self.land.member_borders(m)
            m.landmarks = [str(lm.get("kind", "")) for lm in self.land.member_landmarks(m)]
            m.power_score = float(power.get(m.id, 0.0))

    def current_season(self) -> Tuple[str, float]:
        """Deterministic 12-round seasonal cycle affecting agricultural harvest."""
        phase = (max(1, int(self.current_round)) - 1) % 12
        if phase < 3:
            return ("Spring", 1.05)
        if phase < 6:
            return ("Summer", 1.20)
        if phase < 9:
            return ("Autumn", 1.00)
        return ("Winter", 0.72)

    def compute_power_scores(self) -> Dict[int, float]:
        """Pure composite strategic power score per living member (side-effect-free)."""
        scores: Dict[int, float] = {}
        for m in self.current_members:
            lms = self.land.member_landmarks(m)
            allies = self._count_mutual_allies(m, exclude_id=-1)
            score = (
                0.45 * float(m.vitality)
                + 0.35 * min(100.0, float(m.cargo))
                + 4.5 * float(m.land_num)
                + 12.0 * len(lms)
                + 4.0 * len(allies)
            )
            scores[int(m.id)] = round(score, 1)
        return scores

    def detect_coalitions(self) -> List[Dict[str, Any]]:
        """Detect connected alliance blocs (size >= 2) among living members."""
        living_by_id = {int(m.id): m for m in self.current_members}
        adj: Dict[int, set] = {mid: set() for mid in living_by_id}
        for m in self.current_members:
            for aid in self._count_mutual_allies(m, exclude_id=-1):
                if aid in living_by_id:
                    adj[int(m.id)].add(int(aid))
                    adj[int(aid)].add(int(m.id))
        power = self.compute_power_scores()
        total_power = max(1.0, sum(power.values()))
        visited = set()
        blocs: List[Dict[str, Any]] = []
        for mid in sorted(living_by_id.keys()):
            if mid in visited or not adj[mid]:
                continue
            comp = []
            stack = [mid]
            while stack:
                cur = stack.pop()
                if cur in visited:
                    continue
                visited.add(cur)
                comp.append(cur)
                for nb in sorted(adj[cur]):
                    if nb not in visited:
                        stack.append(nb)
            if len(comp) >= 2:
                comp.sort()
                bloc_power = round(sum(power.get(c, 0.0) for c in comp), 1)
                bloc_land = sum(int(living_by_id[c].land_num) for c in comp)
                bloc_lms = sum(len(self.land.member_landmarks(living_by_id[c])) for c in comp)
                blocs.append({
                    "member_ids": comp,
                    "power_score": bloc_power,
                    "power_share_pct": round(100.0 * bloc_power / total_power, 1),
                    "land_num": bloc_land,
                    "landmarks_count": bloc_lms,
                })
        blocs.sort(key=lambda b: (-b["power_score"], b["member_ids"]))
        return blocs

    def contested_borders(self) -> List[Dict[str, Any]]:
        """Return pairs of living non-allied members sharing a map border."""
        living_by_id = {int(m.id): m for m in self.current_members}
        seen = set()
        pairs: List[Dict[str, Any]] = []
        for m in self.current_members:
            allies = set(self._count_mutual_allies(m, exclude_id=-1))
            for nb_id in self.land.member_borders(m):
                if nb_id not in living_by_id or nb_id in allies:
                    continue
                key = (min(int(m.id), nb_id), max(int(m.id), nb_id))
                if key in seen:
                    continue
                seen.add(key)
                a, b = living_by_id[key[0]], living_by_id[key[1]]
                shared = self.land.shared_border_tiles(a, b)
                pairs.append({
                    "a_id": key[0],
                    "b_id": key[1],
                    "border_tiles": len(shared),
                })
        pairs.sort(key=lambda p: (-p["border_tiles"], p["a_id"], p["b_id"]))
        return pairs

    def nearest_unclaimed_landmark(self, member: Member) -> Optional[Dict[str, Any]]:
        """Find the closest unclaimed World Landmark to any tile owned by member."""
        if not member.owned_land:
            return None
        best = None
        best_dist = float("inf")
        for coord, lm in self.land.landmarks.items():
            if self.land[coord] is not None:
                continue
            d = min(self.land.distance(loc, coord) for loc in member.owned_land)
            if d < best_dist:
                best_dist = d
                best = {**lm, "distance": round(float(d), 1)}
        return best

    # ── Core strategic actions ───────────────────────────────────────────────

    def produce(self) -> None:
        """Seasonal harvest scaling with productivity and tile fertility."""
        _, mult = self.current_season()
        for member in self.current_members:
            self._refresh_member_fertility(member)
            self.record_total_production[-1] += member.produce(season_multiplier=float(mult))

    def _count_mutual_allies(self, target: Member, exclude_id: int) -> List[int]:
        """Return IDs of living bilateral trade allies of target (earned via offers, broken by raids)."""
        allies: List[int] = []
        t_mem = getattr(target, "interaction_memory", {}) or {}
        t_given = t_mem.get("benefit_given", {})
        t_recv = t_mem.get("benefit_received", {})
        t_atk_made = t_mem.get("attack_made", {})
        t_atk_recv = t_mem.get("attack_received", {})
        last_atk_made = getattr(target, "last_round_attacks_made", {}) or {}
        last_atk_recv = getattr(target, "last_round_attacks_received", {}) or {}
        cur_benefit = self.record_action_dict.get("benefit", {})
        cur_attack = self.record_action_dict.get("attack", {})
        for other in self.current_members:
            if other.id in (target.id, exclude_id):
                continue
            if (
                cur_attack.get((target.id, other.id), 0.0) > 0
                or cur_attack.get((other.id, target.id), 0.0) > 0
                or float(last_atk_made.get(other.id, 0.0)) > 0
                or float(last_atk_recv.get(other.id, 0.0)) > 0
            ):
                continue
            given = float(t_given.get(other.id, 0.0)) + float(cur_benefit.get((target.id, other.id), 0.0))
            recv = float(t_recv.get(other.id, 0.0)) + float(cur_benefit.get((other.id, target.id), 0.0))
            hostility = float(t_atk_made.get(other.id, 0.0)) + float(t_atk_recv.get(other.id, 0.0))
            if given >= 2.0 and recv >= 2.0 and hostility < min(given, recv):
                allies.append(other.id)
        return allies

    def _attack(self, member_1: Member, member_2: Member) -> None:
        if member_1 is member_2 or member_1.id == member_2.id:
            return
        if member_2.vitality <= 0 or member_2 not in self.current_members:
            return
        if member_1.vitality <= 0 or member_1 not in self.current_members:
            return

        if "victim" not in self.relationship_dict:
            self.relationship_dict["victim"] = np.full(
                (self.current_member_num, self.current_member_num), np.nan
            )

        was_ally = member_2.id in self._count_mutual_allies(member_1, exclude_id=-1)
        border_tiles = self.land.shared_border_tiles(member_1, member_2)
        is_border = len(border_tiles) > 0

        def_lms = self.land.member_landmarks(member_2)
        def_has_citadel = any(lm.get("kind") == "citadel" for lm in def_lms)

        strength_1 = float(member_1.strength)
        if is_border:
            strength_1 *= 1.15

        steal_1 = min(float(member_1.steal), float(member_2.cargo))

        allies = self._count_mutual_allies(member_2, exclude_id=member_1.id)
        ally_count = min(2, len(allies))
        mitigation = min(
            0.50,
            0.12 * ally_count + (0.25 if def_has_citadel else 0.0),
        )
        damage = strength_1 * (1.0 - mitigation)

        recoil = (
            6.0
            + float(self._rng.uniform(0.06, 0.12)) * float(member_2.vitality)
            + 2.5 * ally_count
            + (4.0 if def_has_citadel else 0.0)
            + (0.0 if is_border else 2.5)
        )

        member_2.vitality -= damage
        member_2.cargo = max(0.0, float(member_2.cargo) - steal_1)
        loot_gained = steal_1 * 0.85
        member_1.cargo = max(0.0, float(member_1.cargo) - 4.0) + loot_gained
        member_1.vitality = max(1.0, float(member_1.vitality) - recoil)

        self.relationship_modify("victim", member_2, member_1, damage + steal_1)
        self._record_actions("attack", member_1, member_2, damage + steal_1)

        killed = member_2.autopsy()
        captured_tile = None
        captured_landmark = None

        if is_border and not killed and member_2.land_num > 1 and (damage >= 12.0 or float(member_2.vitality) < 55.0):
            atk_center = member_1.center_of_land(self.land)

            def _tile_priority(loc: Tuple[int, int]) -> Tuple[int, float, Tuple[int, int]]:
                lm_rank = 0 if loc in self.land.landmarks else 1
                return (lm_rank, float(self.land.distance(atk_center, loc)), loc)

            chosen = min(border_tiles, key=_tile_priority)
            self._discard_land(member_2, chosen)
            self._acquire_land(member_1, chosen)
            captured_tile = [int(chosen[0]), int(chosen[1])]
            if chosen in self.land.landmarks:
                captured_landmark = self.land.landmarks[chosen].get("name")

        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "attack",
                "round_id": self.current_round,
                "actor_id": member_1.id,
                "target_id": member_2.id,
                "damage": round(damage, 2),
                "loot": round(loot_gained, 2),
                "recoil": round(recoil, 2),
                "ally_defense": ally_count,
                "citadel_defense": def_has_citadel,
                "border_raid": is_border,
                "betrayal": was_ally,
                "captured_tile": captured_tile,
                "captured_landmark": captured_landmark,
                "killed": killed,
            })

        if killed:
            if hasattr(self, "round_events"):
                self.round_events.append({
                    "type": "death",
                    "round_id": self.current_round,
                    "member_id": member_2.id,
                    "name": member_2.name,
                    "cause": "combat",
                    "killer_id": member_1.id,
                })
            seized_on_kill = 0
            for loc in border_tiles[:2]:
                if loc in member_2.owned_land:
                    self._discard_land(member_2, loc)
                    self._acquire_land(member_1, loc)
                    seized_on_kill += 1
            self.declare_dead(member_2)
            if seized_on_kill == 0:
                self._expand(member_1, free=True)

        if np.allclose(member_1._current_color, member_2._current_color):
            member_1._current_color = member_1._color.copy()

    def fight(self, prob_to_fight: float = 1.0) -> None:
        """No-op placeholder (LLM agents invoke attack() explicitly via action code)."""

    def _offer(self, member_1: Member, member_2: Member) -> None:
        """Transfer cargo with capped positive-sum aid and bilateral trade dividends."""
        if member_1 is member_2 or member_1.id == member_2.id:
            return
        if member_1 not in self.current_members or member_2 not in self.current_members:
            return

        available = max(0.0, float(member_1.cargo) - 4.0)
        amount = min(float(member_1.offer), available)
        if amount < 1.0:
            return

        m1_mem = getattr(member_1, "interaction_memory", {}) or {}
        prev_from_2 = float(m1_mem.get("benefit_received", {}).get(member_2.id, 0.0))
        cur_from_2 = float(self.record_action_dict.get("benefit", {}).get((member_2.id, member_1.id), 0.0))
        reciprocal = (
            (prev_from_2 + cur_from_2) >= 2.0
            or member_2.id in getattr(member_1, "last_round_offers_received", {})
        )

        aid_bonus = min(2.0, 0.10 * amount)
        member_1.cargo -= amount
        member_2.cargo += amount + aid_bonus

        trade_dividend = 0.0
        pair_key = (min(int(member_1.id), int(member_2.id)), max(int(member_1.id), int(member_2.id)))
        div_pairs = getattr(self, "_round_dividend_pairs", set())
        div_counts = getattr(self, "_round_dividends_by_member", {})
        if (
            reciprocal
            and pair_key not in div_pairs
            and div_counts.get(member_1.id, 0) < 2
            and div_counts.get(member_2.id, 0) < 2
        ):
            div_pairs.add(pair_key)
            div_counts[member_1.id] = div_counts.get(member_1.id, 0) + 1
            div_counts[member_2.id] = div_counts.get(member_2.id, 0) + 1

            base_div = min(2.5, 0.14 * amount)
            p1 = set(getattr(member_1, "parent_ids", []) or [])
            p2 = set(getattr(member_2, "parent_ids", []) or [])
            if member_2.id in p1 or member_1.id in p2:
                base_div *= 0.5

            has_bazaar = any(
                lm.get("kind") == "market"
                for lm in (self.land.member_landmarks(member_1) + self.land.member_landmarks(member_2))
            )
            if has_bazaar:
                base_div += 2.5

            trade_dividend = round(base_div, 2)
            member_1.cargo += trade_dividend
            member_2.cargo += trade_dividend
            member_1.vitality = min(float(Member._MAX_VITALITY), float(member_1.vitality) + 0.5)
            member_2.vitality = min(float(Member._MAX_VITALITY), float(member_2.vitality) + 0.5)

        self.relationship_modify("benefit", member_2, member_1, amount)

        if amount > 1e-15:
            self._record_actions("benefit", member_1, member_2, amount, None)
            if hasattr(self, "round_events"):
                self.round_events.append({
                    "type": "offer",
                    "round_id": self.current_round,
                    "actor_id": member_1.id,
                    "target_id": member_2.id,
                    "amount": round(amount, 2),
                    "aid_bonus": round(aid_bonus, 2),
                    "trade_dividend": round(trade_dividend, 2),
                    "reciprocal": reciprocal,
                })

        member_2._current_color = member_1._current_color

    def trade(self, prob_to_trade: float = 1.0) -> None:
        """No-op placeholder (LLM agents invoke offer() explicitly via action code)."""

    def _expand(self, member: Member, free: bool = False, target: Any = None) -> None:
        """Claim best adjacent empty tile (Map Sites > Fertile Groves) or march toward target."""
        if member not in self.current_members or member.land_num <= 0:
            return
        over = max(0, int(member.land_num) - 12)
        expand_cost = 0.0 if free else (5.0 + 0.45 * float(member.land_num) + 1.5 * float(over))
        if not free and float(member.cargo) < expand_cost + 6.0:
            return

        candidates = self.land.adjacent_empty_tiles(member)
        if not candidates:
            self._maintain_neighbor_list(member)
            if len(member.current_empty_loc_list) == 0:
                self._get_neighbors(member, backend="inner product")
                self._maintain_neighbor_list(member)
            candidates = list(member.current_empty_loc_list)
        if not candidates:
            return

        target_coord: Optional[Tuple[int, int]] = None
        if isinstance(target, (tuple, list)) and len(target) == 2:
            try:
                target_coord = (int(target[0]) % self.land.shape[0], int(target[1]) % self.land.shape[1])
            except (TypeError, ValueError):
                target_coord = None
        elif isinstance(target, Member) and target.owned_land:
            cpos = target.center_of_land(self.land)
            target_coord = (int(cpos[0]), int(cpos[1]))

        if target_coord is not None:
            def _dir_key(c: Tuple[int, int]) -> Tuple[float, float, Tuple[int, int]]:
                lm_bonus = -1.5 if c in self.land.landmarks else 0.0
                return (float(self.land.distance(c, target_coord)) + lm_bonus, -self.land.tile_fertility(c), c)
            loc = min(candidates, key=_dir_key)
        else:
            def _val_key(c: Tuple[int, int]) -> Tuple[int, float, Tuple[int, int]]:
                has_lm = 0 if c in self.land.landmarks else 1
                return (has_lm, -self.land.tile_fertility(c), c)
            loc = min(candidates, key=_val_key)

        if expand_cost > 0:
            member.cargo = max(0.0, float(member.cargo) - expand_cost)
        self._acquire_land(member, loc)
        member.current_empty_loc_list = [c for c in member.current_empty_loc_list if c != loc]
        if not hasattr(self, "_expand_counts"):
            self._expand_counts = {}
        self._expand_counts[member.id] = self._expand_counts.get(member.id, 0) + 1

        terrain_code = str(self.land.terrain[loc[0], loc[1]])
        lm = self.land.landmarks.get(loc)
        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "expand",
                "round_id": self.current_round,
                "actor_id": member.id,
                "coord": [int(loc[0]), int(loc[1])],
                "terrain": terrain_code,
                "cost": round(expand_cost, 2),
                "new_land_num": int(member.land_num),
                "landmark": lm.get("name") if lm else None,
            })
            if lm:
                self.round_events.append({
                    "type": "landmark_claimed",
                    "round_id": self.current_round,
                    "actor_id": member.id,
                    "landmark_kind": lm.get("kind"),
                    "landmark_name": lm.get("name"),
                    "coord": [int(loc[0]), int(loc[1])],
                })

    def colonize(self) -> None:
        for member in self.shuffled_members:
            self._expand(member)

    def consume(self) -> None:
        """Deduct cargo-first upkeep, settle starvation/old-age deaths, recover, and spoil surplus."""
        for member in list(self.current_members):
            consumption = member.consume()
            self.record_total_consumption[-1] += consumption
            if member.autopsy():
                if hasattr(self, "round_events"):
                    self.round_events.append({
                        "type": "death",
                        "round_id": self.current_round,
                        "member_id": member.id,
                        "name": member.name,
                        "cause": "old_age" if member.age >= 85 else "starvation",
                    })
                self.declare_dead(member)

        for member in self.current_members:
            member.recover()
            member.spoil_surplus()

    def _offer_land(
        self,
        member_1: Member,
        member_2: Member,
        assigned_pos: Optional[np.ndarray] = None,
    ) -> None:
        if member_1 is member_2 or member_1.id == member_2.id:
            return
        if assigned_pos is None and member_1.land_num <= 1:
            return
        if member_1.land_num == 0:
            raise RuntimeError("给予土地的人应该拥有至少一块土地")
        if member_2.land_num == 0 and assigned_pos is None:
            return

        pos_1 = member_1.center_of_land(self.land)
        pos_2 = member_2.center_of_land(self.land) if assigned_pos is None else assigned_pos

        farthest_distance = -np.inf
        farthest_pos = member_1.owned_land[0]
        for land in member_1.owned_land:
            distance = self.land.distance(pos_1, land) - self.land.distance(pos_2, land)
            if distance > farthest_distance:
                farthest_distance = distance
                farthest_pos = land

        self._discard_land(member_1, farthest_pos)
        self._acquire_land(member_2, farthest_pos)
        self.relationship_modify("benefit_land", member_2, member_1, 1)
        self._record_actions("benefit_land", member_1, member_2, 1, None)

        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "offer_land",
                "round_id": self.current_round,
                "actor_id": member_1.id,
                "target_id": member_2.id,
                "coord": [int(farthest_pos[0]), int(farthest_pos[1])],
            })

        member_2._current_color = member_1._current_color

    def land_distribute(self, prob_to_distr: float = 1.0) -> None:
        """No-op placeholder (LLM agents invoke offer_land() explicitly via action code)."""

    def can_bear(
        self,
        member_1: Member,
        member_2: Member,
        require_consent: bool = True,
    ) -> Tuple[bool, str]:
        """Validate whether member_1 and member_2 can safely and consensually reproduce."""
        if member_1 is member_2 or member_1.id == member_2.id:
            return False, "cannot reproduce with self"
        if member_1 not in self.current_members or member_2 not in self.current_members:
            return False, "both parents must be alive"
        max_pop = int(getattr(self, "max_population", 10))
        if len(self.current_members) >= max_pop:
            return False, f"population cap reached ({max_pop})"

        p1_parents = set(getattr(member_1, "parent_ids", []) or [])
        p2_parents = set(getattr(member_2, "parent_ids", []) or [])
        if member_1.id in p2_parents or member_2.id in p1_parents:
            return False, "cannot reproduce with parent or child"
        if p1_parents and p2_parents and (p1_parents & p2_parents):
            return False, "cannot reproduce with sibling"

        living_ids = {m.id for m in self.current_members}
        m1_living_kids = [cid for cid in (getattr(member_1, "children_ids", []) or []) if cid in living_ids]
        m2_living_kids = [cid for cid in (getattr(member_2, "children_ids", []) or []) if cid in living_ids]
        if len(set(m1_living_kids) & set(m2_living_kids)) >= 2:
            return False, "pair already has 2 living heirs"
        if len(m1_living_kids) >= 3 or len(m2_living_kids) >= 3:
            return False, "parent already has 3 living heirs"

        if not member_1.is_qualified_to_reproduce:
            return False, f"parent {member_1.id} unqualified (need age>={Member._MIN_REPRODUCE_AGE}, land>={Member._LAND_HERITAGE + 1})"
        if not member_2.is_qualified_to_reproduce:
            return False, f"parent {member_2.id} unqualified (need age>={Member._MIN_REPRODUCE_AGE}, land>={Member._LAND_HERITAGE + 1})"
        if float(member_1.vitality) < 45.0 or float(member_2.vitality) < 45.0:
            return False, "both parents need vitality >= 45"
        if float(member_1.cargo) < 15.0 or float(member_2.cargo) < 15.0:
            return False, "both parents need cargo >= 15"
        if (float(member_1.cargo) + float(member_1.vitality)) < Island._REPRODUCE_REQUIREMENT or (
            float(member_2.cargo) + float(member_2.vitality)
        ) < Island._REPRODUCE_REQUIREMENT:
            return False, f"both parents need vitality+cargo >= {Island._REPRODUCE_REQUIREMENT}"

        cd = int(Island._REPRODUCE_COOLDOWN)
        if (self.current_round - int(getattr(member_1, "last_reproduce_round", -100))) < cd:
            return False, f"parent {member_1.id} on reproduction cooldown"
        if (self.current_round - int(getattr(member_2, "last_reproduce_round", -100))) < cd:
            return False, f"parent {member_2.id} on reproduction cooldown"
        if require_consent:
            allies = self._count_mutual_allies(member_1, exclude_id=-1)
            if member_2.id not in allies:
                return False, "reproduction requires bilateral alliance consent"
        return True, "ok"

    def _bear(
        self,
        member_1: Member,
        member_2: Member,
        require_consent: bool = True,
    ) -> Optional[Member]:
        ok, reason = self.can_bear(member_1, member_2, require_consent=require_consent)
        if not ok:
            self._logger.info(f"\t生育未满足条件 ({member_1}, {member_2}): {reason}")
            return None

        child_id = len(self.all_members)
        child_sur_id = self.current_member_num

        child = Member.born(
            member_1,
            member_2,
            self._NAME_LIST[child_id % len(self._NAME_LIST)],
            child_id,
            child_sur_id,
            self._rng,
        )
        self.member_list_modify(
            append=[child],
            appended_rela_columns=np.zeros((self.current_member_num, 1)),
            appended_rela_rows=np.zeros((1, self.current_member_num)),
        )

        vitality_base = float(Member._CHILD_VITALITY)
        member_1_total = float(member_1.cargo) + float(member_1.vitality)
        member_2_total = float(member_2.cargo) + float(member_2.vitality)
        total = max(1.0, member_1_total + member_2_total)
        member_1_give = vitality_base * member_1_total / total
        member_2_give = vitality_base * member_2_total / total
        for parent, give in ((member_1, member_1_give), (member_2, member_2_give)):
            if parent.cargo >= give:
                parent.cargo -= give
            else:
                shortfall = give - float(parent.cargo)
                parent.cargo = 0.0
                parent.vitality = max(20.0, float(parent.vitality) - shortfall)
        child.vitality = vitality_base

        self.relationship_modify("benefit", child, member_1, member_1_give)
        self.relationship_modify("benefit", child, member_2, member_2_give)
        for parent, give in ((member_1, member_1_give), (member_2, member_2_give)):
            child.record_interaction("benefit_received", parent.id, give)
            child.record_interaction("benefit_given", parent.id, 3.0)
            parent.record_interaction("benefit_given", child.id, give)
            parent.record_interaction("benefit_received", child.id, 3.0)

        self._offer(member_1, child)
        self._offer(member_2, child)

        center_pos = (member_1.center_of_land(self.land) + member_2.center_of_land(self.land)) / 2
        for parent in (member_1, member_2):
            tiles_to_give = min(int(Member._LAND_HERITAGE), max(1, int(parent.land_num) - 2))
            for _ in range(tiles_to_give):
                if parent.land_num > 1:
                    self._offer_land(parent, child, assigned_pos=center_pos)

        child.recover()
        member_1.last_reproduce_round = self.current_round
        member_2.last_reproduce_round = self.current_round

        if hasattr(self, "round_events"):
            self.round_events.append({
                "type": "birth",
                "round_id": self.current_round,
                "child_id": child.id,
                "child_name": child.name,
                "parent_ids": [member_1.id, member_2.id],
                "generation": child.generation,
                "land_num": int(child.land_num),
                "vitality": round(float(child.vitality), 1),
                "cargo": round(float(child.cargo), 1),
            })

        self._logger.info(f"\t{member_1} 和 {member_2} 生育了 {child} (Gen {child.generation})")
        return child

    def reproduce(self, prob_of_reproduce: float = 1.0) -> None:
        """No-op placeholder (LLM agents invoke bear() explicitly via action code)."""

    def new_round(self, save_file: bool = True, log_status: bool = False) -> None:
        for member in self.current_members:
            if hasattr(member, "decay_interaction_memory"):
                member.decay_interaction_memory(0.96)

        self._stamp_member_action_summaries()

        if self.current_round % Island._RECORD_PERIOD == 0:
            if log_status:
                self.log_status()
            self._record_init_per_period()

        self.current_round += 1
        for member in self.current_members:
            member.age += 1


__all__ = ["Island", "Member", "Land", "colored"]
