"""WorldKernel -- facade wrapping IslandExecution for the distributed kernel API."""

import dataclasses
import hashlib
import json
import re
import threading
import uuid
from typing import Dict, List, Optional, Tuple

from llm.kernel.schemas import (
    ActionIntent,
    ActionResult,
    MechanismProposal,
    MechanismResult,
    RoundReceipt,
    WorldConfig,
    WorldSnapshot,
)
from llm.kernel.receipt import compute_state_hash, compute_receipt_hash
from llm.kernel.execution_sandbox import InProcessSandbox, SandboxContext
from llm.kernel.dag_runner import KernelDAGRunner
from llm.kernel.round_metrics import compute_round_metrics
from llm.kernel.constitution import Constitution
from llm.kernel.conservation import check_deltas_conservation, clamp_member_delta
from llm.kernel.oracle import OracleIdentity

from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from llm.kernel.store import Store


class WorldKernel:
    """High-level facade over the simulation engine.

    Provides a clean, deterministic API for:
    - Inspecting world state (snapshots)
    - Submitting agent actions and mechanism proposals
    - Settling rounds with produce/consume
    - Generating immutable round receipts
    """

    def __init__(self, config: WorldConfig, save_path: str, store: Optional["Store"] = None) -> None:
        # Lazy import to avoid circular imports at module level
        from llm.MetaIsland.metaIsland import IslandExecution

        self._config = config
        self._save_path = save_path
        self._execution = IslandExecution(
            init_member_number=config.init_member_number,
            land_shape=config.land_shape,
            save_path=save_path,
            random_seed=config.random_seed,
        )
        # Deterministic world_id when seed is provided, random otherwise
        if config.random_seed is not None:
            self._world_id = str(
                uuid.uuid5(uuid.NAMESPACE_DNS, f"worldkernel-{config.random_seed}")
            )
        else:
            self._world_id = str(uuid.uuid4())
        self._round_id = 0
        self._sandbox = InProcessSandbox()
        self._idempotency_cache: Dict[str, ActionResult] = {}
        self._last_receipt: Optional[RoundReceipt] = None
        self._constitution = Constitution.default()
        if config.random_seed is not None:
            self._oracle = OracleIdentity.from_seed(config.random_seed)
        else:
            self._oracle = OracleIdentity.generate()
        self._store = store
        # Thread safety: protects kernel state from concurrent sim-thread
        # writes and API-thread reads.
        self._lock = threading.RLock()
        # Per-round action budget & message dedupe tracker (reset on begin_round)
        self._round_action_budget: Dict[int, Dict[str, int]] = {}
        self._round_seen_messages: Dict[int, set] = {}
        # Recent structured diplomatic messages & round chronicles for observability
        self._recent_messages: List[Dict] = []
        self._round_chronicles: Dict[int, List[Dict]] = {}
        self._round_snapshots: Dict[int, Dict] = {}
        self._last_submitted_actions: Dict[int, Dict] = {}
        self._store_round_snapshot(self.get_snapshot())

    # ── Properties ────────────────────────────────

    @property
    def round_id(self) -> int:
        return self._round_id

    @property
    def constitution(self) -> Constitution:
        return self._constitution

    @property
    def oracle(self) -> OracleIdentity:
        return self._oracle

    # ── Snapshot ──────────────────────────────────

    def get_snapshot(self) -> WorldSnapshot:
        """Build a full WorldSnapshot from the current engine state (pure, side-effect-free)."""
        with self._lock:
            power_scores = (
                self._execution.compute_power_scores()
                if hasattr(self._execution, "compute_power_scores")
                else {}
            )
            total_power = max(1.0, sum(power_scores.values()))
            members = []
            for m in self._execution.current_members:
                # Deterministic expected strength — avoid calling m.strength which advances _rng
                min_s = float(getattr(m, "_MIN_STRENGTH", 0.1))
                max_s = float(getattr(m, "_MAX_STRENGTH", 0.22))
                expected_strength = 0.5 * (min_s + max_s) * float(m.vitality)
                overall_prod = float(getattr(m, "overall_productivity", 0.0))
                cons = float(getattr(m, "consumption", 0.0))
                raw_color = getattr(m, "_current_color", getattr(m, "_color", [140, 140, 180]))
                color_rgb = [int(c) for c in raw_color]
                owned_land = [[int(r), int(c)] for (r, c) in getattr(m, "owned_land", [])]
                allies = (
                    self._execution._count_mutual_allies(m, exclude_id=-1)
                    if hasattr(self._execution, "_count_mutual_allies")
                    else []
                )
                borders = (
                    self._execution.land.member_borders(m)
                    if hasattr(self._execution.land, "member_borders")
                    else []
                )
                landmarks_held = (
                    self._execution.land.member_landmarks(m)
                    if hasattr(self._execution.land, "member_landmarks")
                    else []
                )
                p_score = float(power_scores.get(m.id, 0.0))
                cd = int(getattr(self._execution, "_REPRODUCE_COOLDOWN", 8))
                cur_r = int(getattr(self._execution, "current_round", 0))
                can_repro = bool(
                    getattr(m, "is_qualified_to_reproduce", False)
                    and float(m.vitality) >= 45.0
                    and float(m.cargo) >= 15.0
                    and (float(m.vitality) + float(m.cargo)) >= float(getattr(self._execution, "_REPRODUCE_REQUIREMENT", 75))
                    and (cur_r - int(getattr(m, "last_reproduce_round", -100))) >= cd
                )

                member_dict = {
                    "id": m.id,
                    "name": getattr(m, "name", f"Member {m.id}"),
                    "vitality": float(m.vitality),
                    "cargo": float(m.cargo),
                    "land_num": int(m.land_num),
                    "age": int(m.age),
                    "productivity": float(m.productivity),
                    "avg_tile_fertility": round(float(getattr(m, "avg_tile_fertility", 1.0)), 3),
                    "strength": round(expected_strength, 3),
                    "consumption": round(cons, 3),
                    "overall_productivity": round(overall_prod, 3),
                    "net_income": round(overall_prod - cons, 3),
                    "color": color_rgb,
                    "owned_land": owned_land,
                    "allies": allies,
                    "borders": borders,
                    "landmarks": landmarks_held,
                    "power_score": round(p_score, 1),
                    "power_share_pct": round(100.0 * p_score / total_power, 1),
                    "parent_ids": list(getattr(m, "parent_ids", [])),
                    "children_ids": list(getattr(m, "children_ids", [])),
                    "generation": int(getattr(m, "generation", 0)),
                    "can_reproduce": can_repro,
                }
                # Action summary from previous round
                if hasattr(m, "last_round_actions"):
                    member_dict["last_round_actions"] = m.last_round_actions
                    member_dict["last_round_attacks_made"] = getattr(m, "last_round_attacks_made", {})
                    member_dict["last_round_attacks_received"] = getattr(m, "last_round_attacks_received", {})
                    member_dict["last_round_offers_made"] = getattr(m, "last_round_offers_made", {})
                    member_dict["last_round_offers_received"] = getattr(m, "last_round_offers_received", {})
                # Cumulative interaction memory (decay-weighted)
                if hasattr(m, "interaction_memory"):
                    member_dict["interaction_memory"] = {
                        k: {str(k2): round(v2, 2) for k2, v2 in v.items() if v2 > 0.01}
                        for k, v in m.interaction_memory.items()
                    }
                # Strategy profile
                if hasattr(m, "strategy_profile"):
                    member_dict["strategy_profile"] = m.strategy_profile
                members.append(member_dict)

            season_name, season_mult = (
                self._execution.current_season()
                if hasattr(self._execution, "current_season")
                else ("Spring", 1.0)
            )
            land_info = {
                "shape": list(self._execution.land.shape),
                "owner_grid": self._execution.land.owner_id().tolist(),
                "terrain_grid": (
                    self._execution.land.terrain_grid()
                    if hasattr(self._execution.land, "terrain_grid")
                    else []
                ),
                "landmarks": (
                    self._execution.land.serialize_landmarks()
                    if hasattr(self._execution.land, "serialize_landmarks")
                    else []
                ),
                "season": season_name,
                "season_multiplier": season_mult,
            }

            # Active mechanisms from execution history
            active_mechanisms: List[Dict] = []
            if self._execution.execution_history.get("rounds"):
                last_round = self._execution.execution_history["rounds"][-1]
                mods = last_round.get("mechanism_modifications", {})
                for mod in mods.get("executed", []):
                    active_mechanisms.append({
                        "member_id": mod.get("member_id"),
                        "round": mod.get("round") or mod.get("executed_round"),
                    })

            # Active contracts
            active_contracts: List[Dict] = []
            if hasattr(self._execution, "contracts"):
                for cid, cdata in self._execution.contracts.contracts.items():
                    active_contracts.append({"id": cid, **cdata})

            # Physics constraints
            physics_constraints: List[Dict] = []
            if hasattr(self._execution, "physics"):
                for constraint in self._execution.physics.constraints:
                    physics_constraints.append(dict(constraint))

            snap_dict = {
                "world_id": self._world_id,
                "round_id": self._round_id,
                "members": members,
                "land": land_info,
                "active_mechanisms": active_mechanisms,
                "active_contracts": active_contracts,
                "physics_constraints": physics_constraints,
                "state_hash": "",
            }
            snap_dict["state_hash"] = compute_state_hash(snap_dict)

            return WorldSnapshot(**snap_dict)

    # ── Round lifecycle ───────────────────────────

    def begin_round(self) -> None:
        """Start a new round: increment round_id, reset caches."""
        with self._lock:
            self._round_id += 1
            self._execution.new_round()
            # Keep execution_history bounded in kernel/server mode (only latest round is queried)
            rounds = self._execution.execution_history.get("rounds")
            if isinstance(rounds, list) and len(rounds) > 20:
                del rounds[:-20]
            # Clean up old idempotency keys from SQLite (keep current round)
            if self._store:
                self._store.clear_idempotency_keys_before_round(self._round_id)
            self._idempotency_cache = {}
            self._round_action_budget = {}
            self._round_seen_messages = {}

    def _cache_result(self, key: str, result: ActionResult) -> None:
        """Store an action result in both memory and SQLite."""
        self._idempotency_cache[key] = result
        if self._store:
            self._store.store_idempotency_key(
                key, self._round_id, json.dumps(dataclasses.asdict(result)),
            )

    def _lookup_idempotency(self, key: str) -> Optional[ActionResult]:
        """Check memory cache, then SQLite for an existing result."""
        if key in self._idempotency_cache:
            return self._idempotency_cache[key]
        if self._store:
            result_json = self._store.get_idempotency_result(key)
            if result_json:
                data = json.loads(result_json)
                result = ActionResult(**data)
                self._idempotency_cache[key] = result
                return result
        return None

    def accept_actions(self, actions: List[ActionIntent]) -> List[ActionResult]:
        """Execute agent actions and return results, with idempotency support."""
        with self._lock:
            results: List[ActionResult] = []
            for action in actions:
                # Scope idempotency key to agent to prevent cross-agent collisions
                scoped_key = f"{action.agent_id}:{action.idempotency_key}"
                # Check idempotency cache (memory + SQLite)
                cached = self._lookup_idempotency(scoped_key)
                if cached is not None:
                    results.append(cached)
                    continue

                # Resolve agent index
                agent_index = self._resolve_agent_index(action.agent_id)

                if agent_index is None:
                    result = ActionResult(
                        agent_id=action.agent_id,
                        success=False,
                        old_stats={},
                        new_stats={},
                        performance_change=0.0,
                        messages_sent=[],
                        error=f"Agent {action.agent_id} not found",
                    )
                    self._cache_result(scoped_key, result)
                    results.append(result)
                    continue

                member = self._execution.current_members[agent_index]

                # Capture old stats
                old_survival = float(self._execution.compute_survival_chance(member))
                old_relation = float(self._execution.compute_relation_balance(member))
                old_stats = {
                    "vitality": float(member.vitality),
                    "cargo": float(member.cargo),
                    "land": float(member.land_num),
                    "survival_chance": old_survival,
                    "relation_balance": old_relation,
                }

                # Run through sandbox
                ctx = SandboxContext(
                    execution_engine=self._execution,
                    member_index=agent_index,
                )
                sandbox_result = self._sandbox.execute_agent_code(action.code, ctx)

                if not sandbox_result.success:
                    result = ActionResult(
                        agent_id=action.agent_id,
                        success=False,
                        old_stats=old_stats,
                        new_stats=old_stats,
                        performance_change=0.0,
                        messages_sent=[],
                        error=sandbox_result.error,
                    )
                    self._cache_result(scoped_key, result)
                    results.append(result)
                    continue

                # Capture new stats (member may still be alive after action)
                new_survival = float(self._execution.compute_survival_chance(member))
                new_relation = float(self._execution.compute_relation_balance(member))
                new_stats = {
                    "vitality": float(member.vitality),
                    "cargo": float(member.cargo),
                    "land": float(member.land_num),
                    "survival_chance": new_survival,
                    "relation_balance": new_relation,
                }

                performance_change = new_survival - old_survival

                result = ActionResult(
                    agent_id=action.agent_id,
                    success=True,
                    old_stats=old_stats,
                    new_stats=new_stats,
                    performance_change=performance_change,
                    messages_sent=[],
                )
                self._idempotency_cache[scoped_key] = result
                results.append(result)

            return results

    def accept_mechanisms(
        self, mechanisms: List[MechanismProposal]
    ) -> List[MechanismResult]:
        """Execute mechanism proposals and return results."""
        with self._lock:
            results: List[MechanismResult] = []
            for mech in mechanisms:
                ctx = SandboxContext(
                    execution_engine=self._execution,
                    member_index=0,
                )
                sandbox_result = self._sandbox.execute_mechanism_code(mech.code, ctx)

                results.append(
                    MechanismResult(
                        proposal_id=mech.proposal_id,
                        executed=sandbox_result.success,
                        error=sandbox_result.error if not sandbox_result.success else None,
                    )
                )
            return results

    def apply_intended_actions(self, actions: list) -> list:
        """Apply intended actions from an EngineProxy to the real engine.

        Each action is a dict like {"action": "attack", "member_id": 1, "target_id": 2}.
        Returns a list of result dicts with {"action": ..., "applied": bool, "error": ...}.
        """
        with self._lock:
            return self._apply_intended_actions_unlocked(actions)

    def _consume_budget(self, member_id: int, bucket: str, limit: int) -> bool:
        """Return True and increment if member has remaining budget in bucket this round."""
        counts = self._round_action_budget.setdefault(member_id, {})
        used = counts.get(bucket, 0)
        if used >= limit:
            return False
        counts[bucket] = used + 1
        return True

    def record_submitted_action(
        self,
        member_id: int,
        code: str,
        actions: Optional[List[Dict]] = None,
        error: Optional[str] = None,
        results: Optional[List[Dict]] = None,
    ) -> None:
        """Store an agent's latest submitted action code, parsed stance/note & execution results."""
        with self._lock:
            stance = ""
            plan_note = ""
            if code:
                ms = re.search(r"^\s*#\s*STANCE\s*:\s*([A-Za-z0-9_\- ]{1,32})", code, re.IGNORECASE | re.MULTILINE)
                if ms:
                    stance = ms.group(1).strip().upper().replace(" ", "_")[:24]
                mn = re.search(r"^\s*#\s*NOTE\s*:\s*(.+)$", code, re.IGNORECASE | re.MULTILINE)
                if mn:
                    plan_note = mn.group(1).strip()[:180]
            self._last_submitted_actions[member_id] = {
                "round_id": self._round_id,
                "member_id": member_id,
                "code": code,
                "actions": list(actions or []),
                "results": list(results or []),
                "stance": stance,
                "plan_note": plan_note,
                "error": error,
            }

    def get_last_submitted_actions(self) -> Dict[int, Dict]:
        with self._lock:
            return dict(self._last_submitted_actions)

    def get_recent_messages(self, limit: int = 60, member_id: Optional[int] = None) -> List[Dict]:
        with self._lock:
            msgs = self._recent_messages
            if member_id is not None:
                msgs = [m for m in msgs if m["to_id"] == member_id or m["from_id"] == member_id]
            return list(msgs[-limit:])

    @staticmethod
    def _compact_round_snapshot(snapshot: WorldSnapshot) -> Dict:
        """Build a compact, copy-safe per-round map snapshot for history scrubbing."""
        owner_grid = snapshot.land.get("owner_grid", [])
        return {
            "round_id": int(snapshot.round_id),
            "owner_grid": [list(row) for row in owner_grid],
            "season": snapshot.land.get("season", "Spring"),
            "season_multiplier": float(snapshot.land.get("season_multiplier", 1.0)),
            "members": [
                {
                    "id": int(m["id"]),
                    "vitality": round(float(m.get("vitality", 0.0)), 2),
                    "cargo": round(float(m.get("cargo", 0.0)), 2),
                    "land_num": int(m.get("land_num", 0)),
                    "net_income": round(float(m.get("net_income", 0.0)), 2),
                    "age": int(m.get("age", 0)),
                    "allies": [int(a) for a in m.get("allies", [])],
                    "power_score": float(m.get("power_score", 0.0)),
                }
                for m in snapshot.members
            ],
        }

    @staticmethod
    def _clone_round_snapshot(snap: Dict) -> Dict:
        return {
            "round_id": snap["round_id"],
            "owner_grid": [list(row) for row in snap["owner_grid"]],
            "season": snap["season"],
            "season_multiplier": snap["season_multiplier"],
            "members": [dict(m, allies=list(m["allies"])) for m in snap["members"]],
        }

    def _store_round_snapshot(self, snapshot: WorldSnapshot) -> None:
        """Retain a compact map snapshot for the given round (bounded window)."""
        self._round_snapshots[int(snapshot.round_id)] = self._compact_round_snapshot(snapshot)
        # Keep up to 101 entries (matching 100 settled rounds + initial round 0)
        while len(self._round_snapshots) > 101:
            oldest = sorted(self._round_snapshots.keys())[0]
            self._round_snapshots.pop(oldest, None)

    def get_round_snapshot(self, round_id: int) -> Optional[Dict]:
        with self._lock:
            snap = self._round_snapshots.get(round_id)
            return self._clone_round_snapshot(snap) if snap is not None else None

    def get_round_snapshots(
        self,
        round_ids: Optional[List[int]] = None,
        limit: int = 30,
    ) -> Dict[int, Dict]:
        with self._lock:
            if round_ids is None:
                keys = sorted(self._round_snapshots.keys())[-limit:]
            else:
                keys = [r for r in round_ids if r in self._round_snapshots]
            return {r: self._clone_round_snapshot(self._round_snapshots[r]) for r in keys}

    def get_round_chronicles(self, limit: int = 30) -> List[Dict]:
        with self._lock:
            rounds = sorted(self._round_chronicles.keys())[-limit:]
            return [{"round_id": r, "events": list(self._round_chronicles[r])} for r in rounds]

    def get_strategic_summary(self) -> Dict:
        """Pure strategic overview: power ranking, alliance blocs, contested borders, and round headline."""
        with self._lock:
            power_scores = (
                self._execution.compute_power_scores()
                if hasattr(self._execution, "compute_power_scores")
                else {}
            )
            total_power = max(1.0, sum(power_scores.values()))
            name_by_id = {
                int(m.id): str(getattr(m, "name", f"m{m.id}"))
                for m in getattr(self._execution, "all_members", self._execution.current_members)
            }
            ranking = []
            for m in self._execution.current_members:
                p = float(power_scores.get(m.id, 0.0))
                last_act = self._last_submitted_actions.get(m.id, {})
                lms = self._execution.land.member_landmarks(m) if hasattr(self._execution.land, "member_landmarks") else []
                allies = self._execution._count_mutual_allies(m, exclude_id=-1) if hasattr(self._execution, "_count_mutual_allies") else []
                ranking.append({
                    "member_id": int(m.id),
                    "name": name_by_id.get(int(m.id), f"m{m.id}"),
                    "power_score": round(p, 1),
                    "power_share_pct": round(100.0 * p / total_power, 1),
                    "land_num": int(m.land_num),
                    "vitality": round(float(m.vitality), 1),
                    "cargo": round(float(m.cargo), 1),
                    "landmarks": [lm.get("kind") for lm in lms],
                    "allies_count": len(allies),
                    "stance": str(last_act.get("stance") or ""),
                })
            ranking.sort(key=lambda r: (-r["power_score"], r["member_id"]))

            coalitions = self._execution.detect_coalitions() if hasattr(self._execution, "detect_coalitions") else []
            contested = self._execution.contested_borders() if hasattr(self._execution, "contested_borders") else []

            # Build deterministic 1-line spectator headline from the latest settled round
            headline = "Island opening — citizens race for fertile valleys and unclaimed landmarks."
            if self._round_chronicles:
                latest_r = sorted(self._round_chronicles.keys())[-1]
                evs = self._round_chronicles[latest_r]
                who = lambda mid: name_by_id.get(int(mid), f"m{mid}") if mid is not None else "?"
                best_prio = 99
                best_txt = ""
                for ev in evs:
                    et = ev.get("type")
                    if et == "death" and 0 < best_prio:
                        best_prio = 0
                        if ev.get("killer_id") is not None:
                            best_txt = f"R{latest_r}: ⚔️ {who(ev.get('killer_id'))} slew {who(ev.get('member_id'))} in combat!"
                        else:
                            best_txt = f"R{latest_r}: 💀 {who(ev.get('member_id'))} perished ({ev.get('cause', 'died')})."
                    elif et == "attack" and ev.get("betrayal") and 1 < best_prio:
                        best_prio = 1
                        cap = f" & seized {ev['captured_landmark']}" if ev.get("captured_landmark") else (" & seized a border tile" if ev.get("captured_tile") else "")
                        best_txt = f"R{latest_r}: 🗡️ BETRAYAL! {who(ev.get('actor_id'))} turned on ally {who(ev.get('target_id'))}{cap}!"
                    elif et == "attack" and ev.get("captured_landmark") and 2 < best_prio:
                        best_prio = 2
                        best_txt = f"R{latest_r}: 🏰 {who(ev.get('actor_id'))} conquered {ev['captured_landmark']} from {who(ev.get('target_id'))}!"
                    elif et == "attack" and ev.get("captured_tile") and 3 < best_prio:
                        best_prio = 3
                        best_txt = f"R{latest_r}: ⚔️ {who(ev.get('actor_id'))} seized border territory from {who(ev.get('target_id'))} (-{float(ev.get('damage', 0)):.0f}♥)."
                    elif et == "landmark_claimed" and 4 < best_prio:
                        best_prio = 4
                        best_txt = f"R{latest_r}: 🏛️ {who(ev.get('actor_id'))} claimed {ev.get('landmark_name')}!"
                    elif et == "birth" and 5 < best_prio:
                        best_prio = 5
                        pids = ev.get("parent_ids") or []
                        p_str = " & ".join(who(p) for p in pids)
                        best_txt = f"R{latest_r}: 👶 Gen-{ev.get('generation', 1)} heir {who(ev.get('child_id'))} born to {p_str}!"
                    elif et == "mechanism_approved" and 6 < best_prio:
                        best_prio = 6
                        best_txt = f"R{latest_r}: ⚖️ Enacted law: {ev.get('description', '')[:70]}"
                    elif et == "attack" and 7 < best_prio:
                        best_prio = 7
                        best_txt = f"R{latest_r}: ⚔️ {who(ev.get('actor_id'))} raided {who(ev.get('target_id'))} (-{float(ev.get('damage', 0)):.0f}♥, loot {float(ev.get('loot', 0)):.0f})."
                    elif et == "offer" and ev.get("reciprocal") and 8 < best_prio:
                        best_prio = 8
                        best_txt = f"R{latest_r}: 🤝 {who(ev.get('actor_id'))} & {who(ev.get('target_id'))} executed a reciprocal trade pact."
                if best_txt:
                    headline = best_txt
                else:
                    headline = f"R{latest_r}: Frontier consolidation — citizens expanded and maneuvered."

            return {
                "power_ranking": ranking,
                "coalitions": coalitions,
                "contested_borders": contested,
                "round_headline": headline,
            }

    def reset(
        self,
        seed: Optional[int] = None,
        init_member_number: Optional[int] = None,
        land_shape: Optional[Tuple[int, int]] = None,
    ) -> Dict:
        """Reset the world in-place with a fresh IslandExecution and new world_id."""
        import random as _random
        from llm.MetaIsland.metaIsland import IslandExecution

        with self._lock:
            new_seed = int(seed) if seed is not None else _random.randint(1, 999999)
            new_members = int(init_member_number) if init_member_number is not None else self._config.init_member_number
            new_land = tuple(land_shape) if land_shape is not None else self._config.land_shape
            self._config = WorldConfig(
                init_member_number=new_members,
                land_shape=new_land,
                random_seed=new_seed,
            )
            self._execution = IslandExecution(
                init_member_number=new_members,
                land_shape=new_land,
                save_path=self._save_path,
                random_seed=new_seed,
            )
            self._world_id = str(uuid.uuid5(uuid.NAMESPACE_DNS, f"worldkernel-{new_seed}-{uuid.uuid4().hex[:8]}"))
            self._round_id = 0
            self._idempotency_cache = {}
            if self._store:
                self._store.clear_idempotency_keys()
            self._last_receipt = None
            self._oracle = OracleIdentity.from_seed(new_seed)
            self._round_action_budget = {}
            self._round_seen_messages = {}
            self._recent_messages = []
            self._round_chronicles = {}
            self._round_snapshots = {}
            self._last_submitted_actions = {}
            self._store_round_snapshot(self.get_snapshot())
            return {
                "world_id": self._world_id,
                "seed": new_seed,
                "members": new_members,
                "land_shape": list(new_land),
            }

    def apply_mechanism_deltas(
        self,
        deltas: List[Dict],
        mechanism_id: str = "",
        description: str = "",
    ) -> List[Dict]:
        """Safely apply bounded, mass-conserving member attribute deltas from a sandboxed mechanism.

        Enforces Layer 0 I-5 (Mass & Energy Conservation) atomically on post-clamp deltas:
        if total cargo, total mass/energy (cargo + vitality), or total productivity increases,
        no member is mutated and an empty list is returned.
        """
        with self._lock:
            # Aggregate raw deltas per valid living member (prevents duplicate-entry exploits)
            raw_by_member: Dict[int, List[float]] = {}
            member_objs: Dict[int, object] = {}
            for d in deltas:
                mid = d.get("member_id")
                member = self._find_member_by_id(mid) if mid is not None else None
                if member is None:
                    continue
                acc = raw_by_member.setdefault(member.id, [0.0, 0.0, 0.0])
                acc[0] += float(d.get("vitality_delta", 0.0))
                acc[1] += float(d.get("cargo_delta", 0.0))
                acc[2] += float(d.get("productivity_delta", 0.0))
                member_objs[member.id] = member

            if not raw_by_member:
                return []

            # Compute tentative post-clamp states and actual deltas WITHOUT mutating yet
            staged: List[Tuple[object, int, float, float, float, float, float, float]] = []
            actual_deltas: List[Dict[str, float]] = []
            for mid, (raw_dv, raw_dc, raw_dp) in raw_by_member.items():
                member = member_objs[mid]
                old_v = float(member.vitality)
                old_c = float(member.cargo)
                old_p = float(member.productivity)
                new_v, new_c, new_p, actual_dv, actual_dc, actual_dp = clamp_member_delta(
                    old_v, old_c, old_p, raw_dv, raw_dc, raw_dp
                )
                staged.append((member, mid, new_v, new_c, new_p, actual_dv, actual_dc, actual_dp))
                actual_deltas.append({
                    "member_id": mid,
                    "vitality_delta": actual_dv,
                    "cargo_delta": actual_dc,
                    "productivity_delta": actual_dp,
                })

            # Layer 0 I-5: Reject atomically if post-clamp deltas create mass/energy/productivity
            check = check_deltas_conservation(actual_deltas)
            if not check.conserved:
                if hasattr(self._execution, "round_events"):
                    self._execution.round_events.append({
                        "type": "mechanism_blocked",
                        "round_id": self._round_id,
                        "mechanism_id": mechanism_id,
                        "description": description,
                        "reason": check.reason or "Conservation violation",
                        "cargo_delta": round(check.cargo_delta, 2),
                        "vitality_delta": round(check.vitality_delta, 2),
                        "mass_delta": round(check.mass_delta, 2),
                        "productivity_delta": round(check.productivity_delta, 2),
                    })
                return []

            # Commit all staged changes atomically
            applied: List[Dict] = []
            for member, mid, new_v, new_c, new_p, actual_dv, actual_dc, actual_dp in staged:
                member.vitality = new_v
                member.cargo = new_c
                member.productivity = new_p
                rdv = round(actual_dv, 2)
                rdc = round(actual_dc, 2)
                rdp = round(actual_dp, 2)
                if abs(rdv) > 0.01 or abs(rdc) > 0.01 or abs(rdp) > 0.01:
                    applied.append({
                        "member_id": mid,
                        "vitality_delta": rdv,
                        "cargo_delta": rdc,
                        "productivity_delta": rdp,
                    })
            if applied and hasattr(self._execution, "round_events"):
                self._execution.round_events.append({
                    "type": "mechanism_effect",
                    "round_id": self._round_id,
                    "mechanism_id": mechanism_id,
                    "description": description,
                    "changes": applied,
                })
            return applied

    def _apply_intended_actions_unlocked(self, actions: list) -> list:
        results = []
        for act in actions:
            action_type = act.get("action")
            try:
                if action_type == "attack":
                    m1 = self._find_member_by_id(act["member_id"])
                    m2 = self._find_member_by_id(act["target_id"])
                    if m1 and m2 and m1.id != m2.id:
                        if not self._consume_budget(m1.id, "attack", 1):
                            results.append({"action": action_type, "applied": False, "error": "attack_limit_reached"})
                            continue
                        self._execution.attack(m1, m2)
                        results.append({"action": action_type, "applied": True})
                    else:
                        results.append({"action": action_type, "applied": False, "error": "member not found"})
                elif action_type == "offer":
                    m1 = self._find_member_by_id(act["member_id"])
                    m2 = self._find_member_by_id(act["target_id"])
                    if m1 and m2 and m1.id != m2.id:
                        if not self._consume_budget(m1.id, "offer", 2):
                            results.append({"action": action_type, "applied": False, "error": "offer_limit_reached"})
                            continue
                        self._execution.offer(m1, m2)
                        results.append({"action": action_type, "applied": True})
                    else:
                        results.append({"action": action_type, "applied": False, "error": "member not found"})
                elif action_type == "offer_land":
                    m1 = self._find_member_by_id(act["member_id"])
                    m2 = self._find_member_by_id(act["target_id"])
                    if m1 and m2 and m1.id != m2.id:
                        if not self._consume_budget(m1.id, "offer", 2):
                            results.append({"action": action_type, "applied": False, "error": "offer_limit_reached"})
                            continue
                        self._execution.offer_land(m1, m2)
                        results.append({"action": action_type, "applied": True})
                    else:
                        results.append({"action": action_type, "applied": False, "error": "member not found"})
                elif action_type == "expand":
                    m1 = self._find_member_by_id(act["member_id"])
                    if m1:
                        if not self._consume_budget(m1.id, "expand", 1):
                            results.append({"action": action_type, "applied": False, "error": "expand_limit_reached"})
                            continue
                        target_arg = None
                        if "target_coord" in act and act["target_coord"] is not None:
                            target_arg = tuple(act["target_coord"])
                        elif "target_id" in act and act["target_id"] is not None:
                            target_arg = self._find_member_by_id(act["target_id"])
                        old_land = int(m1.land_num)
                        self._execution.expand(m1, target=target_arg)
                        if int(m1.land_num) > old_land:
                            results.append({"action": action_type, "applied": True})
                        else:
                            err_reason = "no_adjacent_empty_land" if not self._execution.land.adjacent_empty_tiles(m1) else "insufficient_cargo"
                            results.append({"action": action_type, "applied": False, "error": err_reason})
                    else:
                        results.append({"action": action_type, "applied": False, "error": "member not found"})
                elif action_type == "bear":
                    m1 = self._find_member_by_id(act["member_id"])
                    m2 = self._find_member_by_id(act["target_id"])
                    if m1 and m2 and m1.id != m2.id:
                        if not self._consume_budget(m1.id, "bear", 1):
                            results.append({"action": action_type, "applied": False, "error": "bear_limit_reached"})
                            continue
                        ok, reason = self._execution.can_bear(m1, m2, require_consent=True)
                        if not ok:
                            results.append({"action": action_type, "applied": False, "error": reason})
                            continue
                        child = self._execution.bear(m1, m2, require_consent=True)
                        if child is not None:
                            results.append({"action": action_type, "applied": True, "child_id": child.id})
                        else:
                            results.append({"action": action_type, "applied": False, "error": "reproduction failed"})
                    else:
                        results.append({"action": action_type, "applied": False, "error": "member not found"})
                elif action_type == "message":
                    from_id = act["from_id"]
                    to_id = act["to_id"]
                    msg_text = str(act.get("message", "")).strip()[:280]
                    if not msg_text or from_id == to_id:
                        results.append({"action": action_type, "applied": False, "error": "invalid message"})
                        continue
                    norm_msg = " ".join(msg_text.lower().split())
                    seen_set = self._round_seen_messages.setdefault(from_id, set())
                    if norm_msg in seen_set:
                        results.append({"action": action_type, "applied": False, "error": "duplicate_message"})
                        continue
                    if not self._consume_budget(from_id, "message", 3):
                        results.append({"action": action_type, "applied": False, "error": "message_limit_reached"})
                        continue
                    seen_set.add(norm_msg)
                    self._execution.send_message(from_id, to_id, msg_text)
                    msg_entry = {
                        "type": "message",
                        "round_id": self._round_id,
                        "from_id": from_id,
                        "to_id": to_id,
                        "message": msg_text,
                    }
                    self._recent_messages.append(msg_entry)
                    if len(self._recent_messages) > 200:
                        self._recent_messages = self._recent_messages[-200:]
                    if hasattr(self._execution, "round_events"):
                        self._execution.round_events.append(msg_entry)
                    results.append({"action": action_type, "applied": True})
                else:
                    results.append({"action": action_type, "applied": False, "error": f"unknown action: {action_type}"})
            except Exception as e:
                results.append({"action": action_type, "applied": False, "error": str(e)})
        return results

    def settle_round(
        self,
        seed: int,
        judge_results: Optional[list] = None,
        mechanism_proposals: int = 0,
        mechanism_approvals: int = 0,
    ) -> RoundReceipt:
        """Run all settlement phases via DAG runner and build a round receipt."""
        with self._lock:
            return self._settle_round_unlocked(
                seed, judge_results, mechanism_proposals, mechanism_approvals,
            )

    def _settle_round_unlocked(
        self,
        seed: int,
        judge_results: Optional[list] = None,
        mechanism_proposals: int = 0,
        mechanism_approvals: int = 0,
    ) -> RoundReceipt:
        snap_before = self.get_snapshot()

        runner = KernelDAGRunner(self._execution)
        runner.run_settlement_phases()

        snap_after = self.get_snapshot()

        # Build deterministic timestamp from hash of seed + round_id
        ts_input = f"{seed}:{self._round_id}".encode("utf-8")
        deterministic_ts = hashlib.sha256(ts_input).hexdigest()[:16]

        # Collect action/mechanism IDs from cache
        accepted_ids = [
            key for key, res in self._idempotency_cache.items() if res.success
        ]
        rejected_ids = [
            key for key, res in self._idempotency_cache.items() if not res.success
        ]

        # Compute round metrics from real action records
        benefit_dict = self._execution.record_action_dict.get("benefit", {})
        benefit_land_dict = self._execution.record_action_dict.get("benefit_land", {})
        attack_dict = self._execution.record_action_dict.get("attack", {})
        trade_volume = int(round(sum(benefit_dict.values()))) + len(benefit_land_dict)
        conflict_count = len(attack_dict)

        # Save structured round chronicle & post-settlement map snapshot for live dashboard & history
        round_events = list(getattr(self._execution, "round_events", []))
        self._round_chronicles[self._round_id] = round_events
        if len(self._round_chronicles) > 100:
            oldest = sorted(self._round_chronicles.keys())[0]
            self._round_chronicles.pop(oldest, None)
        self._store_round_snapshot(snap_after)

        metrics = compute_round_metrics(
            members=snap_after.members,
            trade_volume=trade_volume,
            conflict_count=conflict_count,
            mechanism_proposals=mechanism_proposals,
            mechanism_approvals=mechanism_approvals,
        )

        receipt = RoundReceipt(
            round_id=self._round_id,
            seed=seed,
            snapshot_hash_before=snap_before.state_hash,
            snapshot_hash_after=snap_after.state_hash,
            accepted_action_ids=accepted_ids,
            rejected_action_ids=rejected_ids,
            activated_mechanism_ids=[],
            judge_results=judge_results or [],
            round_metrics=metrics,
            timestamp=deterministic_ts,
            constitution_hash=self._constitution.compute_hash(),
            world_public_key=self._oracle.world_public_key,
        )

        # Sign the receipt: serialize with oracle_signature=None, then sign
        receipt_dict = dataclasses.asdict(receipt)
        receipt_dict["oracle_signature"] = None
        canonical = json.dumps(receipt_dict, sort_keys=True, separators=(",", ":"),
                               ensure_ascii=False, default=str).encode("utf-8")
        receipt.oracle_signature = self._oracle.sign(canonical)

        self._last_receipt = receipt
        return receipt

    def get_round_receipt(self) -> Optional[RoundReceipt]:
        """Return the last round receipt."""
        with self._lock:
            return self._last_receipt

    # ── Checkpoints ────────────────────────────────

    def get_available_checkpoints(self) -> List[Dict]:
        """Return checkpoint metadata that agents can see."""
        with self._lock:
            if not self._store:
                return []
            return self._store.list_snapshots()

    def restore_checkpoint(self, round_id: int) -> bool:
        """Restore world state to a checkpoint.

        Appends 'checkpoint_restored' event to log (preserves I-2: append-only).
        Does NOT delete any events — the restore is itself a new event.

        Returns True if restore succeeded, False if snapshot not found.
        """
        with self._lock:
            if not self._store:
                return False
            snapshot_data = self._store.get_snapshot(round_id)
            if snapshot_data is None:
                return False

            # Restore member state from snapshot
            members_data = snapshot_data.get("members", [])
            for mdata in members_data:
                if not isinstance(mdata, dict):
                    continue
                mid = mdata.get("id")
                if mid is None:
                    continue
                member = self._find_member_by_id(mid)
                if member is None:
                    continue
                for attr in ("vitality", "cargo", "land_num"):
                    if attr in mdata:
                        setattr(member, attr, mdata[attr])

            # Append checkpoint_restored event (preserves I-2)
            import datetime as _dt
            self._store.append_event(
                event_type="checkpoint_restored",
                round_id=self._round_id,
                timestamp=_dt.datetime.utcnow().isoformat(),
                payload={
                    "restored_to_round": round_id,
                    "current_round": self._round_id,
                },
                world_id=self._world_id,
                phase="checkpoint_restore",
            )
            return True

    def _collect_snapshot_data(self) -> Dict:
        """Collect current state into a snapshot dict for storage."""
        members = []
        for m in self._execution.current_members:
            members.append({
                "id": m.id,
                "vitality": float(m.vitality),
                "cargo": float(m.cargo),
                "land_num": int(m.land_num),
            })
        return {"members": members, "round_id": self._round_id}

    # ── Private helpers ───────────────────────────

    def _find_member_by_id(self, member_id: int):
        """Find a Member object by permanent id."""
        for m in self._execution.current_members:
            if m.id == member_id:
                return m
        return None

    def _resolve_agent_index(self, agent_id: int) -> Optional[int]:
        """Find the index of a member by its id in current_members."""
        for idx, member in enumerate(self._execution.current_members):
            if member.id == agent_id:
                return idx
        return None
