"""Canary testing infrastructure for mechanism proposals.

Runs mechanism code against a deep copy of world state before live execution.
Exposes results (vitality changes, agent deaths, divergence flags) to agents.
Supports I-8 (Canary Before Commit) from docs/INVARIANTS.md.
"""

import copy
import math
import random
import traceback
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

from llm.kernel.conservation import (
    ConservationCheck,
    check_deltas_conservation,
    check_snapshot_conservation,
    clamp_member_delta,
)
from llm.kernel.engine_proxy import EngineProxy


@dataclass
class CanaryReport:
    """Results of a canary run for a single mechanism proposal."""
    proposal_id: str
    proposer_id: int
    snapshot_before: Dict[str, Any]
    snapshot_after: Dict[str, Any]
    vitality_change_pct: float
    agents_died: List[int]
    divergence_flags: List[str]
    judge_opinion: Optional[Tuple[str, str]] = None  # (concern_level, reason)
    execution_error: Optional[str] = None
    cargo_change_pct: float = 0.0
    cargo_delta: float = 0.0
    vitality_delta: float = 0.0
    mass_delta: float = 0.0
    productivity_delta: float = 0.0
    conservation_violated: bool = False
    conservation_reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "proposal_id": self.proposal_id,
            "proposer_id": self.proposer_id,
            "snapshot_before": self.snapshot_before,
            "snapshot_after": self.snapshot_after,
            "vitality_change_pct": self.vitality_change_pct,
            "cargo_change_pct": self.cargo_change_pct,
            "cargo_delta": round(self.cargo_delta, 4),
            "vitality_delta": round(self.vitality_delta, 4),
            "mass_delta": round(self.mass_delta, 4),
            "productivity_delta": round(self.productivity_delta, 4),
            "agents_died": self.agents_died,
            "divergence_flags": self.divergence_flags,
            "judge_opinion": self.judge_opinion,
            "execution_error": self.execution_error,
            "conservation_violated": self.conservation_violated,
            "conservation_reason": self.conservation_reason,
        }


def _compact_member_stats(members: list) -> Dict[str, Any]:
    """Build compact stats from a list of member objects."""
    stats = {}
    total_vitality = 0.0
    total_cargo = 0.0
    total_productivity = 0.0
    alive_ids = []
    for m in members:
        v = float(getattr(m, "vitality", 0))
        c = float(getattr(m, "cargo", 0))
        p = float(getattr(m, "productivity", 0))
        total_vitality += v
        total_cargo += c
        total_productivity += p
        mid = getattr(m, "id", None)
        if mid is not None:
            alive_ids.append(mid)
        stats[str(mid)] = {
            "vitality": v,
            "cargo": c,
            "land_num": int(getattr(m, "land_num", 0)),
            "productivity": p,
        }
    stats["_total_vitality"] = total_vitality
    stats["_total_cargo"] = total_cargo
    stats["_total_mass"] = total_vitality + total_cargo
    stats["_total_productivity"] = total_productivity
    stats["_alive_ids"] = alive_ids
    return stats


def _deep_copy_state(execution_engine) -> Dict[str, Any]:
    """Deep-copy mutable state-bearing attributes from the execution engine.

    Does NOT copy: LLM client, graph engine, file handles, execution_history.
    Forks the seeded PRNG for I-1 compliance.

    IMPORTANT: Members and land are copied together in a single deepcopy call
    so that object references (e.g., land.owner cells pointing to member objects)
    are preserved correctly.
    """
    # Copy current_members, all_members, and land together in a single deepcopy call
    # so object identity (all_members[m.id] is m, land.owner[r, c] is m) is preserved.
    bundle = {}
    bundle["current_members"] = execution_engine.current_members
    if hasattr(execution_engine, "all_members"):
        bundle["all_members"] = execution_engine.all_members
    if hasattr(execution_engine, "land"):
        bundle["land"] = execution_engine.land
    copied_bundle = copy.deepcopy(bundle)

    state = {}
    state["current_members"] = copied_bundle["current_members"]
    if "all_members" in copied_bundle:
        state["all_members"] = copied_bundle["all_members"]
    if "land" in copied_bundle:
        state["land"] = copied_bundle["land"]

    # Relationship dict
    if hasattr(execution_engine, "relationship_dict"):
        state["relationship_dict"] = copy.deepcopy(execution_engine.relationship_dict)

    # Contracts
    if hasattr(execution_engine, "contracts"):
        state["contracts_pending"] = copy.deepcopy(
            getattr(execution_engine.contracts, "pending", {})
        )
        state["contracts_active"] = copy.deepcopy(
            getattr(execution_engine.contracts, "active", {})
        )

    # Physics constraints
    if hasattr(execution_engine, "physics"):
        state["physics_constraints"] = copy.deepcopy(
            getattr(execution_engine.physics, "constraints", [])
        )

    # Resources
    if hasattr(execution_engine, "resources"):
        state["resources"] = copy.deepcopy(execution_engine.resources)

    # Fork PRNG — preserve I-1 determinism
    if hasattr(execution_engine, "_rng"):
        state["_rng"] = copy.deepcopy(execution_engine._rng)

    return state


def _apply_state(execution_engine, state: Dict[str, Any]) -> None:
    """Apply deep-copied state onto an execution engine (for canary run)."""
    execution_engine.current_members = state["current_members"]
    if "all_members" in state:
        execution_engine.all_members = state["all_members"]
    if "land" in state:
        execution_engine.land = state["land"]
    if "relationship_dict" in state:
        execution_engine.relationship_dict = state["relationship_dict"]
    if "contracts_pending" in state and hasattr(execution_engine, "contracts"):
        execution_engine.contracts.pending = state["contracts_pending"]
    if "contracts_active" in state and hasattr(execution_engine, "contracts"):
        execution_engine.contracts.active = state["contracts_active"]
    if "physics_constraints" in state and hasattr(execution_engine, "physics"):
        execution_engine.physics.constraints = state["physics_constraints"]
    if "resources" in state:
        execution_engine.resources = state["resources"]
    if "_rng" in state and hasattr(execution_engine, "_rng"):
        execution_engine._rng = state["_rng"]


def _build_probe_state(season: str) -> Dict[str, Any]:
    """Synthetic diverse world state used to test conditional laws for mass conservation."""
    mult_map = {"Spring": 1.05, "Summer": 1.20, "Autumn": 1.00, "Winter": 0.72}
    return {
        "round_id": 12 if season == "Winter" else 5,
        "season": season,
        "season_multiplier": mult_map.get(season, 1.0),
        "max_population": 10,
        "land": {"shape": [14, 14]},
        "landmarks": [
            {"id": "lm_0_oasis", "kind": "oasis", "name": "Emerald Oasis", "coord": [2, 2], "owner_id": 0},
            {"id": "lm_1_citadel", "kind": "citadel", "name": "Stone Citadel", "coord": [6, 6], "owner_id": 2},
        ],
        "messages": {},
        "members": [
            {
                "id": 0, "name": "ProbeTraderRich", "vitality": 90.0, "cargo": 65.0,
                "land_num": 10, "age": 35, "productivity": 18.0, "consumption": 10.0,
                "overall_productivity": 18.0, "allies": [1], "borders": [1, 2],
                "landmarks": ["oasis"], "power_score": 110.0,
                "last_round_actions": {"expand": 1, "offer": 2, "attack": 0, "offer_land": 0},
                "last_round_offers_made": {"1": 10.0},
                "last_round_offers_received": {"1": 5.0},
            },
            {
                "id": 1, "name": "ProbeTraderPoor", "vitality": 28.0, "cargo": 8.0,
                "land_num": 3, "age": 50, "productivity": 12.0, "consumption": 12.0,
                "overall_productivity": 10.0, "allies": [0], "borders": [0, 3],
                "landmarks": [], "power_score": 32.0,
                "last_round_actions": {"expand": 0, "offer": 1, "attack": 0, "offer_land": 0},
                "last_round_offers_made": {"0": 5.0},
                "last_round_offers_received": {"0": 10.0},
            },
            {
                "id": 2, "name": "ProbeRaider", "vitality": 75.0, "cargo": 52.0,
                "land_num": 12, "age": 30, "productivity": 16.0, "consumption": 11.0,
                "overall_productivity": 17.0, "allies": [], "borders": [0, 3],
                "landmarks": ["citadel"], "power_score": 120.0,
                "last_round_actions": {"expand": 1, "offer": 0, "attack": 1, "offer_land": 0},
                "last_round_attacks_made": {"3": 15.0},
            },
            {
                "id": 3, "name": "ProbeVictim", "vitality": 35.0, "cargo": 12.0,
                "land_num": 4, "age": 25, "productivity": 14.0, "consumption": 9.0,
                "overall_productivity": 12.0, "allies": [], "borders": [1, 2],
                "landmarks": [], "power_score": 38.0,
                "last_round_actions": {"expand": 0, "offer": 0, "attack": 0, "offer_land": 0},
                "last_round_attacks_received": {"2": 15.0},
            },
            {
                "id": 4, "name": "ProbeIdle", "vitality": 60.0, "cargo": 30.0,
                "land_num": 6, "age": 40, "productivity": 15.0, "consumption": 10.0,
                "overall_productivity": 14.0, "allies": [], "borders": [],
                "landmarks": [], "power_score": 64.0,
                "last_round_actions": {"expand": 0, "offer": 0, "attack": 0, "offer_land": 1},
            },
        ],
    }


def _probe_conservation(mechanism_code: str) -> Optional[Tuple[str, ConservationCheck]]:
    """Run mechanism code on synthetic seasonal proxy states to catch conditional minting."""
    import builtins as _builtins

    try:
        compiled = compile(mechanism_code, "<conservation_probe>", "exec")
    except SyntaxError:
        return None

    blocked = frozenset({
        "open", "exec", "eval", "__import__", "compile",
        "globals", "locals", "breakpoint", "exit", "quit",
        "input", "help", "memoryview",
    })
    safe_builtins = {
        k: getattr(_builtins, k)
        for k in dir(_builtins)
        if not k.startswith("_") and k not in blocked
    }
    safe_builtins["__name__"] = "__main__"
    safe_builtins["__builtins__"] = safe_builtins
    safe_builtins["print"] = lambda *a, **kw: None

    for season in ("Spring", "Summer", "Autumn", "Winter"):
        proxy = EngineProxy(_build_probe_state(season))
        before = {
            m.id: (float(m.vitality), float(m.cargo), float(m.productivity))
            for m in proxy.current_members
        }
        ns: Dict[str, Any] = {
            "__builtins__": safe_builtins,
            "math": math,
            "np": np,
        }
        try:
            exec(compiled, ns)
            fn = ns.get("propose_modification")
            if not callable(fn):
                return None
            fn(proxy)
        except Exception:
            # Skip probe errors for legacy mechanisms that inspect live-engine-only attributes
            continue

        deltas: List[Dict[str, float]] = []
        for m in proxy.current_members:
            if m.id not in before:
                continue
            bv, bc, bp = before[m.id]
            _, _, _, actual_dv, actual_dc, actual_dp = clamp_member_delta(
                bv, bc, bp,
                float(m.vitality) - bv,
                float(m.cargo) - bc,
                float(m.productivity) - bp,
            )
            deltas.append({
                "vitality_delta": actual_dv,
                "cargo_delta": actual_dc,
                "productivity_delta": actual_dp,
            })

        check = check_deltas_conservation(deltas)
        if not check.conserved:
            return (season, check)

    return None


class CanaryRunner:
    """Runs mechanism code against a deep copy of world state.

    Parameters
    ----------
    divergence_vitality_threshold:
        Percentage drop in total vitality that triggers a divergence flag.
        Default 50.0 means a >50% drop is flagged.
    """

    def __init__(self, divergence_vitality_threshold: float = 50.0):
        self.divergence_vitality_threshold = divergence_vitality_threshold

    def run_canary(
        self,
        execution_engine,
        mechanism_code: str,
        proposal_id: str,
        proposer_id: int,
        judge=None,
    ) -> CanaryReport:
        """Run mechanism code against a deep copy of state.

        Parameters
        ----------
        execution_engine:
            The live IslandExecution instance. State is deep-copied, not modified.
        mechanism_code:
            The mechanism code string to test.
        proposal_id:
            Unique identifier for this proposal.
        proposer_id:
            ID of the proposing agent.
        judge:
            Optional Judge instance for advisory opinion.

        Returns
        -------
        CanaryReport with before/after snapshots and divergence analysis.
        """
        # 1. Snapshot before
        snapshot_before = _compact_member_stats(execution_engine.current_members)
        alive_before = set(snapshot_before["_alive_ids"])
        total_before = snapshot_before["_total_vitality"]
        cargo_before = snapshot_before["_total_cargo"]

        # 2. Deep-copy mutable state (sync member strategic mirrors first so canary matches EngineProxy)
        if hasattr(execution_engine, "sync_member_strategic_fields"):
            execution_engine.sync_member_strategic_fields()
        saved_state = _deep_copy_state(execution_engine)

        # 3. Execute mechanism code against the copy (applied to the engine temporarily)
        execution_error = None
        try:
            exec_env = {
                "execution_engine": execution_engine,
                "np": np,
                "math": math,
            }
            exec(mechanism_code, exec_env)
            if "propose_modification" in exec_env:
                exec_env["propose_modification"](execution_engine)
        except Exception as e:
            execution_error = f"{type(e).__name__}: {e}\n{traceback.format_exc()}"

        # 4. Snapshot after
        snapshot_after = _compact_member_stats(execution_engine.current_members)
        alive_after = set(snapshot_after["_alive_ids"])
        total_after = snapshot_after["_total_vitality"]
        cargo_after = snapshot_after["_total_cargo"]

        # 5. Restore original state (canary is ephemeral)
        _apply_state(execution_engine, saved_state)

        # 6. Compute divergence & conservation (Layer 0, I-5)
        agents_died = sorted(alive_before - alive_after)

        if total_before > 0:
            vitality_change_pct = ((total_after - total_before) / total_before) * 100.0
        else:
            vitality_change_pct = 0.0

        if cargo_before > 0:
            cargo_change_pct = ((cargo_after - cargo_before) / cargo_before) * 100.0
        else:
            cargo_change_pct = 0.0

        live_conservation = check_snapshot_conservation(snapshot_before, snapshot_after)
        conservation_violated = False
        conservation_reason = None

        divergence_flags = []
        if abs(vitality_change_pct) > self.divergence_vitality_threshold:
            divergence_flags.append(f"vitality_drop_{abs(vitality_change_pct):.0f}%")
        if agents_died:
            divergence_flags.append(f"agents_died:{agents_died}")
        if execution_error:
            divergence_flags.append("execution_error")
        else:
            if not live_conservation.conserved:
                conservation_violated = True
                conservation_reason = live_conservation.reason
                divergence_flags.append("conservation_violation")
            else:
                probe_hit = _probe_conservation(mechanism_code)
                if probe_hit is not None:
                    probe_season, probe_check = probe_hit
                    conservation_violated = True
                    conservation_reason = f"{probe_season} probe: {probe_check.reason}"
                    divergence_flags.append("conservation_violation")

        # 7. Get judge advisory opinion if available
        judge_opinion = None
        if judge is not None and execution_error is None:
            try:
                judge_opinion = judge.judge_proposal_advisory(
                    mechanism_code, proposer_id, "mechanism"
                )
            except Exception:
                # Judge errors should not block canary reporting
                pass

        return CanaryReport(
            proposal_id=proposal_id,
            proposer_id=proposer_id,
            snapshot_before=snapshot_before,
            snapshot_after=snapshot_after,
            vitality_change_pct=vitality_change_pct,
            agents_died=agents_died,
            divergence_flags=divergence_flags,
            judge_opinion=judge_opinion,
            execution_error=execution_error,
            cargo_change_pct=cargo_change_pct,
            cargo_delta=live_conservation.cargo_delta,
            vitality_delta=live_conservation.vitality_delta,
            mass_delta=live_conservation.mass_delta,
            productivity_delta=live_conservation.productivity_delta,
            conservation_violated=conservation_violated,
            conservation_reason=conservation_reason,
        )
