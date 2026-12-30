"""World state and round endpoints for the Leviathan Read API."""

import asyncio
import dataclasses
import json
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, HTTPException, Request
from sse_starlette.sse import EventSourceResponse

from llm.api.models import DeadlineResponse, EventEnvelope, RoundInfo, RoundReceiptResponse, WorldInfo

router = APIRouter(prefix="/v1/world")


@router.get("", response_model=WorldInfo)
def get_world_info(request: Request) -> WorldInfo:
    """Return summary information about the current world state."""
    kernel = request.app.state.leviathan["kernel"]
    snapshot = kernel.get_snapshot()

    # Compute total vitality from snapshot members
    total_vitality = sum(m.get("vitality", 0.0) for m in snapshot.members)

    # Count active mechanisms and pending proposals from mechanism_registry + snapshot
    mechanism_registry = request.app.state.leviathan.get("mechanism_registry")
    active_mechanisms_count = (
        len(mechanism_registry.get_active())
        if mechanism_registry is not None
        else len(snapshot.active_mechanisms)
    )
    active_contracts_count = len(snapshot.active_contracts)

    pending_proposals_count = (
        len(mechanism_registry.get_votable()) + len(mechanism_registry.get_pending())
        if mechanism_registry is not None
        else 0
    )
    execution = kernel._execution
    if pending_proposals_count == 0 and hasattr(execution, 'pending_proposals'):
        pending_proposals_count = len(execution.pending_proposals)

    # Count available checkpoints
    checkpoints_available = 0
    if hasattr(execution, 'get_available_checkpoints'):
        checkpoints_available = len(execution.get_available_checkpoints())

    # Governance defaults (amendable layer)
    governance = {
        "judge_role": "advisory",
        "voting_threshold": "majority",
        "activation_timing": "deferred until threshold met",
    }

    return WorldInfo(
        world_id=snapshot.world_id,
        round_id=snapshot.round_id,
        member_count=len(snapshot.members),
        state_hash=snapshot.state_hash,
        world_public_key=kernel.oracle.world_public_key,
        total_vitality=total_vitality,
        active_mechanisms_count=active_mechanisms_count,
        active_contracts_count=active_contracts_count,
        pending_proposals_count=pending_proposals_count,
        checkpoints_available=checkpoints_available,
        governance=governance,
    )


@router.get("/snapshot")
def get_snapshot(request: Request) -> Dict[str, Any]:
    """Return the full world snapshot as a plain dictionary."""
    kernel = request.app.state.leviathan["kernel"]
    snapshot = kernel.get_snapshot()
    return dataclasses.asdict(snapshot)


@router.get("/chronicle")
def get_chronicle(request: Request, limit: int = 30) -> List[Dict[str, Any]]:
    """Return recent round-by-round structured interaction events."""
    kernel = request.app.state.leviathan["kernel"]
    return kernel.get_round_chronicles(limit=limit)


@router.get("/messages")
def get_messages(
    request: Request,
    member_id: Optional[int] = None,
    limit: int = 60,
) -> List[Dict[str, Any]]:
    """Return recent diplomatic messages exchanged between agents."""
    kernel = request.app.state.leviathan["kernel"]
    return kernel.get_recent_messages(limit=limit, member_id=member_id)


@router.get("/observer")
def get_observer_state(request: Request, history_limit: int = 80, chronicle_limit: int = 25) -> Dict[str, Any]:
    """Consolidated real-time state bundle for the live observer dashboard."""
    from llm.kernel.round_metrics import compute_round_metrics

    state = request.app.state.leviathan
    kernel = state["kernel"]
    registry = state["registry"]
    round_state = state["round_state"]
    mechanism_registry = state["mechanism_registry"]
    event_log = state["event_log"]
    moderator = state["moderator"]

    snapshot = kernel.get_snapshot()
    snap_dict = dataclasses.asdict(snapshot)

    # Map member_id -> registered external agent metadata
    agent_by_member: Dict[int, Dict[str, Any]] = {}
    agents_list: List[Dict[str, Any]] = []
    for rec in registry.list_all():
        info = {
            "agent_id": rec.agent_id,
            "member_id": rec.member_id,
            "name": rec.name,
            "description": rec.description,
            "registered_at": rec.registered_at,
        }
        agents_list.append(info)
        agent_by_member[rec.member_id] = info

    # Enrich living snapshot members with registered persona name, description, stance & plan note
    last_actions_map = kernel.get_last_submitted_actions()
    for m in snap_dict["members"]:
        ag = agent_by_member.get(m["id"])
        if ag:
            m["agent_name"] = ag["name"]
            m["agent_description"] = ag["description"]
        else:
            m["agent_name"] = None
            m["agent_description"] = ""
        la = last_actions_map.get(m["id"]) or {}
        m["stance"] = la.get("stance", "")
        m["plan_note"] = la.get("plan_note", "")

    # Complete member directory (living + dead) so chronicles resolve names, colors & family lineage
    living_ids = {m["id"] for m in snap_dict["members"]}
    member_directory: Dict[str, Dict[str, Any]] = {}
    all_members_list = getattr(kernel._execution, "all_members", [])
    total_births = 0
    max_generation = 0
    for m in all_members_list:
        ag = agent_by_member.get(m.id)
        raw_color = getattr(m, "_color", [140, 140, 180])
        gen = int(getattr(m, "generation", 0))
        if gen > 0:
            total_births += 1
        if gen > max_generation:
            max_generation = gen
        member_directory[str(m.id)] = {
            "id": m.id,
            "name": getattr(m, "name", f"Member {m.id}"),
            "agent_name": ag["name"] if ag else None,
            "agent_description": ag["description"] if ag else "",
            "color": [int(c) for c in raw_color],
            "alive": m.id in living_ids,
            "parent_ids": list(getattr(m, "parent_ids", [])),
            "children_ids": list(getattr(m, "children_ids", [])),
            "generation": gen,
        }

    # Metrics + metrics history
    receipt = kernel.get_round_receipt()
    if receipt and receipt.round_metrics:
        latest_metrics = {"round_id": receipt.round_id, **receipt.round_metrics}
    else:
        latest_metrics = {"round_id": snapshot.round_id, **compute_round_metrics(members=snap_dict["members"])}

    metrics_history: List[Dict[str, Any]] = []
    if hasattr(event_log, "recent"):
        recent_settled = event_log.recent(history_limit, event_type="round_settled")
    else:
        recent_settled = [ev for ev in event_log if ev.event_type == "round_settled"][-history_limit:]
    for ev in recent_settled:
        rm = ev.payload.get("round_metrics", {})
        if rm:
            metrics_history.append({"round_id": ev.round_id, **rm})

    # Mechanisms with vote tallies, impact stats & compact canary reports
    living_count = len(snap_dict["members"])
    majority = (living_count // 2) + 1 if living_count > 0 else 1
    all_mech_recs = mechanism_registry.get_all()
    live_mechs = [r for r in all_mech_recs if r.status not in ("rejected", "superseded")]
    terminal_mechs = [r for r in all_mech_recs if r.status in ("rejected", "superseded")][-12:]
    selected_mechs = live_mechs + terminal_mechs
    selected_mechs.sort(key=lambda r: (r.submitted_round, r.mechanism_id))

    mechanisms: List[Dict[str, Any]] = []
    for rec in selected_mechs:
        votes = rec.votes or {}
        yes_w = sum(1 for v in votes.values() if v)
        no_w = sum(1 for v in votes.values() if not v)
        compact_canary = None
        if isinstance(rec.canary_report, dict):
            compact_canary = {
                k: v for k, v in rec.canary_report.items()
                if k not in ("snapshot_before", "snapshot_after")
            }
        mechanisms.append({
            "mechanism_id": rec.mechanism_id,
            "proposer_id": rec.proposer_id,
            "code": rec.code,
            "description": rec.description,
            "status": rec.status,
            "submitted_round": rec.submitted_round,
            "judged_round": rec.judged_round,
            "judge_reason": rec.judge_reason,
            "activated_round": rec.activated_round,
            "canary_report": compact_canary,
            "votes": {str(k): bool(v) for k, v in votes.items()},
            "votes_yes": yes_w,
            "votes_no": no_w,
            "vote_threshold": majority,
            "impact": {
                "times_triggered": int(getattr(rec, "times_triggered", 0)),
                "total_cargo_shifted": float(getattr(rec, "total_cargo_shifted", 0.0)),
                "total_vitality_shifted": float(getattr(rec, "total_vitality_shifted", 0.0)),
                "last_triggered_round": getattr(rec, "last_triggered_round", None),
            },
        })

    season_name = snap_dict["land"].get("season", "Spring")
    season_mult = snap_dict["land"].get("season_multiplier", 1.0)
    strategic_summary = (
        kernel.get_strategic_summary()
        if hasattr(kernel, "get_strategic_summary")
        else {"power_ranking": [], "coalitions": [], "contested_borders": [], "round_headline": ""}
    )

    chronicle = kernel.get_round_chronicles(limit=chronicle_limit)
    snapshot_round_ids = [c["round_id"] for c in chronicle]
    if snapshot_round_ids and snapshot_round_ids[0] == 1:
        snapshot_round_ids = [0] + snapshot_round_ids
    round_snapshots = {
        str(r): rs
        for r, rs in kernel.get_round_snapshots(round_ids=snapshot_round_ids).items()
    }

    return {
        "world": {
            "world_id": snapshot.world_id,
            "round_id": snapshot.round_id,
            "member_count": living_count,
            "max_population": int(getattr(kernel._execution, "max_population", 10)),
            "total_births": total_births,
            "max_generation": max_generation,
            "total_vitality": round(sum(m.get("vitality", 0.0) for m in snap_dict["members"]), 2),
            "active_mechanisms_count": len(mechanism_registry.get_active()),
            "pending_proposals_count": len(mechanism_registry.get_votable()) + len(mechanism_registry.get_pending()),
            "paused": bool(moderator.paused),
            "season": season_name,
            "season_multiplier": season_mult,
            "open_admin": not request.app.state.auth.enabled,
        },
        "deadline": {
            "round_id": round_state.round_id,
            "state": round_state.state,
            "seconds_remaining": round(round_state.seconds_remaining(), 2),
            "pace": float(getattr(round_state, "pace", 0.0)),
        },
        "metrics": latest_metrics,
        "metrics_history": metrics_history,
        "snapshot": snap_dict,
        "strategic_summary": strategic_summary,
        "agents": agents_list,
        "member_directory": member_directory,
        "chronicle": chronicle,
        "round_snapshots": round_snapshots,
        "messages": kernel.get_recent_messages(limit=50),
        "mechanisms": mechanisms,
        "last_actions": {str(k): v for k, v in last_actions_map.items()},
    }


@router.get("/rounds/current", response_model=RoundInfo)
def get_current_round(request: Request) -> RoundInfo:
    """Return the current round info with optional last receipt."""
    kernel = request.app.state.leviathan["kernel"]
    receipt = kernel.get_round_receipt()
    last_receipt = None
    if receipt is not None:
        last_receipt = RoundReceiptResponse(**dataclasses.asdict(receipt))
    return RoundInfo(round_id=kernel.round_id, last_receipt=last_receipt)


@router.get("/rounds/current/deadline", response_model=DeadlineResponse)
def get_deadline(request: Request) -> DeadlineResponse:
    """Return the current round's submission deadline."""
    round_state = request.app.state.leviathan["round_state"]
    return DeadlineResponse(
        round_id=round_state.round_id,
        state=round_state.state,
        deadline_utc=round_state.deadline.isoformat() if round_state.deadline else None,
        seconds_remaining=round_state.seconds_remaining(),
    )


@router.get("/rounds/{round_id}/snapshot")
def get_round_snapshot(round_id: int, request: Request) -> Dict[str, Any]:
    """Return the compact map snapshot (owner_grid + members) for a specific round."""
    kernel = request.app.state.leviathan["kernel"]
    snap = kernel.get_round_snapshot(round_id)
    if snap is None:
        raise HTTPException(status_code=404, detail=f"Snapshot for round {round_id} not found")
    return snap


@router.get("/rounds/{round_id}", response_model=RoundReceiptResponse)
def get_round_by_id(round_id: int, request: Request) -> RoundReceiptResponse:
    """Return the receipt for a specific round, or 404 if not found."""
    event_log: List[EventEnvelope] = request.app.state.leviathan["event_log"]
    for event in event_log:
        if event.event_type == "round_settled" and event.round_id == round_id:
            return RoundReceiptResponse(**event.payload)
    raise HTTPException(status_code=404, detail=f"Round {round_id} not found")


@router.get("/events", response_model=List[EventEnvelope])
def get_events(
    request: Request, since_round: Optional[int] = None
) -> List[EventEnvelope]:
    """Return event log entries, optionally filtered to rounds after since_round."""
    event_log: List[EventEnvelope] = request.app.state.leviathan["event_log"]
    if since_round is None:
        return list(event_log)
    return [e for e in event_log if e.round_id > since_round]


@router.get("/events/stream")
async def stream_events(request: Request, since_round: Optional[int] = None):
    """Server-Sent Events stream for real-time event observation.

    Sends all existing events matching the filter, then pushes new
    events as they are appended to the event log.  The client receives
    one SSE message per ``round_settled`` event with the JSON payload.
    """
    event_log = request.app.state.leviathan["event_log"]

    async def event_generator():
        last_event_id = 0
        # Replay existing events that match the filter
        for event in list(event_log):
            last_event_id = max(last_event_id, int(event.event_id))
            if since_round is not None and event.round_id <= since_round:
                continue
            yield {
                "event": event.event_type,
                "id": str(event.event_id),
                "data": json.dumps(dataclasses.asdict(event), default=str),
            }

        # Stream new events as they arrive (safe across EventLog cache eviction)
        while True:
            await asyncio.sleep(1.0)
            if await request.is_disconnected():
                break
            if hasattr(event_log, "since_event_id"):
                new_events = event_log.since_event_id(last_event_id)
            else:
                new_events = [e for e in event_log if int(e.event_id) > last_event_id]
            for event in new_events:
                last_event_id = max(last_event_id, int(event.event_id))
                if since_round is not None and event.round_id <= since_round:
                    continue
                yield {
                    "event": event.event_type,
                    "id": str(event.event_id),
                    "data": json.dumps(dataclasses.asdict(event), default=str),
                }

    return EventSourceResponse(event_generator())
