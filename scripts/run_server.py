#!/usr/bin/env python3
"""Run the Leviathan Read API server with a background simulation loop."""

import argparse
import dataclasses
import logging
import os
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import List, Optional, Set

from fastapi import FastAPI

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.api.app import create_app
from llm.api.models import EventEnvelope
from llm.kernel.schemas import WorldConfig
from llm.kernel.world_kernel import WorldKernel

logger = logging.getLogger(__name__)


def build_app(
    members: int,
    land_w: int,
    land_h: int,
    seed: int,
    api_keys: Optional[Set[str]] = None,
    moderator_keys: Optional[Set[str]] = None,
    rate_limit: int = 60,
    data_dir: str = "",
) -> FastAPI:
    """Create a WorldKernel and return a fully configured FastAPI app.

    This is the testable entry point -- no threads, no uvicorn,
    just the wired-up application ready for TestClient or production.
    """
    if data_dir:
        os.makedirs(data_dir, exist_ok=True)
        save_path = data_dir
    else:
        save_path = tempfile.mkdtemp(prefix="leviathan_")
    config = WorldConfig(
        init_member_number=members,
        land_shape=(land_w, land_h),
        random_seed=seed,
    )
    kernel = WorldKernel(config, save_path=save_path)
    app = create_app(kernel, api_keys=api_keys, moderator_keys=moderator_keys, rate_limit=rate_limit, data_dir=data_dir)
    # Wire the store into the kernel for persistent idempotency
    store = app.state.leviathan.get("store")
    if store:
        kernel._store = store
    return app


def _simulation_loop(
    kernel: WorldKernel,
    event_log: List[EventEnvelope],
    round_state,
    mechanism_registry,
    judge,
    moderator,
    pace: float,
    max_rounds: int,
    stop_event: threading.Event,
    early_settle: bool = False,
    early_settle_grace: float = 0.35,
) -> None:
    """Background thread that advances the simulation.

    Each iteration runs one full round with a submission window:
      begin_round -> open_submissions -> wait(pace or all living submitted) ->
      close_submissions -> judge_proposals -> execute_mechanisms ->
      execute_actions -> settle_round -> append_event

    The loop exits cleanly when *stop_event* is set or
    *max_rounds* is reached (0 means unlimited).
    """
    from llm.kernel.subprocess_sandbox import SubprocessSandbox
    from llm.kernel.execution_sandbox import SandboxContext
    from llm.kernel.canary import CanaryRunner

    sandbox = SubprocessSandbox()
    rounds_completed = 0

    while not stop_event.is_set():
        try:
            # Check pause flag — sleep briefly and retry
            if moderator.paused:
                stop_event.wait(timeout=0.5)
                continue

            gen_before = getattr(round_state, "reset_generation", 0)
            kernel.begin_round()
            round_state.open_submissions(round_id=kernel.round_id, pace=pace)

            # Wait for the submission window (poll every 0.1s so reset/stop/early-settle reacts promptly)
            deadline_mono = time.monotonic() + pace
            all_submitted_at: Optional[float] = None
            while not stop_event.is_set():
                if getattr(round_state, "reset_generation", 0) != gen_before:
                    break
                now = time.monotonic()
                remaining = deadline_mono - now
                if remaining <= 0:
                    break
                if early_settle and hasattr(round_state, "submitted_member_ids"):
                    living_ids = {m.id for m in kernel._execution.current_members}
                    if living_ids and living_ids.issubset(round_state.submitted_member_ids()):
                        if all_submitted_at is None:
                            all_submitted_at = now
                        if (now - all_submitted_at) >= early_settle_grace:
                            break
                step = min(0.1, remaining)
                stop_event.wait(timeout=step)
            if stop_event.is_set():
                break
            if getattr(round_state, "reset_generation", 0) != gen_before:
                logger.info("World reset detected; starting fresh round")
                continue

            round_state.close_submissions()

            # ── Canary test pending mechanism proposals ──
            proposals = round_state.drain_proposals()
            canary_runner = CanaryRunner()
            judge_results = []
            mechanism_approvals = 0

            for pp in proposals:
                matching_rec = None
                for rec in mechanism_registry.get_pending():
                    if rec.proposer_id == pp.member_id and rec.code == pp.code:
                        matching_rec = rec
                        break
                if matching_rec is None:
                    continue

                report = canary_runner.run_canary(
                    execution_engine=kernel._execution,
                    mechanism_code=pp.code,
                    proposal_id=matching_rec.mechanism_id,
                    proposer_id=pp.member_id,
                    judge=judge,
                )
                mechanism_registry.mark_canary_result(matching_rec.mechanism_id, report.to_dict())
                if hasattr(kernel._execution, "round_events"):
                    kernel._execution.round_events.append({
                        "type": "mechanism_proposed",
                        "round_id": kernel.round_id,
                        "mechanism_id": matching_rec.mechanism_id,
                        "proposer_id": pp.member_id,
                        "description": matching_rec.description,
                        "canary_error": report.execution_error is not None,
                        "conservation_violated": report.conservation_violated,
                        "conservation_reason": report.conservation_reason,
                        "vitality_change_pct": round(report.vitality_change_pct, 1),
                        "cargo_change_pct": round(report.cargo_change_pct, 1),
                    })

            # ── Resolve votes on all pending mechanisms (1 citizen = 1 vote) ──
            living_count = len(kernel._execution.current_members)
            approved_recs, rejected_recs = mechanism_registry.resolve_votes(
                living_count, kernel.round_id
            )
            mechanism_approvals = len(approved_recs)

            for rec in approved_recs + rejected_recs:
                judge_results.append({
                    "proposer_id": rec.proposer_id,
                    "approved": rec.status == "approved",
                    "reason": rec.judge_reason,
                    "latency_ms": 0.0,
                    "proposal_id": rec.mechanism_id,
                })
                if hasattr(kernel._execution, "round_events"):
                    kernel._execution.round_events.append({
                        "type": "mechanism_approved" if rec.status == "approved" else "mechanism_rejected",
                        "round_id": kernel.round_id,
                        "mechanism_id": rec.mechanism_id,
                        "proposer_id": rec.proposer_id,
                        "description": rec.description,
                        "reason": rec.judge_reason,
                    })

            # ── Activate newly approved mechanisms ──
            from llm.kernel.conservation import check_deltas_conservation, clamp_member_delta
            for rec in approved_recs:
                try:
                    ctx = SandboxContext(
                        execution_engine=kernel._execution,
                        member_index=0,
                    )
                    sandbox_result = sandbox.execute_mechanism_code(rec.code, ctx)
                    if sandbox_result.success:
                        # Defense-in-depth Layer 0 I-5 conservation check before activation
                        clamped_deltas = []
                        for d in (sandbox_result.member_deltas or []):
                            m = kernel._find_member_by_id(d.get("member_id"))
                            if m is None:
                                continue
                            _, _, _, adv, adc, adp = clamp_member_delta(
                                float(m.vitality), float(m.cargo), float(m.productivity),
                                float(d.get("vitality_delta", 0.0)),
                                float(d.get("cargo_delta", 0.0)),
                                float(d.get("productivity_delta", 0.0)),
                            )
                            clamped_deltas.append({
                                "vitality_delta": adv,
                                "cargo_delta": adc,
                                "productivity_delta": adp,
                            })
                        cons_check = check_deltas_conservation(clamped_deltas)
                        if cons_check.conserved:
                            mechanism_registry.activate(rec.mechanism_id, kernel.round_id)
                        else:
                            mechanism_registry.mark_rejected(
                                rec.mechanism_id,
                                kernel.round_id,
                                f"Conservation violation: {cons_check.reason}",
                            )
                except Exception:
                    logger.exception("Failed to validate newly approved mechanism %s", rec.mechanism_id)

            # Execute pending actions through SubprocessSandbox
            pending = round_state.drain_actions()
            for pa in pending:
                try:
                    member_index = kernel._resolve_agent_index(pa.member_id)
                    if member_index is not None:
                        ctx = SandboxContext(
                            execution_engine=kernel._execution,
                            member_index=member_index,
                        )
                        result = sandbox.execute_agent_code(pa.code, ctx)
                        if result.success:
                            applied = kernel.apply_intended_actions(result.intended_actions)
                            kernel.record_submitted_action(
                                pa.member_id,
                                pa.code,
                                actions=result.intended_actions,
                                results=applied,
                            )
                        else:
                            kernel.record_submitted_action(
                                pa.member_id, pa.code, actions=[], error=result.error
                            )
                except Exception as exc:
                    logger.exception("Failed to execute action for member %d", pa.member_id)
                    kernel.record_submitted_action(pa.member_id, pa.code, actions=[], error=str(exc))

            # ── Execute all active standing laws (mechanisms) every round ──
            for rec in mechanism_registry.get_active():
                if not kernel._execution.current_members:
                    break
                try:
                    ctx = SandboxContext(
                        execution_engine=kernel._execution,
                        member_index=0,
                    )
                    mech_res = sandbox.execute_mechanism_code(rec.code, ctx)
                    if mech_res.success:
                        if mech_res.member_deltas:
                            applied_deltas = kernel.apply_mechanism_deltas(
                                mech_res.member_deltas,
                                mechanism_id=rec.mechanism_id,
                                description=rec.description,
                            )
                            if applied_deltas and hasattr(mechanism_registry, "record_impact"):
                                mechanism_registry.record_impact(rec.mechanism_id, kernel.round_id, applied_deltas)
                        if mech_res.intended_actions:
                            # Allow safe non-mutating law announcements only (mass transfers go through conserved deltas)
                            safe_acts = [
                                a for a in mech_res.intended_actions
                                if a.get("action") == "message"
                            ]
                            if safe_acts:
                                kernel.apply_intended_actions(safe_acts)
                except Exception:
                    logger.exception("Failed to run active standing mechanism %s", rec.mechanism_id)

            # Store snapshot for potential rollback
            moderator.store_snapshot(kernel.get_snapshot())

            receipt = kernel.settle_round(
                seed=kernel.round_id,
                judge_results=judge_results,
                mechanism_proposals=len(proposals),
                mechanism_approvals=mechanism_approvals,
            )
            round_state.mark_settled()

            event_log.append(
                EventEnvelope(
                    event_id=len(event_log) + 1,
                    event_type="round_settled",
                    round_id=receipt.round_id,
                    timestamp=receipt.timestamp,
                    payload=dataclasses.asdict(receipt),
                )
            )
            rounds_completed += 1
            logger.info("Round %d settled", receipt.round_id)

            if max_rounds > 0 and rounds_completed >= max_rounds:
                logger.info("Reached max rounds (%d), stopping", max_rounds)
                break
        except Exception:
            logger.exception("Simulation loop error in round %d", kernel.round_id)
            stop_event.wait(timeout=2.0)


def _parse_land(value: str):
    """Parse a 'WxH' string into (width, height)."""
    parts = value.lower().replace("x", ",").split(",")
    if len(parts) != 2:
        raise argparse.ArgumentTypeError("land must be like '20x20' or '20,20'")
    return int(parts[0]), int(parts[1])


def main() -> None:
    """CLI entry point: parse args, start simulation thread, run uvicorn."""
    parser = argparse.ArgumentParser(
        description="Run the Leviathan Read API server.",
    )
    _env = os.environ.get
    parser.add_argument("--members", type=int, default=int(_env("LEVIATHAN_MEMBERS", "10")))
    parser.add_argument("--land", type=_parse_land, default=_env("LEVIATHAN_LAND", "20x20"))
    parser.add_argument("--seed", type=int, default=int(_env("LEVIATHAN_SEED", "42")))
    parser.add_argument("--port", type=int, default=int(_env("PORT", _env("LEVIATHAN_PORT", "8000"))))
    parser.add_argument("--rounds", type=int, default=int(_env("LEVIATHAN_ROUNDS", "0")), help="0 = infinite")
    parser.add_argument("--pace", type=float, default=float(_env("LEVIATHAN_PACE", "2.0")))
    parser.add_argument(
        "--api-keys",
        type=str,
        default=_env("LEVIATHAN_API_KEYS", ""),
        help="Comma-separated API keys (empty = open access)",
    )
    parser.add_argument(
        "--rate-limit",
        type=int,
        default=int(_env("LEVIATHAN_RATE_LIMIT", "60")),
        help="Max requests per minute per client IP",
    )
    parser.add_argument(
        "--moderator-keys",
        type=str,
        default=_env("LEVIATHAN_MODERATOR_KEYS", ""),
        help="Comma-separated moderator API keys (empty = no moderator access)",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default=_env("LEVIATHAN_DATA_DIR", ""),
        help="Stable data directory for persistent state (empty = ephemeral tmpdir)",
    )
    parser.add_argument(
        "--early-settle",
        action=argparse.BooleanOptionalAction,
        default=_env("LEVIATHAN_EARLY_SETTLE", "1").lower() not in ("0", "false", "no"),
        help="Settle a round early once every living member has submitted an action (default: enabled)",
    )
    args = parser.parse_args()

    land_w, land_h = args.land
    api_keys: Optional[Set[str]] = None
    if args.api_keys:
        api_keys = {k.strip() for k in args.api_keys.split(",") if k.strip()}
    moderator_keys: Optional[Set[str]] = None
    if args.moderator_keys:
        moderator_keys = {k.strip() for k in args.moderator_keys.split(",") if k.strip()}

    app = build_app(
        members=args.members,
        land_w=land_w,
        land_h=land_h,
        seed=args.seed,
        api_keys=api_keys,
        moderator_keys=moderator_keys,
        rate_limit=args.rate_limit,
        data_dir=args.data_dir,
    )

    kernel = app.state.leviathan["kernel"]
    event_log = app.state.leviathan["event_log"]
    round_state = app.state.leviathan["round_state"]
    mechanism_registry = app.state.leviathan["mechanism_registry"]
    judge = app.state.leviathan["judge"]
    moderator = app.state.leviathan["moderator"]
    stop_event = threading.Event()

    sim_thread = threading.Thread(
        target=_simulation_loop,
        args=(kernel, event_log, round_state, mechanism_registry, judge, moderator, args.pace, args.rounds, stop_event),
        kwargs={"early_settle": args.early_settle},
        daemon=True,
        name="sim-loop",
    )

    def _shutdown(signum, frame):
        logger.info("Received signal %s, shutting down", signum)
        stop_event.set()

    signal.signal(signal.SIGINT, _shutdown)
    signal.signal(signal.SIGTERM, _shutdown)

    sim_thread.start()
    app.state.sim_thread = sim_thread

    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=args.port)

    # After uvicorn exits, ensure the sim thread stops
    stop_event.set()
    sim_thread.join(timeout=5)


if __name__ == "__main__":
    main()
