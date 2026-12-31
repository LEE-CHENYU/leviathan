"""Binary LVF1 frame packing/unpacking and Glass Brain member inspection.

Zero web or LLM dependencies: stdlib + numpy + evolutionary/shared only.
"""

from __future__ import annotations

from collections import Counter, deque
import json
import math
import struct
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from evolutionary.chronicle import Chronicle, _clip_rgb, _member_coalition_id, _member_pos, default_coalition_name
from evolutionary.member import Member
from shared.metrics import compute_gini


LVF1_MAGIC: bytes = b"LVF1"
LVF1_HEADER_STRUCT: struct.Struct = struct.Struct("<4sIHHII")
LVF1_HEADER_SIZE: int = LVF1_HEADER_STRUCT.size  # 20 bytes
LVF1_BYTES_PER_TILE: int = 13  # int32(4) + rgb(3) + gene_rgb(3) + fert(1) + pass(1) + churn(1)

# Plain-English labels for all 5 evolutionary actions
ACTION_LABELS: Dict[str, str] = {
    "attack": "Raid",
    "offer": "Gift Food",
    "reproduce": "Have Child",
    "clear": "Open Borders",
    "offer_land": "Share Land",
}

# Plain-English labels for all 23 decision inputs
INPUT_LABELS: Dict[str, str] = {
    "self_productivity": "Own harvest skill",
    "self_vitality": "Own health",
    "self_cargo": "Own food store",
    "self_age": "Own age",
    "self_neighbor": "Own open allies",
    "obj_productivity": "Neighbor harvest skill",
    "obj_vitality": "Neighbor health",
    "obj_cargo": "Neighbor food store",
    "obj_age": "Neighbor age",
    "obj_neighbor": "Neighbor open allies",
    "victim_overlap": "Shared enemies",
    "benefit_overlap": "Shared trade friends",
    "benefit_land_overlap": "Shared land allies",
    "victim_passive": "Times they raided me",
    "victim_active": "Times I raided them",
    "benefit_passive": "Gifts received from them",
    "benefit_active": "Gifts given to them",
    "benefit_land_passive": "Land received from them",
    "benefit_land_active": "Land given to them",
    "recent_help_received": "Recent help from them",
    "recent_harm_received": "Recent raids from them",
    "same_color": "Same team color",
    "bias": "Base urge",
}

# Curated high-impact gene levers shown in the Glass Brain Gene Splicer
_EDITABLE_INPUTS_BY_ACTION: Dict[str, Tuple[str, ...]] = {
    "attack": ("same_color", "bias", "recent_harm_received", "recent_help_received", "obj_cargo", "obj_vitality"),
    "offer": ("same_color", "bias", "recent_help_received", "recent_harm_received", "benefit_overlap", "self_cargo"),
    "clear": ("same_color", "bias", "recent_help_received", "recent_harm_received", "benefit_overlap"),
    "reproduce": ("same_color", "bias", "recent_help_received", "benefit_overlap"),
    "offer_land": ("same_color", "bias", "recent_help_received", "self_cargo"),
}


def _safe_float(val: Any, default: float = 0.0) -> float:
    try:
        f = float(val)
        return f if math.isfinite(f) else default
    except (TypeError, ValueError):
        return default


def _member_gene_rgb(member: Any) -> Tuple[int, int, int]:
    if hasattr(member, "gene_archetype_rgb"):
        try:
            rgb = member.gene_archetype_rgb()
            return _clip_rgb(rgb)
        except Exception:
            pass
    bars = _member_personality_bars(member)
    return (
        int(max(0, min(255, round(bars["aggression"] * 255)))),
        int(max(0, min(255, round(bars["generosity"] * 255)))),
        int(max(0, min(255, round(bars["open_borders"] * 255)))),
    )


def _member_personality_bars(member: Any) -> Dict[str, float]:
    if hasattr(member, "personality_bars"):
        try:
            raw = member.personality_bars()
            if isinstance(raw, dict):
                return {
                    "aggression": _safe_float(raw.get("aggression", 0.5), 0.5),
                    "generosity": _safe_float(raw.get("generosity", 0.5), 0.5),
                    "open_borders": _safe_float(raw.get("open_borders", 0.5), 0.5),
                    "land_sharing": _safe_float(raw.get("land_sharing", 0.5), 0.5),
                    "family": _safe_float(raw.get("family", 0.5), 0.5),
                }
        except Exception:
            pass

    def _sigmoid_propensity(action: str) -> float:
        pdict = getattr(member, "parameter_dict", {})
        vec = pdict.get(action)
        if vec is None or len(vec) == 0:
            return 0.5
        arr = np.asarray(vec, dtype=float)
        score = float(np.mean(arr)) + (0.5 * float(arr[-1]) if arr.size >= 23 else 0.0)
        return float(1.0 / (1.0 + math.exp(-3.0 * score)))

    return {
        "aggression": round(_sigmoid_propensity("attack"), 4),
        "generosity": round(_sigmoid_propensity("offer"), 4),
        "open_borders": round(_sigmoid_propensity("clear"), 4),
        "land_sharing": round(_sigmoid_propensity("offer_land"), 4),
        "family": round(_sigmoid_propensity("reproduce"), 4),
    }


def _compute_clear_graph_metrics(living: Sequence[Any]) -> Tuple[float, float]:
    """Compute (clear_density, giant_clear_component_share) without mutating RNG."""
    n = len(living)
    if n <= 1:
        return (0.0, 1.0 if n == 1 else 0.0)

    living_ids = {int(m.id) for m in living}
    directed_edges = 0
    adj: Dict[int, Set[int]] = {mid: set() for mid in living_ids}
    for m in living:
        mid = int(m.id)
        seen_targets: Set[int] = set()
        for tgt in getattr(m, "current_clear_list", ()):
            tid = int(tgt)
            if tid in living_ids and tid != mid and tid not in seen_targets:
                seen_targets.add(tid)
                directed_edges += 1
                adj[mid].add(tid)
                adj[tid].add(mid)

    density = directed_edges / float(max(1, n * (n - 1)))

    visited: Set[int] = set()
    largest = 0
    for node in living_ids:
        if node in visited:
            continue
        size = 0
        q: Deque[int] = deque([node])
        visited.add(node)
        while q:
            u = q.popleft()
            size += 1
            for v in adj[u]:
                if v not in visited:
                    visited.add(v)
                    q.append(v)
        if size > largest:
            largest = size

    return (float(density), float(largest / n))


def _compute_fallback_color_metrics(living: Sequence[Any]) -> Dict[str, Any]:
    n = len(living)
    if n == 0:
        return {
            "color_groups": 0,
            "color_entropy": 0.0,
            "color_evenness": 0.0,
            "dominant_color_share": 0.0,
        }
    counts = Counter(_clip_rgb(getattr(m, "_current_color", (0, 0, 0))) for m in living)
    k = len(counts)
    shares = [c / float(n) for c in counts.values()]
    dominant = max(shares)
    raw_h = -sum(p * math.log(p) for p in shares if p > 0.0)
    entropy = (raw_h / math.log(n)) if (n > 1 and k > 1) else 0.0
    evenness = (raw_h / math.log(k)) if k > 1 else 0.0
    return {
        "color_groups": k,
        "color_entropy": float(entropy),
        "color_evenness": float(evenness),
        "dominant_color_share": float(dominant),
    }


def _extract_laws(island: Any) -> Dict[str, Any]:
    cfg = getattr(island, "config", None)
    param_inf = getattr(island, "parameter_influence", None)
    if param_inf is None and cfg is not None:
        param_inf = getattr(cfg, "parameter_influence", None)
    if param_inf is None:
        param_inf = Member._PARAMETER_INFLUENCE

    learning_mode = getattr(island, "learning_mode", None)
    if learning_mode is None:
        if cfg is not None and getattr(cfg, "learning_mode", None) is not None:
            learning_mode = str(cfg.learning_mode)
        else:
            learning_mode = "baldwin" if getattr(island, "enable_learning", False) else "none"

    decision_threshold = getattr(island, "decision_threshold", None)
    if decision_threshold is None and cfg is not None:
        decision_threshold = getattr(cfg, "decision_threshold", 1.0)
    if decision_threshold is None:
        decision_threshold = 1.0

    def _cfg(name: str, default: Any) -> Any:
        return getattr(cfg, name, default) if cfg is not None else default

    return {
        "color_visible": bool(_cfg("color_visible", True)),
        "color_schisms": bool(_cfg("color_schisms", True)),
        "direct_memory_only": bool(_cfg("direct_memory_only", False)),
        "adjacent_reproduction": bool(_cfg("adjacent_reproduction", False)),
        "loot_efficiency": _safe_float(_cfg("loot_efficiency", 0.75), 0.75),
        "attack_cost": _safe_float(_cfg("attack_cost", 2.0), 2.0),
        "retaliation_rate": _safe_float(_cfg("retaliation_rate", 0.25), 0.25),
        "trade_synergy": _safe_float(_cfg("trade_synergy", 1.15), 1.15),
        "parameter_influence": _safe_float(param_inf, 0.01),
        "mutation_sigma": _safe_float(_cfg("mutation_sigma", 0.08), 0.08),
        "color_adopt_prob": _safe_float(_cfg("color_adopt_prob", 1.0), 1.0),
        "color_cooldown": int(_cfg("color_cooldown", 5)),
        "color_inertia": _safe_float(_cfg("color_inertia", 1.5), 1.5),
        "learning_mode": str(learning_mode),
        "free_genome_bounds": bool(_cfg("free_genome_bounds", False)),
        "seasonal_amplitude": _safe_float(_cfg("seasonal_amplitude", 0.0), 0.0),
        "decision_threshold": _safe_float(decision_threshold, 1.0),
        "immediate_conquest": bool(_cfg("immediate_conquest", True)),
        "fresh_schism_color": bool(_cfg("fresh_schism_color", True)),
    }


def _sanitize_event(ev: Dict[str, Any]) -> Dict[str, Any]:
    fpos = ev.get("from_pos") or [0, 0]
    tpos = ev.get("to_pos") or fpos
    out: Dict[str, Any] = {
        "type": str(ev.get("type", "event")),
        "actor_id": int(ev["actor_id"]) if ev.get("actor_id") is not None else -1,
        "target_id": int(ev["target_id"]) if ev.get("target_id") is not None else None,
        "from_pos": [int(fpos[0]), int(fpos[1])],
        "to_pos": [int(tpos[0]), int(tpos[1])],
        "amount": round(_safe_float(ev.get("amount", 0.0)), 3),
        "actor_rgb": list(_clip_rgb(ev.get("actor_rgb", (200, 200, 200)))),
        "target_rgb": list(_clip_rgb(ev.get("target_rgb", (200, 200, 200)))),
        "same_color": bool(ev.get("same_color", False)),
    }
    if ev.get("seq") is not None:
        out["seq"] = int(ev["seq"])
    if ev.get("round") is not None:
        out["round"] = int(ev["round"])
    if ev.get("coalition_id") is not None:
        out["coalition_id"] = int(ev["coalition_id"])

    for str_key in (
        "phase",
        "actor_name",
        "target_name",
        "cause",
        "cause_label",
        "summary",
        "coalition_name",
        "old_coalition_name",
        "new_coalition_name",
    ):
        val = ev.get(str_key)
        if val is not None:
            out[str_key] = str(val)

    for int_key in ("age", "land_lost", "old_coalition_id", "new_coalition_id"):
        val = ev.get(int_key)
        if val is not None:
            out[int_key] = int(val)

    for flt_key in (
        "damage",
        "steal",
        "loot_gained",
        "attack_cost",
        "retaliation",
        "actor_vit_before",
        "actor_vit_after",
        "target_vit_before",
        "target_vit_after",
        "gained",
        "synergy_bonus",
        "upkeep",
        "vit_start",
        "combat_damage_taken",
        "raid_self_damage",
        "vit_before_upkeep",
        "cargo_left",
    ):
        val = ev.get(flt_key)
        if val is not None:
            out[flt_key] = round(_safe_float(val, 0.0), 2)

    for bool_key in ("defender_died", "attacker_died", "conquest"):
        if ev.get(bool_key) is not None:
            out[bool_key] = bool(ev[bool_key])

    if isinstance(ev.get("parent_ids"), (list, tuple)):
        out["parent_ids"] = [int(x) for x in ev["parent_ids"]]
    if isinstance(ev.get("parent_names"), (list, tuple)):
        out["parent_names"] = [str(x) for x in ev["parent_names"]]
    if isinstance(ev.get("attackers"), list):
        out["attackers"] = [
            {
                "id": int(a.get("id", -1)),
                "name": str(a.get("name", "")),
                "damage": round(_safe_float(a.get("damage", 0.0)), 2),
                "steal": round(_safe_float(a.get("steal", 0.0)), 2),
            }
            for a in ev["attackers"]
            if isinstance(a, dict)
        ]
    if ev.get("old_rgb") is not None:
        out["old_rgb"] = list(_clip_rgb(ev["old_rgb"]))
    if ev.get("new_rgb") is not None:
        out["new_rgb"] = list(_clip_rgb(ev["new_rgb"]))
    return out


_MAX_FRAME_EVENTS: int = 240
_HIGH_PRIORITY_EVENT_TYPES: Set[str] = {"death", "kill", "schism", "birth", "color_change", "attack"}


def _select_frame_events(raw_events: Sequence[Dict[str, Any]], max_events: int = _MAX_FRAME_EVENTS) -> List[Dict[str, Any]]:
    """Bound visual events packed into LVF1 frames while keeping all high-signal events."""
    if len(raw_events) <= max_events:
        return list(raw_events)

    indexed = list(enumerate(raw_events))
    high = [(i, ev) for i, ev in indexed if str(ev.get("type", "")) in _HIGH_PRIORITY_EVENT_TYPES]
    if len(high) >= max_events:
        # Always preserve all deaths/schisms first, then cap remaining high-signal events
        critical = [(i, ev) for i, ev in high if str(ev.get("type", "")) in ("death", "kill", "schism")]
        other_high = [(i, ev) for i, ev in high if str(ev.get("type", "")) not in ("death", "kill", "schism")]
        rem = max(0, max_events - len(critical))
        chosen = critical + other_high[:rem]
        chosen.sort(key=lambda pair: pair[0])
        return [ev for _, ev in chosen]

    chosen = list(high)
    rem = max_events - len(chosen)
    mid = [(i, ev) for i, ev in indexed if str(ev.get("type", "")) in ("offer_land", "colonize")]
    if len(mid) <= rem:
        chosen.extend(mid)
        rem -= len(mid)
    else:
        chosen.extend(mid[:rem])
        rem = 0

    if rem > 0:
        rest = [
            (i, ev)
            for i, ev in indexed
            if str(ev.get("type", "")) not in _HIGH_PRIORITY_EVENT_TYPES
            and str(ev.get("type", "")) not in ("offer_land", "colonize")
        ]
        # Keep the largest-amount gifts/offers for clear visual arcs
        rest.sort(key=lambda pair: -_safe_float(pair[1].get("amount", 0.0)))
        chosen.extend(rest[:rem])

    chosen.sort(key=lambda pair: pair[0])
    return [ev for _, ev in chosen]


def build_frame_metadata(
    island: Any,
    chronicle: Optional[Chronicle] = None,
    *,
    paused: bool = False,
    fps: float = 10.0,
    control_seq: Optional[int] = None,
) -> Dict[str, Any]:
    """Build the JSON-serializable metadata payload paired with every LVF1 binary frame."""
    round_num = int(getattr(island, "current_round", 0))
    living: List[Any] = list(getattr(island, "current_members", []))
    land = getattr(island, "land", None)
    ctx: Dict[str, Any] = dict(getattr(island, "round_context", {}) or {})
    laws = _extract_laws(island)
    cfg = getattr(island, "config", None)

    pop = len(living)
    living_by_id: Dict[int, Any] = {int(m.id): m for m in living}

    # Precompute centroids & personality bars once per living member
    member_positions: Dict[int, List[int]] = {}
    agents_payload: List[Dict[str, Any]] = []

    coalition_buckets: Dict[int, Dict[str, Any]] = {}
    for m in living:
        mid = int(m.id)
        pos = _member_pos(m, land)
        member_positions[mid] = pos
        rgb = list(_clip_rgb(getattr(m, "_current_color", (180, 180, 180))))
        gene_rgb = list(_member_gene_rgb(m))
        bars = _member_personality_bars(m)
        cid = _member_coalition_id(m)
        fid = int(getattr(m, "founder_id", mid))

        agents_payload.append(
            {
                "id": mid,
                "name": str(m.name),
                "pos": pos,
                "land": int(getattr(m, "land_num", 0)),
                "vit": round(_safe_float(getattr(m, "vitality", 0.0)), 2),
                "cargo": round(_safe_float(getattr(m, "cargo", 0.0)), 2),
                "age": int(getattr(m, "age", 0)),
                "upkeep": round(_safe_float(getattr(m, "consumption", 15.0)), 1),
                "gen": int(getattr(m, "generation", 0)),
                "founder_id": fid,
                "coalition_id": cid,
                "rgb": rgb,
                "gene_rgb": gene_rgb,
                "aggression": round(bars["aggression"], 3),
                "generosity": round(bars["generosity"], 3),
                "open_borders": round(bars["open_borders"], 3),
            }
        )

        bucket = coalition_buckets.get(cid)
        if bucket is None:
            cname = (
                chronicle.name_for_coalition(cid, rgb)
                if chronicle is not None
                else default_coalition_name(cid, rgb)
            )
            coalition_buckets[cid] = {
                "id": cid,
                "name": cname,
                "rgb": rgb,
                "members": 1,
                "tiles": int(getattr(m, "land_num", 0)),
            }
        else:
            bucket["members"] += 1
            bucket["tiles"] += int(getattr(m, "land_num", 0))

    clade_shares: List[Dict[str, Any]] = []
    for bucket in coalition_buckets.values():
        share = bucket["members"] / float(pop) if pop > 0 else 0.0
        clade_shares.append(
            {
                "id": int(bucket["id"]),
                "name": str(bucket["name"]),
                "rgb": list(bucket["rgb"]),
                "share": round(share, 4),
                "members": int(bucket["members"]),
                "tiles": int(bucket["tiles"]),
            }
        )
    clade_shares.sort(key=lambda item: (-item["members"], -item["tiles"], item["id"]))

    # Passage-clearance edges (Silk Roads)
    clear_edges: List[Dict[str, Any]] = []
    max_edges = 600
    for m in living:
        mid = int(m.id)
        fpos = member_positions[mid]
        mrgb = list(_clip_rgb(getattr(m, "_current_color", (120, 200, 240))))
        seen_tgt: Set[int] = set()
        for tgt in getattr(m, "current_clear_list", ()):
            tid = int(tgt)
            if tid == mid or tid not in living_by_id or tid in seen_tgt:
                continue
            seen_tgt.add(tid)
            clear_edges.append(
                {
                    "from_id": mid,
                    "to_id": tid,
                    "from_pos": fpos,
                    "to_pos": member_positions[tid],
                    "rgb": mrgb,
                }
            )
            if len(clear_edges) >= max_edges:
                break
        if len(clear_edges) >= max_edges:
            break

    # Round events (prefer chronicle-enriched trace events for this round when present)
    trace_for_round = chronicle.get_round_trace(round_num) if chronicle is not None else None
    raw_events = (
        list(trace_for_round.get("events", []))
        if trace_for_round is not None and len(trace_for_round.get("events", [])) >= len(getattr(island, "last_round_events", []) or [])
        else list(getattr(island, "last_round_events", []) or [])
    )
    total_round_events = len(raw_events)
    selected_events = _select_frame_events(raw_events)
    events_payload = [_sanitize_event(ev) for ev in selected_events]

    # Metrics (with clean live fallbacks for round 0 before first step)
    color_fallback = _compute_fallback_color_metrics(living)
    clear_density_fb, giant_comp_fb = _compute_clear_graph_metrics(living)
    mean_gen_fb = float(np.mean([m.generation for m in living])) if living else 0.0
    gini_wealth_fb = compute_gini([float(m.cargo) + float(m.land_num) for m in living]) if living else 0.0
    clade_count_fb = len({int(getattr(m, "founder_id", m.id)) for m in living})
    schism_count_fb = sum(1 for ev in raw_events if ev.get("type") == "schism")

    amp = laws["seasonal_amplitude"]
    period = max(1, int(getattr(cfg, "season_period", 24) if cfg is not None else 24))
    season_mult_fb = 1.0 + amp * math.sin(2.0 * math.pi * round_num / float(period)) if amp > 0 else 1.0

    metrics = {
        "population": pop,
        "births": int(ctx.get("births", len(getattr(island, "record_born", [])))),
        "deaths": int(ctx.get("deaths", len(getattr(island, "record_death", [])))),
        "mean_generation": round(_safe_float(ctx.get("mean_generation", mean_gen_fb)), 4),
        "color_groups": int(ctx.get("color_groups", color_fallback["color_groups"])),
        "color_entropy": round(_safe_float(ctx.get("color_entropy", color_fallback["color_entropy"])), 4),
        "color_evenness": round(_safe_float(ctx.get("color_evenness", color_fallback["color_evenness"])), 4),
        "dominant_color_share": round(
            _safe_float(ctx.get("dominant_color_share", color_fallback["dominant_color_share"])), 4
        ),
        "gini_wealth": round(_safe_float(ctx.get("gini_wealth", gini_wealth_fb)), 4),
        "attack_total": round(_safe_float(ctx.get("attack_total", 0.0)), 3),
        "benefit_total": round(_safe_float(ctx.get("benefit_total", 0.0)), 3),
        "clear_density": round(_safe_float(ctx.get("clear_density", clear_density_fb)), 4),
        "giant_clear_component_share": round(
            _safe_float(ctx.get("giant_clear_component_share", giant_comp_fb)), 4
        ),
        "schism_count": int(ctx.get("schism_count", schism_count_fb)),
        "clade_count": int(ctx.get("clade_count", clade_count_fb)),
        "season_multiplier": round(_safe_float(ctx.get("season_multiplier", season_mult_fb)), 4),
    }

    out: Dict[str, Any] = {
        "round": round_num,
        "paused": bool(paused),
        "fps": round(_safe_float(fps, 10.0), 2),
        "seed": int(getattr(island, "_random_seed", 0)),
        "metrics": metrics,
        "clear_edges": clear_edges,
        "events": events_payload,
        "total_round_events": total_round_events,
        "agents": agents_payload,
        "clade_shares": clade_shares,
        "chronicle": chronicle.recent_events(limit=25) if chronicle is not None else [],
        "replay_available_rounds": chronicle.replay_range() if chronicle is not None else [],
        "trace_available_rounds": chronicle.trace_range() if chronicle is not None else [],
        "round_digest": trace_for_round.get("digest", "") if trace_for_round is not None else "",
        "laws": laws,
    }
    if control_seq is not None:
        out["control_seq"] = int(control_seq)
    return out


# Convenience alias matching evolutionary/__init__.py export expectations
build_frame_snapshot = build_frame_metadata


def pack_binary_frame(
    island: Any,
    chronicle: Optional[Chronicle] = None,
    *,
    paused: bool = False,
    fps: float = 10.0,
    control_seq: Optional[int] = None,
) -> bytes:
    """Pack current island state into the exact LVF1 binary frame wire format.

    Layout (little-endian):
      - Header (20 bytes): `<4sIHHII` = ("LVF1", round, H, W, json_len, flags=1)
      - owner_id:      int32[H*W]        (4*N bytes, -1 for empty)
      - coalition_rgb: uint8[H*W*3]      (3*N bytes, [0,0,0] for empty)
      - gene_rgb:      uint8[H*W*3]      (3*N bytes, [0,0,0] for empty)
      - fertility:     uint8[H*W]        (N bytes, uint8(clip(fert/2*255, 0, 255)))
      - passable:      uint8[H*W]        (N bytes, 1=passable, 0=wall)
      - churn:         uint8[H*W]        (N bytes, uint8(clip(churn*255, 0, 255)))
      - metadata_json: UTF-8 JSON bytes  (json_len bytes)
    """
    land = island.land
    h, w = int(land.shape[0]), int(land.shape[1])

    owner_id = np.full((h, w), -1, dtype="<i4")
    coalition_rgb = np.zeros((h, w, 3), dtype=np.uint8)
    gene_rgb = np.zeros((h, w, 3), dtype=np.uint8)

    # Precompute member color tables so per-tile loop does O(1) dict lookups
    coalition_lut: Dict[int, Tuple[int, int, int]] = {}
    gene_lut: Dict[int, Tuple[int, int, int]] = {}
    for m in getattr(island, "current_members", []):
        mid = int(m.id)
        coalition_lut[mid] = _clip_rgb(getattr(m, "_current_color", (0, 0, 0)))
        gene_lut[mid] = _member_gene_rgb(m)

    owner_grid = land.owner
    for r in range(h):
        row_obj = owner_grid[r]
        for c in range(w):
            mem = row_obj[c]
            if mem is not None:
                mid = int(mem.id)
                owner_id[r, c] = mid
                crgb = coalition_lut.get(mid)
                if crgb is None:
                    crgb = _clip_rgb(getattr(mem, "_current_color", (0, 0, 0)))
                    coalition_lut[mid] = crgb
                coalition_rgb[r, c, 0] = crgb[0]
                coalition_rgb[r, c, 1] = crgb[1]
                coalition_rgb[r, c, 2] = crgb[2]

                grgb = gene_lut.get(mid)
                if grgb is None:
                    grgb = _member_gene_rgb(mem)
                    gene_lut[mid] = grgb
                gene_rgb[r, c, 0] = grgb[0]
                gene_rgb[r, c, 1] = grgb[1]
                gene_rgb[r, c, 2] = grgb[2]

    raw_fert = getattr(land, "fertility", None)
    if raw_fert is None:
        fertility_u8 = np.full((h, w), 128, dtype=np.uint8)
    else:
        fertility_u8 = np.rint(
            np.clip(np.asarray(raw_fert, dtype=np.float32) / 2.0 * 255.0, 0.0, 255.0)
        ).astype(np.uint8)

    raw_pass = getattr(land, "passable", None)
    if raw_pass is None:
        passable_u8 = np.ones((h, w), dtype=np.uint8)
    else:
        passable_u8 = np.asarray(raw_pass, dtype=bool).astype(np.uint8)

    raw_churn = getattr(island, "tile_churn", None)
    if raw_churn is None:
        churn_u8 = np.zeros((h, w), dtype=np.uint8)
    else:
        churn_u8 = np.rint(
            np.clip(np.asarray(raw_churn, dtype=np.float32) * 255.0, 0.0, 255.0)
        ).astype(np.uint8)

    metadata = build_frame_metadata(
        island,
        chronicle=chronicle,
        paused=paused,
        fps=fps,
        control_seq=control_seq,
    )
    json_bytes = json.dumps(metadata, separators=(",", ":"), ensure_ascii=False).encode("utf-8")

    round_num = int(getattr(island, "current_round", 0))
    flags = 1  # bit 0 = has_terrain (always 1)
    header = LVF1_HEADER_STRUCT.pack(LVF1_MAGIC, round_num, h, w, len(json_bytes), flags)

    return b"".join(
        (
            header,
            np.ascontiguousarray(owner_id, dtype="<i4").tobytes(),
            np.ascontiguousarray(coalition_rgb, dtype=np.uint8).tobytes(),
            np.ascontiguousarray(gene_rgb, dtype=np.uint8).tobytes(),
            np.ascontiguousarray(fertility_u8, dtype=np.uint8).tobytes(),
            np.ascontiguousarray(passable_u8, dtype=np.uint8).tobytes(),
            np.ascontiguousarray(churn_u8, dtype=np.uint8).tobytes(),
            json_bytes,
        )
    )


def unpack_binary_frame(data: bytes) -> Dict[str, Any]:
    """Inverse decoder for LVF1 binary frames (for verification, replay, and tests)."""
    buf = memoryview(data)
    if len(buf) < LVF1_HEADER_SIZE:
        raise ValueError(f"Frame too short ({len(buf)} bytes; need at least {LVF1_HEADER_SIZE})")

    magic, round_num, h, w, json_len, flags = LVF1_HEADER_STRUCT.unpack_from(buf, 0)
    if magic != LVF1_MAGIC:
        raise ValueError(f"Invalid frame magic {magic!r}; expected {LVF1_MAGIC!r}")

    n_tiles = int(h) * int(w)
    grid_bytes = LVF1_BYTES_PER_TILE * n_tiles
    expected_len = LVF1_HEADER_SIZE + grid_bytes + int(json_len)
    if len(buf) != expected_len:
        raise ValueError(
            f"Frame length mismatch: got {len(buf)} bytes, expected {expected_len} "
            f"(header=20, grid={grid_bytes}, json={json_len})"
        )

    offset = LVF1_HEADER_SIZE
    owner_end = offset + 4 * n_tiles
    owner_id = np.frombuffer(buf[offset:owner_end], dtype="<i4").reshape((h, w)).copy()
    offset = owner_end

    coal_end = offset + 3 * n_tiles
    coalition_rgb = np.frombuffer(buf[offset:coal_end], dtype=np.uint8).reshape((h, w, 3)).copy()
    offset = coal_end

    gene_end = offset + 3 * n_tiles
    gene_rgb = np.frombuffer(buf[offset:gene_end], dtype=np.uint8).reshape((h, w, 3)).copy()
    offset = gene_end

    fert_end = offset + n_tiles
    fertility = np.frombuffer(buf[offset:fert_end], dtype=np.uint8).reshape((h, w)).copy()
    offset = fert_end

    pass_end = offset + n_tiles
    passable = np.frombuffer(buf[offset:pass_end], dtype=np.uint8).reshape((h, w)).copy()
    offset = pass_end

    churn_end = offset + n_tiles
    churn = np.frombuffer(buf[offset:churn_end], dtype=np.uint8).reshape((h, w)).copy()
    offset = churn_end

    metadata = json.loads(bytes(buf[offset : offset + json_len]).decode("utf-8"))

    return {
        "magic": magic.decode("ascii"),
        "round": int(round_num),
        "H": int(h),
        "W": int(w),
        "flags": int(flags),
        "owner_id": owner_id,
        "coalition_rgb": coalition_rgb,
        "gene_rgb": gene_rgb,
        "fertility": fertility,
        "passable": passable,
        "churn": churn,
        "metadata": metadata,
    }


def _find_member(island: Any, member_id: int) -> Tuple[Any, bool]:
    mid = int(member_id)
    for m in getattr(island, "current_members", []):
        if int(m.id) == mid:
            return m, True
    all_members = getattr(island, "all_members", [])
    if 0 <= mid < len(all_members) and int(all_members[mid].id) == mid:
        return all_members[mid], False
    for m in all_members:
        if int(m.id) == mid:
            return m, False
    raise KeyError(f"Member {member_id} not found")


def inspect_member(
    island: Any,
    member_id: int,
    chronicle: Optional[Chronicle] = None,
) -> Dict[str, Any]:
    """Build the Glass Brain inspector payload for a single member."""
    member, alive = _find_member(island, member_id)
    all_members = getattr(island, "all_members", [])
    living_by_id: Dict[int, Any] = {int(m.id): m for m in getattr(island, "current_members", [])}
    cfg = getattr(island, "config", None)
    free_bounds = bool(getattr(cfg, "free_genome_bounds", False)) if cfg is not None else False

    cid = _member_coalition_id(member)
    rgb = list(_clip_rgb(getattr(member, "_current_color", (180, 180, 180))))
    innate_rgb = list(_clip_rgb(getattr(member, "_color", rgb)))
    gene_rgb = list(_member_gene_rgb(member))
    coalition_name = (
        chronicle.name_for_coalition(cid, rgb)
        if chronicle is not None
        else default_coalition_name(cid, rgb)
    )

    def _resolve_name(oid: Optional[int]) -> str:
        if oid is None:
            return "Unknown"
        oid_i = int(oid)
        if oid_i in living_by_id:
            return str(living_by_id[oid_i].name)
        if 0 <= oid_i < len(all_members):
            return str(all_members[oid_i].name)
        return f"Creature #{oid_i}"

    # Format latest decision traces with plain-English top reasons sorted by abs(contribution)
    input_names: List[str] = list(getattr(type(member), "_DECISION_INPUT_NAMES", Member._DECISION_INPUT_NAMES))
    inactive_indices = set(cfg.inactive_input_indices()) if cfg is not None else set()
    raw_last = getattr(member, "last_decisions", {}) or {}
    last_decisions_out: Dict[str, Dict[str, Any]] = {}

    for action_name, trace in raw_last.items():
        if not isinstance(trace, dict):
            continue
        tgt_id = trace.get("target_id")
        contribs = list(trace.get("contributions", ()))
        weights_raw = trace.get("weights")
        if weights_raw is not None:
            weights_list = [float(x) for x in weights_raw]
        else:
            weights_arr = member.parameter_dict.get(action_name)
            if weights_arr is None:
                weights_list = [0.0] * len(input_names)
            else:
                weights_list = [float(x) for x in weights_arr]
        inputs_raw = trace.get("inputs")

        reasons: List[Dict[str, Any]] = []
        n_dim = min(len(input_names), len(contribs))
        for idx in range(n_dim):
            if idx in inactive_indices:
                continue
            in_name = input_names[idx]
            w_val = weights_list[idx] if idx < len(weights_list) else 0.0
            c_val = _safe_float(contribs[idx], 0.0)
            if inputs_raw is not None and idx < len(inputs_raw):
                v_val = _safe_float(inputs_raw[idx], 0.0)
            elif abs(w_val) > 1e-9:
                v_val = c_val / w_val
            else:
                v_val = 0.0
            reasons.append(
                {
                    "input": in_name,
                    "label": INPUT_LABELS.get(in_name, in_name.replace("_", " ").capitalize()),
                    "weight": round(w_val, 4),
                    "value": round(v_val, 4),
                    "contribution": round(c_val, 4),
                }
            )

        reasons.sort(key=lambda item: (-abs(item["contribution"]), -abs(item["weight"])))
        top_reasons = reasons[:6]

        last_decisions_out[str(action_name)] = {
            "action_label": ACTION_LABELS.get(str(action_name), str(action_name).replace("_", " ").title()),
            "target_id": int(tgt_id) if tgt_id is not None else None,
            "target_name": _resolve_name(tgt_id),
            "score": round(_safe_float(trace.get("score", 0.0)), 4),
            "threshold": round(_safe_float(trace.get("threshold", getattr(island, "decision_threshold", 1.0))), 4),
            "fired": bool(trace.get("fired", False)),
            "top_reasons": top_reasons,
        }

    # Ego social links: open-border friends & top grudges
    cleared_links: List[Dict[str, Any]] = []
    seen_clear: Set[int] = set()
    for cid_other in getattr(member, "current_clear_list", ()):
        oid = int(cid_other)
        if oid in seen_clear or oid not in living_by_id:
            continue
        seen_clear.add(oid)
        other = living_by_id[oid]
        cleared_links.append(
            {
                "id": oid,
                "name": str(other.name),
                "rgb": list(_clip_rgb(getattr(other, "_current_color", (180, 180, 180)))),
            }
        )

    grudge_scores: Dict[int, float] = {}
    mem_harm = getattr(member, "interaction_memory", {}).get("attack_received", {})
    for oid, amt in mem_harm.items():
        val = _safe_float(amt, 0.0)
        if val > 0.01:
            grudge_scores[int(oid)] = grudge_scores.get(int(oid), 0.0) + val

    # Supplement with positive victim matrix entries if alive
    if alive and member.surviver_id is not None and "victim" in getattr(island, "relationship_dict", {}):
        vic_mat = island.relationship_dict["victim"]
        s_idx = int(member.surviver_id)
        if 0 <= s_idx < vic_mat.shape[0]:
            for other in getattr(island, "current_members", []):
                if other.id == member.id or other.surviver_id is None:
                    continue
                o_idx = int(other.surviver_id)
                if 0 <= o_idx < vic_mat.shape[1]:
                    v = _safe_float(vic_mat[s_idx, o_idx], 0.0)
                    if v > 50.0 and int(other.id) not in grudge_scores:
                        grudge_scores[int(other.id)] = v * 0.1

    grudges_out = [
        {
            "id": int(oid),
            "name": _resolve_name(oid),
            "amount": round(float(amt), 2),
        }
        for oid, amt in sorted(grudge_scores.items(), key=lambda kv: -kv[1])[:8]
    ]

    # Editable gene sliders for live Gene Splicer
    editable_genes: List[Dict[str, Any]] = []
    init_bounds_map = getattr(type(member), "_INITIAL_PARAMETER", Member._INITIAL_PARAMETER)
    innate_dict = getattr(member, "innate_params", None) or getattr(member, "parameter_dict", {})

    for action_name in ("attack", "offer", "clear", "reproduce", "offer_land"):
        vec = innate_dict.get(action_name)
        if vec is None:
            vec = member.parameter_dict.get(action_name)
        if vec is None:
            continue
        bounds = init_bounds_map.get(action_name)
        selected_inputs = _EDITABLE_INPUTS_BY_ACTION.get(action_name, ())
        for in_name in selected_inputs:
            if in_name not in input_names:
                continue
            idx = input_names.index(in_name)
            if idx >= len(vec) or idx in inactive_indices:
                continue
            if free_bounds:
                lo, hi = -1.0, 1.0
            elif bounds is not None and idx < len(bounds):
                lo, hi = float(bounds[idx, 0]), float(bounds[idx, 1])
            else:
                lo, hi = -1.0, 1.0
            if hi <= lo:
                continue
            editable_genes.append(
                {
                    "action": action_name,
                    "action_label": ACTION_LABELS.get(action_name, action_name),
                    "input": in_name,
                    "label": INPUT_LABELS.get(in_name, in_name),
                    "value": round(_safe_float(vec[idx], 0.0), 4),
                    "min": round(lo, 3),
                    "max": round(hi, 3),
                }
            )

    upkeep_val = round(_safe_float(getattr(member, "consumption", 15.0)), 2)
    vit_val = round(_safe_float(getattr(member, "vitality", 0.0)), 2)
    combat_margin = round(max(0.0, vit_val - upkeep_val), 2) if alive else 0.0
    raw_death = getattr(member, "death_record", None)
    death_record = dict(raw_death) if isinstance(raw_death, dict) else None
    raw_history = list(getattr(member, "round_history", ()) or ())
    round_history = [dict(row) for row in reversed(raw_history[-20:])]
    recent_events = (
        [_sanitize_event(ev) for ev in chronicle.member_events(int(member.id), limit=25)]
        if chronicle is not None
        else []
    )

    return {
        "id": int(member.id),
        "name": str(member.name),
        "alive": bool(alive),
        "coalition_name": coalition_name,
        "coalition_id": cid,
        "founder_id": int(getattr(member, "founder_id", member.id)),
        "generation": int(getattr(member, "generation", 0)),
        "parent_ids": [int(pid) for pid in getattr(member, "parent_ids", [])],
        "children_count": len(getattr(member, "children_ids", [])),
        "age": int(getattr(member, "age", 0)),
        "vitality": vit_val,
        "upkeep_per_round": upkeep_val,
        "combat_margin": combat_margin,
        "cargo": round(_safe_float(getattr(member, "cargo", 0.0)), 2),
        "land_num": int(getattr(member, "land_num", 0)),
        "productivity": round(_safe_float(getattr(member, "productivity", 0.0)), 2),
        "avg_tile_fertility": round(_safe_float(getattr(member, "avg_tile_fertility", 1.0), 1.0), 3),
        "rgb": rgb,
        "innate_rgb": innate_rgb,
        "gene_rgb": gene_rgb,
        "personality_bars": _member_personality_bars(member),
        "last_decisions": last_decisions_out,
        "ego_links": {
            "cleared": cleared_links,
            "grudges": grudges_out,
        },
        "editable_genes": editable_genes,
        "death_record": death_record,
        "round_history": round_history,
        "recent_events": recent_events,
    }


def build_member_roster(
    island: Any,
    chronicle: Optional[Chronicle] = None,
) -> List[Dict[str, Any]]:
    """Build a compact roster of all living and deceased members for history filtering and autopsy lookup."""
    living_ids = {int(m.id) for m in getattr(island, "current_members", [])}
    land = getattr(island, "land", None)
    roster: List[Dict[str, Any]] = []
    for m in getattr(island, "all_members", []):
        mid = int(m.id)
        alive = mid in living_ids
        cid = _member_coalition_id(m)
        rgb = list(_clip_rgb(getattr(m, "_current_color", (180, 180, 180))))
        cname = (
            chronicle.name_for_coalition(cid, rgb)
            if chronicle is not None
            else default_coalition_name(cid, rgb)
        )
        death_rec = getattr(m, "death_record", None)
        pos = (
            _member_pos(m, land)
            if alive
            else (list(death_rec["pos"]) if isinstance(death_rec, dict) and death_rec.get("pos") else [0, 0])
        )
        roster.append(
            {
                "id": mid,
                "name": str(m.name),
                "alive": alive,
                "coalition_id": cid,
                "coalition_name": cname,
                "rgb": rgb,
                "age": int(getattr(m, "age", 0)),
                "generation": int(getattr(m, "generation", 0)),
                "vitality": round(_safe_float(getattr(m, "vitality", 0.0)), 1),
                "upkeep_per_round": round(_safe_float(getattr(m, "consumption", 15.0)), 1),
                "cargo": round(_safe_float(getattr(m, "cargo", 0.0)), 1),
                "land_num": int(getattr(m, "land_num", 0)),
                "pos": pos,
                "death_round": int(death_rec["round"]) if isinstance(death_rec, dict) and death_rec.get("round") is not None else None,
                "death_cause": str(death_rec["cause"]) if isinstance(death_rec, dict) and death_rec.get("cause") else None,
                "death_cause_label": str(death_rec["cause_label"]) if isinstance(death_rec, dict) and death_rec.get("cause_label") else None,
            }
        )
    roster.sort(
        key=lambda r: (
            0 if r["alive"] else 1,
            -(r["land_num"] if r["alive"] else (r["death_round"] or 0)),
            r["id"],
        )
    )
    return roster


__all__ = [
    "ACTION_LABELS",
    "INPUT_LABELS",
    "LVF1_BYTES_PER_TILE",
    "LVF1_HEADER_SIZE",
    "LVF1_HEADER_STRUCT",
    "LVF1_MAGIC",
    "build_frame_metadata",
    "build_frame_snapshot",
    "build_member_roster",
    "inspect_member",
    "pack_binary_frame",
    "unpack_binary_frame",
]
