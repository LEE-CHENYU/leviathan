"""Emergent chronicle, deterministic coalition naming, and instant-replay ring buffer.

Zero web or LLM dependencies: stdlib + numpy only.
"""

from __future__ import annotations

from collections import deque
import colorsys
import math
from typing import Any, Deque, Dict, List, Optional, Sequence, Set, Tuple

import numpy as np


# Hue-bucketed plain-English color adjectives (12 hue bands, 3 variants each)
_HUE_ADJECTIVES: Tuple[Tuple[str, ...], ...] = (
    ("Crimson", "Scarlet", "Ruby"),        # 0: red
    ("Copper", "Vermilion", "Rust"),       # 1: red-orange
    ("Amber", "Ochre", "Marigold"),        # 2: orange-gold
    ("Saffron", "Citrine", "Sunlit"),      # 3: yellow
    ("Moss", "Olive", "Chartreuse"),       # 4: yellow-green
    ("Jade", "Emerald", "Verdant"),        # 5: green
    ("Teal", "Viridian", "Seafoam"),       # 6: cyan-green
    ("Turquoise", "Cerulean", "Lagoon"),   # 7: cyan
    ("Azure", "Cobalt", "Sapphire"),       # 8: blue
    ("Indigo", "Twilight", "Dusk"),        # 9: blue-violet
    ("Violet", "Amethyst", "Plum"),        # 10: purple
    ("Rose", "Coral", "Magenta"),          # 11: pink-red
)

_NEUTRAL_LIGHT_ADJECTIVES: Tuple[str, ...] = ("Silver", "Ivory", "Pearl")
_NEUTRAL_MID_ADJECTIVES: Tuple[str, ...] = ("Slate", "Ash", "Pewter")
_NEUTRAL_DARK_ADJECTIVES: Tuple[str, ...] = ("Obsidian", "Iron", "Basalt")

_COALITION_NOUNS: Tuple[str, ...] = (
    "Compact",
    "League",
    "March",
    "Pact",
    "Union",
    "Syndicate",
    "Realm",
    "Order",
    "Commonwealth",
    "Covenant",
    "Guild",
    "Banner",
    "Accord",
    "Dominion",
    "Enclave",
    "Vanguard",
    "Circle",
    "Federation",
)

_ROMAN_SUFFIXES: Tuple[str, ...] = (
    "II", "III", "IV", "V", "VI", "VII", "VIII", "IX", "X",
    "XI", "XII", "XIII", "XIV", "XV", "XVI",
)


def _clip_rgb(rgb: Sequence[Any]) -> Tuple[int, int, int]:
    """Convert any 3-element color sequence into clipped (R, G, B) ints."""
    if rgb is None or len(rgb) < 3:
        return (128, 128, 128)
    return (
        int(max(0, min(255, round(float(rgb[0]))))),
        int(max(0, min(255, round(float(rgb[1]))))),
        int(max(0, min(255, round(float(rgb[2]))))),
    )


def _adjective_pool_for_rgb(rgb: Tuple[int, int, int]) -> Tuple[str, ...]:
    r, g, b = rgb[0] / 255.0, rgb[1] / 255.0, rgb[2] / 255.0
    h, s, v = colorsys.rgb_to_hsv(r, g, b)
    if s < 0.18:
        if v >= 0.72:
            return _NEUTRAL_LIGHT_ADJECTIVES
        if v >= 0.35:
            return _NEUTRAL_MID_ADJECTIVES
        return _NEUTRAL_DARK_ADJECTIVES
    # Shift hue by half a bucket (1/24) so pure red (0.0 and 1.0) maps cleanly to band 0
    band = int(((h + 1.0 / 24.0) % 1.0) * len(_HUE_ADJECTIVES)) % len(_HUE_ADJECTIVES)
    return _HUE_ADJECTIVES[band]


def _mix_hash(value: int) -> int:
    """Deterministic integer hash independent of Python's per-process PYTHONHASHSEED."""
    x = (int(value) + 0x9E3779B9) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    x = ((x ^ (x >> 16)) * 0x45D9F3B) & 0xFFFFFFFF
    return x ^ (x >> 16)


def default_coalition_name(coalition_id: int, rgb: Sequence[Any]) -> str:
    """Stateless deterministic coalition name from coalition ID and RGB hue."""
    clipped = _clip_rgb(rgb)
    adjectives = _adjective_pool_for_rgb(clipped)
    h = _mix_hash(coalition_id)
    adj = adjectives[h % len(adjectives)]
    noun = _COALITION_NOUNS[(h // len(adjectives)) % len(_COALITION_NOUNS)]
    return f"{adj} {noun}"


def _member_coalition_id(member: Any) -> int:
    cid = getattr(member, "coalition_id", None)
    if cid is not None:
        return int(cid)
    return int(getattr(member, "id", 0))


def _member_pos(member: Any, land: Any) -> List[int]:
    owned = getattr(member, "owned_land", None)
    if not owned:
        return [0, 0]
    if len(owned) == 1:
        return [int(owned[0][0]), int(owned[0][1])]
    if len(owned) <= 20 and land is not None and hasattr(member, "center_of_land"):
        try:
            pos = member.center_of_land(land)
            return [int(pos[0]), int(pos[1])]
        except Exception:
            pass
    # Fast O(k) toroidal circular-mean fallback for large territories
    shape = getattr(land, "shape", None) if land is not None else None
    if shape is not None and shape[0] > 0 and shape[1] > 0:
        h, w = int(shape[0]), int(shape[1])
        rs = np.fromiter((p[0] for p in owned), dtype=float, count=len(owned))
        cs = np.fromiter((p[1] for p in owned), dtype=float, count=len(owned))
        ang_r = 2.0 * math.pi * rs / h
        ang_c = 2.0 * math.pi * cs / w
        mean_r = (math.atan2(float(np.mean(np.sin(ang_r))), float(np.mean(np.cos(ang_r)))) % (2.0 * math.pi)) * h / (2.0 * math.pi)
        mean_c = (math.atan2(float(np.mean(np.sin(ang_c))), float(np.mean(np.cos(ang_c)))) % (2.0 * math.pi)) * w / (2.0 * math.pi)
        dr = np.minimum((rs - mean_r) % h, (mean_r - rs) % h)
        dc = np.minimum((cs - mean_c) % w, (mean_c - cs) % w)
        best = int(np.argmin(dr * dr + dc * dc))
        return [int(owned[best][0]), int(owned[best][1])]
    return [int(owned[0][0]), int(owned[0][1])]


def _member_aggression(member: Any) -> float:
    if hasattr(member, "personality_bars"):
        try:
            bars = member.personality_bars()
            if isinstance(bars, dict) and "aggression" in bars:
                return float(bars["aggression"])
        except Exception:
            pass
    params = getattr(member, "parameter_dict", None)
    if isinstance(params, dict) and "attack" in params:
        vec = np.asarray(params["attack"], dtype=float)
        val = float(np.mean(vec)) + (float(vec[-1]) if vec.size >= 23 else 0.0)
        return float(1.0 / (1.0 + math.exp(-3.0 * val)))
    return 0.5


def _toroidal_distance(pos_a: Sequence[int], pos_b: Sequence[int], shape: Tuple[int, int]) -> float:
    h, w = max(1, int(shape[0])), max(1, int(shape[1]))
    d0 = min((int(pos_a[0]) - int(pos_b[0])) % h, (int(pos_b[0]) - int(pos_a[0])) % h)
    d1 = min((int(pos_a[1]) - int(pos_b[1])) % w, (int(pos_b[1]) - int(pos_a[1])) % w)
    return math.hypot(d0, d1)


class Chronicle:
    """Deterministic coalition namer, emergent Story Sifter, replay ring buffer, and full round trace."""

    def __init__(
        self,
        max_events: int = 80,
        replay_capacity: int = 30,
        trace_capacity: int = 300,
    ) -> None:
        self.max_events: int = max(10, int(max_events))
        self.replay_capacity: int = max(1, int(replay_capacity))
        self.trace_capacity: int = max(10, int(trace_capacity))
        self.reset()

    def reset(self) -> None:
        """Clear all recorded headlines, replay frames, round traces, and naming/tracking state."""
        self._coalition_names: Dict[int, str] = {}
        self._used_names: Dict[str, int] = {}
        self._coalition_meta: Dict[int, Dict[str, Any]] = {}

        self._entries: Deque[Dict[str, Any]] = deque(maxlen=self.max_events)
        self._replay_order: Deque[int] = deque()
        self._replay_frames: Dict[int, bytes] = {}
        self._trace_order: Deque[int] = deque()
        self._round_traces: Dict[int, Dict[str, Any]] = {}

        self._prev_shares: Dict[int, float] = {}
        self._prev_tile_shares: Dict[int, float] = {}
        self._risen_empires: Set[int] = set()
        self._prev_population: Optional[int] = None
        self._peak_population: int = 0
        self._last_arc_round: Dict[str, int] = {}
        self._last_trojan_by_actor: Dict[int, int] = {}
        self._best_corridor_len: int = 0

    # ── Deterministic Coalition Naming ───────────────────────────────────────

    def name_for_coalition(self, coalition_id: int, rgb: Sequence[Any]) -> str:
        """Return a stable, unique plain-English coalition name keyed by coalition_id & RGB hue."""
        cid = int(coalition_id)
        if cid in self._coalition_names:
            return self._coalition_names[cid]

        clipped = _clip_rgb(rgb)
        adjectives = _adjective_pool_for_rgb(clipped)
        h = _mix_hash(cid)
        n_adj = len(adjectives)
        n_nouns = len(_COALITION_NOUNS)

        # Probe deterministic (adjective, noun) pairs in hue pool first
        for step in range(n_adj * n_nouns):
            adj = adjectives[(h + step // n_nouns) % n_adj]
            noun = _COALITION_NOUNS[(h // n_adj + step) % n_nouns]
            candidate = f"{adj} {noun}"
            if candidate not in self._used_names:
                self._coalition_names[cid] = candidate
                self._used_names[candidate] = cid
                return candidate

        # Fallback: append Roman numeral suffix if all base pairs in this hue are taken
        base = default_coalition_name(cid, clipped)
        for suffix in _ROMAN_SUFFIXES:
            candidate = f"{base} {suffix}"
            if candidate not in self._used_names:
                self._coalition_names[cid] = candidate
                self._used_names[candidate] = cid
                return candidate

        # Final guaranteed-unique fallback
        idx = 2
        while True:
            candidate = f"{base} #{idx}"
            if candidate not in self._used_names:
                self._coalition_names[cid] = candidate
                self._used_names[candidate] = cid
                return candidate
            idx += 1

    def coalition_name_for_member(self, member: Any) -> str:
        cid = _member_coalition_id(member)
        rgb = getattr(member, "_current_color", (128, 128, 128))
        return self.name_for_coalition(cid, rgb)

    # ── Instant Replay Ring Buffer ───────────────────────────────────────────

    def record_replay_frame(self, round_num: int, frame_bytes: bytes) -> None:
        """Store a packed LVF1 binary frame in the compact ring buffer."""
        r = int(round_num)
        if r in self._replay_frames:
            self._replay_frames[r] = bytes(frame_bytes)
            return
        while len(self._replay_order) >= self.replay_capacity:
            oldest = self._replay_order.popleft()
            self._replay_frames.pop(oldest, None)
        self._replay_order.append(r)
        self._replay_frames[r] = bytes(frame_bytes)

    def capture_replay_frame(self, round_num: int, build_frame: Any) -> bytes:
        """Reserve the ring-buffer slot for `round_num`, build the LVF1 frame, and store it atomically.

        Reserving before invoking `build_frame()` guarantees `replay_range()` inside the packed
        frame metadata already includes `round_num` (and reflects any capacity eviction), while
        restoring the prior buffer state if `build_frame()` raises an error.
        """
        r = int(round_num)
        existed = r in self._replay_frames
        prev_bytes = self._replay_frames.get(r)
        evicted: List[Tuple[int, bytes]] = []

        if not existed:
            while len(self._replay_order) >= self.replay_capacity:
                oldest = self._replay_order.popleft()
                old_bytes = self._replay_frames.pop(oldest, None)
                if old_bytes is not None:
                    evicted.append((oldest, old_bytes))
            self._replay_order.append(r)
            self._replay_frames[r] = b""

        try:
            frame_bytes = bytes(build_frame())
        except Exception:
            if existed:
                if prev_bytes is not None:
                    self._replay_frames[r] = prev_bytes
            else:
                self._replay_frames.pop(r, None)
                if self._replay_order and self._replay_order[-1] == r:
                    self._replay_order.pop()
                for oldest, old_bytes in reversed(evicted):
                    self._replay_order.appendleft(oldest)
                    self._replay_frames[oldest] = old_bytes
            raise

        self._replay_frames[r] = frame_bytes
        return frame_bytes

    def get_replay_frame(self, round_num: int) -> Optional[bytes]:
        """Retrieve a stored LVF1 binary frame by round number, or None if evicted/missing."""
        return self._replay_frames.get(int(round_num))

    def replay_rounds(self) -> List[int]:
        """Return sorted list of round numbers currently available for Instant Replay."""
        return sorted(self._replay_frames.keys())

    def replay_range(self) -> List[int]:
        """Return [oldest_round, newest_round] for available replay frames, or []."""
        if not self._replay_frames:
            return []
        keys = self._replay_frames.keys()
        return [min(keys), max(keys)]

    # ── Structured Per-Round Forensic Trace Archive ──────────────────────────

    def sync_live_events(self, island: Any) -> None:
        """Refresh the current round's trace with any live god-mode interventions (drops, wall/famine deaths)."""
        round_num = int(getattr(island, "current_round", 0))
        raw_events = list(getattr(island, "last_round_events", []) or [])
        if not raw_events:
            return
        existing = self._round_traces.get(round_num)
        if existing is not None and len(existing.get("events", [])) >= len(raw_events):
            return
        all_members = list(getattr(island, "all_members", []))
        living = list(getattr(island, "current_members", []))
        living_by_id = {int(m.id): m for m in living}

        def _name(mid: Optional[int]) -> str:
            if mid is None:
                return "a neighbor"
            if mid in living_by_id:
                return str(living_by_id[mid].name)
            if 0 <= int(mid) < len(all_members):
                return str(all_members[int(mid)].name)
            return f"Creature #{mid}"

        enriched: List[Dict[str, Any]] = []
        counts: Dict[str, int] = {}
        deaths: List[Dict[str, Any]] = []
        for idx_ev, raw_ev in enumerate(raw_events):
            ev = dict(raw_ev)
            ev["seq"] = int(ev.get("seq", idx_ev))
            ev["frame_round"] = round_num
            ev["round"] = round_num
            if not ev.get("actor_name") and ev.get("actor_id") is not None:
                ev["actor_name"] = _name(ev.get("actor_id"))
            if not ev.get("target_name") and ev.get("target_id") is not None:
                ev["target_name"] = _name(ev.get("target_id"))
            etype = str(ev.get("type", "event"))
            counts[etype] = counts.get(etype, 0) + 1
            if etype == "death":
                deaths.append(ev)
            enriched.append(ev)

        base = dict(existing) if existing is not None else {
            "round": round_num,
            "prev_round": max(0, round_num - 1),
            "population": len(living),
            "season_multiplier": 1.0,
            "member_deltas": [],
        }
        base["population"] = len(living)
        base["counts"] = counts
        base["deaths"] = deaths
        base["events"] = enriched
        parts: List[str] = []
        if deaths:
            parts.append(f"{len(deaths)} died ({', '.join(str(d.get('actor_name', '?')) for d in deaths[:3])})")
        if counts.get("birth", 0):
            parts.append(f"{counts['birth']} born")
        if counts.get("attack", 0):
            parts.append(f"{counts['attack']} raids")
        if counts.get("offer", 0):
            parts.append(f"{counts['offer']} gifts")
        base["digest"] = " · ".join(parts) if parts else base.get("digest", "Live intervention")
        self.record_round_trace(round_num, base)

    def record_round_trace(self, round_num: int, trace: Dict[str, Any]) -> None:
        """Store a complete per-round forensic trace record in the rolling archive."""
        r = int(round_num)
        if r in self._round_traces:
            self._round_traces[r] = trace
            return
        while len(self._trace_order) >= self.trace_capacity:
            oldest = self._trace_order.popleft()
            self._round_traces.pop(oldest, None)
        self._trace_order.append(r)
        self._round_traces[r] = trace

    def get_round_trace(self, round_num: int) -> Optional[Dict[str, Any]]:
        """Retrieve the full forensic trace for a completed round, or None if unavailable."""
        return self._round_traces.get(int(round_num))

    def trace_range(self) -> List[int]:
        """Return [oldest_round, newest_round] for stored forensic round traces, or []."""
        if not self._round_traces:
            return []
        keys = self._round_traces.keys()
        return [min(keys), max(keys)]

    def member_events(self, member_id: int, limit: int = 40) -> List[Dict[str, Any]]:
        """Return the most recent trace events involving `member_id` (newest first)."""
        mid = int(member_id)
        cap = max(1, int(limit))
        matched: List[Dict[str, Any]] = []
        for r in reversed(self._trace_order):
            trace = self._round_traces.get(r)
            if not trace:
                continue
            for ev in reversed(trace.get("events", ())):
                aid = ev.get("actor_id")
                tid = ev.get("target_id")
                pids = ev.get("parent_ids") or ()
                if aid == mid or tid == mid or mid in pids:
                    matched.append(ev)
                    if len(matched) >= cap:
                        return matched
        return matched

    def query_history(
        self,
        *,
        round_num: Optional[int] = None,
        from_round: Optional[int] = None,
        to_round: Optional[int] = None,
        member_id: Optional[int] = None,
        types: Optional[Sequence[str]] = None,
        limit: int = 200,
    ) -> Dict[str, Any]:
        """Query either a single round's full forensic trace or a filtered cross-round event feed."""
        type_set: Optional[Set[str]] = (
            {str(t).strip().lower() for t in types if str(t).strip()} if types else None
        )
        mid_filter = int(member_id) if member_id is not None else None

        def _matches(ev: Dict[str, Any]) -> bool:
            if type_set is not None and str(ev.get("type", "")).lower() not in type_set:
                return False
            if mid_filter is not None:
                aid = ev.get("actor_id")
                tid = ev.get("target_id")
                pids = ev.get("parent_ids") or ()
                if aid != mid_filter and tid != mid_filter and mid_filter not in pids:
                    return False
            return True

        avail_traces = self.trace_range()
        avail_replay = self.replay_range()

        if round_num is not None:
            r = int(round_num)
            trace = self._round_traces.get(r)
            if trace is None:
                return {
                    "mode": "round",
                    "round": r,
                    "prev_round": max(0, r - 1),
                    "found": False,
                    "digest": "No recorded events for this round." if r == 0 else f"Round {r} trace unavailable.",
                    "counts": {},
                    "deaths": [],
                    "events": [],
                    "member_deltas": [],
                    "available_rounds": avail_traces,
                    "replay_available_rounds": avail_replay,
                }
            filtered_events = [ev for ev in trace.get("events", ()) if _matches(ev)]
            filtered_deltas = trace.get("member_deltas", [])
            if mid_filter is not None:
                filtered_deltas = [d for d in filtered_deltas if d.get("id") == mid_filter]
            return {
                "mode": "round",
                "round": r,
                "prev_round": trace.get("prev_round", max(0, r - 1)),
                "found": True,
                "population": trace.get("population", 0),
                "season_multiplier": trace.get("season_multiplier", 1.0),
                "digest": trace.get("digest", ""),
                "counts": dict(trace.get("counts", {})),
                "deaths": list(trace.get("deaths", [])),
                "events": filtered_events,
                "total_round_events": len(trace.get("events", ())),
                "member_deltas": filtered_deltas,
                "available_rounds": avail_traces,
                "replay_available_rounds": avail_replay,
            }

        cap = max(1, min(1000, int(limit)))
        events_out: List[Dict[str, Any]] = []
        round_summaries: List[Dict[str, Any]] = []
        counts_total: Dict[str, int] = {}

        for r in reversed(self._trace_order):
            if from_round is not None and r < int(from_round):
                continue
            if to_round is not None and r > int(to_round):
                continue
            trace = self._round_traces.get(r)
            if not trace:
                continue
            matched_in_round = [ev for ev in trace.get("events", ()) if _matches(ev)]
            if matched_in_round or (mid_filter is None and type_set is None):
                round_summaries.append(
                    {
                        "round": r,
                        "digest": trace.get("digest", ""),
                        "counts": dict(trace.get("counts", {})),
                        "matched": len(matched_in_round),
                    }
                )
            for ev in reversed(matched_in_round):
                etype = str(ev.get("type", "event"))
                counts_total[etype] = counts_total.get(etype, 0) + 1
                if len(events_out) < cap:
                    events_out.append(ev)

        return {
            "mode": "timeline",
            "member_id": mid_filter,
            "types": sorted(type_set) if type_set else [],
            "counts": counts_total,
            "events": events_out,
            "rounds": round_summaries[:120],
            "available_rounds": avail_traces,
            "replay_available_rounds": avail_replay,
        }

    # ── Chronicle Feed Accessors ─────────────────────────────────────────────

    @property
    def entries(self) -> List[Dict[str, Any]]:
        """Chronological list of recorded story events (oldest first)."""
        return list(self._entries)

    def recent_events(self, limit: int = 25) -> List[Dict[str, Any]]:
        """Return up to `limit` most recent story events in chronological order (oldest -> newest)."""
        if limit <= 0:
            return []
        items = list(self._entries)
        return items[-limit:]

    # ── Lightweight Per-Round Story Sifter ───────────────────────────────────

    def observe(
        self,
        island: Any,
        frame_bytes: Optional[bytes] = None,
    ) -> List[Dict[str, Any]]:
        """Inspect the latest round's events & island state, emitting crisp plain-English arcs."""
        round_num = int(getattr(island, "current_round", 0))
        if frame_bytes is not None:
            self.record_replay_frame(round_num, frame_bytes)

        living: List[Any] = list(getattr(island, "current_members", []))
        all_members: List[Any] = list(getattr(island, "all_members", []))
        land = getattr(island, "land", None)
        land_shape: Tuple[int, int] = tuple(getattr(land, "shape", (1, 1))) if land is not None else (1, 1)
        events: List[Dict[str, Any]] = list(getattr(island, "last_round_events", []) or [])

        pop = len(living)
        living_by_id: Dict[int, Any] = {int(m.id): m for m in living}

        # Aggregate active coalitions
        coalition_members: Dict[int, List[Any]] = {}
        coalition_tiles: Dict[int, int] = {}
        coalition_rgb: Dict[int, List[int]] = {}
        rgb_to_coalition: Dict[Tuple[int, int, int], int] = {}

        for m in living:
            cid = _member_coalition_id(m)
            rgb = list(_clip_rgb(getattr(m, "_current_color", (128, 128, 128))))
            coalition_members.setdefault(cid, []).append(m)
            coalition_tiles[cid] = coalition_tiles.get(cid, 0) + int(getattr(m, "land_num", 0))
            if cid not in coalition_rgb:
                coalition_rgb[cid] = rgb
            rgb_to_coalition[tuple(rgb)] = cid

        current_shares: Dict[int, float] = {}
        total_owned_tiles = sum(coalition_tiles.values())
        current_tile_shares: Dict[int, float] = {}
        for cid, members in coalition_members.items():
            share = len(members) / float(pop) if pop > 0 else 0.0
            current_shares[cid] = share
            current_tile_shares[cid] = (
                coalition_tiles[cid] / float(total_owned_tiles) if total_owned_tiles > 0 else 0.0
            )
            rgb = coalition_rgb[cid]
            cname = self.name_for_coalition(cid, rgb)
            pos = _member_pos(members[0], land)
            self._coalition_meta[cid] = {
                "name": cname,
                "rgb": rgb,
                "pos": pos,
                "members": len(members),
                "tiles": coalition_tiles[cid],
            }

        def _member_name(mid: Optional[int]) -> str:
            if mid is None:
                return "a neighbor"
            if mid in living_by_id:
                return str(living_by_id[mid].name)
            if 0 <= mid < len(all_members):
                return str(all_members[mid].name)
            return f"Creature #{mid}"

        def _coalition_name_safe(cid: Optional[int], rgb_hint: Sequence[Any]) -> str:
            if cid is None:
                return default_coalition_name(0, rgb_hint)
            return self.name_for_coalition(int(cid), rgb_hint)

        # Build & archive the complete structured trace for this round (frame round_num)
        trace_events: List[Dict[str, Any]] = []
        event_counts: Dict[str, int] = {}
        death_summaries: List[Dict[str, Any]] = []
        for idx_ev, raw_ev in enumerate(events):
            ev = dict(raw_ev)
            ev["seq"] = int(ev.get("seq", idx_ev))
            ev["frame_round"] = round_num
            ev["round"] = round_num
            aid = ev.get("actor_id")
            tid = ev.get("target_id")
            if not ev.get("actor_name") and aid is not None:
                ev["actor_name"] = _member_name(int(aid))
            if not ev.get("target_name") and tid is not None:
                ev["target_name"] = _member_name(int(tid))

            ev_cid = ev.get("coalition_id")
            ev_rgb = ev.get("actor_rgb", (180, 180, 180))
            if ev_cid is not None:
                ev["coalition_name"] = _coalition_name_safe(int(ev_cid), ev_rgb)

            etype = str(ev.get("type", "event"))
            if etype in ("color_change", "schism"):
                old_cid = ev.get("old_coalition_id")
                new_cid = ev.get("new_coalition_id")
                old_rgb = ev.get("old_rgb", ev.get("target_rgb", ev_rgb))
                new_rgb = ev.get("new_rgb", ev_rgb)
                if old_cid is not None:
                    ev["old_coalition_name"] = _coalition_name_safe(int(old_cid), old_rgb)
                if new_cid is not None:
                    ev["new_coalition_name"] = _coalition_name_safe(int(new_cid), new_rgb)
                if etype == "color_change" and ev.get("old_coalition_name") and ev.get("new_coalition_name"):
                    ev["summary"] = (
                        f"{ev.get('actor_name', 'Creature')} switched from "
                        f"{ev['old_coalition_name']} to {ev['new_coalition_name']} (trade persuasion)"
                    )
                elif etype == "schism" and ev.get("old_coalition_name") and ev.get("new_coalition_name"):
                    ev["summary"] = (
                        f"{ev.get('actor_name', 'Creature')} betrayed teammate "
                        f"{ev.get('target_name', 'neighbor')} in {ev['old_coalition_name']} "
                        f"and formed {ev['new_coalition_name']}"
                    )

            if not ev.get("summary"):
                an = ev.get("actor_name") or _member_name(aid)
                tn = ev.get("target_name") or _member_name(tid)
                amt = float(ev.get("amount", 0.0) or 0.0)
                if etype == "attack":
                    ev["summary"] = f"{an} raided {tn} (impact {amt:.1f})"
                elif etype == "offer":
                    ev["summary"] = f"{an} gifted {amt:.1f} food to {tn}"
                elif etype == "offer_land":
                    ev["summary"] = f"{an} shared a tile with {tn}"
                elif etype == "birth":
                    ev["summary"] = f"{an} was born (Gen {int(round(amt))})"
                elif etype == "death":
                    ev["summary"] = f"{an} died"
                elif etype == "kill":
                    ev["summary"] = f"{an} defeated {tn} in combat"
                elif etype == "colonize":
                    tpos = ev.get("to_pos") or [0, 0]
                    ev["summary"] = f"{an} expanded to ({tpos[0]}, {tpos[1]})"

            event_counts[etype] = event_counts.get(etype, 0) + 1
            if etype == "death":
                death_summaries.append(ev)
            trace_events.append(ev)

        raw_ledger = list(getattr(island, "last_round_ledger", []) or [])
        member_deltas: List[Dict[str, Any]] = []
        for row in raw_ledger:
            d = dict(row)
            rgb_a = d.get("rgb", (180, 180, 180))
            d["coalition_before_name"] = _coalition_name_safe(d.get("coalition_before"), rgb_a)
            d["coalition_after_name"] = _coalition_name_safe(d.get("coalition_after"), rgb_a)
            member_deltas.append(d)

        digest_parts: List[str] = []
        if death_summaries:
            names = ", ".join(str(d.get("actor_name", "?")) for d in death_summaries[:3])
            extra_n = f" +{len(death_summaries) - 3}" if len(death_summaries) > 3 else ""
            digest_parts.append(f"{len(death_summaries)} died ({names}{extra_n})")
        if event_counts.get("schism", 0):
            n_s = event_counts["schism"]
            digest_parts.append(f"{n_s} betrayal{'s' if n_s != 1 else ''}")
        if event_counts.get("birth", 0):
            n_b = event_counts["birth"]
            digest_parts.append(f"{n_b} born")
        if event_counts.get("attack", 0):
            n_a = event_counts["attack"]
            digest_parts.append(f"{n_a} raid{'s' if n_a != 1 else ''}")
        if event_counts.get("offer", 0):
            n_o = event_counts["offer"]
            digest_parts.append(f"{n_o} gift{'s' if n_o != 1 else ''}")
        if event_counts.get("color_change", 0):
            n_c = event_counts["color_change"]
            digest_parts.append(f"{n_c} team flip{'s' if n_c != 1 else ''}")
        if event_counts.get("offer_land", 0):
            n_l = event_counts["offer_land"]
            digest_parts.append(f"{n_l} land share{'s' if n_l != 1 else ''}")
        if event_counts.get("colonize", 0):
            n_x = event_counts["colonize"]
            digest_parts.append(f"{n_x} expanded")

        ctx_now = getattr(island, "round_context", None) or {}
        self.record_round_trace(
            round_num,
            {
                "round": round_num,
                "prev_round": max(0, round_num - 1),
                "population": pop,
                "season_multiplier": round(float(ctx_now.get("season_multiplier", 1.0)), 4),
                "digest": " · ".join(digest_parts) if digest_parts else "Quiet round",
                "counts": event_counts,
                "deaths": death_summaries,
                "events": trace_events,
                "member_deltas": member_deltas,
            },
        )

        def _resolve_team_for_target(ev: Dict[str, Any]) -> Tuple[str, List[int]]:
            tid = ev.get("target_id")
            trgb = list(_clip_rgb(ev.get("target_rgb", ev.get("actor_rgb", (180, 100, 100)))))
            if tid is not None and tid in living_by_id:
                tm = living_by_id[tid]
                tcid = _member_coalition_id(tm)
                return self.name_for_coalition(tcid, getattr(tm, "_current_color", trgb)), trgb
            if tid is not None and 0 <= int(tid) < len(all_members):
                tm = all_members[int(tid)]
                tcid = _member_coalition_id(tm)
                return self.name_for_coalition(tcid, getattr(tm, "_current_color", trgb)), trgb
            if tuple(trgb) in rgb_to_coalition:
                tcid = rgb_to_coalition[tuple(trgb)]
                return self.name_for_coalition(tcid, trgb), trgb
            ev_cid = ev.get("coalition_id")
            if ev_cid is not None:
                return self.name_for_coalition(int(ev_cid), trgb), trgb
            return default_coalition_name(0, trgb), trgb

        new_entries: List[Dict[str, Any]] = []
        seq = 0

        def _emit(
            kind: str,
            headline: str,
            detail: str,
            pos: Sequence[int],
            actor_id: Optional[int],
            coalition_name: str,
            rgb: Sequence[Any],
        ) -> None:
            nonlocal seq
            entry = {
                "id": f"ev_{round_num}_{seq}",
                "round": round_num,
                "kind": kind,
                "headline": headline,
                "detail": detail,
                "pos": [int(pos[0]), int(pos[1])],
                "actor_id": int(actor_id) if actor_id is not None else None,
                "coalition_name": str(coalition_name),
                "rgb": list(_clip_rgb(rgb)),
            }
            seq += 1
            self._entries.append(entry)
            new_entries.append(entry)
            self._last_arc_round[kind] = round_num

        # ── Arc (a): Judas Schism (same-color betrayal splitting a team) ─────
        schism_events = [ev for ev in events if ev.get("type") == "schism"]
        if not schism_events:
            schism_events = [
                ev for ev in events
                if ev.get("type") == "attack" and bool(ev.get("same_color"))
            ]
        if schism_events:
            # Pick the most impactful schism (largest affected team or highest amount)
            def _schism_priority(ev: Dict[str, Any]) -> Tuple[int, float]:
                tid = ev.get("target_id")
                team_sz = 1
                if tid is not None and tid in living_by_id:
                    team_sz = len(coalition_members.get(_member_coalition_id(living_by_id[tid]), []))
                return (team_sz, float(ev.get("amount", 0.0)))

            best_schism = max(schism_events, key=_schism_priority)
            actor_id = best_schism.get("actor_id")
            target_id = best_schism.get("target_id")
            victim_team, victim_rgb = _resolve_team_for_target(best_schism)
            actor_name = _member_name(actor_id)
            target_name = _member_name(target_id)
            pos = best_schism.get("from_pos") or best_schism.get("to_pos") or [0, 0]

            new_team = None
            if actor_id is not None and actor_id in living_by_id:
                am = living_by_id[actor_id]
                new_cid = _member_coalition_id(am)
                new_team = self.name_for_coalition(new_cid, getattr(am, "_current_color", victim_rgb))

            headline = f"Insider betrayal splits {victim_team}!"
            if new_team and new_team != victim_team:
                detail = (
                    f"{actor_name} turned on teammate {target_name} "
                    f"and broke away to form {new_team}."
                )
            else:
                detail = f"{actor_name} turned on teammate {target_name} and broke away."
            _emit("schism", headline, detail, pos, actor_id, victim_team, victim_rgb)

        # ── Arc (a2): Notable Death (large landholder, vanished faction, or slain power) ─
        if death_summaries and len(new_entries) < 3:
            total_tiles_map = max(1, int(land_shape[0]) * int(land_shape[1]))
            notable_deaths: List[Tuple[float, Dict[str, Any]]] = []
            for dev in death_summaries:
                l_lost = int(dev.get("land_lost", 0) or 0)
                cid_dead = dev.get("coalition_id")
                vanished_team = cid_dead is not None and int(cid_dead) not in coalition_members
                cause = str(dev.get("cause", ""))
                is_notable = (
                    l_lost >= max(10, int(round(0.04 * total_tiles_map)))
                    or (vanished_team and l_lost >= 6)
                    or (cause == "combat_killed" and l_lost >= 5)
                )
                if is_notable:
                    score = float(l_lost) + (15.0 if vanished_team else 0.0) + (8.0 if cause == "combat_killed" else 0.0)
                    notable_deaths.append((score, dev))
            if notable_deaths:
                notable_deaths.sort(key=lambda item: -item[0])
                _, top_death = notable_deaths[0]
                v_id = top_death.get("actor_id")
                v_name = str(top_death.get("actor_name") or _member_name(v_id))
                v_rgb = list(_clip_rgb(top_death.get("actor_rgb", (244, 63, 94))))
                v_cid = top_death.get("coalition_id")
                v_team = _coalition_name_safe(int(v_cid), v_rgb) if v_cid is not None else "Independent"
                c_label = str(top_death.get("cause_label") or "fell")
                l_lost = int(top_death.get("land_lost", 0) or 0)
                headline = f"{v_name} fell ({c_label}) — {l_lost} tiles vacated!" if l_lost > 0 else f"{v_name} fell ({c_label})!"
                detail = str(top_death.get("summary") or f"{v_name} died on round {round_num}.")
                pos = top_death.get("from_pos") or [0, 0]
                _emit("death", headline, detail, pos, v_id, v_team, v_rgb)

        # ── Arc (b): Silk Road (multi-hop open-border trade corridor) ────────
        silk_cooldown_ok = (round_num - self._last_arc_round.get("silk_road", -999)) >= 6
        corridor_len, corridor_nodes = self._longest_clear_corridor(living)
        offer_events = [ev for ev in events if ev.get("type") == "offer"]
        long_trade_ev: Optional[Dict[str, Any]] = None
        best_dist = 0.0

        if offer_events and land is not None:
            for ev in offer_events:
                aid = ev.get("actor_id")
                tid = ev.get("target_id")
                if aid is None or tid is None:
                    continue
                actor_obj = living_by_id.get(int(aid))
                is_direct = False
                if actor_obj is not None and hasattr(land, "member_borders"):
                    try:
                        is_direct = int(tid) in land.member_borders(actor_obj)
                    except Exception:
                        is_direct = False
                fpos = ev.get("from_pos") or [0, 0]
                tpos = ev.get("to_pos") or [0, 0]
                dist = _toroidal_distance(fpos, tpos, land_shape)
                if (not is_direct and dist >= 1.5) or dist >= 3.0:
                    if dist > best_dist:
                        best_dist = dist
                        long_trade_ev = ev

        if long_trade_ev is not None and (silk_cooldown_ok or corridor_len >= self._best_corridor_len + 2):
            aid = long_trade_ev.get("actor_id")
            tid = long_trade_ev.get("target_id")
            argb = list(_clip_rgb(long_trade_ev.get("actor_rgb", (90, 200, 220))))
            team_name = (
                self.coalition_name_for_member(living_by_id[int(aid)])
                if aid is not None and int(aid) in living_by_id
                else default_coalition_name(int(aid or 0), argb)
            )
            pos = long_trade_ev.get("from_pos") or [0, 0]
            hops = max(2, int(round(best_dist)))
            span_len = max(corridor_len, 3)
            self._best_corridor_len = max(self._best_corridor_len, span_len)
            _emit(
                "silk_road",
                f"Silk Road opens across {span_len} realms!",
                (
                    f"Open borders let {_member_name(aid)} ship food {hops} tiles "
                    f"through neighboring territory to {_member_name(tid)}."
                ),
                pos,
                aid,
                team_name,
                argb,
            )
        elif (
            corridor_len >= 4
            and offer_events
            and (silk_cooldown_ok and corridor_len > self._best_corridor_len)
        ):
            self._best_corridor_len = corridor_len
            anchor = living_by_id.get(corridor_nodes[0])
            if anchor is not None:
                argb = list(_clip_rgb(getattr(anchor, "_current_color", (90, 200, 220))))
                team_name = self.coalition_name_for_member(anchor)
                _emit(
                    "silk_road",
                    f"Open-border highway links {corridor_len} neighbors!",
                    (
                        f"A chain of {corridor_len} trusting realms around {anchor.name} "
                        f"now lets trade flow across the map."
                    ),
                    _member_pos(anchor, land),
                    anchor.id,
                    team_name,
                    argb,
                )

        # ── Arc (c): Trojan Parasite (high-raid insider in a large team) ─────
        trojan_cooldown_ok = (round_num - self._last_arc_round.get("trojan", -999)) >= 5
        if trojan_cooldown_ok and len(new_entries) < 3:
            attacks_by_actor: Dict[int, List[Dict[str, Any]]] = {}
            for ev in events:
                if ev.get("type") == "attack" and ev.get("actor_id") is not None:
                    attacks_by_actor.setdefault(int(ev["actor_id"]), []).append(ev)

            best_trojan: Optional[Tuple[float, Any, int, List[Dict[str, Any]]]] = None
            for cid, members in coalition_members.items():
                if len(members) < 3:
                    continue
                aggs = [_member_aggression(m) for m in members]
                median_agg = float(np.median(aggs))
                for m, agg in zip(members, aggs):
                    mid = int(m.id)
                    if mid not in attacks_by_actor:
                        continue
                    if (round_num - self._last_trojan_by_actor.get(mid, -999)) < 10:
                        continue
                    actor_attacks = attacks_by_actor[mid]
                    raided_teammate = any(bool(ev.get("same_color")) for ev in actor_attacks)
                    is_hidden_raider = (agg >= 0.62 and (agg - median_agg) >= 0.18) or (
                        len(actor_attacks) >= 2 and agg >= 0.58 and median_agg <= 0.52
                    )
                    if raided_teammate or is_hidden_raider:
                        score = (2.0 if raided_teammate else 0.0) + (agg - median_agg) + 0.25 * len(actor_attacks)
                        if best_trojan is None or score > best_trojan[0]:
                            best_trojan = (score, m, cid, actor_attacks)

            if best_trojan is not None:
                _, tm, tcid, t_attacks = best_trojan
                team_name = self.name_for_coalition(tcid, coalition_rgb[tcid])
                self._last_trojan_by_actor[int(tm.id)] = round_num
                raided_same = any(bool(ev.get("same_color")) for ev in t_attacks)
                pos = _member_pos(tm, land)
                if raided_same:
                    detail = (
                        f"{tm.name} hides inside {team_name} while preying on teammates "
                        f"({len(t_attacks)} raid{'s' if len(t_attacks) != 1 else ''} this round)."
                    )
                else:
                    detail = (
                        f"{tm.name} wears {team_name}'s peaceful banner while aggressively "
                        f"raiding neighbors from within."
                    )
                _emit(
                    "trojan",
                    f"Trojan raider lurks inside {team_name}!",
                    detail,
                    pos,
                    tm.id,
                    team_name,
                    coalition_rgb[tcid],
                )

        # ── Arc (d): Empire Rise / Fall & Population Bottleneck ──────────────
        # Empire rise (crossing 35% population share)
        if len(new_entries) < 3 and pop >= 4:
            rising = [
                (share, cid)
                for cid, share in current_shares.items()
                if share >= 0.35
                and len(coalition_members[cid]) >= 3
                and cid not in self._risen_empires
                and self._prev_shares.get(cid, 0.0) < 0.35
            ]
            if rising:
                rising.sort(reverse=True)
                share, cid = rising[0]
                self._risen_empires.add(cid)
                meta = self._coalition_meta[cid]
                pct = int(round(share * 100))
                _emit(
                    "empire_rise",
                    f"{meta['name']} rises as a major empire!",
                    (
                        f"{meta['name']} now unites {pct}% of the island "
                        f"({meta['members']} creatures across {meta['tiles']} tiles)."
                    ),
                    meta["pos"],
                    coalition_members[cid][0].id,
                    meta["name"],
                    meta["rgb"],
                )

        # Empire fall (major coalition plunges sharply or vanishes)
        if len(new_entries) < 3 and self._prev_shares:
            falling: List[Tuple[float, int, float, float]] = []
            for cid, prev_share in self._prev_shares.items():
                curr_share = current_shares.get(cid, 0.0)
                if curr_share < 0.25:
                    self._risen_empires.discard(cid)
                drop = prev_share - curr_share
                if prev_share >= 0.30 and (drop >= 0.12 or curr_share < 0.15):
                    falling.append((drop, cid, prev_share, curr_share))
            if falling:
                falling.sort(reverse=True)
                _, cid, prev_share, curr_share = falling[0]
                self._risen_empires.discard(cid)
                meta = self._coalition_meta.get(
                    cid,
                    {"name": f"Faction #{cid}", "rgb": [180, 180, 180], "pos": [0, 0]},
                )
                prev_pct = int(round(prev_share * 100))
                curr_pct = int(round(curr_share * 100))
                if curr_pct == 0:
                    detail = f"{meta['name']} fell from {prev_pct}% share and vanished from the map."
                else:
                    detail = f"Share plunged from {prev_pct}% to {curr_pct}% in a single upheaval."
                anchor_id = coalition_members[cid][0].id if cid in coalition_members else None
                _emit(
                    "empire_fall",
                    f"{meta['name']} suffers a sudden collapse!",
                    detail,
                    meta["pos"],
                    anchor_id,
                    meta["name"],
                    meta["rgb"],
                )

        # Population bottleneck / extinction
        if len(new_entries) < 3 and self._prev_population is not None:
            ctx = getattr(island, "round_context", None) or {}
            deaths = int(ctx.get("deaths", len(getattr(island, "record_death", []))))
            if pop == 0 and self._prev_population > 0:
                _emit(
                    "bottleneck",
                    "The island fell silent: total extinction!",
                    f"The last {self._prev_population} survivor(s) perished on round {round_num}.",
                    [land_shape[0] // 2, land_shape[1] // 2],
                    None,
                    "Island",
                    [160, 170, 185],
                )
            elif pop > 0:
                drop_count = self._prev_population - pop
                sharp_drop = self._prev_population >= 8 and drop_count >= max(3, int(math.ceil(0.25 * self._prev_population)))
                deep_trough = (
                    self._peak_population >= 12
                    and pop <= max(5, int(0.35 * self._peak_population))
                    and (round_num - self._last_arc_round.get("bottleneck", -999)) >= 12
                )
                if (sharp_drop or deep_trough) and (round_num - self._last_arc_round.get("bottleneck", -999)) >= 6:
                    anchor = living[0]
                    _emit(
                        "bottleneck",
                        "Population bottleneck grips the island!",
                        f"Only {pop} survivors remain after {max(deaths, max(0, drop_count))} fell.",
                        _member_pos(anchor, land),
                        anchor.id,
                        self.coalition_name_for_member(anchor),
                        getattr(anchor, "_current_color", [220, 140, 80]),
                    )

        # Update rolling trackers
        self._prev_shares = current_shares
        self._prev_tile_shares = current_tile_shares
        self._prev_population = pop
        if pop > self._peak_population:
            self._peak_population = pop

        return new_entries

    # Alias for callers expecting observe_round
    observe_round = observe

    @staticmethod
    def _longest_clear_corridor(living: List[Any]) -> Tuple[int, List[int]]:
        """Estimate the longest open-border corridor (diameter of largest weakly connected component)."""
        living_ids = {int(m.id) for m in living}
        if len(living_ids) < 2:
            return (len(living_ids), list(living_ids))

        adj: Dict[int, Set[int]] = {mid: set() for mid in living_ids}
        has_edge = False
        for m in living:
            mid = int(m.id)
            for tgt in getattr(m, "current_clear_list", ()):
                tid = int(tgt)
                if tid in living_ids and tid != mid:
                    adj[mid].add(tid)
                    adj[tid].add(mid)
                    has_edge = True

        if not has_edge:
            return (1, [next(iter(living_ids))])

        visited: Set[int] = set()
        best_path: List[int] = []

        for start in living_ids:
            if start in visited or not adj[start]:
                continue
            # Collect connected component via BFS
            comp: List[int] = []
            q: Deque[int] = deque([start])
            visited.add(start)
            while q:
                u = q.popleft()
                comp.append(u)
                for v in adj[u]:
                    if v not in visited:
                        visited.add(v)
                        q.append(v)

            if len(comp) <= len(best_path):
                continue

            # Two-sweep BFS gives a tight diameter estimate in O(|V|+|E|)
            def _farthest_path(src: int) -> List[int]:
                parent: Dict[int, Optional[int]] = {src: None}
                dq: Deque[int] = deque([src])
                last = src
                while dq:
                    u = dq.popleft()
                    last = u
                    for v in adj[u]:
                        if v not in parent:
                            parent[v] = u
                            dq.append(v)
                path: List[int] = []
                cur: Optional[int] = last
                while cur is not None:
                    path.append(cur)
                    cur = parent[cur]
                path.reverse()
                return path

            p1 = _farthest_path(comp[0])
            p2 = _farthest_path(p1[-1])
            if len(p2) > len(best_path):
                best_path = p2

        return (len(best_path), best_path)


__all__ = ["Chronicle", "default_coalition_name"]
