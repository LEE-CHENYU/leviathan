"""Lightweight proxy objects for running agent & mechanism code in a subprocess.

The EngineProxy mimics the IslandExecution interface, records intended actions
as JSON dicts, and captures bounded member attribute deltas for mechanism code.
"""

from dataclasses import dataclass, field
from typing import Any, Dict, List, Tuple


@dataclass
class MemberProxy:
    """Read-only/mutable stand-in for a Member object inside the sandbox."""
    id: int
    vitality: float
    cargo: float
    land_num: int
    name: str = ""
    age: int = 0
    productivity: float = 0.0
    consumption: float = 0.0
    overall_productivity: float = 0.0
    last_round_actions: Dict[str, int] = field(default_factory=lambda: {"expand": 0, "attack": 0, "offer": 0, "offer_land": 0})
    last_round_attacks_made: Dict[int, float] = field(default_factory=dict)
    last_round_attacks_received: Dict[int, float] = field(default_factory=dict)
    last_round_offers_made: Dict[int, float] = field(default_factory=dict)
    last_round_offers_received: Dict[int, float] = field(default_factory=dict)
    interaction_memory: Dict[str, Dict[str, float]] = field(default_factory=dict)
    parent_ids: List[int] = field(default_factory=list)
    children_ids: List[int] = field(default_factory=list)
    generation: int = 0
    can_reproduce: bool = False

    @property
    def land(self) -> int:
        """Convenience alias for land_num (prevents common LLM attribute typos)."""
        return self.land_num


@dataclass
class LandProxy:
    """Read-only stand-in for the Land object."""
    shape: Tuple[int, int]


def _normalize_int_key_dict(d: Any) -> Dict[int, float]:
    if not isinstance(d, dict):
        return {}
    out: Dict[int, float] = {}
    for k, v in d.items():
        try:
            out[int(k)] = float(v)
        except (TypeError, ValueError):
            pass
    return out


class EngineProxy:
    """Stand-in for IslandExecution that records actions as JSON."""

    def __init__(self, state: dict) -> None:
        self.current_members: List[MemberProxy] = []
        for m in state["members"]:
            kwargs = {
                "id": m["id"],
                "vitality": float(m["vitality"]),
                "cargo": float(m["cargo"]),
                "land_num": int(m["land_num"]),
                "name": m.get("name", ""),
                "age": int(m.get("age", 0)),
                "productivity": float(m.get("productivity", 0.0)),
                "consumption": float(m.get("consumption", 0.0)),
                "overall_productivity": float(m.get("overall_productivity", 0.0)),
                "last_round_actions": dict(m.get("last_round_actions") or {"expand": 0, "attack": 0, "offer": 0, "offer_land": 0}),
                "last_round_attacks_made": _normalize_int_key_dict(m.get("last_round_attacks_made")),
                "last_round_attacks_received": _normalize_int_key_dict(m.get("last_round_attacks_received")),
                "last_round_offers_made": _normalize_int_key_dict(m.get("last_round_offers_made")),
                "last_round_offers_received": _normalize_int_key_dict(m.get("last_round_offers_received")),
                "interaction_memory": dict(m.get("interaction_memory") or {}),
                "parent_ids": list(m.get("parent_ids") or []),
                "children_ids": list(m.get("children_ids") or []),
                "generation": int(m.get("generation", 0)),
                "can_reproduce": bool(m.get("can_reproduce", False)),
            }
            self.current_members.append(MemberProxy(**kwargs))
        land_shape = state["land"]["shape"]
        self.land = LandProxy(shape=tuple(land_shape))
        self.current_round: int = int(state.get("round_id", 0))
        self.season: str = str(state.get("season", "Spring"))
        self.season_multiplier: float = float(state.get("season_multiplier", 1.0))
        self.max_population: int = int(state.get("max_population", 10))
        self.messages: Dict[int, List[str]] = {
            int(k): list(v) for k, v in (state.get("messages") or {}).items()
        }
        self.actions: List[Dict[str, Any]] = []

    def _id_of(self, member_or_id: Any) -> int:
        if isinstance(member_or_id, MemberProxy):
            return member_or_id.id
        return int(member_or_id)

    def attack(self, member: MemberProxy, target: MemberProxy) -> None:
        self.actions.append({"action": "attack", "member_id": self._id_of(member), "target_id": self._id_of(target)})

    def offer(self, member: MemberProxy, target: MemberProxy) -> None:
        self.actions.append({"action": "offer", "member_id": self._id_of(member), "target_id": self._id_of(target)})

    def offer_land(self, member: MemberProxy, target: MemberProxy) -> None:
        self.actions.append({"action": "offer_land", "member_id": self._id_of(member), "target_id": self._id_of(target)})

    def expand(self, member: MemberProxy) -> None:
        self.actions.append({"action": "expand", "member_id": self._id_of(member)})

    def bear(self, member: MemberProxy, partner: MemberProxy) -> None:
        self.actions.append({"action": "bear", "member_id": self._id_of(member), "target_id": self._id_of(partner)})

    def send_message(self, from_id: Any, to_id: Any, message: str) -> None:
        self.actions.append({
            "action": "message",
            "from_id": self._id_of(from_id),
            "to_id": self._id_of(to_id),
            "message": str(message)[:280],
        })

