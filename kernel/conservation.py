"""Mass and energy conservation checks for standing mechanisms (Layer 0, I-5).

Standing laws may redistribute or burn resources (sum <= 0), or convert cargo
into vitality 1:1 (funding heals from taxed cargo, matching Member.recover()),
but may never create net cargo, net mass/energy (cargo + vitality), or net
base productivity out of nothing.
"""

from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Tuple

CONSERVATION_EPSILON = 1e-6

# Bounds mirrored from WorldKernel.apply_mechanism_deltas
MAX_VITALITY_DELTA = 20.0
MAX_CARGO_DELTA = 25.0
MAX_PRODUCTIVITY_DELTA = 3.0
MIN_VITALITY = 1.0
MAX_VITALITY = 100.0
MIN_CARGO = 0.0
MIN_PRODUCTIVITY = 8.0
MAX_PRODUCTIVITY = 30.0


@dataclass
class ConservationCheck:
    """Result of checking mass/energy conservation across member state deltas."""

    conserved: bool
    cargo_delta: float
    vitality_delta: float
    mass_delta: float
    productivity_delta: float
    reason: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        return {
            "conserved": self.conserved,
            "cargo_delta": round(self.cargo_delta, 4),
            "vitality_delta": round(self.vitality_delta, 4),
            "mass_delta": round(self.mass_delta, 4),
            "productivity_delta": round(self.productivity_delta, 4),
            "reason": self.reason,
        }


def clamp_member_delta(
    old_v: float,
    old_c: float,
    old_p: float,
    raw_dv: float,
    raw_dc: float,
    raw_dp: float,
) -> Tuple[float, float, float, float, float, float]:
    """Clamp raw mechanism deltas to per-member bounds and physical floors/caps.

    Returns ``(new_v, new_c, new_p, actual_dv, actual_dc, actual_dp)``.
    """
    dv = max(-MAX_VITALITY_DELTA, min(MAX_VITALITY_DELTA, float(raw_dv)))
    dc = max(-MAX_CARGO_DELTA, min(MAX_CARGO_DELTA, float(raw_dc)))
    dp = max(-MAX_PRODUCTIVITY_DELTA, min(MAX_PRODUCTIVITY_DELTA, float(raw_dp)))

    new_v = max(MIN_VITALITY, min(MAX_VITALITY, float(old_v) + dv))
    new_c = max(MIN_CARGO, float(old_c) + dc)
    new_p = max(MIN_PRODUCTIVITY, min(MAX_PRODUCTIVITY, float(old_p) + dp))

    return (
        new_v,
        new_c,
        new_p,
        new_v - float(old_v),
        new_c - float(old_c),
        new_p - float(old_p),
    )


def check_deltas_conservation(
    deltas: Iterable[Dict[str, float]],
    eps: float = CONSERVATION_EPSILON,
) -> ConservationCheck:
    """Verify that post-clamp deltas do not create cargo, mass/energy, or productivity.

    Rules enforced across all affected members:
    - ``sum(cargo_delta) <= eps`` (cannot create cargo from nothing or from vitality)
    - ``sum(cargo_delta + vitality_delta) <= eps`` (cannot create mass/energy from nothing;
      cargo-funded healing where ``cargo_delta <= 0`` and ``cargo_delta + vitality_delta <= 0``
      is allowed)
    - ``sum(productivity_delta) <= eps`` (cannot inflate total base productivity)
    """
    cargo_delta = 0.0
    vitality_delta = 0.0
    productivity_delta = 0.0

    for d in deltas:
        cargo_delta += float(d.get("cargo_delta", 0.0))
        vitality_delta += float(d.get("vitality_delta", 0.0))
        productivity_delta += float(d.get("productivity_delta", 0.0))

    mass_delta = cargo_delta + vitality_delta
    violations: List[str] = []

    if cargo_delta > eps:
        violations.append(f"cargo created from nothing (+{cargo_delta:.2f})")
    if mass_delta > eps:
        violations.append(f"mass/energy (cargo+vitality) created from nothing (+{mass_delta:.2f})")
    if productivity_delta > eps:
        violations.append(f"productivity created from nothing (+{productivity_delta:.2f})")

    if violations:
        return ConservationCheck(
            conserved=False,
            cargo_delta=cargo_delta,
            vitality_delta=vitality_delta,
            mass_delta=mass_delta,
            productivity_delta=productivity_delta,
            reason="; ".join(violations),
        )

    return ConservationCheck(
        conserved=True,
        cargo_delta=cargo_delta,
        vitality_delta=vitality_delta,
        mass_delta=mass_delta,
        productivity_delta=productivity_delta,
        reason=None,
    )


def check_snapshot_conservation(
    snapshot_before: Dict[str, Any],
    snapshot_after: Dict[str, Any],
    eps: float = CONSERVATION_EPSILON,
) -> ConservationCheck:
    """Check mass/energy conservation between two compact canary member snapshots.

    Physical floors (``cargo >= 0``, ``vitality >= 0``) are applied when computing
    effective totals so deducting below zero cannot hide net creation elsewhere.
    """
    member_keys = {
        k for k in set(snapshot_before.keys()) | set(snapshot_after.keys())
        if not str(k).startswith("_")
    }
    deltas: List[Dict[str, float]] = []
    for k in member_keys:
        b = snapshot_before.get(k) or {}
        a = snapshot_after.get(k) or {}
        b_c = max(0.0, float(b.get("cargo", 0.0)))
        a_c = max(0.0, float(a.get("cargo", 0.0)))
        b_v = max(0.0, float(b.get("vitality", 0.0)))
        a_v = max(0.0, float(a.get("vitality", 0.0)))
        b_p = float(b.get("productivity", 0.0))
        a_p = float(a.get("productivity", 0.0))
        deltas.append({
            "cargo_delta": a_c - b_c,
            "vitality_delta": a_v - b_v,
            "productivity_delta": a_p - b_p,
        })
    return check_deltas_conservation(deltas, eps=eps)
