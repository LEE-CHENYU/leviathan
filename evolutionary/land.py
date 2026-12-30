"""Evolutionary Leviathan Land with programmatic passage-clearance decisions."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from shared.land import Land as SharedLand

if TYPE_CHECKING:
    from evolutionary.island import Island
    from evolutionary.member import Member


class Land(SharedLand):
    """2D toroidal grid where passage through another agent's territory uses the `clear` gene."""

    def _allows_passage(
        self,
        member_to_pass: "Member",
        traveler: "Member",
        island: "Island",
        backend: Optional[str] = None,
    ) -> bool:
        allowed = member_to_pass.decision(
            "clear",
            traveler,
            island,
            backend=backend,
        )
        if allowed and hasattr(island, "round_action_dict") and "clear" in island.round_action_dict:
            island._record_actions("clear", member_to_pass, traveler, 1.0)
        return allowed
