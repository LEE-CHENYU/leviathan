"""Evolutionary Leviathan grid land with inner-product passage clearance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from shared.land import Land as SharedLand

if TYPE_CHECKING:
    from evolutionary.island import Island
    from evolutionary.member import Member


class Land(SharedLand):
    """Toroidal grid whose passage clearance is evaluated via `Member.decision('clear')`."""

    def _allows_passage(
        self,
        member_to_pass: "Member",
        traveler: "Member",
        island: "Island",
        backend: Optional[str] = None,
    ) -> bool:
        static_mat = getattr(island, "_static_clear_matrix", None)
        if static_mat is not None:
            hi = member_to_pass.surviver_id
            ti = traveler.surviver_id
            if hi is not None and ti is not None and hi < static_mat.shape[0] and ti < static_mat.shape[1]:
                allowed = bool(static_mat[hi, ti])
                if allowed and hasattr(island, "round_action_dict") and "clear" in island.round_action_dict:
                    island._record_actions("clear", member_to_pass, traveler, 1.0)
                return allowed

        fast_ctx = getattr(island, "_clear_fast_ctx", None)
        if fast_ctx is not None and (backend is None or backend == "inner product"):
            hi = member_to_pass.surviver_id
            ti = traveler.surviver_id
            if hi is not None and ti is not None:
                score = (
                    float(fast_ctx["static_scores"][hi, ti])
                    + float(fast_ctx["w4"][hi]) * float(fast_ctx["nb_feat"][hi])
                    + float(fast_ctx["w9"][hi]) * float(fast_ctx["nb_feat"][ti])
                )
                allowed = score > fast_ctx["threshold"]
                if allowed:
                    if fast_ctx["record_inputs"]:
                        member_to_pass.decision("clear", traveler, island, backend=backend)
                    elif hasattr(island, "round_action_dict") and "clear" in island.round_action_dict:
                        island._record_actions("clear", member_to_pass, traveler, 1.0)
                        return True
                    if hasattr(island, "round_action_dict") and "clear" in island.round_action_dict:
                        island._record_actions("clear", member_to_pass, traveler, 1.0)
                return allowed

        allowed = member_to_pass.decision("clear", traveler, island, backend=backend)
        if allowed and hasattr(island, "round_action_dict") and "clear" in island.round_action_dict:
            island._record_actions("clear", member_to_pass, traveler, 1.0)
        return allowed
