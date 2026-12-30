"""Round-level metrics computation for the WorldKernel."""

from typing import Dict, List

from shared.metrics import compute_gini


def compute_round_metrics(
    members: List[Dict],
    trade_volume: int = 0,
    conflict_count: int = 0,
    mechanism_proposals: int = 0,
    mechanism_approvals: int = 0,
) -> Dict[str, float]:
    """Compute aggregate metrics for a round."""
    vitalities = [m.get("vitality", 0.0) for m in members]
    return {
        "total_vitality": sum(vitalities),
        "gini_coefficient": compute_gini(vitalities),
        "trade_volume": trade_volume,
        "conflict_count": conflict_count,
        "mechanism_proposals": mechanism_proposals,
        "mechanism_approvals": mechanism_approvals,
        "population": len(members),
    }
