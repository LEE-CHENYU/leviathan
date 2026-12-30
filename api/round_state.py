"""Thread-safe round state shared between the API and simulation threads."""

import threading
from dataclasses import dataclass
from datetime import datetime, timezone, timedelta
from typing import Dict, List, Optional, Set


@dataclass
class PendingAction:
    """An action submitted by an external agent, waiting for execution."""
    agent_id: int
    member_id: int
    code: str
    idempotency_key: str


@dataclass
class PendingProposal:
    """A mechanism proposal submitted by an external agent, waiting for judge."""
    agent_id: int
    member_id: int
    code: str
    description: str
    idempotency_key: str


class RoundState:
    """Manages the submission window between begin_round and settle_round.
    Thread-safe: all public methods acquire self._lock."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self.state: str = "settled"
        self.round_id: int = 0
        self.pace: float = 0.0
        self.deadline: Optional[datetime] = None
        self._pending: List[PendingAction] = []
        self._pending_proposals: List[PendingProposal] = []
        self._seen_keys: Dict[str, bool] = {}
        self.reset_generation: int = 0

    def open_submissions(self, round_id: int, pace: float) -> None:
        with self._lock:
            self.state = "accepting"
            self.round_id = round_id
            self.pace = float(pace)
            self.deadline = datetime.now(timezone.utc) + timedelta(seconds=pace)
            self._pending = []
            self._pending_proposals = []
            self._seen_keys = {}

    def reset(self) -> None:
        with self._lock:
            self.state = "settled"
            self.round_id = 0
            self.deadline = None
            self._pending = []
            self._pending_proposals = []
            self._seen_keys = {}
            self.reset_generation += 1

    def submit_action(self, action: PendingAction) -> bool:
        with self._lock:
            if self.state != "accepting":
                return False
            if action.idempotency_key in self._seen_keys:
                return True  # Idempotent accept
            self._seen_keys[action.idempotency_key] = True
            self._pending.append(action)
            return True

    def close_submissions(self) -> None:
        with self._lock:
            self.state = "executing"

    def drain_actions(self) -> List[PendingAction]:
        with self._lock:
            actions = list(self._pending)
            self._pending = []
            return actions

    def mark_settled(self) -> None:
        with self._lock:
            self.state = "settled"

    def get_pending_actions(self) -> List[PendingAction]:
        with self._lock:
            return list(self._pending)

    def submitted_member_ids(self) -> Set[int]:
        """Return distinct member IDs that have submitted an action this round."""
        with self._lock:
            return {pa.member_id for pa in self._pending}

    def seconds_remaining(self) -> float:
        with self._lock:
            if self.deadline is None:
                return 0.0
            remaining = (self.deadline - datetime.now(timezone.utc)).total_seconds()
            return max(0.0, remaining)

    def submit_proposal(self, proposal: PendingProposal) -> bool:
        with self._lock:
            if self.state != "accepting":
                return False
            if proposal.idempotency_key in self._seen_keys:
                return True
            self._seen_keys[proposal.idempotency_key] = True
            self._pending_proposals.append(proposal)
            return True

    def drain_proposals(self) -> List[PendingProposal]:
        with self._lock:
            proposals = list(self._pending_proposals)
            self._pending_proposals = []
            return proposals
