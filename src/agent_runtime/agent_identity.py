"""One governance for every engineering agent.

Agents register with the same identity shape and claim tasks through the same EventStore facts, so
the Agent Bar sees them side by side and a task has one owner whichever agent it is. There is no
agent-specific path.

An agent can be RETIRED (ADR 0005): it stays a known name, so the facts it recorded keep reading as
they always did, but a new session or claim for it is refused with the reason, never accepted in
silence nor mapped to another agent. Codex was retired on 2026-12-11.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass

from .event_store import EventStore

ACTIVE_AGENTS = frozenset({"claude-code"})
# name -> why it no longer starts sessions. The facts it recorded before stay readable.
RETIRED_AGENTS: dict[str, str] = {
    "codex": "Codex was retired from Plan2Space operations on 2026-12-11 (ADR 0005); "
             "its recorded facts stay readable, new sessions are not started",
}
AGENTS = ACTIVE_AGENTS | frozenset(RETIRED_AGENTS)                     # every name a recorded fact may carry


class OwnershipConflict(RuntimeError):
    pass


class AgentRetired(ValueError):
    """A new session or claim for a retired agent; carries the reason."""

    def __init__(self, agent: str) -> None:
        self.agent, self.reason = agent, RETIRED_AGENTS[agent]
        super().__init__(f"agent {agent!r} is retired: {self.reason}")


class MalformedIdentity(ValueError):
    """A recorded identity payload that cannot be read back (wrong shape, type or agent name)."""


@dataclass(frozen=True)
class AgentIdentity:
    agent: str
    session_id: str
    frente: str
    worktree: str
    task_id: str

    def __post_init__(self) -> None:
        _require_active(self.agent)
        self._require_fields()

    @classmethod
    def from_recorded(cls, payload: Mapping[str, object]) -> AgentIdentity:
        """Rebuild the identity a recorded fact carries, retired agents included.

        For reading history only: a retired agent's identity built here is still refused by
        ``register_session`` and ``claim_task``. A payload that is not a mapping, lacks a field, carries a
        non-string or empty field, or names an unknown agent raises ``MalformedIdentity``.
        """
        if not isinstance(payload, Mapping):
            raise MalformedIdentity(f"identity payload must be a mapping, got {type(payload).__name__}")
        missing = [k for k in _FIELDS if k not in payload]
        if missing:
            raise MalformedIdentity(f"identity payload lacks {missing}")
        wrong = [k for k in _FIELDS if not isinstance(payload[k], str)]
        if wrong:
            raise MalformedIdentity(f"identity fields must be strings: {wrong}")
        if payload["agent"] not in AGENTS:
            raise MalformedIdentity(f"unknown agent {payload['agent']!r}; expected one of {sorted(AGENTS)}")
        who = object.__new__(cls)
        for k in _FIELDS:
            object.__setattr__(who, k, payload[k])
        try:
            who._require_fields()
        except ValueError as exc:
            raise MalformedIdentity(str(exc)) from None
        return who

    def _require_fields(self) -> None:
        for k in _FIELDS[1:]:
            if not getattr(self, k):
                raise ValueError(f"{k} must be non-empty")


_FIELDS = ("agent", "session_id", "frente", "worktree", "task_id")


def _require_active(agent: str) -> None:
    if agent in RETIRED_AGENTS:
        raise AgentRetired(agent)
    if agent not in ACTIVE_AGENTS:
        raise ValueError(f"unknown agent {agent!r}; expected one of {sorted(ACTIVE_AGENTS)}")


def register_session(store: EventStore, who: AgentIdentity) -> int:
    _require_active(who.agent)
    eid, _ = store.publish("AGENT_SESSION_REGISTERED", f"agent:{who.agent}:{who.session_id}:registered",
                           who.task_id, asdict(who), aggregate_type="agent_task", producer=who.agent)
    return eid


def current_owner(store: EventStore, task_id: str) -> dict | None:
    owner = None
    for e in store.events(job_id=task_id):
        if e["event_type"] == "TASK_OWNERSHIP_CLAIMED":
            owner = json.loads(e["payload"])
        elif e["event_type"] == "TASK_OWNERSHIP_RELEASED":
            owner = None
    return owner


def claim_task(store: EventStore, who: AgentIdentity) -> None:
    _require_active(who.agent)
    owner = current_owner(store, who.task_id)
    if owner is not None:
        if (owner["agent"], owner["session_id"]) == (who.agent, who.session_id):
            return
        raise OwnershipConflict(f"{who.task_id} is owned by {owner['agent']}:{owner['session_id']}")
    store.publish("TASK_OWNERSHIP_CLAIMED", f"agent:{who.task_id}:{who.agent}:{who.session_id}:claimed",
                  who.task_id, asdict(who), aggregate_type="agent_task", producer=who.agent)
