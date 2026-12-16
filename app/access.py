"""Permission-aware retrieval: which chunks a caller may ever see.

An AccessScope is applied *inside* every retriever (the Qdrant query filter for dense search,
the same predicate for BM25), so a chunk the caller can't read never enters the candidate
pool, the reranker, the prompt or the citations. It is a required argument of retrieve():
there is no default, so a new call site cannot forget it and silently read everything.

Fail-closed rules: a chunk with no `allowed_roles` is readable by nobody; a caller with no
roles reads nothing. UNRESTRICTED exists only for offline tools (the eval runner, the CLI),
which already have direct access to the vector store; the API never uses it.
"""
from __future__ import annotations

from dataclasses import dataclass

from qdrant_client import models


class AccessViolation(RuntimeError):
    """A retrieved chunk is outside the caller's scope. Means a filter bug; never swallowed."""


@dataclass(frozen=True)
class AccessScope:
    roles: frozenset[str] | None  # None = unrestricted

    @classmethod
    def for_roles(cls, roles) -> "AccessScope":
        return cls(frozenset(roles))

    @classmethod
    def for_user(cls, user) -> "AccessScope":
        return cls.for_roles(user.roles)

    @property
    def unrestricted(self) -> bool:
        return self.roles is None

    def condition(self) -> models.FieldCondition | None:
        """Qdrant condition: allowed_roles shares at least one role with the caller. A point with
        no allowed_roles field matches nothing, and an empty role set matches nothing."""
        if self.unrestricted:
            return None
        # MatchAny([]) is not a valid "match nothing" in every Qdrant version, so use a role
        # name no document can carry (roles are validated against app.auth.ROLES on ingest).
        return models.FieldCondition(key="allowed_roles",
                                     match=models.MatchAny(any=sorted(self.roles) or ["__no_role__"]))

    def allows(self, payload: dict) -> bool:
        """The same rule as condition(), in Python (BM25, guards, listing)."""
        if self.unrestricted:
            return True
        allowed = payload.get("allowed_roles")
        return isinstance(allowed, list) and bool(self.roles.intersection(allowed))

    def check(self, hits, stage: str) -> None:
        """Defence in depth: raise if any hit escaped the filters."""
        leaked = [h for h in hits if not self.allows(h.payload)]
        if leaked:
            sources = sorted({h.payload.get("source") for h in leaked})
            raise AccessViolation(f"{len(leaked)} chunk(s) outside scope {sorted(self.roles)} at {stage}: {sources}")


UNRESTRICTED = AccessScope(None)
