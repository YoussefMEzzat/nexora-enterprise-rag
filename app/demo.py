"""Demo users: one per role, for the Streamlit UI and the public demo.

A demo user's API key is derived from DEMO_SECRET with HMAC-SHA256, so the API (which stores
only the key's hash, like any user) and the UI (which needs the key to call the API) agree on
it without sharing a key file. Whoever knows DEMO_SECRET can sign in as any demo user, so it is
a server-side secret: the UI uses the key on the server and never sends it to the browser.

DEMO_ROLES lists the roles the demo offers. Seeding *removes* demo users for every other role,
so a role left out of DEMO_ROLES can't be used even by someone calling the API directly.
"""
from __future__ import annotations

import hashlib
import hmac
import os

from app.auth import ROLES, UserStore, validate_roles

DEMO_PREFIX = "demo-"


def demo_username(role: str) -> str:
    return f"{DEMO_PREFIX}{role}"


def demo_secret() -> str:
    return os.getenv("DEMO_SECRET", "")


def demo_roles() -> tuple[str, ...]:
    raw = os.getenv("DEMO_ROLES", ",".join(ROLES))
    roles = [r.strip() for r in raw.split(",") if r.strip()]
    return validate_roles(roles) if roles else ()


def demo_key(role: str, secret: str | None = None) -> str:
    secret = demo_secret() if secret is None else secret
    if not secret:
        raise ValueError("DEMO_SECRET is not set")
    if role not in ROLES:
        raise ValueError(f"Unknown role {role!r}")
    digest = hmac.new(secret.encode("utf-8"), f"nexora-demo-user:{role}".encode("utf-8"), hashlib.sha256)
    return "nx_demo_" + digest.hexdigest()


def seed_demo_users(store: UserStore, roles: tuple[str, ...] | None = None, secret: str | None = None) -> list[str]:
    """Creates demo-<role> for each role in `roles` and removes every other demo user."""
    roles = demo_roles() if roles is None else validate_roles(list(roles))
    for name in store.usernames():
        if name.startswith(DEMO_PREFIX) and name[len(DEMO_PREFIX):] not in roles:
            store.remove(name)
    for role in roles:
        store.put(demo_username(role), [role], demo_key(role, secret))
    store.save()
    return [demo_username(r) for r in roles]
