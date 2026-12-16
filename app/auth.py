"""Users, roles and API-key authentication.

Each user has a random API key, sent in the `X-API-Key` header. The server stores only
the key's SHA-256 hash (in USERS_FILE, git-ignored), so a leaked users file cannot be
used to log in. Create users with `python scripts/create_user.py <username> <role> [...]`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import secrets
from dataclasses import dataclass
from pathlib import Path

from fastapi import Depends, HTTPException, Security, status
from fastapi.security import APIKeyHeader

from app.config import ROOT_DIR

# Every role a document's allowed_roles may name. There is no role hierarchy: admin reads a
# document only because the manifest lists "admin", so the manifest is the single source of truth.
ROLES = ("employee", "manager", "hr", "finance", "admin")

API_KEY_HEADER = "X-API-Key"
_KEY_PREFIX = "nx_"


@dataclass(frozen=True)
class User:
    username: str
    roles: tuple[str, ...]

    @property
    def is_admin(self) -> bool:
        return "admin" in self.roles


def hash_key(api_key: str) -> str:
    return hashlib.sha256(api_key.encode("utf-8")).hexdigest()


def new_api_key() -> str:
    return _KEY_PREFIX + secrets.token_urlsafe(32)  # 256 random bits


def validate_roles(roles: list[str] | tuple[str, ...]) -> tuple[str, ...]:
    unknown = sorted(set(roles) - set(ROLES))
    if unknown or not roles:
        raise ValueError(f"Roles must be a non-empty subset of {list(ROLES)}; unknown: {unknown}")
    return tuple(dict.fromkeys(roles))  # dedupe, keep order


def users_file() -> Path:
    return ROOT_DIR / os.getenv("USERS_FILE", "users.json")


class UserStore:
    """Users keyed by API-key hash, loaded from a JSON file:
    {"users": [{"username": "sara", "roles": ["hr"], "key_sha256": "..."}]}"""

    def __init__(self, path: Path | None = None):
        self.path = path or users_file()
        self._by_hash: dict[str, User] = {}
        if self.path.exists():
            for u in json.loads(self.path.read_text(encoding="utf-8"))["users"]:
                self._by_hash[u["key_sha256"]] = User(u["username"], validate_roles(u["roles"]))

    def add(self, username: str, roles: list[str]) -> str:
        """Adds a user and returns their new API key (shown once, never stored)."""
        if any(u.username == username for u in self._by_hash.values()):
            raise ValueError(f"User {username!r} already exists")
        key = new_api_key()
        self._by_hash[hash_key(key)] = User(username, validate_roles(roles))
        self.save()
        return key

    def put(self, username: str, roles: list[str], api_key: str) -> None:
        """Adds or replaces a user whose key the caller chose (demo users, see app/demo.py)."""
        self.remove(username)
        self._by_hash[hash_key(api_key)] = User(username, validate_roles(roles))
        self.save()

    def remove(self, username: str) -> None:
        self._by_hash = {h: u for h, u in self._by_hash.items() if u.username != username}

    def usernames(self) -> list[str]:
        return [u.username for u in self._by_hash.values()]

    def save(self) -> None:
        data = {"users": [{"username": u.username, "roles": list(u.roles), "key_sha256": h}
                          for h, u in self._by_hash.items()]}
        self.path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")

    def authenticate(self, api_key: str | None) -> User | None:
        if not api_key:
            return None
        digest = hash_key(api_key)
        # Constant-time comparison against every stored hash: no early exit that leaks timing
        found = None
        for stored, user in self._by_hash.items():
            if hmac.compare_digest(stored, digest):
                found = user
        return found


_store: UserStore | None = None


def get_user_store() -> UserStore:
    """FastAPI dependency; tests override it with app.dependency_overrides."""
    global _store
    if _store is None:
        _store = UserStore()
    return _store


_api_key = APIKeyHeader(name=API_KEY_HEADER, auto_error=False)


def current_user(api_key: str | None = Security(_api_key), store: UserStore = Depends(get_user_store)) -> User:
    user = store.authenticate(api_key)
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Missing or invalid API key",
                            headers={"WWW-Authenticate": "ApiKey"})
    return user


def require_admin(user: User = Depends(current_user)) -> User:
    if not user.is_admin:
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Admin role required")
    return user
