"""API-key auth: hashing, user store, and the FastAPI dependencies (offline)."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

os.environ["EMBEDDING_PROVIDER"] = "hash"

import pytest  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app import api  # noqa: E402
from app.auth import UserStore, get_user_store, hash_key, validate_roles  # noqa: E402


@pytest.fixture
def users(tmp_path):
    store = UserStore(tmp_path / "users.json")
    keys = {name: store.add(name, roles) for name, roles in
            [("emp", ["employee"]), ("sara", ["hr"]), ("root", ["admin"])]}
    return store, keys


@pytest.fixture
def client(users):
    api.app.dependency_overrides[get_user_store] = lambda: users[0]
    yield TestClient(api.app)
    api.app.dependency_overrides.clear()


def test_only_the_hash_is_stored(users):
    store, keys = users
    text = store.path.read_text(encoding="utf-8")
    assert keys["sara"] not in text and hash_key(keys["sara"]) in text
    reloaded = UserStore(store.path)
    assert reloaded.authenticate(keys["sara"]).roles == ("hr",)


def test_authenticate_rejects_wrong_or_missing_keys(users):
    store, keys = users
    assert store.authenticate(None) is None
    assert store.authenticate("") is None
    assert store.authenticate(keys["emp"] + "x") is None
    assert store.authenticate(keys["emp"]).username == "emp"


def test_roles_are_validated():
    assert validate_roles(["hr", "admin", "hr"]) == ("hr", "admin")
    for bad in ([], ["ceo"], "hr"):
        with pytest.raises(ValueError):
            validate_roles(bad)


def test_duplicate_usernames_are_rejected(users):
    with pytest.raises(ValueError):
        users[0].add("emp", ["manager"])


def test_endpoints_require_a_key(client, users):
    _, keys = users
    assert client.get("/health").status_code == 200  # liveness stays public
    for method, path in [("get", "/me"), ("get", "/documents"), ("post", "/ask")]:
        kwargs = {"json": {"question": "annual leave?"}} if method == "post" else {}
        assert getattr(client, method)(path, **kwargs).status_code == 401
        assert getattr(client, method)(path, headers={"X-API-Key": "nx_wrong"}, **kwargs).status_code == 401
    r = client.get("/me", headers={"X-API-Key": keys["sara"]})
    assert r.status_code == 200 and r.json() == {"username": "sara", "roles": ["hr"]}


def test_only_admins_upload(client, users):
    _, keys = users
    files = {"file": ("note.txt", b"Office hours are 9 to 5.", "text/plain")}
    r = client.post("/documents", files=files, headers={"X-API-Key": keys["sara"]})
    assert r.status_code == 403
    r = client.post("/documents", files=files, data={"allowed_roles": json.dumps(["ceo"])},
                    headers={"X-API-Key": keys["root"]})
    assert r.status_code == 400  # unknown role: never store a document nobody can be matched against
