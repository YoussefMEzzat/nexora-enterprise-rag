"""HTTP client the Streamlit UI uses to talk to the API.

The UI is only a client: it authenticates with an API key like any other caller, so roles,
the retrieval filter and rate limits are enforced in one place (the API), not re-implemented
in the UI. Tests pass FastAPI's TestClient as `http`.
"""
from __future__ import annotations

import os

import httpx

from app.auth import API_KEY_HEADER


def api_url() -> str:
    return os.getenv("NEXORA_API_URL", "http://localhost:8000").rstrip("/")


class ApiError(RuntimeError):
    def __init__(self, status_code: int, detail: str):
        super().__init__(f"{status_code}: {detail}")
        self.status_code, self.detail = status_code, detail


class ApiClient:
    def __init__(self, api_key: str, http: httpx.Client | None = None, client_ip: str | None = None):
        # the agent can take ~30 s on a free tier with backoff; the API's own LLM timeout is 60 s per call
        self.http = http or httpx.Client(base_url=api_url(), timeout=180)
        self.headers = {API_KEY_HEADER: api_key}
        if client_ip:  # the browser's address, for the API's per-IP limit (see app/limits.py)
            self.headers["X-Forwarded-For"] = client_ip

    def _send(self, method: str, path: str, **kwargs) -> dict | list:
        try:
            r = self.http.request(method, path, headers=self.headers, **kwargs)
        except httpx.HTTPError as e:
            raise ApiError(503, f"API unreachable at {api_url()}: {e}") from e
        if r.status_code >= 400:
            try:
                detail = r.json().get("detail", r.text)
            except ValueError:
                detail = r.text
            raise ApiError(r.status_code, str(detail))
        return r.json()

    def me(self) -> dict:
        return self._send("GET", "/me")

    def documents(self) -> list[dict]:
        return self._send("GET", "/documents")

    def ask(self, question: str, mode: str = "rag") -> dict:
        return self._send("POST", "/ask", json={"question": question, "mode": mode})


def make_client(api_key: str, client_ip: str | None = None) -> ApiClient:
    """The UI builds clients only through this, so tests can swap in an in-process API."""
    return ApiClient(api_key, client_ip=client_ip)
