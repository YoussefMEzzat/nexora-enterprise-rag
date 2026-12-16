"""Usage limits for a public demo: per-IP rate limit and a daily question cap on /ask.

Off unless configured (0 = off), so local use and the eval runner are unaffected:
  RATE_LIMIT_PER_IP_HOUR    questions one IP may ask per rolling hour
  RATE_LIMIT_PER_IP_MINUTE  burst limit per IP
  DAILY_QUESTION_CAP        questions per UTC day, all users together

The hard backstop for the LLM key is in app/llm.py (LLM_DAILY_CALL_CAP): it counts every real
LLM call (answers, agent steps, rewrites), so no path through the code can exceed it.

Client IP: request.client.host, unless the request comes from a trusted proxy (TRUSTED_PROXIES,
default the loopback, i.e. the UI in the same container), in which case the *last* entry of
X-Forwarded-For. The last entry is the one the trusted hop wrote; anything left of it was sent
by the client and can be forged.
"""
from __future__ import annotations

import os
import threading
import time
from collections import defaultdict, deque
from datetime import datetime, timezone


def _int(name: str) -> int:
    return int(os.getenv(name, "0") or 0)


def trusted_proxies() -> set[str]:
    return {p.strip() for p in os.getenv("TRUSTED_PROXIES", "127.0.0.1,::1").split(",") if p.strip()}


def client_ip(peer: str | None, forwarded_for: str | None) -> str:
    peer = peer or "unknown"
    proxies = trusted_proxies()
    if forwarded_for and ("*" in proxies or peer in proxies):
        last = forwarded_for.split(",")[-1].strip()
        if last:
            return last
    return peer


class LimitExceeded(Exception):
    def __init__(self, message: str, retry_after_s: int):
        super().__init__(message)
        self.retry_after_s = max(int(retry_after_s), 1)


class DemoLimiter:
    def __init__(self, per_hour: int = 0, per_minute: int = 0, daily_cap: int = 0, clock=time.time):
        self.per_hour, self.per_minute, self.daily_cap, self.clock = per_hour, per_minute, daily_cap, clock
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._day, self._today = "", 0
        self._lock = threading.Lock()

    @classmethod
    def from_env(cls) -> "DemoLimiter":
        return cls(_int("RATE_LIMIT_PER_IP_HOUR"), _int("RATE_LIMIT_PER_IP_MINUTE"), _int("DAILY_QUESTION_CAP"))

    @property
    def active(self) -> bool:
        return bool(self.per_hour or self.per_minute or self.daily_cap)

    def check(self, ip: str) -> None:
        """Counts one question for `ip`, or raises LimitExceeded without counting it."""
        if not self.active:
            return
        with self._lock:
            now = self.clock()
            day = datetime.fromtimestamp(now, timezone.utc).strftime("%Y-%m-%d")
            if day != self._day:
                self._day, self._today = day, 0
            if self.daily_cap and self._today >= self.daily_cap:
                midnight = (int(now) // 86400 + 1) * 86400
                raise LimitExceeded("The demo's daily question limit is reached. Please come back tomorrow "
                                    "(it resets at 00:00 UTC).", midnight - now)
            hits = self._hits[ip]
            while hits and now - hits[0] >= 3600:
                hits.popleft()
            if self.per_hour and len(hits) >= self.per_hour:
                raise LimitExceeded(f"You've asked {self.per_hour} questions in the last hour, the demo's limit. "
                                    "Please try again later.", hits[0] + 3600 - now)
            recent = [t for t in hits if now - t < 60]
            if self.per_minute and len(recent) >= self.per_minute:
                raise LimitExceeded("Too many questions in a minute; please wait a moment.", recent[0] + 60 - now)
            hits.append(now)
            self._today += 1
