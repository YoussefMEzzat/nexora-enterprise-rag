"""Create one demo user per role in DEMO_ROLES (keys derived from DEMO_SECRET; see app/demo.py).

    DEMO_SECRET=... python scripts/seed_demo_users.py
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.auth import UserStore  # noqa: E402
from app.demo import demo_secret, seed_demo_users  # noqa: E402


def main() -> None:
    if not demo_secret():
        sys.exit("DEMO_SECRET is not set: demo users need it to derive their keys.")
    store = UserStore()
    names = seed_demo_users(store)
    print(f"Demo users in {store.path}: {', '.join(names) or 'none'}")


if __name__ == "__main__":
    main()
