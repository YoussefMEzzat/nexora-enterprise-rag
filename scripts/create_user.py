"""Create a user and print their API key (shown once; only its hash is stored).

    python scripts/create_user.py sara hr
    python scripts/create_user.py omar manager finance
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.auth import ROLES, UserStore  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("username")
    parser.add_argument("roles", nargs="+", choices=ROLES)
    args = parser.parse_args()
    store = UserStore()
    try:
        key = store.add(args.username, args.roles)
    except ValueError as e:
        sys.exit(str(e))
    print(f"Created {args.username} ({', '.join(args.roles)}) in {store.path}")
    print(f"API key (store it now, it cannot be shown again): {key}")


if __name__ == "__main__":
    main()
