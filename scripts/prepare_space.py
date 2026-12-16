"""Build a folder ready to push to a Hugging Face Space (Docker SDK). It pushes nothing.

    python scripts/prepare_space.py build/space
    # then, yourself:  cd build/space && git init && git remote add space https://huggingface.co/spaces/<you>/<name> ...

The Space gets the same image as docker compose, with two differences baked into its Dockerfile:
  * models downloaded at build time (free Spaces have no persistent disk: otherwise every restart
    downloads ~3 GB before the first answer);
  * the public-demo protections as defaults (see docs/deployment.md), so a Space with only its
    secrets set is already safe. Space variables can tighten or loosen them.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
INCLUDE = ["app", "scripts", "data", "docker", "requirements.txt", "Dockerfile", ".dockerignore", "LICENSE"]

DEMO_ENV = """
# ---- public demo defaults (scripts/prepare_space.py) ----
ENV PORT=7860 \\
    UI_BEHIND_PROXY=1 \\
    DEMO_ROLES=employee,manager \\
    ALLOW_UPLOADS=0 \\
    INGEST_ARGS="--exclude-confidentiality restricted" \\
    RATE_LIMIT_PER_IP_MINUTE=4 \\
    RATE_LIMIT_PER_IP_HOUR=20 \\
    DAILY_QUESTION_CAP=150 \\
    LLM_DAILY_CALL_CAP=300 \\
    LLM_USAGE_FILE=/data/llm_usage.json \\
    LLM_MAX_RETRIES=3 \\
    LANGFUSE_TRACING_ENVIRONMENT=demo
"""

SPACE_README = """---
title: Nexora Enterprise RAG
emoji: 📚
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
license: mit
short_description: Bilingual (Arabic/English) policy assistant with RBAC and citations
---

Demo of [Nexora Enterprise RAG]({repo}): an internal knowledge assistant for a fictional company.
Ask company-policy questions in Arabic or English and get short answers with citations.

The demo signs you in as a demo **employee** or **manager**, so each sees only the documents its role
may read. Restricted documents (salary bands) are not part of this demo's index at all.
Questions are rate-limited per visitor and per day.
"""


def tracked(path: Path) -> bool:
    """Only files in git: never .env, users.json, qdrant_data or caches."""
    out = subprocess.run(["git", "ls-files", "--error-unmatch", str(path.relative_to(ROOT))], cwd=ROOT,
                         capture_output=True)
    return out.returncode == 0


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("out", type=Path)
    parser.add_argument("--repo-url", default="https://github.com/YoussefMEzzat/nexora-enterprise-rag")
    args = parser.parse_args()
    out: Path = args.out.resolve()
    if out.exists() and any(out.iterdir()):
        sys.exit(f"{out} is not empty")
    out.mkdir(parents=True, exist_ok=True)

    copied = 0
    for name in INCLUDE:
        src = ROOT / name
        files = [src] if src.is_file() else [p for p in src.rglob("*") if p.is_file()]
        for f in files:
            if "__pycache__" in f.parts or not tracked(f):
                continue
            dest = out / f.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            copied += 1

    dockerfile = (out / "Dockerfile").read_text(encoding="utf-8")
    dockerfile = dockerfile.replace("ARG PRELOAD_MODELS=0", "ARG PRELOAD_MODELS=1")
    dockerfile = dockerfile.replace("EXPOSE 8000 8501", DEMO_ENV.strip() + "\nEXPOSE 7860")
    assert "PRELOAD_MODELS=1" in dockerfile and "PORT=7860" in dockerfile, "Dockerfile layout changed"
    (out / "Dockerfile").write_text(dockerfile, encoding="utf-8", newline="\n")
    (out / "README.md").write_text(SPACE_README.format(repo=args.repo_url), encoding="utf-8", newline="\n")
    # Space repos store binaries via LFS/Xet; mark the documents as binary like the main repo does
    (out / ".gitattributes").write_text("*.pdf filter=lfs diff=lfs merge=lfs -text\n"
                                        "*.docx filter=lfs diff=lfs merge=lfs -text\n", encoding="utf-8")
    print(f"{copied} files + Space README/Dockerfile in {out}. Nothing was pushed.")


if __name__ == "__main__":
    main()
