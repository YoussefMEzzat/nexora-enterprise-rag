"""Pure formatting helpers for the Streamlit UI (no Streamlit import, so they're unit-tested).

Everything that ends up in HTML is escaped first: answers come from an LLM and snippets from
uploaded documents, so neither may inject markup or script into the page.
"""
from __future__ import annotations

import html
import re

_ARABIC = re.compile(r"[؀-ۿݐ-ݿࢠ-ࣿﭐ-﷿ﹰ-﻿]")
_LATIN = re.compile(r"[A-Za-z]")
_CITE = re.compile(r"\[(\d+)\]")


def is_rtl(text: str) -> bool:
    """Arabic if most letters are Arabic. Better than dir="auto", which only looks at the first
    strong character: an Arabic answer that starts with "L3" or a file name would render LTR."""
    ar, lat = len(_ARABIC.findall(text or "")), len(_LATIN.findall(text or ""))
    return ar > lat


def direction(text: str) -> str:
    return "rtl" if is_rtl(text) else "ltr"


def text_html(text: str, css_class: str = "nx-text") -> str:
    """Escaped text in a block with the right direction; [n] markers styled as citations."""
    body = html.escape(text or "").replace("\n", "<br>")
    body = _CITE.sub(r'<sup class="nx-cite">[\1]</sup>', body)
    return f'<div class="{css_class}" dir="{direction(text)}">{body}</div>'


def where(c: dict) -> str:
    if c.get("page"):
        return f"p. {c['page']}"
    return c.get("section") or ""


def citation_label(c: dict) -> str:
    """Short button label: number, file, page or section."""
    parts = [f"[{c['number']}]", c.get("source") or c.get("title") or "?"]
    if where(c):
        parts.append(where(c))
    return " · ".join(parts)


def usage_caption(resp: dict, mode: str) -> str:
    bits = ["Agent" if mode == "agent" else "RAG"]
    if resp.get("latency_ms") is not None:
        bits.append(f"{resp['latency_ms'] / 1000:.1f} s")
    calls = resp.get("llm_calls")
    if calls is None:
        calls = 1 if resp.get("usage", {}).get("total_tokens") else 0
    bits.append(f"{calls} LLM call{'s' if calls != 1 else ''}")
    tokens = (resp.get("usage") or {}).get("total_tokens")
    if tokens:
        bits.append(f"{int(tokens):,} tokens")
    return " · ".join(bits)
