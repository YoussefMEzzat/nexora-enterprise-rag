"""Streamlit UI: sign in as a demo user (one per role) or with an API key, then chat.

    streamlit run app/ui.py          # needs the API running (NEXORA_API_URL, default localhost:8000)

The UI is a thin client of the API (app/ui_client.py): it never touches the vector store, so
what a user can see is decided by the API's role filter, exactly as for any other caller.
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import streamlit as st  # noqa: E402

from app import demo, ui_client  # noqa: E402
from app.ui_client import ApiError  # noqa: E402
from app.ui_format import citation_label, text_html, usage_caption, where  # noqa: E402

ROLE_INFO = {
    "employee": "Everyday policies: HR, IT security, incentives, onboarding.",
    "manager": "Adds the travel and expense policy.",
    "hr": "Adds salary bands and HR meeting notes.",
    "finance": "Adds travel, expenses and finance documents.",
    "admin": "Reads every document.",
}
EXAMPLES = [
    "How many annual leave days with 3 years of experience?",
    "كام يوم إجازة لو عندي 12 سنة خبرة؟",
    "Can I use SMS codes for MFA?",
    "كام حافز ترشيح موظف تقني؟",
]
MODES = {"rag": "RAG: one search, one LLM call", "agent": "Agent: split, re-query, verify (2-4 LLM calls)"}

CSS = """
<style>
.nx-text { line-height: 1.7; font-size: 1.02rem; }
.nx-text[dir="rtl"] { text-align: right; font-family: "Noto Naskh Arabic", "Segoe UI", Tahoma, sans-serif; }
.nx-muted { opacity: .75; font-style: italic; }
.nx-cite { color: #2f6fde; font-weight: 600; }
.nx-snippet { background: rgba(127,127,127,.08); border-radius: 6px; padding: .6rem .8rem; line-height: 1.6; }
.nx-snippet[dir="rtl"] { text-align: right; }
.nx-doc { font-size: .92rem; margin: .15rem 0; }
/* typed text follows its own direction: Arabic questions are typed right to left */
textarea, input[type="text"] { unicode-bidi: plaintext; text-align: start; }
</style>
"""


def client_ip() -> str | None:
    """The browser's address, passed to the API for its per-IP limit (None when unknown, e.g. in tests).
    Behind a reverse proxy (UI_BEHIND_PROXY=1, e.g. Hugging Face Spaces) Streamlit only sees the
    proxy, so use the last X-Forwarded-For entry: the one the proxy wrote, not one the client sent."""
    if os.getenv("UI_BEHIND_PROXY", "0") == "1":
        forwarded = st.context.headers.get("X-Forwarded-For") if st.context.headers else None
        if isinstance(forwarded, str) and forwarded.strip():
            return forwarded.split(",")[-1].strip()
    ip = st.context.ip_address
    return ip if isinstance(ip, str) and ip else None


def client():
    return ui_client.make_client(st.session_state["api_key"], client_ip=client_ip())


def sign_in(api_key: str) -> None:
    try:
        me = ui_client.make_client(api_key, client_ip=client_ip()).me()
    except ApiError as e:
        st.error("Sign-in failed: invalid key." if e.status_code == 401 else f"Sign-in failed: {e.detail}")
        return
    st.session_state.update(api_key=api_key, me=me, history=[], docs=None)
    st.rerun()


def sign_out() -> None:
    for key in ("api_key", "me", "history", "docs"):
        st.session_state.pop(key, None)
    st.rerun()


# ------------------------------------------------------------------------------ views

def login_view() -> None:
    st.title("Nexora knowledge assistant")
    st.markdown("Ask company-policy questions in **Arabic or English** and get short answers with citations. "
                "Each role sees only the documents it may read: try the same question as two roles.")
    roles = demo.demo_roles() if demo.demo_secret() else ()
    if roles:
        role = st.radio("Sign in as a demo user", roles, horizontal=True,
                        captions=[ROLE_INFO.get(r, "") for r in roles])
        if st.button("Sign in", type="primary"):
            sign_in(demo.demo_key(role))
    with st.expander("Sign in with your own API key", expanded=not roles):
        key = st.text_input("API key", type="password", placeholder="nx_...")
        if st.button("Sign in with key") and key:
            sign_in(key.strip())


def sidebar(me: dict) -> str:
    with st.sidebar:
        st.markdown(f"**{me['username']}**  \nroles: `{', '.join(me['roles'])}`")
        mode = st.radio("Answer mode", list(MODES), format_func=MODES.get, key="mode")
        st.divider()
        if st.session_state.get("docs") is None:
            try:
                st.session_state["docs"] = client().documents()
            except ApiError as e:
                st.error(f"Couldn't list documents: {e.detail}")
                st.session_state["docs"] = []
        docs = st.session_state["docs"]
        st.subheader(f"Documents you can read ({len(docs)})")
        for d in docs:
            title = d.get("title") or d["source"]
            st.markdown(text_html(title, "nx-doc"), unsafe_allow_html=True)
            st.caption(f"{d['source']} · {d.get('language') or '?'} · {d['chunks']} chunks")
        st.divider()
        if st.button("Sign out"):
            sign_out()
    return mode


def render_answer(resp: dict, mode: str) -> None:
    css = "nx-text" if resp.get("found") else "nx-text nx-muted"
    st.markdown(text_html(resp.get("answer", ""), css), unsafe_allow_html=True)
    citations = resp.get("citations") or []
    if citations:
        cols = st.columns(min(len(citations), 3))
        for i, c in enumerate(citations):
            with cols[i % len(cols)].popover(citation_label(c), width="stretch"):
                st.markdown(f"**{c.get('title') or c['source']}**  \n{c['source']} · {where(c)} · "
                            f"score {c.get('score', 0):.3f}")
                snippet = c.get("snippet") or ""
                st.markdown(text_html(snippet + ("…" if len(snippet) >= 300 else ""), "nx-snippet"),
                            unsafe_allow_html=True)
    st.caption(usage_caption(resp, mode))


def chat_view() -> None:
    me = st.session_state["me"]
    mode = sidebar(me)
    history: list[dict] = st.session_state.setdefault("history", [])

    if not history:
        st.markdown("#### Ask a question, or try one of these")
        cols = st.columns(2)
        for i, example in enumerate(EXAMPLES):
            if cols[i % 2].button(example, key=f"example-{i}", width="stretch"):
                st.session_state["pending"] = example
    for turn in history:
        with st.chat_message(turn["role"]):
            if turn["role"] == "user":
                st.markdown(text_html(turn["text"]), unsafe_allow_html=True)
            else:
                render_answer(turn["response"], turn["mode"])

    question = st.chat_input("Ask about company policies, in Arabic or English") or st.session_state.pop("pending", None)
    if not question:
        return
    question = question.strip()
    history.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.markdown(text_html(question), unsafe_allow_html=True)
    with st.chat_message("assistant"):
        with st.spinner("Searching the documents…" if mode == "rag" else "Agent at work: split, search, verify…"):
            try:
                resp = client().ask(question, mode)
            except ApiError as e:
                history.pop()
                message = {401: "Your session expired; sign in again.",
                           429: e.detail}.get(e.status_code, f"Error {e.status_code}: {e.detail}")
                st.error(message)
                return
        render_answer(resp, mode)
    history.append({"role": "assistant", "response": resp, "mode": mode})


def main() -> None:
    st.set_page_config(page_title="Nexora knowledge assistant", page_icon="📚", layout="wide")
    st.markdown(CSS, unsafe_allow_html=True)
    if "api_key" in st.session_state:
        chat_view()
    else:
        login_view()


main()
