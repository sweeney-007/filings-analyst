"""Streamlit chat UI.

    uv run streamlit run ui/app.py
"""

import os
import sys
import uuid

import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from analyst.config import get_settings  # noqa: E402
from analyst.errors import AnalystError  # noqa: E402
from analyst.log import setup_logging  # noqa: E402

st.set_page_config(page_title="Filings Analyst", page_icon="📊", layout="centered")

EXAMPLES = [
    "What were NVIDIA's main supply chain risks in 2023?",
    "Compare Apple's and NVIDIA's research and development spending.",
    "How did Tesla describe its automotive revenue drivers?",
    "What is Costco's current share price?",
]


@st.cache_resource(show_spinner="Loading 6,761 filing passages and the search index...")
def load_service():
    from analyst.service import AnalystService

    s = get_settings()
    setup_logging(s.log_level, s.log_json)
    return AnalystService(s)


def render_details(result: dict) -> None:
    verdict = result.get("verdict") or {}
    if verdict.get("supported") is True:
        st.caption("✅ Fact-checked against the sources")
    elif verdict.get("supported") is False:
        st.caption("⚠️ Fact-check found possible issues: " + "; ".join(verdict.get("issues", [])))
    if result.get("citations"):
        with st.expander(f"Sources ({len(result['citations'])})"):
            for c in result["citations"]:
                st.markdown(f"**[{c['id']}]** *{c['source']}*  \n{c['text']}")
    if result.get("steps"):
        with st.expander("How I answered"):
            if result.get("plan"):
                st.json(result["plan"], expanded=False)
            for s in result["steps"]:
                if s["type"] == "tool_call":
                    st.markdown(f"🔧 `{s['tool']}` {s['args']}")
                else:
                    icon = "✔️" if s.get("status") != "error" else "❌"
                    st.caption(f"{icon} {s['preview'][:200]}")
            if result.get("latency_ms"):
                st.caption(f"{result['latency_ms'] / 1000:.1f}s")


st.title("📊 Filings Analyst")
st.caption("Ask about 2023 annual reports (10-K) of 69 US companies. Answers cite their sources. "
           "Information only, not investment advice.")

try:
    service = load_service()
except AnalystError as exc:
    st.error(exc.user_message)
    st.code("cp .env.example .env   # then add e.g. GROQ_API_KEY=...", language="bash")
    st.stop()

if "thread_id" not in st.session_state:
    st.session_state.thread_id = uuid.uuid4().hex
    st.session_state.history = []

with st.sidebar:
    st.subheader("Settings")
    st.write(f"Model: `{service.settings.llm_model}`")
    st.write(f"Tools: {', '.join(t.name for t in service.tools)}")
    if st.button("New conversation"):
        st.session_state.thread_id = uuid.uuid4().hex
        st.session_state.history = []
        st.rerun()
    with st.expander("Companies covered"):
        st.write(", ".join(service.kb.tickers))

for turn in st.session_state.history:
    with st.chat_message(turn["role"]):
        st.markdown(turn["content"])
        if turn["role"] == "assistant":
            render_details(turn["result"])

question = st.chat_input("Ask about a company's annual report...")
if not st.session_state.history and not question:
    cols = st.columns(2)
    for i, ex in enumerate(EXAMPLES):
        if cols[i % 2].button(ex, use_container_width=True):
            question = ex

if question:
    st.session_state.history.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)
    with st.chat_message("assistant"):
        with st.status("Planning, searching filings, checking facts...") as status:
            try:
                result = service.ask(question, st.session_state.thread_id).to_dict()
                status.update(label="Done", state="complete")
            except AnalystError as exc:
                result = {"answer": exc.user_message, "error": exc.to_dict()}
                status.update(label="Failed", state="error")
        st.markdown(result["answer"])
        render_details(result)
    st.session_state.history.append({"role": "assistant", "content": result["answer"], "result": result})
