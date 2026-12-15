"""Local chat interface for the HR Knowledge Management System."""

import logging

import streamlit as st

from project import config
from project.app.service import answer_question


logger = logging.getLogger(__name__)

st.set_page_config(page_title="HR Knowledge Management System")
st.title("HR Knowledge Management System")

if "selected_role" not in st.session_state:
    st.session_state.selected_role = None

if st.session_state.selected_role is None:
    st.write("Select a role to begin.")
    st.warning(
        "Local testing only: selecting a role does not verify your identity. "
        "Anyone with access can select a privileged role."
    )
    selected_role = st.selectbox("Role", config.ROLES)
    if st.button("Submit"):
        st.session_state.selected_role = selected_role
        st.session_state.messages = []
        st.rerun()
    st.stop()

role = st.session_state.selected_role
st.write("Ask a question about the HR documents.")

with st.sidebar:
    st.header("Settings")
    st.write(f"Session role: {role}")
    st.warning(
        "Local testing only: the session role is not authenticated. "
        "Anyone with access can select a privileged role."
    )
    pipeline = st.selectbox(
        "Search method",
        config.PIPELINES,
        index=config.PIPELINES.index(config.PIPELINE),
        format_func={
            "baseline": "Basic search",
            "hybrid_rerank": "Hybrid search + reranker",
            "agentic": "Agentic search",
        }.get,
    )
    if not config.USE_REAL_LLM:
        st.info("Fake LLM mode is enabled in config.py.")
    if st.button("Change role"):
        st.session_state.selected_role = None
        st.session_state.messages = []
        st.rerun()
    clear = st.button("Clear chat")

if "messages" not in st.session_state or clear:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])
        if message.get("citations"):
            st.caption("Sources: " + ", ".join(message["citations"]))

if question := st.chat_input("Ask an HR question"):
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.write(question)
    with st.chat_message("assistant"):
        try:
            with st.spinner("Looking for an answer..."):
                result = answer_question(question, role, pipeline)
        except Exception:
            logger.exception("Unable to answer the question")
            st.error("Unable to answer the question. Check the terminal for details and try again.")
        else:
            text = result["answer"]
            citations = result["citations"]
            st.write(text)
            if citations:
                st.caption("Sources: " + ", ".join(citations))
            st.session_state.messages.append(
                {"role": "assistant", "content": text, "citations": citations}
            )
