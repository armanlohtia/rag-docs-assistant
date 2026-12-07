"""
Streamlit UI for the RAG Docs Assistant.
Run: streamlit run ui/app.py
Requires the FastAPI service to be running on http://127.0.0.1:8000
"""
import os

import requests
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")

st.set_page_config(page_title="RAG Docs Assistant", page_icon="📚", layout="centered")

st.title("📚 RAG Docs Assistant")
st.caption(
    "Ask questions about FastAPI's documentation. "
    "Answers cite their source files; if the docs don't cover it, "
    "the assistant says so instead of guessing."
)

# Session state so answers persist across reruns
if "history" not in st.session_state:
    st.session_state.history = []

with st.form("query_form", clear_on_submit=False):
    question = st.text_input(
        "Your question",
        placeholder="e.g. How do I define a path parameter in FastAPI?",
    )
    submitted = st.form_submit_button("Ask")

if submitted and question.strip():
    with st.spinner("Retrieving and generating answer..."):
        try:
            resp = requests.post(
                f"{API_URL}/query",
                json={"question": question},
                timeout=60,
            )
            resp.raise_for_status()
            data = resp.json()
            st.session_state.history.insert(
                0,
                {
                    "question": question,
                    "answer": data["answer"],
                    "sources": data["sources"],
                },
            )
        except requests.exceptions.ConnectionError:
            st.error(
                "Cannot reach the API. Is `uvicorn app.main:app --reload --port 8000` running?"
            )
        except requests.exceptions.HTTPError as e:
            st.error(f"API error {e.response.status_code}: {e.response.text}")
        except Exception as e: # noqa: BLE001
            st.error(f"Unexpected error: {e}")

# Render history, newest first
for entry in st.session_state.history:
    st.markdown("---")
    st.markdown(f"**Q:** {entry['question']}")
    st.markdown(f"**A:** {entry['answer']}")
    if entry["sources"]:
        st.caption("Sources: " + ", ".join(f"`{s}`" for s in entry["sources"]))

# Sidebar: helpful debug panel
with st.sidebar:
    st.header("About")
    st.markdown(
        "This app answers questions using only the FastAPI docs "
        "ingested on Day 1 — 48 chunks embedded with `all-MiniLM-L6-v2` "
        "and stored in ChromaDB."
    )
    st.markdown(f"**API endpoint:** `{API_URL}`")
    if st.button("Clear history"):
        st.session_state.history = []
        st.rerun()