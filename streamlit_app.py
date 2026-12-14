"""Chat page for the Talent Market Scout. It only talks to our FastAPI /chat endpoint.

Run (two terminals):
  .venv\\Scripts\\python -m uvicorn main:app --port 8000
  .venv\\Scripts\\python -m streamlit run streamlit_app.py
"""

import json
import os

import httpx
import streamlit as st

API_URL = os.getenv("API_URL", "http://127.0.0.1:8000")
EXAMPLES = ["Data Analyst in Bangalore", "Engineer, Texas", "Senior ML Engineer in London, remote"]

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")


# ---------------- state that survives Streamlit's reruns ----------------

if "messages" not in st.session_state:
    st.session_state.messages = []  # every chat message, so you can scroll back up
if "api" not in st.session_state:
    # one HTTP client per browser tab: it keeps the session cookie, like a browser does
    st.session_state.api = httpx.Client(base_url=API_URL, timeout=300)


def send_to_agent(text):
    """Call /chat and turn the answer into a chat message."""
    try:
        response = st.session_state.api.post("/chat", json={"message": text})
    except httpx.HTTPError:
        return {"role": "assistant", "content": (
            f"I can't reach the API at {API_URL}. Start it with:\n\n"
            "`.venv\\Scripts\\python -m uvicorn main:app --port 8000`"
        )}

    if response.status_code == 422:
        return {"role": "assistant", "content": "Please write a message between 2 and 500 characters."}
    if response.status_code != 200:
        return {"role": "assistant", "content": f"Something went wrong on the server ({response.status_code}). Please try again."}

    body = response.json()
    return {"role": "assistant", "content": body["reply"], "status": body["status"], "result": body.get("result")}


def smaller_headings(markdown):
    """The brief's # and ## headings are too big inside a chat bubble; show them 2 levels smaller."""
    lines = []
    for line in markdown.splitlines():
        if line.startswith("#"):
            line = "##" + line
        lines.append(line)
    return "\n".join(lines)


def show_downloads(message, index):
    """Download buttons and details under a finished brief."""
    brief = message["result"]["brief"]
    name = f"brief_{brief['role']}_{brief['location']}".replace(" ", "_").replace(",", "").lower()
    left, right = st.columns(2)
    left.download_button("Download brief (.md)", message["content"], file_name=f"{name}.md", key=f"md{index}")
    right.download_button("Download data (.json)", json.dumps(message["result"], indent=2),
                          file_name=f"{name}.json", key=f"json{index}")
    with st.expander("Show details (search plan, postings found, run log)"):
        details = {k: v for k, v in message["result"].items() if k not in ("brief", "analysis")}
        st.json(details)


# ---------------- page ----------------

with st.sidebar:
    st.header("Talent Market Scout")
    st.write("Ask about a role and a location. I read real job postings and write a short market brief: "
             "open roles, pay, top skills and hiring outlook.")
    st.caption("Try: " + " · ".join(f"*{e}*" for e in EXAMPLES))
    if st.button("New chat", use_container_width=True):
        try:
            st.session_state.api.post("/chat/reset")
        except httpx.HTTPError:
            pass  # the API being down shouldn't stop us clearing the page
        st.session_state.messages = []
        st.rerun()

st.title("🔎 Talent Market Scout")

if not st.session_state.messages:
    st.info("Hi! Tell me a role and a location, for example: **Data Analyst in Bangalore**.")

for i, message in enumerate(st.session_state.messages):
    with st.chat_message(message["role"]):
        if message.get("status") == "completed" and message.get("result"):
            st.markdown(smaller_headings(message["content"]))
            show_downloads(message, i)  # the downloaded .md keeps the normal headings
        else:
            st.markdown(message["content"])

text = st.chat_input("e.g. Data Analyst in Bangalore")
if text:
    st.session_state.messages.append({"role": "user", "content": text})
    with st.chat_message("user"):
        st.markdown(text)
    with st.chat_message("assistant"):
        with st.spinner("Working on it... a full search takes about a minute."):
            answer = send_to_agent(text)
    st.session_state.messages.append(answer)
    st.rerun()  # redraw so the new answer shows with its download buttons
