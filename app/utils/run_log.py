"""Writes a readable log file for each run: every step, every prompt and answer, every search.

One file per run, in the logs folder. If the run pauses to ask the user something, the answer and the
rest of the run are added to the same file, so you can read the whole conversation top to bottom.

It works as a LangChain callback. We pass it to graph.invoke once, and LangGraph hands it down to
every node, every LLM call and every tool call, so the nodes themselves don't need any logging code.
"""

import json
import threading
from datetime import datetime
from pathlib import Path

from langchain_core.callbacks import BaseCallbackHandler
from pydantic import BaseModel

from app import config

MAX_TEXT = 4000  # long values are cut so the log stays readable


def log_path(thread_id):
    """The log file for this run. A resumed run finds the file it started."""
    folder = Path(config.LOG_DIR)
    folder.mkdir(parents=True, exist_ok=True)
    existing = sorted(folder.glob(f"*_{thread_id[:8]}.log"))
    if existing:
        return existing[0]
    started = datetime.now().strftime("%Y-%m-%d_%H%M%S")
    return folder / f"{started}_{thread_id[:8]}.log"


def to_plain(value):
    """Turn Pydantic objects into dicts, and shorten long lists, so they print nicely."""
    if isinstance(value, BaseModel):
        return to_plain(value.model_dump())
    if isinstance(value, dict):
        return {k: to_plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        items = [to_plain(v) for v in value[:3]]
        if len(value) > 3:
            items.append(f"... and {len(value) - 3} more (total {len(value)})")
        return items
    return value


def pretty(value):
    if isinstance(value, str):
        text = value
    else:
        text = json.dumps(to_plain(value), indent=2, default=str, ensure_ascii=False)
    if len(text) > MAX_TEXT:
        text = text[:MAX_TEXT] + f"\n... (cut, {len(text)} characters in total)"
    return text


class RunLogger(BaseCallbackHandler):
    def __init__(self, thread_id):
        self.path = log_path(thread_id)
        self.lock = threading.Lock()  # skill batches run in parallel and write at the same time
        self.steps = {}  # run id of a node or LLM call, mapped to the node it belongs to

    def write(self, title, body=""):
        time = datetime.now().strftime("%H:%M:%S")
        with self.lock, open(self.path, "a", encoding="utf-8") as f:
            f.write(f"\n[{time}] {title}\n")
            if body:
                for line in pretty(body).splitlines():
                    f.write(f"    {line}\n")

    # Things the runner writes itself

    def user_message(self, text, resuming):
        if resuming:
            self.write("USER ANSWERED (the paused run continues)", text)
        else:
            self.write("=" * 70)
            self.write("NEW RUN, USER ASKED", text)

    def finished(self, status, reply, tokens=""):
        self.write(f"RUN ENDED WITH STATUS: {status}", reply)
        if tokens:
            self.write(f"TOKENS USED: {tokens}")

    # Graph nodes

    def on_chain_start(self, serialized, inputs, *, run_id, metadata=None, **kwargs):
        node = (metadata or {}).get("langgraph_node")
        name = kwargs.get("name") or (serialized or {}).get("name")
        # LangGraph also runs small internal steps; we only log the real nodes of our graph
        if node and name == node and run_id not in self.steps:
            self.steps[run_id] = node
            if node == "extract_skills" and isinstance(inputs, dict) and "skill_batch" in inputs:
                self.write(f"STEP {node} started with a batch of {len(inputs['skill_batch'])} postings")
            else:
                self.write(f"STEP {node} started")

    def on_chain_end(self, outputs, *, run_id, **kwargs):
        node = self.steps.pop(run_id, None)
        if node:
            self.write(f"STEP {node} finished, it updated the state with:", outputs)

    def on_chain_error(self, error, *, run_id, **kwargs):
        node = self.steps.pop(run_id, None)
        if not node:
            return
        if type(error).__name__ == "GraphInterrupt":
            self.write(f"STEP {node} PAUSED the run to wait for the user's answer")
        else:
            self.write(f"STEP {node} FAILED", f"{type(error).__name__}: {error}")

    # LLM calls

    def on_chat_model_start(self, serialized, messages, *, run_id, metadata=None, **kwargs):
        node = (metadata or {}).get("langgraph_node", "?")
        model = (metadata or {}).get("ls_model_name", "")
        self.steps[run_id] = node
        prompt = []
        for message in messages[0]:
            prompt.append(f"--- {message.type} ---\n{message.content}")
        self.write(f"LLM CALL from {node} ({model}), prompt:", "\n".join(prompt))

    def on_llm_end(self, response, *, run_id, **kwargs):
        node = self.steps.pop(run_id, "?")
        message = getattr(response.generations[0][0], "message", None)
        if message is None:
            self.write(f"LLM ANSWER to {node}", response.generations[0][0].text)
            return
        answer = {}
        if message.content:
            answer["text"] = message.content
        if getattr(message, "tool_calls", None):
            answer["tool_calls"] = [{"name": c["name"], "args": c["args"]} for c in message.tool_calls]
        usage = getattr(message, "usage_metadata", None) or {}
        tokens = f" ({usage.get('total_tokens', 0)} tokens)" if usage else ""
        self.write(f"LLM ANSWER to {node}{tokens}", answer or "(empty)")

    def on_llm_error(self, error, *, run_id, **kwargs):
        node = self.steps.pop(run_id, "?")
        self.write(f"LLM CALL from {node} FAILED", f"{type(error).__name__}: {error}")

    # Tool calls (the job search)

    def on_tool_start(self, serialized, input_str, *, run_id, inputs=None, **kwargs):
        self.write("TOOL search_jobs called with", inputs or input_str)

    def on_tool_end(self, output, *, run_id, **kwargs):
        text = getattr(output, "content", output)
        self.write("TOOL search_jobs returned", text)

    def on_tool_error(self, error, *, run_id, **kwargs):
        self.write("TOOL search_jobs FAILED", f"{type(error).__name__}: {error}")
