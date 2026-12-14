"""Counts the LLM tokens a run uses, so we know how many searches fit in Groq's daily limit.

Like the run log, it is a LangChain callback: passed to graph.invoke once, it sees every LLM call.
"""

import threading

from langchain_core.callbacks import BaseCallbackHandler


class TokenCounter(BaseCallbackHandler):
    def __init__(self):
        self.lock = threading.Lock()  # skill batches finish at the same time
        self.calls = 0
        self.input_tokens = 0
        self.output_tokens = 0

    @property
    def total(self):
        return self.input_tokens + self.output_tokens

    def on_llm_end(self, response, **kwargs):
        message = getattr(response.generations[0][0], "message", None)
        usage = getattr(message, "usage_metadata", None) or {}
        with self.lock:
            self.calls += 1
            self.input_tokens += usage.get("input_tokens", 0)
            self.output_tokens += usage.get("output_tokens", 0)

    def summary(self):
        return (f"{self.total:,} tokens in {self.calls} LLM calls "
                f"({self.input_tokens:,} in, {self.output_tokens:,} out)")
