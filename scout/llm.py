from langchain_groq import ChatGroq

from scout import config


def get_llm(model_name):
    # temperature=0 so we get the same kind of answer every run
    # max_retries: Groq client retries automatically on rate limits (429) and server errors
    return ChatGroq(model=model_name, temperature=0, max_retries=3, timeout=60)


def get_structured_llm(schema):
    """LLM that returns a filled Pydantic object instead of free text.

    If the main model fails twice (bad output or API error), we try the smaller backup model.
    If that also fails, the error goes back to the node, which handles it.
    """
    main = get_llm(config.PRIMARY_MODEL).with_structured_output(schema)
    backup = get_llm(config.FALLBACK_MODEL).with_structured_output(schema)
    return main.with_retry(stop_after_attempt=2).with_fallbacks(
        [backup.with_retry(stop_after_attempt=2)]
    )
