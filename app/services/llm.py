from langchain_groq import ChatGroq

from app import config


def get_llm(model_name):
    # temperature=0 so we get the same kind of answer every run
    # max_retries: Groq client retries automatically on rate limits (429) and server errors
    # reasoning_effort: the gpt-oss models "think" in hidden text before answering, and those tokens count
    # towards Groq's daily limit. Our tasks are simple (pick titles, list skills, write a few sentences),
    # so low is enough and makes each run much cheaper and faster.
    return ChatGroq(model=model_name, temperature=0, max_retries=3, timeout=60,
                    reasoning_effort=config.REASONING_EFFORT, max_tokens=config.MAX_ANSWER_TOKENS)


def get_structured_llm(schema):
    """LLM that returns a filled Pydantic object instead of free text.

    If the main model fails 3 times (bad output, API error, or the per-minute rate limit), we try the
    smaller backup model.
    If that also fails, the error goes back to the node, which handles it.
    """
    main = get_llm(config.PRIMARY_MODEL).with_structured_output(schema)
    backup = get_llm(config.FALLBACK_MODEL).with_structured_output(schema)
    return main.with_retry(stop_after_attempt=3).with_fallbacks(
        [backup.with_retry(stop_after_attempt=2)]
    )
