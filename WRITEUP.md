# Write-up: Talent Market Scout Agent

## Architecture

The agent is a LangGraph StateGraph with a typed state (`ScoutState`). Each node reads the state and returns only
the fields it changes; lists such as questions asked, assumptions and errors use a reducer so nodes add to them
instead of overwriting. The flow is intake, assess the request, plan the search, fetch postings with a `@tool`
bound to the model, read skills in parallel batches of 10 (Send API), compute stats, write the brief.

There are two routing decisions, both conditional edges. Is the request clear? If not, ask the user. Are there at
least 30 relevant postings? If not, widen and fetch again, at most twice: first other names for the same job and a
longer date range, then same-tier cities in the same country. I never generalise the title or change country,
because that would mix pay for different jobs or currencies.

The rule throughout: the LLM handles language, Python handles numbers. Python calculates every count, median and
share and passes them to the writer as numbered facts. The writer (a Pydantic model) must cite them, and Python
drops any finding with a number that isn't in its facts. Confidence comes from sample size (30+ high, 10 to 29
medium, under 10 low), and the outlook label comes from a fixed rule, because the LLM gave different labels for the
same data.

## Human-in-the-loop

`assess_request` asks the LLM whether the request is clear. If not, `ask_user` calls `interrupt()` with 1 to 3
questions ("Engineer" could be software or civil; "Texas" is a whole state). The checkpointer saves the state
under the session's thread id. When the user answers, the runner calls the graph with `Command(resume=answers)` on
the same thread, and the answers are checked again. After two rounds the agent goes ahead with stated assumptions,
or stops politely if it still has no role or country. If the user asks a question instead of answering, it answers
and asks again without using up a round. The questions and answers are listed in the brief's run notes.

## Failure modes (what it gets wrong)

- Pay comes only from postings that show a salary, often 10 or fewer in India, so the band can be wide. It is not
  split by experience, because Adzuna has no experience field, so it mixes junior and senior roles. Impossible
  values (one posting said INR 100 a year) are left out and listed.
- Adzuna returns only about 500 characters of each description, so skill shares are low, and they can change a
  little between runs because an LLM reads them.
- Early live runs taught me a lot: 36 of 50 "Data Analyst" results were other jobs until I switched to title-only
  search, and a run with zero relevant postings still claimed strong demand until no postings meant no claims.
- The free Groq tier allows about 200k tokens per model per day, and testing used it up in an hour. Runs now use low
  reasoning effort, capped answers and a skill cache per posting, so a fresh search costs about 13k tokens. When the
  LLM fails anyway, it retries, switches to a backup model, and at worst the brief lists the facts directly.

