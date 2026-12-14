# Write-up: Talent Market Scout Agent

## Approach

I built the agent the way a request travels through it: first a chat endpoint, then each step of the graph in
order, each with its own prompt and its own tests. The graph has two decision points. After reading the request,
the agent either asks the user to clarify (`interrupt()`, resumed with `Command(resume=...)`), or plans the
search. After fetching postings, it either has enough to analyse or widens the search and fetches again, at most
twice. A checkpointer keeps each chat's state between messages, so a paused run can be picked up again.

The rule I kept throughout: **the LLM handles language, Python handles numbers.** The LLM reads the request, picks
job titles, calls the jobs tool, pulls skills out of job descriptions and writes the brief. Every number (pay
median and range, skill shares, demand, confidence) is calculated in Python and passed to the writer as numbered
facts. The writer has to cite fact ids, and Python drops any insight with a number that isn't in its facts.
In testing this caught the model rounding 634 to "over 600" and 12.5% to "13%".

## Key decisions

- **Confidence comes from sample size, not from the LLM.** 30+ data points is high, 10-29 medium, under 10 low.
  There's no industry standard, so I used the common statistical rule of thumb: at 30 a percentage is accurate to
  about ±18 points, at 10 only about ±31. Confidence is per insight, so pay based on 3 salaries is low even when
  50 postings were analysed.
- **Widening changes pay as little as possible.** First the same job under other names and a longer time window,
  then cities of the same tier in the same country (for India, the government's HRA classification). I never
  generalise the title, because an ML engineer and a frontend developer are both "software engineers" but are paid
  very differently, and I never change country, because that would mix currencies.
- **Asking has limits.** Small talk gets a fixed reply without a search. Unclear requests get at most two rounds
  of questions; after that the agent continues with stated assumptions, or stops politely if it still has no role
  or country, instead of searching for nothing.

## What live data taught me

The first live run looked fine in code but wasn't: 36 of 50 "Data Analyst" results were other jobs (data
engineers, product managers), because Adzuna matches words in descriptions too. My relevance filter removed them,
but then the agent had to widen twice and used 7 API calls. Switching to Adzuna's title-only search brought that
to 0 other jobs in 1 call. Responses are cached for 24 hours, since postings change daily. Testing the web page
also showed a run with zero relevant postings still claiming "strong demand" from Adzuna's total count; now no
postings means no demand claims.

## Limitations and what's next

- Adzuna only returns ~500 characters of each description, so skill data is thin, and few postings show a
  salary. The brief says this rather than guessing. A second source (e.g. JSearch) would help, but needs matching
  of the same job across sites so it isn't counted twice.
- State is in memory. Next: a database checkpointer so chats survive a restart, and a LangGraph Store to remember
  preferences such as currency.
- Model choice is by task today (smaller model for skill extraction). Next: route by query difficulty, so simple
  requests go to a cheaper model.
- A second pause to let the user approve the search plan, and a deployed link.
