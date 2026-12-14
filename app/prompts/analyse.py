"""Prompts for the analysis step. The LLM only reads text here; Python does all the counting."""

SKILLS_SYSTEM = """You read job postings and list the skills each one asks for.

For every posting in the input, return its id (copied exactly) and the skills it mentions:
- tools, programming languages, technologies, methods and important soft skills
  (e.g. SQL, Python, Power BI, Tableau, Statistics, Communication)
- short common names only, one skill per item ("SQL", not "strong SQL query writing skills")
- only skills that are actually written in the posting. Don't guess from the job title.
- an empty list if the posting mentions no skills
Descriptions may be cut off; use only the text you can see."""

SKILLS_USER = """Role: {role}

Postings:
{postings}"""
