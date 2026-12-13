# Talent Market Scout: Write-up

## Architecture
The agent is one explicit LangGraph `StateGraph` of 16 small nodes with **three routing decisions as conditional edges**:
*request clear?* (`route_clarity`), *enough postings?* (`route_enough`) and *brief valid?* (`route_validation`).

**State** (`ScoutState`, a `TypedDict`) is grouped by stage: input, clarification, search, analysis and output. Reducers do
real work. `postings` uses a custom `merge_postings` reducer, so de-duplication happens on every write, including retries.
`batch_results` uses `operator.add`, so parallel `Send` branches can all append. `messages` uses `add_messages` for the
tool-calling loop. `stats` is the single source of truth for every number.

The central decision is **"the LLM reads text and code does the maths."** The model extracts per-posting facts (relevance,
skills, pay phrases, themes) in parallel batches, the *map* step. Python computes the medians, IQRs, shares, recency and
counts, the *reduce* step. The writer only gets a table of named stats (`salary.median`, `skills:SQL`, …), must cite one
per insight, and a validator rejects any number in the prose that doesn't match a computed value. Confidence tags, evidence
counts, evidence posting IDs and the salary band are filled in by code, so the model cannot invent a count.

A second choice keeps raw data away from the model. The `search_jobs` tool returns `content_and_artifact`, so the LLM sees
"50 postings, sample titles…" while the full postings go straight into state. The fetch step is a real ReAct loop: the model
chooses titles, pages and `title_only`, with a hard cap on tool calls. Broadening is a deterministic ladder because it should
be predictable and explainable.

Models: OpenAI `gpt-5.4-mini` for judgement (clarity, planning, the fetch agent, the brief) and `gpt-5.4-nano` for high-volume extraction, behind a small provider layer (`llm.py`) that also supports Claude and Gemini. Structured output goes through Pydantic; a lenient base model coerces real-world LLM sloppiness (null lists, near-miss enum values) instead of failing whole batches.

## Human-in-the-loop
**Pause 1 (clarification).** `assess_clarity` combines deterministic rules (one-word roles like "Engineer", US states,
"remote", missing fields) with an LLM judge. If the request is unclear, `ask_user` calls `interrupt({...questions})`. The
graph checkpoints and stops. The caller resumes with `Command(resume={question: answer})` **on the same `thread_id`**, and the
answers are appended to the request, which loops back through `intake` to be re-parsed. `ask_user` deliberately contains no
LLM call, because LangGraph re-executes the interrupted node from its first line on resume. Vague answers ("idk") get at most one more
round. After 2 rounds the graph proceeds on stated assumptions, which are recorded in the brief's run notes.
**Pause 2 (optional).** `review_plan` lets the user approve or edit the search plan before any API call.
**Persistence.** The CLI uses `InMemorySaver`. The web UI uses `SqliteSaver` and puts the thread id in the URL, so a run paused in
one process can be resumed after a restart. I tested this by pausing in one process and resuming in another.
**Long-term memory.** A LangGraph `Store` saves a currency the user states and applies it on their next run.

## Failure modes (honest)
- **Skills: snippets lie, so I count market-wide.** Adzuna returns only ~500-character snippets, mostly company boilerplate:
  extracted from snippets, SQL appeared in 2 of 41 Data Analyst postings. Adzuna's *search* runs over the full text, so the
  agent now asks it directly: one count query per skill (title matches the role AND full text contains the skill) divided by
  all postings with that title. SQL is now 48% of 63, Power BI 35%, Python 33%. The LLM only *proposes* candidate skills
  (and filters snippet noise such as "Pension"); every count comes from Adzuna. Limits: a skill nobody proposed isn't
  measured, and a phrase can match in a non-requirement context ("no Java needed").
- **Salary coverage is uneven.** Many postings, especially in India, state no pay, and I exclude Adzuna's own estimates, so the band
  can rest on few points. When the text doesn't state a period, I infer it from magnitude, which can misclassify (e.g. a
  monthly figure that looks like a low annual one).
- **The outlook is a demand-side proxy.** There is no candidate-supply data. "Hard to fill" really means "high, fresh, long-open, agency-heavy demand."
- **Relevance is an LLM call.** Borderline titles (BI Developer vs Data Analyst) can flip between runs. In live runs the cheap
  bulk extractor even rejected postings titled exactly "Data Analyst", so the title classifier now decides clear titles and
  the extractor only rules on borderline ones.
- **Sampling bias from title variants.** The sample is whatever the planned titles return. If the planner adds "Full Stack
  Developer" for a Software Engineer request, that title can become the most common, and the recommended title follows the data.
- **Location matching relies on Adzuna's `location.area`.** Inconsistent area data can drop or keep the wrong postings.
- **The number validator** uses tolerances and ignores numbers ≤ 10, so a wrong small number could slip through. In the other
  direction it can be strict, and drop a correct insight phrased with unusual rounding.
- **Evaluation coverage.** The clarity eval scores 12/12 on live OpenAI calls (it asks about "Engineer, Texas", "Analyst,
  London", "Designer"; it does not ask about "Civil Engineer, Pune"), but 12 cases is indicative, not statistically strong.

**Bugs that only real data exposed** (fixed, each with a regression test or guard): Adzuna's `what_exclude` matches whole
descriptions, so excluding "business" removed nearly every Data Analyst posting (212 down to 6); exclusions now apply to titles only.
Keyword search returns mostly other jobs, so the agent now searches title-first. `sort_by=date` made page 1 the newest postings
only, inflating "posted in the last 7 days" to 94% (49% after the fix). And Adzuna's salary *estimates*, shown to the extractor,
were copied back as "stated pay", inflating Texas pay disclosure from 25% to 93%. Estimates are now hidden, and a pay phrase
counts only if it appears verbatim in the posting.

## What's next
Skill co-occurrence (which skills appear together) via combined count queries; time trends via Adzuna's
`/history` endpoint; a larger hand-labelled eval set and prompt hill-climbing on it; FX conversion with dated rates;
supply-side signals (e.g. profile counts) for a real outlook; and a Postgres checkpointer/store plus LangSmith dashboards for deployment.
