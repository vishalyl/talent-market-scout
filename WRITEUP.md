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

Models: Claude Sonnet 5.5 for judgement (clarity, planning, the fetch agent, the brief) and Haiku 5.5 for high-volume
extraction. Both use native JSON-schema structured output, not forced tool calls, which current models reject.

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
- **Skills are undercounted.** Adzuna returns about 500-character description snippets, so "SQL in 40% of postings" is a lower bound.
- **Salary coverage is uneven.** Many postings, especially in India, state no pay, and I exclude Adzuna's own estimates, so the band
  can rest on few points. When the text doesn't state a period, I infer it from magnitude, which can misclassify (e.g. a
  monthly figure that looks like a low annual one).
- **The outlook is a demand-side proxy.** There is no candidate-supply data. "Hard to fill" really means "high, fresh, long-open, agency-heavy demand."
- **Relevance is an LLM call.** Borderline titles (BI Developer vs Data Analyst) can flip between runs. The "enough?" check uses
  title-level verdicts, while the final count uses posting-level verdicts, so the two numbers can differ.
- **Location matching relies on Adzuna's `location.area`.** Inconsistent area data can drop or keep the wrong postings.
- **The number validator** uses tolerances and ignores numbers ≤ 10, so a wrong small number could slip through. In the other
  direction it can be strict, and drop a correct insight phrased with unusual rounding.
- **Evaluation coverage.** The eval harness exists, but my labelled set is small (12 clarity cases; extraction labels from one run), so the
  accuracy numbers are indicative, not statistically strong.

## What's next
Full descriptions from a second API (e.g. a source with complete text) to fix the skill undercount; time trends via Adzuna's
`/history` endpoint; a larger hand-labelled eval set and prompt hill-climbing on it; FX conversion with dated rates;
supply-side signals (e.g. profile counts) for a real outlook; and a Postgres checkpointer/store plus LangSmith dashboards for deployment.
