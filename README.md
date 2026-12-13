# Talent Market Scout

A human-in-the-loop agent, built with **LangGraph** and **LangChain**, that turns a hiring request
("Data Analyst, Bangalore") into an evidence-backed talent-market brief. The brief covers how many jobs
are open, what they pay, which skills employers want, and how hard the role will be to fill.
**Every number in the brief is computed in code from real postings, and each insight carries
the IDs of the postings behind it.**

**Live demo:** https://joveo-talent-scout.streamlit.app (open, no login: try "Data Analyst, Bangalore" or the ambiguous "Engineer, Texas")

```
"Engineer, Texas"  ──►  🤖 "Which kind of engineer? All of Texas or one city?"  ──►  you answer
      ──►  agent searches the Adzuna jobs API (tool calls), de-duplicates, broadens if thin
      ──►  LLM reads postings in parallel batches  ──►  code computes pay / demand / skills
      ──►  validated brief (JSON + Markdown): summary, insights + confidence, recommendations, outlook, run notes
```

## How it works

The full generated graph is in [docs/graph.mmd](docs/graph.mmd).

```mermaid
flowchart TD
    S([START]) --> intake
    intake --> assess_clarity{assess_clarity}
    assess_clarity -- unclear --> ask_user[["ask_user ⏸ interrupt()"]]
    ask_user -- "Command(resume=answers)" --> intake
    assess_clarity -- "2 rounds used" --> proceed_with_assumptions --> plan_search
    assess_clarity -- clear --> plan_search
    assess_clarity -- "unsupported market" --> cannot_search --> render
    plan_search -- "review on" --> review_plan[["review_plan ⏸ interrupt()"]] --> fetch_agent
    plan_search -- auto-approve --> fetch_agent
    fetch_agent -- tool calls --> tools[ToolNode: search_jobs] --> fetch_agent
    fetch_agent -- done --> collect{collect}
    collect -- "too few & retries < 2" --> broaden --> fetch_agent
    collect -- "enough, or retries used: Send × N" --> analyze_batch --> aggregate
    aggregate --> write_brief --> validate_brief{validate_brief}
    validate_brief -- "errors & attempts < 2" --> write_brief
    validate_brief -- ok --> render --> E([END])
```

| Node | What it does | LLM? |
|---|---|---|
| `intake` | Parses free text into a typed `HiringRequest`; applies saved preferences from the Store | primary |
| `assess_clarity` | **Decision 1.** Rule checks (one-word roles, US states, missing fields) + an LLM judge | primary |
| `ask_user` | **Pause.** `interrupt()` with 1–3 questions; resumed by `Command(resume=...)` | no |
| `proceed_with_assumptions` | After 2 vague rounds, continue and log assumptions | no |
| `plan_search` | Title variants, location, date range, area filter | primary |
| `review_plan` | Optional **second pause**: approve or edit the plan | no |
| `fetch_agent` ⇄ `tools` | **Tool calling.** Model decides which `search_jobs` calls to make (titles, pages, title-only) | primary |
| `collect` | Pulls postings from tool artifacts, de-dupes, filters by location, classifies titles | extraction |
| `broaden` | **Decision 2.** Deterministic widening ladder (dates, then titles, then location), max 2 | no |
| `analyze_batch` × N | Parallel `Send` fan-out: relevance, skills, pay phrases, themes per posting | extraction |
| `aggregate` | **Pure Python:** salary median/IQR, disclosure share, recency, employers; skill shares from market-wide Adzuna full-text counts | no* |
| `write_brief` | Prose only, citing pre-computed `stat_ref`s | primary |
| `validate_brief` | **Decision 3.** Every insight must cite a real stat; every number must match one | no |
| `render` | `brief.json`, `brief.md`, `transcript.md`, `postings.jsonl` (audit trail) | no |

LLM column: **primary** = judgement model (default OpenAI `gpt-5.4-mini`), **extraction** = cheap bulk model (default `gpt-5.4-nano`).
The provider is pluggable: OpenAI, Anthropic Claude or Google Gemini, picked from whichever key is in `.env`.

\* small optional LLM calls to merge skill-name spellings and theme labels and to propose candidate skills; all counting is done in code or by Adzuna.

### Design decisions
1. **The LLM reads text and code does the maths.** The LLM extracts per-posting facts. Python computes every
   statistic. The brief writer may only quote numbers from those statistics, and a validator rejects any
   number it can't match. Confidence tags and salary bands are set by code, never by the model.
2. **Postings never pass through the LLM on their way into state.** `search_jobs` uses
   `response_format="content_and_artifact"`. The model sees a 1-line summary, and the full postings travel in
   `ToolMessage.artifact` straight into graph state.
3. **The pause node has no side effects.** On resume LangGraph re-runs the interrupted node from the
   top, so the LLM clarity call lives in `assess_clarity` and `ask_user` only interrupts. The questions
   answered are exactly the ones shown, and no tokens are spent twice.
4. **De-duplication is a state reducer** (`merge_postings`), so it applies on every write, including retries.
5. **Broadening is a fixed ladder**, so the agent behaves predictably and each step is logged.
   The model still picks the extra title synonyms.

## Setup

Python 3.11+.

```powershell
git clone https://github.com/vishalyl/talent-market-scout.git
cd talent-market-scout
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -e ".[ui,dev]"
copy .env.example .env          # macOS/Linux: cp .env.example .env
```

Fill in `.env`:
- **One** LLM key: `OPENAI_API_KEY` (platform.openai.com), `ANTHROPIC_API_KEY` (platform.claude.com) or `GOOGLE_API_KEY` (aistudio.google.com, free tier). The provider is detected from whichever key is set; models default per provider (see `config.py`) and can be overridden with `PRIMARY_MODEL` / `EXTRACTION_MODEL`.
- `ADZUNA_APP_ID` and `ADZUNA_APP_KEY`: free key at developer.adzuna.com.
- Optional: `LANGSMITH_TRACING=true` + `LANGSMITH_API_KEY` to trace every run.

## Run

```powershell
# CLI: answers questions in the terminal
scout "Data Analyst, Bangalore"
scout "Engineer, Texas"
scout "Engineer, Texas" --review-plan                       # also pause to approve/edit the search plan
scout "Engineer, Texas" --answers "Software" "All of Texas"  # non-interactive

# Web UI (pauses survive a restart: the thread id is in the URL)
streamlit run app/streamlit_app.py

# LangGraph Studio: visual graph, step-through, state inspection
pip install "langgraph-cli[inmem]"; langgraph dev

# Tests (no keys or network needed: fake LLM + fake jobs API)
pytest

# Regenerate the sample runs (real APIs)
python scripts/make_samples.py
```

Outputs go to `runs/<timestamp>_<role-location>/`: `brief.json`, `brief.md`, `transcript.md` and `postings.jsonl`.
Every `evidence_ids` value in the brief is a line in `postings.jsonl`.

## Deploy (Streamlit Community Cloud)

1. On share.streamlit.io choose this repo, branch `main`, main file `app/streamlit_app.py`, Python 3.12+.
2. Under Advanced settings, Secrets, add the same keys as `.env` (TOML, e.g. `OPENAI_API_KEY = "..."`).
   The app copies `st.secrets` into the environment before loading its config.

`requirements.txt` installs the package itself (`.[ui]`), so the cloud uses the same dependencies as `pyproject.toml`.
Checkpoints and the preference Store use SQLite under `.cache/`, which is ephemeral on Community Cloud (fine for a demo).

## Samples

`samples/01_data_analyst_bangalore/` is a clear request that goes straight through.
`samples/02_engineer_texas/` is an ambiguous request that triggers the clarifying pause; its questions and answers are in `transcript.md`.

## Confidence and outlook rules

| Tag | Rule (n = postings behind the insight) |
|---|---|
| High | n ≥ 30 and consistent evidence |
| Medium | 10 ≤ n < 30, or mixed evidence (pay IQR/median > 0.6, mostly converted hourly/monthly pay, skill in < 15% of postings, or a broadened search) |
| Low | n < 10 (directional only) |

With fewer than 10 postings, one posting moves a share by 10+ points. At 30+, the 95% margin on a share is about ±18 points or less.
The **hiring outlook** starts from a transparent rule-based score: demand volume, number of employers, freshness,
share of postings open more than 30 days, and agency share. The LLM may adjust it with a stated reason, and the brief shows both verdicts and the signals.

## Edge cases handled

| Case | Behaviour |
|---|---|
| More than 200 postings | Batches of 40 analysed in parallel (`Send`); cap of 400 analysed, noted in the brief |
| Niche role / small town | Broadens twice (90 days + synonyms, then parent region / country + remote), then continues with Low-confidence insights |
| No postings at all | An "insufficient data" brief with run notes instead of a crash |
| Vague request or vague answers | Up to 2 clarification rounds, then proceeds on logged assumptions |
| Hourly vs annual vs monthly, LPA, no salary | Period detection, annualisation and outlier trimming; Adzuna salary *estimates* excluded; no band if fewer than 5 salaries |
| Adzuna 429 / 5xx / timeout | Retries with backoff and `Retry-After`, then an `ERROR` tool result the agent adapts to; disk cache saves quota |
| LLM malformed output / outage | Native structured output, one retry with the error fed back, fallback model, rule-based fallbacks per node |
| Unsupported country | A clear message listing the markets Adzuna covers |

## Project layout

```
src/scout/
  graph.py        nodes, edges, checkpointer, store
  state.py        ScoutState (typed, with reducers)
  schemas.py      every Pydantic model
  prompts.py      every prompt
  llm.py          model factory, structured output, retry + fallback
  tools/adzuna.py HTTP client (retry, cache) + @tool search_jobs
  nodes/          intake, plan, fetch, analyze, brief, finish
  analysis/       salary, skills, dedupe, confidence, outlook (pure Python, unit tested)
  render_md.py    JSON -> Markdown (template, no LLM)
app/streamlit_app.py   web UI
evals/                 clarity + extraction evals against hand labels
tests/                 85 tests; fake LLM + fake API
```

## Known limitations
- **Demand-side data only.** Postings show employer demand, not candidate supply, so "Hard to fill" is a proxy.
- **Adzuna descriptions are ~500-character snippets**, so skill demand is measured market-wide instead: one Adzuna count
  query per candidate skill (title = role AND full text contains the skill) over all postings with that title. The LLM only
  proposes candidates; a skill nobody proposed is not measured.
- **Pay coverage varies by market.** Many postings (especially in India) don't state pay, and Adzuna's estimated
  salaries are deliberately excluded.
- **Period detection is heuristic** when the text doesn't say "per hour" or "per month".
- **Adzuna covers 19 countries**, and its free tier is rate-limited (responses are cached for 24h).
- **The relevance verdict is an LLM judgement**, so borderline titles can go either way. The "enough postings?" check uses
  title-level relevance, while the final count uses posting-level relevance.
- **No FX conversion.** If a user asks for another currency, pay is reported in the market's currency with a note.
- **The CLI checkpointer and store are in memory** (use `--persistent` or the UI for SQLite).
