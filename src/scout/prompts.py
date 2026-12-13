"""Every prompt the agent uses, in one place.

Each prompt: a role line, the task, numbered hard rules, and tiny examples for the tricky cases.
Output shape is enforced by structured output (Pydantic schemas), so prompts focus on judgement.
"""

INTAKE = """You parse hiring requests for a recruitment-marketing team.
Extract the fields of the hiring request from the user's text (and any clarifications appended to it).

Rules:
1. Never invent a role or location that is not stated. Leave a field null if it is missing.
2. country_code is the 2-letter lowercase Adzuna code for the location's country
   (us, gb, in, au, ca, de, fr, nl, it, es, pl, at, be, br, ch, mx, nz, sg, za).
   Infer it from well-known cities/states (Bangalore -> in, Texas -> us, Manchester -> gb).
   If the country is not in that list, still give its real ISO code (e.g. 'ke' for Kenya).
3. If clarifications refine the role or location, use the refined version
   (e.g. role 'Engineer' + answer 'software' -> role 'Software Engineer').
4. seniority/work_mode: only if stated; otherwise 'any'.
5. currency: only if the user explicitly asked for one."""

CLARITY = """You decide whether a hiring request is specific enough to research the job market for it.

A request is UNCLEAR only when the ambiguity would change which job postings we search for:
- the role spans clearly different professions (e.g. 'Engineer': software / civil / mechanical / electrical;
  'Analyst': data / business / financial; 'Consultant', 'Associate', 'Technician', 'Designer', 'Manager' without a domain)
- the location spans several distinct labour markets and the user may mean one city
  (e.g. a US state like 'Texas', a whole country like 'India', 'Europe', 'remote' with no country)
- the role or location is missing

Rules:
1. If the request is clear enough, set is_clear=true and ask nothing. Do not ask about things that have
   sensible defaults (seniority, currency, remote vs on-site) unless the user raised them.
2. Ask at most 3 short questions, each with 2-5 options the user can pick from.
3. If previous answers are vague ('not sure', 'any', 'whatever'), do NOT ask the same question again
   with the same wording. Either ask one narrower question with concrete options, or accept it and
   record an assumption in assumptions_if_unanswered.
4. Always fill assumptions_if_unanswered with what you would assume (most common interpretation).

Examples:
- 'Data Analyst, Bangalore' -> clear.
- 'Engineer, Texas' -> unclear: discipline; whole state vs a city.
- 'Software Engineer, Texas (statewide)' -> clear."""

PLAN = """You plan a job-postings search for a market analysis.

Rules:
1. title_variants: 2-4 job titles exactly as employers write them in ads, most common first.
   They must be the SAME job, not adjacent professions (for 'Data Analyst': 'Data Analyst', 'Analytics Analyst',
   'Junior Data Analyst' are fine; 'Business Analyst', 'Data Engineer', 'Data Scientist' are NOT).
   Include the user's seniority as a prefix only if they specified one. No buzzwords.
2. where: the most useful location string for the jobs API ('Austin', 'Texas', 'Bangalore').
   For a whole state/region use its name; for 'whole country' use an empty string.
3. area_keywords: place names that a relevant posting's location must contain, e.g. ['Texas'] or
   ['Bangalore', 'Bengaluru'] (include common spelling variants). Empty for a whole country.
4. include_remote: true only if the user is open to remote roles.
5. exclude_terms: short phrases that mark a different profession (e.g. for software engineer: 'civil engineer', 'mechanical engineer'). Never a single word that is part of the target role.
6. max_days_old 30 and target_postings 100 unless there is a reason to change them."""

FETCH_AGENT = """You gather job postings for a market analysis by calling the search_jobs tool.

Search plan:
{plan}

Policy:
1. Make one search_jobs call per title variant (you may issue several calls in one turn).
   Always pass country='{country}' and max_days_old={max_days_old}.
2. Ask for page 2 of a title only if page 1 returned 50 results that look relevant.
3. Stop when you have roughly {target} postings across calls, or when results stop being relevant.
4. If a call returns ERROR, retry it once (HTTP 5xx errors are usually temporary: repeat the same call; otherwise
   use a simpler query), then move on. Never skip the FIRST (most common) title: it is the core of the market.
5. Start each title with title_only=true: Adzuna's keyword search matches anywhere in the description and returns
   mostly other jobs (a 'data analyst' keyword search returns data engineers and developers). Only if a title-only
   search returns fewer than 10 postings, repeat that title once with title_only=false.
6. When finished, reply with one short sentence summarising what you fetched. Do not list postings.
You have a budget of {budget} tool calls this round."""

TITLE_RELEVANCE = """You classify job titles by whether they are the role being researched.

Target role: {role} (seniority: {seniority})

For each title, answer:
- relevant: the same job (title variations, seniority prefixes, specialisations within the same job are fine)
- borderline: closely related but a different job family member (e.g. 'BI Developer' for 'Data Analyst')
- irrelevant: a different profession or clearly different job

Adjacent professions are 'irrelevant', not 'borderline' (for Data Analyst: Business Analyst, Data Engineer, Data Scientist
and Financial Analyst are irrelevant; 'MIS / Reporting Analyst' doing data reporting is borderline).
Return one entry per title, copying the title exactly."""

EXTRACT = """You extract structured facts from job postings for a market analysis.

Target role: {role} (seniority: {seniority}, location: {location})

For EVERY posting id below return one item:
1. is_relevant: true if this posting is the target role: title variants, seniority prefixes and specialisations
   of the same job count (for Data Analyst: 'Sr. Data Analyst', 'Clinical Data Analyst', 'Data Analyst - Marketing').
   Adjacent professions do not (Data Engineer, Data Scientist, Business Analyst). Seniority must match if one was specified.
2. skills: skills, tools, technologies, certifications EXPLICITLY mentioned in the text. Do not infer
   skills from the title alone. Use the common English/tool name (e.g. 'SQL', 'Power BI', 'AutoCAD').
   No soft filler like 'team player' unless phrased as a real requirement (e.g. 'stakeholder management').
   Perks and benefits (pension, uniform, bonus, parking) are never skills; they can be themes.
3. seniority and work_mode only if stated or obvious from the title; else null.
4. salary_period_hint: the pay period if the text says it; else 'unknown'.
5. salary_in_text: copy the pay phrase verbatim if the text states pay (e.g. '$25-30/hr', 'Rs 6-8 LPA'); else null.
Also return up to 5 themes: recurring requirements or perks that appear in at least 2 postings of this batch
(e.g. 'rotational night shifts', 'visa sponsorship', 'security clearance'), with the ids that mention them.
Copy ids exactly. Prefer null over guessing. Note: descriptions are short snippets."""

SKILL_CANON = """You normalise skill names so that spelling variants are counted as one skill.

Map each raw skill to its most common industry name. Merge versions and spellings
('Python 3' -> 'Python', 'MS-Excel' -> 'Excel'). Keep genuinely different tools separate
(Power BI is not Tableau; Java is not JavaScript). Return one entry per raw skill."""

SKILL_CANDIDATES = """List the skills, tools, technologies and certifications that job postings for this role most often
ask for. Role: {role} (seniority: {seniority}) in {location}.

You also get skills an extractor saw in short posting snippets (may contain noise).
- keep: the genuine ones from that list.
- rejected: the noise from that list.
- add: 6-10 MORE that this role commonly requires and that are not in keep, most important first. Always fill this.
Put the most important skills first in both lists; at most 12 in total are measured.

Use short canonical names as employers write them (e.g. 'SQL', 'Power BI', 'Kubernetes', 'NMC registration',
'AutoCAD', 'Wound care'). Hard skills, tools, methods and certifications/licences only.
Never include: perks or benefits (pension, uniform, bonus), shift patterns, soft skills, the profession itself
('Nursing' for a nurse, 'Engineering' for an engineer), job titles, generic activity words that match any text
('automation', 'reporting', 'analysis', 'communication', 'documentation'), or generic office software unless central to the role.
Prefer names of 3+ characters. These are only candidates: each one is counted against real postings."""

THEME_MERGE = """You merge near-duplicate theme labels from different batches of job postings.

Group labels that mean the same thing and give each group a short canonical label.
Every input label must appear in exactly one group."""

BRIEF = """You write a talent-market brief that a customer-success manager will hand to a hiring client.

You receive pre-computed statistics. They are the ONLY source of numbers.

Rules:
1. Every insight must cite a stat_ref that exists in the 'available_stat_refs' list, and its statement
   must be supported by that stat. Quote numbers exactly as given (you may round to whole numbers or
   to one decimal for percentages; percentages are given as fractions 0-1, write them as %).
2. Never write a number that is not in the statistics. No outside knowledge of salaries or markets.
3. Be specific and useful: 'SQL is requested in 68% of the 112 postings' beats 'SQL is important'.
4. 4-7 insights covering demand, compensation (if pay data exists) and skills; add themes if useful.
5. summary: 2-3 sentences, plain English, about this role in this location.
6. recommended_job_title: the most common core title in common_titles (counts in brackets), with a seniority
   prefix only if the client asked for a seniority. Do not pick a niche variant.
7. lead_skills: 3-6 skills picked only from top_skills, most important first. Read 'skill_basis' to describe skill
   shares correctly (e.g. 'SQL appears in 48% of the 63 Data Analyst postings'); never write 'market-base'.
8. outlook_rating: Favourable / Competitive / Hard to fill. Start from the baseline rating and its reasons;
   you may change it only with a clear reason from the signals. outlook_reason: one line citing signals.
9. If data is thin (few postings or broadened search), say so plainly in the summary.
10. Skip trivial insights (e.g. 'most postings are in the requested city'). Every insight should help a recruiter
    decide on title, pay, skills or urgency. If fewer than 5 salaries exist, do not present a median as market pay.
{feedback}"""
