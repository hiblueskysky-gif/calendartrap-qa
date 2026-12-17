# CalendarTrap QA Agent

An AI agent that QA-tests a China public-holiday / make-up-workday calendar
API, instrumented with **Sentry Agent Tracing** (manual `gen_ai` spans).

China's calendar has a trap that breaks naive holiday logic: some Saturdays
are official working days （调休补班， make-up workdays) that swap a weekend
day for a longer holiday stretch. Saturday 14 Feb 2026 is a working day;
Tuesday 17 Feb 2026 is a Spring Festival holiday. This agent plans edge-case
probes around exactly those dates, calls calendar tools, and judges the
answers against the official 2026 State Council schedule.

It ships in two modes so the tracing story is reproducible:

- `--mode buggy` — v1: re-sends the full history on every step, asks the
  model to recount working days by hand, and repeats identical tool calls.
- `--mode fixed` — v2: tool-result cache + compact state summary.

## Run it

```bash
pip install -r requirements.txt

export SENTRY_DSN="<your Sentry DSN>"
export LLM_BASE_URL="https://api.groq.com/openai/v1"   # any OpenAI-compatible endpoint
export LLM_API_KEY="<your free-tier key>"
export LLM_MODEL="openai/gpt-oss-20b"
export LLM_CALL_DELAY_S=7   # stay under free-tier requests-per-minute

python agent.py --mode buggy
python agent.py --mode fixed
```

Then open your Sentry project → AI Agents to compare the traces:
model calls, tool calls, input/output tokens per conversation.

Without `LLM_API_KEY` the agent falls back to a clearly-labelled simulated
planner for offline development; without `SENTRY_DSN` envelopes are captured
to a local file instead of being sent. Neither fallback is used for the
published results.

## What the traces showed

See the DEV article for the full write-up and screenshots. In short: v1 spent
most of its tokens re-reading its own history and recounting days the tool
had already counted; v2 cut model calls, tool calls, and tokens roughly in
half with identical verdicts.
