#!/usr/bin/env python3
"""CalendarTrap QA agent.

An AI agent that QA-tests a China public-holiday / make-up-workday calendar
API. It plans edge-case date probes, calls calendar tools, and judges whether
the answers match the official schedule -- the exact class of bug (a Saturday
that is secretly a working day) that breaks naive holiday logic.

Instrumentation: Sentry Agent Tracing via manual gen_ai spans
(gen_ai.invoke_agent / gen_ai.chat / gen_ai.execute_tool) with token usage.

LLM backends:
  * Real model: any OpenAI-compatible endpoint via LLM_BASE_URL / LLM_API_KEY
    / LLM_MODEL env vars (e.g. a free-tier provider). Traces from this
    backend are the ones used for the challenge submission.
  * Simulated planner (default, offline dev only): a deterministic local
    stand-in so the harness can be developed and trace structure verified
    without a key. Its model name says so in every span; token counts are
    length-based estimates. NEVER used for submission screenshots.

Modes:
  --mode buggy   v1 behaviour: re-sends full history every step, re-asks the
                 model to recount working days, repeats identical tool calls.
  --mode fixed   v2 behaviour: tool-result cache + compact state summary.
"""
import argparse
import json
import os
import time
import urllib.error
import urllib.request
import uuid

import sentry_sdk
from sentry_sdk.transport import Transport

# ---------------------------------------------------------------- calendar --
# Official mainland China schedule excerpts for 2026 (State Council notice).
HOLIDAYS_2026 = {
    "2026-01-01", "2026-01-02", "2026-01-03",
    "2026-02-15", "2026-02-16", "2026-02-17", "2026-02-18", "2026-02-19",
    "2026-02-20", "2026-02-21", "2026-02-22", "2026-02-23",
    "2026-04-04", "2026-04-05", "2026-04-06",
    "2026-05-01", "2026-05-02", "2026-05-03", "2026-05-04", "2026-05-05",
    "2026-06-19", "2026-06-20", "2026-06-21",
    "2026-09-25", "2026-09-26", "2026-09-27",
    "2026-10-01", "2026-10-02", "2026-10-03", "2026-10-04", "2026-10-05",
    "2026-10-06", "2026-10-07",
}
MAKEUP_WORKDAYS_2026 = {"2026-01-04", "2026-02-14", "2026-02-28",
                        "2026-05-09", "2026-09-20", "2026-10-10"}


def tool_check_dates(dates):
    from datetime import date
    out = []
    for d in dates:
        y, m, dd = map(int, d.split("-"))
        wd = date(y, m, dd).weekday()  # Mon=0
        if d in MAKEUP_WORKDAYS_2026:
            kind = "makeup_workday"
        elif d in HOLIDAYS_2026:
            kind = "public_holiday"
        elif wd >= 5:
            kind = "weekend"
        else:
            kind = "working_day"
        out.append({"date": d, "weekday": wd, "type": kind,
                    "is_working": kind in ("working_day", "makeup_workday")})
    return out


def tool_count_working_days(start, end):
    from datetime import date, timedelta
    y, m, d = map(int, start.split("-")); cur = date(y, m, d)
    y, m, d = map(int, end.split("-")); last = date(y, m, d)
    days = []
    while cur <= last:
        days.append(cur.isoformat()); cur += timedelta(days=1)
    return {"start": start, "end": end,
            "working_days": sum(r["is_working"] for r in tool_check_dates(days))}


TOOLS = {"check_dates": tool_check_dates,
         "count_working_days": tool_count_working_days}

PROBES = [
    {"dates": ["2026-02-14", "2026-02-17"]},          # makeup Sat + CNY
    {"dates": ["2026-10-10", "2026-10-01"]},          # makeup Sat + National Day
    {"start": "2026-02-09", "end": "2026-02-28"},     # count across CNY
]
# Expected results from the official 2026 State Council schedule.
EXPECTED = [
    "2026-02-14 makeup_workday (working), 2026-02-17 public_holiday",
    "2026-10-10 makeup_workday (working), 2026-10-01 public_holiday",
    "11 working days between 2026-02-09 and 2026-02-28 inclusive",
]

# ------------------------------------------------------------------- model --
class SimulatedModel:
    name = "simulated-local-planner (offline dev only)"
    def chat(self, messages):
        text = json.dumps(messages)
        time.sleep(0.05)
        reply = "probe planned; verify makeup workdays against official notice"
        return reply, max(1, len(text) // 4), max(1, len(reply) // 4)


class OpenAICompatibleModel:
    def __init__(self):
        self.base = os.environ["LLM_BASE_URL"].rstrip("/")
        self.key = os.environ["LLM_API_KEY"]
        self.name = os.environ["LLM_MODEL"]
    def chat(self, messages):
        req = urllib.request.Request(
            self.base + "/chat/completions",
            data=json.dumps({"model": self.name, "messages": messages,
                             "temperature": 0, "max_tokens": 800,
                             "reasoning_effort": "low"}).encode(),
            headers={"Content-Type": "application/json",
                     "User-Agent": "Mozilla/5.0 (X11; Linux x86_64) "
                                   "AppleWebKit/537.36 (KHTML, like Gecko) "
                                   "Chrome/126.0 Safari/537.36",
                     "Authorization": f"Bearer {self.key}"})
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = json.load(r)
        except urllib.error.HTTPError as e:
            raise RuntimeError(
                f"LLM HTTP {e.code}: {e.read()[:400].decode(errors='replace')}"
            ) from e
        usage = data.get("usage", {})
        return (data["choices"][0]["message"]["content"],
                usage.get("prompt_tokens", 0), usage.get("completion_tokens", 0))


def get_model():
    if os.environ.get("LLM_API_KEY"):
        return OpenAICompatibleModel()
    return SimulatedModel()

# ------------------------------------------------------------------- agent --
def run(mode):
    model = get_model()
    conversation_id = uuid.uuid4().hex
    cache, history, findings = {}, [], []
    stats = {"model_calls": 0, "tool_calls": 0, "input_tokens": 0, "output_tokens": 0}

    def chat_span(messages, purpose):
        with sentry_sdk.start_span(attributes={"sentry.op": "gen_ai.chat"}, name=f"chat {model.name}") as span:
            span.set_attribute("gen_ai.operation.name", "chat")
            span.set_attribute("gen_ai.request.model", model.name)
            span.set_attribute("gen_ai.conversation.id", conversation_id)
            span.set_attribute("gen_ai.agent.name", "calendartrap-qa")
            reply, tin, tout = model.chat(messages)
            span.set_attribute("gen_ai.usage.input_tokens", tin)
            span.set_attribute("gen_ai.usage.output_tokens", tout)
            span.set_attribute("calendartrap.purpose", purpose)
        stats["model_calls"] += 1
        stats["input_tokens"] += tin; stats["output_tokens"] += tout
        delay = float(os.environ.get("LLM_CALL_DELAY_S", "0"))
        if delay:
            time.sleep(delay)
        return reply

    def tool_span(name, args):
        key = name + json.dumps(args, sort_keys=True)
        if mode == "fixed" and key in cache:
            return cache[key]
        with sentry_sdk.start_span(attributes={"sentry.op": "gen_ai.execute_tool"}, name=f"execute_tool {name}") as span:
            span.set_attribute("gen_ai.tool.name", name)
            span.set_attribute("gen_ai.conversation.id", conversation_id)
            result = TOOLS[name](**args)
            span.set_attribute("gen_ai.tool.call.result",
                          json.dumps(result)[:500])
        stats["tool_calls"] += 1
        cache[key] = result
        return result

    with sentry_sdk.start_span(attributes={"sentry.op": "gen_ai.invoke_agent"}, name="invoke_agent calendartrap-qa") as span:
        span.set_attribute("gen_ai.agent.name", "calendartrap-qa")
        span.set_attribute("gen_ai.conversation.id", conversation_id)
        span.set_attribute("calendartrap.mode", mode)

        for i, probe in enumerate(PROBES):
            tool = "check_dates" if "dates" in probe else "count_working_days"
            ctx = history if mode == "buggy" else history[-1:]
            chat_span([{"role": "system", "content":
                        "You QA a China holiday calendar API. Plan probe "
                        f"{i+1}: {probe}. Context: {json.dumps(ctx)}"}],
                      "plan_probe")
            result = tool_span(tool, probe)
            if mode == "buggy":
                # v1 bug: model recounts by hand + duplicate tool call
                chat_span([{"role": "user", "content":
                            "Recount working days yourself from this raw "
                            f"result and full history: {json.dumps(history)} "
                            f"{json.dumps(result)}"}], "recount_by_hand")
                result = tool_span(tool, probe)
            verdict = chat_span([{"role": "user", "content":
                                  f"Judge probe {probe} result {json.dumps(result)} "
                                  f"against the expected official 2026 schedule: "
                                  f"{EXPECTED[i]}. Reply starting with PASS if the "
                                  "result matches the expectation, else FAIL, "
                                  "then one sentence why."}],
                                "judge_result")
            findings.append({"probe": probe, "result": result, "verdict": verdict[:120]})
            history.append({"probe": probe, "result": result})

    return {"mode": mode, "model": model.name, "conversation_id": conversation_id,
            "stats": stats, "findings": findings}


class CaptureTransport(Transport):
    """Local dev transport: writes envelopes to a file instead of sending."""
    def __init__(self, path):
        self.path = path
    def capture_envelope(self, envelope):
        with open(self.path, "ab") as f:
            envelope.serialize_into(f)
            f.write(b"\n---ENVELOPE---\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["buggy", "fixed"], default="fixed")
    ap.add_argument("--capture", default="captured-envelopes.txt",
                    help="local envelope capture file (ignored if SENTRY_DSN set)")
    args = ap.parse_args()

    dsn = os.environ.get("SENTRY_DSN")
    sentry_sdk.init(
        dsn=dsn or "https://public@example.invalid/1",
        transport=None if dsn else CaptureTransport(args.capture),
        traces_sample_rate=1.0,
    )
    started = time.time()
    result = run(args.mode)
    result["duration_s"] = round(time.time() - started, 2)
    # Ground truth: the calendar tool implements the official schedule, so a
    # correct judge verdict is PASS on every probe.
    result["verdicts_correct"] = sum(
        1 for f in result["findings"]
        if f["verdict"].strip().upper().startswith("PASS"))
    result["verdicts_total"] = len(result["findings"])
    flushed = sentry_sdk.flush(timeout=10)
    result["sentry_flush_ok"] = flushed is not False
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
