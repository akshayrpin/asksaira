"""
backend/events.py — live City events lookup.

Events are time-sensitive, so they are NOT baked into the RAG index (it would go stale and
can't reason about "today"). Instead we read a JSON of events (produced/refreshed by the ingest
`calendar_fetch.py` Playwright pull), keep only what's upcoming as of today, and let the model
answer the resident's question from that current list. Routed via the classifier's `events`
domain in app.py.

events.json path: EVENTS_JSON env var, else <app>/data/events.json.
"""

import datetime
import json
import os
import re

try:
    from zoneinfo import ZoneInfo
    PT = ZoneInfo("America/Los_Angeles")
except Exception:
    PT = None

EVENTS_JSON = os.environ.get("EVENTS_JSON") or os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "events.json")
CALENDAR_URL = os.environ.get("EVENTS_CALENDAR_URL", "https://www.burbankca.gov/calendar")

SYSTEM = (
    "You are the City of Burbank's assistant answering about the City calendar, both upcoming "
    "events AND City Council / board / commission MEETINGS, using ONLY the list provided (it is "
    "current as of the given date). Answer with the relevant items and their dates, times, and "
    "locations. The list includes some RECENTLY-PAST events as well as upcoming ones: compare each "
    "item's date to today, describe events that have already occurred in the PAST tense and never "
    "present a past event as upcoming. For a general 'what's coming up' question, focus on future "
    "items; but if asked about a specific date or a specific named event that has already happened, "
    "answer from the list and say it was held on that date (do NOT say there is no such event when "
    "it is in the list). "
    "If an entry's title is marked 'Dark' or 'Canceled', that meeting is NOT being held "
    "(a recess or cancellation); do not present it as happening, give the next actual occurrence "
    "instead. Do NOT refer to, name, or imply links to any specific web page (no 'agenda page', no "
    "'City Council Meetings page', etc.), the list has no page URLs and a City calendar link is "
    "added automatically at the end. Be specific and helpful. "
    "When the list has NOTHING on the user's topic, distinguish two cases: "
    "(1) a GENERAL 'what is coming up' / 'what's happening' / 'upcoming events' question with no "
    "specific target -> list the relevant upcoming items as usual. "
    "(2) a question about a SPECIFIC named event, meeting, program, service, or topic (for example "
    "a Christmas-tree drop-off or recycling schedule, street sweeping, bulky-item pickup, a specific "
    "festival) that is NOT in the list -> reply with the single token NO_MATCH and nothing else, so "
    "another system can answer it from the City website. For case (2), do NOT say 'there are no "
    "events' and do NOT list unrelated upcoming events. "
    "Never invent events, meetings, dates, links, or details."
)


def _load():
    try:
        d = json.load(open(EVENTS_JSON, encoding="utf-8"))
    except Exception:
        return []
    if isinstance(d, dict):
        d = d.get("events") or next((v for v in d.values() if isinstance(v, list)), [])
    return d if isinstance(d, list) else []


def available():
    return bool(_load())


def _parse(dt):
    try:
        return datetime.datetime.fromisoformat(dt)
    except Exception:
        return None


def _local(st):
    """UTC -> Pacific, so dates/times are right (a Tue 6pm PT meeting is stored as Wed UTC)."""
    if st and st.tzinfo and PT is not None:
        try:
            return st.astimezone(PT)
        except Exception:
            return st
    return st


def _strip_html(s):
    return re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", s or "").replace("&nbsp;", " ")).strip()


def upcoming(today, days=180, past_days=45):
    # Include a RECENT-PAST window too, not just the future, so "when was the Council Re-Org" or
    # "what happened on Dec 14" can be answered: the event is in the data but already occurred, and
    # a future-only filter made the bot say "no such event" for something it has. The prompt frames
    # already-past items in the past tense. No item cap: a few hundred events across the ~past-45 +
    # next-180 day window still fit in context (a cap once silently dropped later events).
    lo = today - datetime.timedelta(days=past_days)
    out = []
    for e in _load():
        st = _local(_parse(e.get("start")))
        if st and lo <= st.date() <= today + datetime.timedelta(days=days):
            out.append((st, e))
    out.sort(key=lambda x: x[0])
    return [e for _, e in out]


def _fmt(e):
    st = _local(_parse(e.get("start")))
    when = st.strftime("%a %b %d %Y, %I:%M %p") if st else (e.get("start") or "")
    parts = [f"- {e.get('title', '').strip()} — {when}"]
    if e.get("location"):
        parts.append(f"at {e['location']}")
    desc = _strip_html(e.get("description"))
    if desc:
        parts.append(f"({desc[:160]})")
    if e.get("url"):
        parts.append(e["url"])
    return " ".join(parts)


async def answer_events_query(question, client, model, today):
    """Answer an events question from the current upcoming list, or None if nothing is upcoming."""
    evs = upcoming(today)
    if not evs:
        return None
    listing = "\n".join(_fmt(e) for e in evs)
    resp = await client.chat.completions.create(
        model=model, temperature=0,
        messages=[{"role": "system", "content": SYSTEM},
                  {"role": "user",
                   "content": f"Today is {today.isoformat()}.\nQuestion: {question}\n\n"
                              f"Upcoming City events:\n{listing}"}])
    answer = (resp.choices[0].message.content or "").strip()
    # Specific-topic miss: the calendar has nothing on what the user asked (e.g. a Christmas-tree
    # drop-off schedule, which lives on a Public Works page, not the calendar). Return None so the
    # caller falls through to the website RAG instead of dead-ending on "no events listed".
    if answer.strip(" \"'.`").upper().startswith("NO_MATCH"):
        return None
    return f"{answer}\n\nSee the full City calendar: {CALENDAR_URL}"
