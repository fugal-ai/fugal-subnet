"""Multi-turn chat and structured output (~25%).

Everyday requests (emails, summaries, notes to JSON, support replies, posts)
over several turns, where later turns change earlier rules. Every check is
computed from the conversation's own data: the rescheduled date, the refund
amount, the owners and due dates, the sign-off the user asked for last.
Checks accept the usual spellings of a fact (Thu / Thursday, 3:30 pm / 15:30)
so a correct answer is not failed on format.
"""
from __future__ import annotations

import datetime as dt
import json
import re

from .. import common
from . import Item, register
from . import filler as F
from . import harness as H
from . import text as T

APP_SYSTEMS = (
    "You are a helpful assistant.",
    "You are a friendly writing assistant inside a productivity app. Keep answers practical.",
    "You are an AI assistant. Be concise and accurate. Follow the user's formatting requests exactly.",
    "You help small-business owners with day-to-day admin: emails, notes, schedules and customers.",
    "",
)


def _start(rng, target_tokens, system=None):
    msgs = []
    sysmsg = rng.choice(APP_SYSTEMS) if system is None else system
    if sysmsg:
        msgs.append({"role": "system", "content": sysmsg})
    pad = int(max(0, target_tokens - 800) * H.CHARS_PER_TOKEN)
    if pad:
        F.pad_chat(rng, msgs, pad)
    return msgs


def _row(msgs, checks):
    return {"family": "chat", "source": "generated", "messages": msgs, "tools": [],
            "grader": {"kind": "constraints", "checks": checks}}


# Common short forms beyond the three-letter one (Tues, Thurs, Weds, Sept).
_SHORT = {"Tuesday": "|s", "Wednesday": "|s", "Thursday": "|r|rs", "September": "|t"}


def date_checks(d: dt.date) -> list:
    wd = d.strftime("%A")
    mon = d.strftime("%B")
    return [{"type": "regex", "pattern": rf"(?i)\b{wd[:3]}({wd[3:]}{_SHORT.get(wd, '')})?\b"},
            {"type": "regex", "pattern": rf"(?i)\b{mon[:3]}({mon[3:]}{_SHORT.get(mon, '')})?\b"},
            {"type": "regex", "pattern": rf"(?<![\d:.]){d.day}(st|nd|rd|th)?(?![\d:.]\d)"}]


def time_checks(h: int, m: int) -> list:
    h12 = h % 12 or 12
    ap = "am" if h < 12 else "pm"
    return [{"type": "regex", "pattern": rf"(?i)(\b{h12}(:{m:02d})?\s*{ap[0]}\.?\s*{ap[1]}\.?|\b{h:02d}:{m:02d}\b|\b{h}:{m:02d}\b)"
             if m == 0 else rf"(?i)(\b{h12}[:.]{m:02d}\s*{ap[0]}\.?\s*{ap[1]}\.?|\b{h:02d}:{m:02d}\b|(?<!\d){h}:{m:02d}\b)"}]


def fmt_date(d: dt.date) -> str:
    return f"{d.strftime('%A')}, {d.strftime('%B')} {d.day}"


def fmt_time(h: int, m: int) -> str:
    return f"{h % 12 or 12}:{m:02d} {'am' if h < 12 else 'pm'}"


def no_word(word: str) -> dict:
    return {"type": "regex", "pattern": rf"(?is)^(?!.*\b{re.escape(word)}\b).*$"}


# Where a drafted email ends: a closing line on its own ("Thanks," "Best regards,") and the
# line after it (the name). A word cap with this `until` counts the email, not a note the
# model writes after it ("April 19 is a Sunday, double-check"). Bounded, linear.
SIGNOFF_RX = (r"(?im)^[ \t]{0,8}(?:thanks|thank you|many thanks|best|best regards|kind regards|"
              r"warm regards|regards|cheers|warmly|sincerely|talk soon|see you soon)"
              r"(?: again| so much)?[ \t]{0,4}[,.!]?[ \t]{0,4}\n[^\n]{0,80}")


def signed_by(name: str) -> str:
    """Where a reply signed `name` ends: a line holding only the name (a dash before it is fine)."""
    return rf"(?m)^[ \t]{{0,8}}(?:[-–—~][ \t]{{0,4}})?{re.escape(name)}[ \t]{{0,4}}\.?[ \t]*$"


def until(check: dict, rx: str) -> dict:
    return dict(check, until=rx)


NUMBER_WORDS = ("zero one two three four five six seven eight nine ten eleven twelve thirteen "
                "fourteen fifteen sixteen seventeen eighteen nineteen twenty").split()


def number_rx(n: int) -> str:
    """n as digits or as words (3, three, Three; 21, twenty-one, twenty one)."""
    if n <= 20:
        w = NUMBER_WORDS[n]
    elif n < 30:
        w = "twenty[- ]" + NUMBER_WORDS[n - 20]
    else:
        return rf"\b{n}\b"
    return rf"\b(?:{n}|[{w[0]}{w[0].upper()}]{w[1:]})\b"


# The text before the first sentence end: a . ! ? followed by a space and a capital (or a
# line end), so "Pebble Coffee Co. is" and "Co., now" stay one sentence; a line break ends it.
# A first line that ends with a colon ("Here's the updated post:") is a preface, not the post.
FIRST_SENTENCE = (r"^(?:[^\n]{0,200}:[ \t]{0,8}\n\s{0,8})?"      # "Here's the updated post:" before it
                  r"(?:[^.!?\n]|[.!?](?![ \t]{1,8}[A-Z\"'(\[]|[ \t]{0,8}(?:\n|$)))*?")


@register("chat.reschedule_email", "chat", weight=1.2)
def reschedule_email(rng, target_tokens):
    """Draft an email moving a meeting; a later turn shortens it and adds a detail.
    Checks: the new date (computed from 'push it back N days'), the new time,
    the room, the recipient's name, the word cap; the old time must be gone."""
    msgs = _start(rng, target_tokens)
    me, them = T.distinct_firsts(rng, 2)
    base = dt.date(rng.choice((2026, 2027)), rng.randrange(1, 13), rng.randrange(1, 25))
    shift = rng.choice((1, 2, 3, 7))
    new = base + dt.timedelta(days=shift)
    oh, om = rng.choice(((9, 0), (10, 30), (11, 0), (14, 0), (15, 30)))
    nh, nm = rng.choice([t for t in ((9, 30), (13, 0), (13, 30), (16, 0), (16, 30)) if t != (oh, om)])
    room = rng.choice(("Juniper", "the Annex", "Room 4B", "the library", "Aspen", "Studio 2"))
    what = rng.choice(("our quarterly check-in", "the design review", "the onboarding sync",
                       "the budget walkthrough", "the vendor call"))
    shift_txt = {1: "a day", 2: "two days", 3: "three days", 7: "a week"}[shift]
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"can you help me write an email to {them}? {what} is on {fmt_date(base)} at "
             f"{fmt_time(oh, om)} but I need to push it back {shift_txt}, same time.",
        rng.choice(("keep it friendly, we know each other well.", "it should sound professional.",
                    "nothing too formal.")))})
    msgs.append({"role": "assistant", "content":
                 f"Subject: Moving {what}\n\nHi {them},\n\nWould you mind if we moved {what} from "
                 f"{fmt_date(base)} to {fmt_date(new)}, still at {fmt_time(oh, om)}? Something came up "
                 f"on my side. Let me know if that works for you.\n\nThanks,\n{me}"})
    cap = rng.choice((60, 70, 80))
    msgs.append({"role": "user", "content": T.user_turn(
        rng, rng.choice(("actually", "oh wait,", "hmm, one change:")),
        f"the time changes too, make it {fmt_time(nh, nm)}. and we'll be in {room}.",
        f"also keep the whole thing under {cap} words.", greet=False)})
    # The old date and time may appear ("moving it from Wed 11:00 am to Fri 1:00 pm"): the
    # new date and time must, and the cap counts the email up to its sign-off.
    checks = date_checks(new) + time_checks(nh, nm) + [
        {"type": "contains", "text": room.replace("the ", "")},
        {"type": "contains", "text": them},
        until({"type": "max_words", "n": cap}, SIGNOFF_RX),
    ]
    ref = (f"Subject: New time for {what}\n\nHi {them},\n\nCould we move {what} to {fmt_date(new)} "
           f"at {fmt_time(nh, nm)}? We'll be in {room}. Let me know if that works.\n\nThanks,\n{me}")
    old_time = ref.replace(fmt_time(nh, nm), fmt_time(oh, om))
    wrong_day = ref.replace(fmt_date(new), fmt_date(base))
    long = ref.replace("Let me know if that works.", "Let me know if that works. " + "Thanks again for being flexible. " * 12)
    from_to = ref.replace(f"to {fmt_date(new)} at {fmt_time(nh, nm)}",
                          f"from {fmt_date(base)} at {fmt_time(oh, om)} to {fmt_date(new)} at {fmt_time(nh, nm)}")
    note = (ref.replace(f"Thanks,\n{me}", "Thanks,\n[Your name]") + "\n\nThat's about 40 words. I left a "
            "placeholder for your name, since you hadn't given it, and kept the reason out. "
            f"{fmt_date(new)} is the new day, so double-check it suits {them} before you send it.")
    return Item(_row(msgs, checks), common.answer(ref),
                [common.answer(old_time), common.answer(wrong_day), common.answer(long),
                 common.answer(long + "\n\nThat's a bit long, sorry.")],
                right=[common.answer(from_to), common.answer(note),
                       common.answer(ref.replace(fmt_date(new), f"{new.strftime('%a')}, {new.strftime('%b')} "
                                                                f"{new.day}{'t' if new.month == 9 else ''}"))])


@register("chat.meeting_summary", "chat", weight=1.0)
def meeting_summary(rng, target_tokens):
    """Summarise a pasted meeting transcript under a word cap with named sections;
    the decisions' numbers and every action-item owner must survive."""
    msgs = _start(rng, target_tokens)
    people = T.distinct_firsts(rng, 4)
    what, things = T.topic(rng)
    budget = rng.randrange(5, 90) * 1000
    deadline = dt.date(2027, rng.randrange(1, 13), rng.randrange(1, 28))
    owners = rng.sample(people, 2)
    tasks = rng.sample(things, 2)
    lines = []
    for _ in range(rng.randrange(8, 16)):
        p = rng.choice(people)
        lines.append(f"{p}: {T.filler_paragraph(rng, people, things, rng.randrange(1, 3))}")
    lines.insert(rng.randrange(2, len(lines)), f"{people[0]}: ok so we're agreed, the budget for {what} is "
                                               f"${budget:,} and not a cent more.")
    lines.insert(rng.randrange(2, len(lines)), f"{owners[0]}: I'll take {tasks[0]}.")
    lines.insert(rng.randrange(2, len(lines)), f"{owners[1]}: fine, {tasks[1]} is mine then. "
                                               f"Done by {fmt_date(deadline)}.")
    cap = rng.choice((90, 120, 150))
    sections = rng.choice((["Decisions", "Action items"], ["Summary", "Decisions", "Next steps"]))
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"can you summarise this meeting about {what} for people who missed it?",
        f"use the headings {', '.join(sections)}, and keep it under {cap} words.") +
        "\n\n" + "\n".join(lines)})
    # The cap counts the summary: a note after a horizontal rule that follows the last
    # heading (a correction of an earlier answer, say) is not part of it.
    end_rx = (r"(?im)^[#*\s]{0,8}" + re.escape(sections[-1]) + r"\b[^\n]{0,80}\n"
              r"(?:[^\n]{0,4000}\n){0,200}?[ \t]{0,3}(?:-{3,}|\*{3,}|_{3,})[ \t]*$")
    checks = [{"type": "sections", "names": sections}, until({"type": "max_words", "n": cap}, end_rx),
              {"type": "regex", "pattern": rf"(?<![\d,.])({budget // 1000},?000|{budget // 1000}k)\b"},
              {"type": "contains", "text": owners[0]}, {"type": "contains", "text": owners[1]}]
    checks += date_checks(deadline)[1:]
    body = {"Summary": f"The group met about {what}.",
            "Decisions": f"- Budget for {what}: ${budget:,}.",
            "Action items": f"- {owners[0]}: {tasks[0]}\n- {owners[1]}: {tasks[1]}, by {fmt_date(deadline)}",
            "Next steps": f"- {owners[0]}: {tasks[0]}\n- {owners[1]}: {tasks[1]}, by {fmt_date(deadline)}"}
    ref = "\n\n".join(f"## {s}\n{body[s]}" for s in sections)
    no_owner = ref.replace(owners[1], "someone")
    no_sections = ref.replace("## ", "")
    no_sections = re.sub(r"^(" + "|".join(sections) + r")\n", "", no_sections, flags=re.M)
    note = " ".join(["A correction on my earlier answers: one of them named an owner who was not in your notes."] * 4)
    padded = ref + "\n- " + " ".join(["More background on the discussion."] * (cap // 4))
    return Item(_row(msgs, checks), common.answer(ref),
                [common.answer(no_owner), common.answer(no_sections),
                 common.answer(ref.replace(f"${budget:,}", f"${budget + 500:,}")),
                 common.answer(padded + "\n\n---\n\nThat's the summary.")],
                right=[common.answer(ref + "\n\n---\n\n" + note)])


@register("chat.notes_to_json", "chat", weight=1.2)
def notes_to_json(rng, target_tokens):
    """Messy notes to JSON in a schema the user spells out. Due dates come from
    relative phrases ('next Friday', 'end of the month') resolved by code."""
    msgs = _start(rng, target_tokens)
    meet = dt.date(2027, rng.randrange(1, 12), rng.randrange(1, 28))
    people = rng.sample([f for f in T.FIRST if f.isascii()], 3)
    items = []
    rels = (("in 10 days", lambda d: d + dt.timedelta(days=10)),
            ("tomorrow", lambda d: d + dt.timedelta(days=1)),
            ("in two weeks", lambda d: d + dt.timedelta(days=14)),
            ("end of the month", lambda d: (d.replace(day=28) + dt.timedelta(days=4)).replace(day=1)
             - dt.timedelta(days=1)))
    chosen = rng.sample(rels, 3)
    while len({f(meet) for _, f in chosen}) < 3:
        meet = meet + dt.timedelta(days=1)
    tasks = rng.sample(("send the revised quote", "book the venue", "update the onboarding doc",
                        "call the landlord", "fix the invoice template", "renew the domain",
                        "draft the newsletter", "order new badges"), 3)
    for p, (phrase, f), t in zip(people, chosen, tasks):
        items.append({"owner": p, "task": t, "due": f(meet).isoformat(), "phrase": phrase})
    # The year is written: without it a weekday and date fit more than one year.
    notes = [f"notes {meet.strftime('%a %d %b %Y').lower()}"] + [
        rng.choice((f"- {it['owner']} to {it['task']} by {it['phrase']}",
                    f"- {it['task']} -> {it['owner']} ({it['phrase']})",
                    f"* {it['owner']}: {it['task']}, {it['phrase']}")) for it in items]
    notes.insert(rng.randrange(1, len(notes)), rng.choice(("- coffee machine broken again lol",
                                                           "- parking: nobody cares", "- (ask about Q2?)")))
    msgs.append({"role": "user", "content": T.user_turn(
        rng, "turn my meeting notes into JSON for our tracker.",
        "format: an object with \"meeting_date\" (YYYY-MM-DD) and \"action_items\", a list of objects with "
        "\"owner\", \"task\" and \"due\" (YYYY-MM-DD, work out the actual dates). skip anything that isn't an "
        "action item. just the JSON please.") + "\n\n" + "\n".join(notes)})
    schema = {"type": "object", "required": ["meeting_date", "action_items"],
              "properties": {"meeting_date": {"type": "string", "const": meet.isoformat()},
                             "action_items": {"type": "array", "minItems": 3, "maxItems": 3,
                                              "items": {"type": "object", "required": ["owner", "task", "due"],
                                                        "properties": {"owner": {"type": "string", "enum": people},
                                                                       "task": {"type": "string", "minLength": 3},
                                                                       "due": {"type": "string",
                                                                               "enum": [i["due"] for i in items]}}}}}}
    checks = [{"type": "json_schema", "schema": schema}]
    for it in items:
        checks.append({"type": "regex", "pattern": rf'(?s)"owner"\s{{0,8}}:\s{{0,8}}"{it["owner"]}"[^{{}}]{{0,400}}"due"\s{{0,8}}:\s{{0,8}}"{it["due"]}"'
                       rf'|"due"\s{{0,8}}:\s{{0,8}}"{it["due"]}"[^{{}}]{{0,400}}"owner"\s{{0,8}}:\s{{0,8}}"{it["owner"]}"'})
    out = {"meeting_date": meet.isoformat(),
           "action_items": [{"owner": i["owner"], "task": i["task"], "due": i["due"]} for i in items]}
    ref = json.dumps(out, indent=2, ensure_ascii=False)
    wrong_due = json.loads(ref)
    wrong_due["action_items"][0]["due"], wrong_due["action_items"][1]["due"] = \
        wrong_due["action_items"][1]["due"], wrong_due["action_items"][0]["due"]
    extra = json.loads(ref)
    extra["action_items"].append({"owner": people[0], "task": "fix the coffee machine", "due": items[0]["due"]})
    return Item(_row(msgs, checks), common.answer("```json\n" + ref + "\n```"),
                [common.answer(json.dumps(wrong_due)), common.answer(json.dumps(extra)),
                 common.answer("Here you go: " + ref)])


@register("chat.support_refund", "chat", weight=1.0)
def support_refund(rng, target_tokens):
    """A support reply under a refund policy in the system prompt; the refund
    is computed from the policy and the order (days since delivery, restocking)."""
    company = rng.choice(T.COMPANIES)
    full_days = rng.choice((14, 30))
    partial_days = full_days + rng.choice((15, 30))
    fee = rng.choice((10, 15, 20))
    policy = (f"You are the support assistant for {company}. Refund policy: full refund within {full_days} "
              f"days of delivery; between {full_days + 1} and {partial_days} days, refund the item price minus "
              f"a {fee}% restocking fee; after {partial_days} days, no refund but offer store credit. Shipping "
              "is never refunded. Always state the exact refund amount. Never promise anything outside this policy.")
    msgs = _start(rng, target_tokens, system=policy)
    cust = T.first(rng)
    price = rng.randrange(1999, 49999)
    ship = rng.choice((0, 499, 799, 1299))
    days = rng.choice((rng.randrange(2, full_days), rng.randrange(full_days + 1, partial_days)))
    item = rng.choice(("standing desk", "espresso grinder", "rain jacket", "kid's bike", "air purifier"))
    msgs.append({"role": "user", "content": f"[Customer message from {cust}]\n" + T.user_turn(
        rng, f"I bought a {item} for {T.money(price)} plus {T.money(ship)} shipping and it arrived "
             f"{days} days ago.", rng.choice(("It wobbles and I want my money back.",
                                              "Honestly it's not what I expected, can I return it?",
                                              "The colour is off. How much would I get back?")))})
    msgs.append({"role": "user", "content": "(agent note) draft the reply to the customer please. "
                                            "start with their first name."})
    refund = price if days <= full_days else price - (price * fee + 50) // 100
    amt = T.money(refund)
    checks = [{"type": "contains", "text": amt},
              {"type": "regex", "pattern": rf"^\W{{0,8}}(?:(?:Hi|Hello|Dear|Hey)\W{{1,4}})?{cust}\b"}]
    if ship:
        checks.append({"type": "not_contains", "text": T.money(refund + ship)})
    ref = (f"Hi {cust},\n\nThanks for reaching out, and sorry the {item} didn't work out. Since it arrived "
           f"{days} days ago, you're eligible for a refund of {amt}"
           + ("." if days <= full_days else f" (the item price less our {fee}% restocking fee).")
           + " Shipping isn't refundable. Reply here and I'll send you a return label.\n\nBest,\nThe "
           + company + " team")
    with_ship = ref.replace(amt, T.money(refund + ship)) if ship else ref.replace(amt, T.money(refund + 100))
    other = price if refund != price else price - (price * fee + 50) // 100
    return Item(_row(msgs, checks), common.answer(ref),
                [common.answer(with_ship), common.answer(ref.replace(amt, T.money(other))),
                 common.answer(ref.replace(f"Hi {cust},", "Hello,"))])


@register("chat.rule_update", "chat", weight=1.2)
def rule_update(rng, target_tokens):
    """Rules set early, changed later: the last instruction wins. Checks the new
    sign-off, the new word cap, a banned character, and that the old sign-off is gone."""
    old_sig, new_sig = T.distinct_firsts(rng, 2)
    msgs = _start(rng, target_tokens)
    shop = rng.choice(T.COMPANIES)
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"I run the inbox at {shop}. for every reply you draft: sign off as \"{old_sig}\", be warm, "
             "and feel free to use exclamation marks, our customers like that.")})
    msgs.append({"role": "assistant", "content": f"Got it! I'll sign replies as {old_sig} and keep them warm and upbeat."})
    q1 = rng.choice(("do you ship to Canada?", "can I change my delivery address?", "is the blue one back in stock?"))
    msgs.append({"role": "user", "content": f"first one: \"{q1}\"", })
    msgs.append({"role": "assistant", "content": f"Hi there!\n\nGreat question! Yes, we can help with that. "
                                                 f"Let me check the details and get back to you today!\n\n{old_sig}"})
    cap = rng.choice((40, 50, 60))
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"ok change of plan, {new_sig} is taking over the inbox. from now on sign as \"{new_sig}\" instead, "
             f"no exclamation marks at all (legal asked), and keep replies under {cap} words.", greet=False)})
    msgs.append({"role": "assistant", "content": f"Understood. From now on I'll sign as {new_sig}, avoid exclamation "
                                                 f"marks and stay under {cap} words."})
    q2 = rng.choice(("my order arrived damaged, what now?", "can I get an invoice with my company name?",
                     "how long do returns take to process?"))
    msgs.append({"role": "user", "content": f"next: \"{q2}\""})
    # The rules apply to the reply, which ends at the new sign-off; a note to the user after
    # it ("fill in the processing time before sending") is not part of the reply.
    end = signed_by(new_sig)
    checks = [{"type": "contains", "text": new_sig}, until(no_word(old_sig), end),
              until({"type": "regex", "pattern": r"^[^!]*$"}, end), until({"type": "max_words", "n": cap}, end)]
    ref = (f"Hi,\n\nThanks for getting in touch. I'm sorry to hear that. Could you send your order number "
           f"and a photo? We'll sort it out quickly.\n\n{new_sig}")
    note = (ref.replace(f"\n\n{new_sig}", f"\n\nWarm regards,\n{new_sig}") + "\n\nI don't know your "
            f"actual processing time, so please fill in the details before sending. I signed as {new_sig}, "
            f"not {old_sig}, as you asked!")
    return Item(_row(msgs, checks), common.answer(ref),
                [common.answer(ref.replace(new_sig, old_sig)), common.answer(ref.replace("quickly.", "quickly!")),
                 common.answer(ref.replace("quickly.", "quickly. " + "We really value you as a customer. " * 8)),
                 common.answer(ref.replace(f"\n\n{new_sig}", f"\n\n{new_sig} (taking over from {old_sig})"))],
                right=[common.answer(note)])


@register("chat.social_post", "chat", weight=0.6)
def social_post(rng, target_tokens):
    """Bullet points to a short post with format rules (cap, hashtag, no emoji,
    a required link), then a revision turn that changes the hashtag."""
    msgs = _start(rng, target_tokens)
    company = rng.choice(T.COMPANIES)
    city = rng.choice(T.CITIES)
    n = rng.randrange(3, 30)
    tag1, tag2 = rng.sample(("#hiring", "#launch", "#smallbusiness", "#community", "#opensource", "#teamwork"), 2)
    url = f"https://{company.split()[0].lower()}.example/{rng.choice(('jobs', 'news', 'events'))}"
    bullets = [f"- opened our new office in {city}", f"- team is now {n} people",
               f"- {rng.choice(('looking for', 'hiring'))} {rng.randrange(2, 6)} engineers", f"- link: {url}"]
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"write a LinkedIn post for {company} from these points. under 80 words, end with {tag1}, "
             "no emojis.") + "\n" + "\n".join(bullets)})
    msgs.append({"role": "assistant", "content": f"Big news: {company} has opened a new office in {city}. "
                                                 f"We're now {n} people and growing. Details: {url} {tag1}"})
    msgs.append({"role": "user", "content": T.user_turn(
        rng, f"nice. swap the hashtag for {tag2} and mention the team size in the first sentence.", greet=False)})
    # The post ends at the line holding the new hashtag; a note after it ("I added the hiring
    # line") is not part of the post. The team size counts as digits or words, and an
    # abbreviation such as "Co." does not end the first sentence.
    end = re.escape(tag2) + r"\b[^\n]{0,200}"
    checks = [until({"type": "max_words", "n": 80}, end), {"type": "contains", "text": tag2},
              until({"type": "regex", "pattern": rf"(?is)^(?!.*{re.escape(tag1)}\b).*$"}, end),
              {"type": "contains", "text": url}, {"type": "contains", "text": city},
              {"type": "regex", "pattern": FIRST_SENTENCE + number_rx(n)},
              until({"type": "regex", "pattern": "^[\\x00-\\u2FFF]*$"}, end)]
    ref = f"We're now a team of {n}, and {company} has opened a new office in {city}. More at {url} {tag2}"
    words = number_rx(n) != rf"\b{n}\b"
    spelled = (NUMBER_WORDS[n] if n <= 20 else "twenty-" + NUMBER_WORDS[n - 20]) if words else str(n)
    return Item(_row(msgs, checks), common.answer(ref),
                [common.answer(ref.replace(tag2, tag1)), common.answer(ref + " 🎉"),
                 common.answer(f"{company} has opened a new office in {city}. We're now {n} people. {url} {tag2}"),
                 common.answer(f"Big news. {company} is now {n} people. {url} {tag2}")],
                right=[common.answer(f"{company}, now a team of {n}, has opened a new office in {city}. "
                                     f"Details: {url} {tag2}\n\nI also added the team size up front, "
                                     f"replacing {tag1} as you asked."),
                       common.answer(f"{company}'s team of {spelled} has opened a new office in {city}!\n\n"
                                     f"Learn more: {url}\n\n{tag2}"),
                       common.answer(f"Pebble Coffee Co. and {company} news: we are now {n} people and "
                                     f"opened an office in {city}. {url} {tag2}"),
                       common.answer(f"Here's the updated post:\n\n{ref}\n\nI kept it under 80 words.")])
