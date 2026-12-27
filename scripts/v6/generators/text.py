"""Word pools and phrasing helpers so generated prompts read like real requests.

Everything is drawn from a `random.Random` the caller seeds, so a row is a pure
function of the batch seed and its index. No model writes any of this text.
"""
from __future__ import annotations

import random

FIRST = ("Priya", "Marcus", "Aiko", "Tomás", "Fatima", "Jonah", "Lena", "Wei", "Olu", "Sofia",
         "Dmitri", "Grace", "Hamid", "Ines", "Kwame", "Maya", "Rafael", "Saanvi", "Theo", "Yara",
         "Bea", "Callum", "Dara", "Elif", "Farah", "Gus", "Hana", "Ivo", "Jess", "Kenji",
         "Lucia", "Mateo", "Nadia", "Oskar", "Pita", "Quinn", "Rosa", "Sven", "Tariq", "Uma",
         "Vikram", "Wren", "Ximena", "Yusuf", "Zoe", "Amara", "Bruno", "Chloe", "Diego", "Esme")
LAST = ("Patel", "Okafor", "Nakamura", "García", "Haddad", "Fischer", "Chen", "Adeyemi", "Rossi",
        "Kowalski", "Murphy", "Silva", "Novak", "Larsen", "Ibrahim", "Moreau", "Kim", "Brennan",
        "Duarte", "Svensson", "Achebe", "Lindqvist", "Varga", "Morales", "Tanaka", "Osei")
COMPANIES = ("Northwind Logistics", "Bluefin Analytics", "Harbor & Pine", "Copperleaf Studio",
             "Tandem Health", "Lumen Freight", "Quarry Labs", "Brightwater Foods", "Kestrel Bikes",
             "Fernhill Dental", "Orbit Payroll", "Saltmarsh Books", "Juniper Legal", "Atlas Rentals",
             "Meridian Clinics", "Pebble Coffee Co.", "Redwood Robotics", "Cinder Games")
PROJECTS = ("billing", "checkout", "inventory", "onboarding", "reports", "scheduler", "search",
            "notifications", "payments", "catalog", "analytics", "auth", "shipping", "support")
PKGS = ("ledger", "tally", "courier", "stockroom", "atlas", "beacon", "harbor", "orchard",
        "quill", "relay", "sparrow", "tessera", "vantage", "willow", "kiln", "lattice")
CITIES = ("Lisbon", "Denver", "Osaka", "Nairobi", "Toronto", "Kraków", "Melbourne", "Austin",
          "Edinburgh", "Bogotá", "Seoul", "Accra", "Porto", "Vancouver", "Dublin", "Lyon")
WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = ("January", "February", "March", "April", "May", "June", "July", "August",
          "September", "October", "November", "December")

GREETINGS = ("hey", "hi", "Hi!", "Hello", "hey there", "morning", "Hi again", "yo", "ok so",
             "Quick one", "Hiya", "hey, sorry to bug you", "")
THANKS = ("thanks!", "thank you", "ty", "appreciate it", "cheers", "thanks so much", "", "")
HEDGES = ("I think", "pretty sure", "if I remember right", "unless I'm wrong", "afaik", "")
URGENCY = ("no rush", "kind of urgent", "before standup if possible", "when you get a sec",
           "need this today", "ASAP please", "", "")
SIGNOFF_TONE = ("friendly", "warm but professional", "brief and direct", "polite", "upbeat",
                "calm and reassuring")


def name(rng: random.Random) -> str:
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def first(rng: random.Random, exclude=()) -> str:
    pool = [f for f in FIRST if f not in exclude]
    return rng.choice(pool)


def distinct_firsts(rng: random.Random, k: int) -> list[str]:
    return rng.sample(FIRST, k)


def maybe(rng: random.Random, p: float, text: str) -> str:
    return text if rng.random() < p else ""


def join_nonempty(parts, sep=" ") -> str:
    return sep.join(p for p in parts if p)


def casual(rng: random.Random, text: str) -> str:
    """Lowercase the first letter sometimes, drop a final period sometimes,
    add a rare doubled-letter typo: how people actually type in chat."""
    if not text:
        return text
    if rng.random() < 0.3:
        text = text[0].lower() + text[1:]
    if rng.random() < 0.3 and text.endswith("."):
        text = text[:-1]
    if rng.random() < 0.08:
        words = text.split(" ")
        idx = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        if idx:
            i = rng.choice(idx)
            w = words[i]
            j = rng.randrange(1, len(w) - 1)
            words[i] = w[:j] + w[j] + w[j:]
            text = " ".join(words)
    return text


def opener(rng: random.Random) -> str:
    g = rng.choice(GREETINGS)
    return (g + (", " if g and not g.endswith(("!", ",")) else " ")) if g else ""


def user_turn(rng: random.Random, *sentences: str, greet: bool = True) -> str:
    """One natural user message from a few sentences, with an optional greeting
    (only on a conversation's first turn) and sign-off."""
    body = join_nonempty([s.strip() for s in sentences if s and s.strip()])
    body = casual(rng, body)
    tail = rng.choice(THANKS + URGENCY)
    out = (opener(rng) if greet else "") + body
    if tail:
        out += (" " if out.endswith((".", "!", "?")) else ". ") + tail
    return out


def pick_phrase(rng: random.Random, options) -> str:
    return rng.choice(options)


def ident(rng: random.Random, n=8, alphabet="abcdef0123456789") -> str:
    return "".join(rng.choice(alphabet) for _ in range(n))


def money(cents: int) -> str:
    sign = "-" if cents < 0 else ""
    cents = abs(cents)
    return f"{sign}${cents // 100:,}.{cents % 100:02d}"


LOREM_TOPICS = (
    ("the Q3 roadmap", ("mobile release", "search revamp", "pricing page", "SSO", "audit log")),
    ("the warehouse move", ("forklift lease", "racking", "insurance", "staff rota", "IT cabling")),
    ("the conference trip", ("flights", "hotel block", "booth design", "swag", "visa letters")),
    ("the kitchen renovation", ("cabinets", "plumbing", "permits", "countertops", "lighting")),
    ("the data migration", ("schema mapping", "backfill", "cutover window", "rollback plan",
                            "row counts")),
    ("the school fundraiser", ("raffle", "bake sale", "sponsors", "venue", "volunteers")),
)


def topic(rng: random.Random):
    return rng.choice(LOREM_TOPICS)


SENTENCE_BITS = (
    "We went back and forth on {x} for a while.",
    "{p} said {x} is mostly sorted but wants a second look.",
    "Nobody had strong opinions about {x}.",
    "{p} flagged that {x} might slip a week.",
    "There was a long tangent about {x} that went nowhere.",
    "{p} will send round the notes on {x}.",
    "The vendor for {x} still hasn't replied.",
    "{p} thinks {x} is overpriced but we don't have alternatives.",
    "Someone asked whether {x} needs sign-off from finance.",
    "We agreed to park {x} until the next meeting.",
)


def filler_paragraph(rng: random.Random, people, things, n=4) -> str:
    return " ".join(rng.choice(SENTENCE_BITS).format(p=rng.choice(people), x=rng.choice(things))
                    for _ in range(n))
