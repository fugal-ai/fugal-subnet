"""The tagged public slice (D16, D29): commercially licensed seeds, rewritten under the
private seed, tagged `source: "public:<id>"` in metadata only (never in prompt text).

Loaders never touch the network. A source is either
- a local JSONL file (`jsonl:<path>:<dataset-id>:<SPDX>`), one object per line with
  `question`, `answer` and `normalize` ("number" | "text" | "choice"); or
- a dataset already in the local Hugging Face cache, from `HF_SOURCES` (offline
  mode is forced); or
- `builtin`, a small sample written for this repo (CC0-1.0) so the pipeline runs
  end to end with nothing downloaded. It is a placeholder: the D29 check needs
  different-author sources, so `build_batch.py` warns when it is used.
"""
from __future__ import annotations

import json
import os
import random
import re
from dataclasses import dataclass

from . import common
from .generators import text as T

REWRITE_SYSTEMS = (
    "You are a careful assistant. When a question has a single final answer, end your reply with a line "
    "of the form `Answer: <answer>`.",
    "You are a helpful tutor. Work it out, then finish with `Answer: <answer>` on its own line.",
)
FRAMES = (
    "{q}",
    "my kid brought this home and I'm embarrassed to say I'm stuck:\n\n{q}",
    "can you check my reasoning on this one? I got a different answer than the book.\n\n{q}",
    "quick one from a practice set:\n\n{q}",
    "settle an argument for us please.\n\n{q}",
)


@dataclass
class PublicItem:
    question: str
    answer: str
    normalize: str


@dataclass
class PublicSource:
    id: str
    spdx: str
    family: str
    items: list
    placeholder: bool = False

    def __post_init__(self):
        if self.spdx not in common.ALLOWED_SPDX:
            raise ValueError(f"{self.id}: licence {self.spdx!r} is not in the allowed list")
        if not re.fullmatch(r"[A-Za-z0-9._/@+-]{1,128}", self.id):
            raise ValueError(f"bad dataset id {self.id!r}")


BUILTIN = [
    PublicItem("A train leaves at 09:40 and the trip takes 2 hours 35 minutes. At what time does it arrive? "
               "Give HH:MM (24h).", "12:15", "text"),
    PublicItem("A shop sells pens at 3 for $2. How many dollars do 27 pens cost?", "18", "number"),
    PublicItem("What is the sum of the first 50 positive odd numbers?", "2500", "number"),
    PublicItem("A rectangle has perimeter 36 cm and its length is twice its width. What is its area in cm^2?",
               "72", "number"),
    PublicItem("How many ways can 3 different books be chosen from 7, if order does not matter?", "35", "number"),
    PublicItem("If 5 machines make 5 widgets in 5 minutes, how many minutes do 100 machines need for 100 "
               "widgets?", "5", "number"),
    PublicItem("Which is largest? A) 2^10 B) 10^3 C) 3^6 D) 5^4", "A", "choice"),
    PublicItem("A recipe for 4 people uses 300 g of flour. How many grams for 10 people?", "750", "number"),
    PublicItem("What is 15% of 240?", "36", "number"),
    PublicItem("Two dice are rolled. What is the probability the sum is 7? Exact fraction.", "1/6", "number"),
    PublicItem("Name the planet closest to the Sun.", "Mercury", "text"),
    PublicItem("A car uses 6 litres per 100 km. How many litres for 350 km?", "21", "number"),
]


def builtin_source() -> PublicSource:
    return PublicSource("fugal-builtin-sample", "CC0-1.0", "reason", BUILTIN, placeholder=True)


def jsonl_source(spec: str) -> PublicSource:
    """`jsonl:<path>:<dataset-id>:<SPDX>`."""
    _, rest = spec.split(":", 1)
    path, ds, spdx = rest.rsplit(":", 2)
    items = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                d = json.loads(line)
                items.append(PublicItem(str(d["question"]), str(d["answer"]), d.get("normalize", "text")))
    return PublicSource(ds, spdx, "reason", items)


def _gsm8k(split="test", limit=None):
    from datasets import load_dataset
    rows = load_dataset("openai/gsm8k", "main", split=split)
    out = []
    for r in rows:
        ans = r["answer"].split("####")[-1].strip().replace(",", "")
        out.append(PublicItem(r["question"], ans, "number"))
        if limit and len(out) >= limit:
            break
    return out


# Datasets usable from the local cache. Licences checked against each dataset card
# before adding a line here (D16: SPDX-pinned).
HF_SOURCES = {
    "openai/gsm8k": ("MIT", "reason", _gsm8k),
}


def hf_source(ds: str, limit=None) -> PublicSource:
    if ds not in HF_SOURCES:
        raise ValueError(f"{ds} is not in HF_SOURCES")
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["HF_HUB_OFFLINE"] = "1"
    spdx, fam, fn = HF_SOURCES[ds]
    return PublicSource(ds, spdx, fam, fn(limit=limit))


def load(spec: str) -> PublicSource:
    if spec == "builtin":
        return builtin_source()
    if spec.startswith("jsonl:"):
        return jsonl_source(spec)
    if spec.startswith("hf:"):
        return hf_source(spec[3:])
    raise ValueError(f"unknown public source {spec!r}")


def rewrite(src: PublicSource, item: PublicItem, rng: random.Random):
    """One schema row from a public item: a private-seed framing in a natural
    chat; the answer key is the dataset's own answer, graded by `exact`."""
    from .generators import Item
    q = rng.choice(FRAMES).format(q=item.question)
    msgs = [{"role": "system", "content": rng.choice(REWRITE_SYSTEMS)},
            {"role": "user", "content": T.user_turn(rng, q.split("\n\n")[0]) +
             ("\n\n" + q.split("\n\n", 1)[1] if "\n\n" in q else "")}]
    row = {"family": src.family, "source": f"public:{src.id}", "messages": msgs, "tools": [],
           "grader": {"kind": "exact", "answer": item.answer, "normalize": item.normalize}}
    ref = common.answer(f"Answer: {item.answer}")
    wrong = common.answer("Answer: " + ("Z" if item.normalize == "choice" else "-999999"))
    return Item(row, ref, [wrong], {"generator": f"public:{src.id}"})
