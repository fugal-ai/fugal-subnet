#!/usr/bin/env python3
"""Build the protocol v5.4 exam pool's added questions (on top of the v5.2 stored pool) and manifest.

The exam draws each RouterArena dataset family at RouterArena's share. The v5.2 pool (95,464
questions) has run dry in the hard multiple-choice families, so v5.4 keeps every v5.2 question
unchanged (same id, same bytes: the published-question history carries over by id) and adds:

* headroom from the original source datasets (the questions their v5.1 caps left out, taken in
  the pool's own order, sha256(POOL_SALT:question_id));
* named substitutes for families whose original source is exhausted, each under its OWN source
  name (`metadata.source_dataset`) and weighted under the RouterArena family it stands in for
  (`metadata.family`, which equals `metadata.ra_dataset`, the grading and stratum key):
    - MMLUPro family: m-a-p/SuperGPQA (outside geography/geology and musicology),
      microsoft/MMLU-CF (validation), and part of cais/mmlu (all subjects);
    - MMLU family (RouterArena's ArcMMLU share folded in): cais/mmlu (all subjects) and
      allenai/ai2_arc (ARC-Challenge);
    - GeoBench family (GeoGraphyData's share folded in): SuperGPQA geography/geology fields,
      GeoBench's NPEE multiple-choice file, MMLU high_school_geography;
    - MusicTheoryBench family: SuperGPQA musicology;
    - AsDiv family: ChilleD/SVAMP (MIT); the original ASDiv (CC BY-NC 4.0) only with
      --include-asdiv.

Every new row is rendered in the v5.2 Fugal wording (never RouterArena's templates) and must pass:
RouterArena exclusion (exact normalised text, a shared 12-word shingle with ANY RouterArena
question, or an equal letters-only question), and duplicate removal (normalised route text equal
to any pool row or earlier new row; a new MMLU-sourced stem equal to an MMLU-Pro stem).
Deterministic: the same inputs give the same bytes (gzip mtime 0) and the same content hash.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import io
import json
import math
import os
import re
import sys
import unicodedata
import urllib.request
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from fugal_subnet import graders_arena  # noqa: E402
from fugal_subnet.benchmarks import arena_sets as A  # noqa: E402

PKG = os.path.join(os.path.dirname(__file__), "..", "fugal_subnet", "benchmarks")
MANIFEST_V5_4 = "pool_manifest_v5_4.json"

# --- pinned inputs (v5.4 additions; the v5.1 sources stay pinned in arena_sets.SOURCES) -------
SOURCES_V5_4: dict[str, dict] = {
    "m-a-p/SuperGPQA": {"revision": "4430d4458112c7d4497fdcf94d7cc223313d6acf",
                        "licence": "ODC-BY-1.0"},
    "microsoft/MMLU-CF": {"revision": "c25b89a968a2062e422dd96ddf0fe3387507f0dd",
                          "licence": "CDLA-Permissive-2.0"},
    "cais/mmlu": {"revision": A.SOURCES["cais/mmlu"], "licence": "MIT"},
    "allenai/ai2_arc": {"revision": "210d026faf9955653af8916fad021475a3f00453",
                        "licence": "CC-BY-SA-4.0"},
    "daven3/geobench": {"revision": A.SOURCES["daven3/geobench"], "licence": "Apache-2.0"},
    "ChilleD/SVAMP": {"revision": "5e0bf1e5e7c0e9c4bc39180d224f41f3f801b7ef", "licence": "MIT"},
    "chaochun/nlu-asdiv-dataset": {"revision": "883f90a9a65bf00304ba8f37423910fe743abc47",
                                   "licence": "CC-BY-NC-4.0", "host": "github"},
}
# RouterArena datasets with no source of their own: their share is folded into a family.
FOLD_INTO = {"ArcMMLU": "MMLU", "GeoGraphyData": "GeoBench"}
# New rows per family: ceil(EXTRA_TOTAL_V5_4 x family share), on top of the v5.2 rows. At the
# measured ~96 spec questions an epoch and 20 epochs a day, 4/5 of a row in the exam part, this
# is ~EXTRA_TOTAL x 0.8 / 1,920 days of draw for a family whose sources can supply it.
EXTRA_TOTAL_V5_4 = 150_000
KNOWN_NEAR_DUPLICATES = ("arena_MMLUPro_8f02a7d251cb039c",)   # = RouterArena MMLUPro_psychology_1893
# A code task shares input-format boilerplate ("input is given from standard input in the
# following format ...") with RouterArena's; it is a copy only when this share of its 12-word
# shingles appears in RouterArena.
CODE_COPY_SHARE = 0.1
SUPERGPQA_GEO = frozenset({"Geography", "Geology", "Geophysics",
                           "Geological Resources and Geological Engineering"})
SUPERGPQA_MUSIC = frozenset({"Musicology"})
REGRADED = ("Ethics_justice",)   # v5_epoch.REGRADED_SUBSETS_V5_1: not added
STEM_MIN_WORDS = 8          # the MMLU-vs-MMLU-Pro stem rule ignores generic short stems
LETTERS_MIN_CHARS = 40      # the letters-only RouterArena rule ignores short generic questions

# Default source label of a v5.2 row (no metadata.source_dataset): its RouterArena key, except
# the stand-ins the v5.1 manifest already names.
BASE_SOURCE_LABEL = {"OpenTDB": "OpenTriviaQA", "LiveCodeBench": "v3-code-sets"}


# --- text normalisation -----------------------------------------------------------------------
_PUNCT = re.compile(r"[^\w\s]", re.UNICODE)
_WS = re.compile(r"\s+")


def norm_text(s: str) -> str:
    """NFKC, casefold, punctuation stripped, whitespace collapsed."""
    s = unicodedata.normalize("NFKC", s or "").casefold()
    return _WS.sub(" ", _PUNCT.sub(" ", s)).strip()


def letters_only(s: str) -> str:
    return "".join(ch for ch in unicodedata.normalize("NFKC", s or "").casefold() if ch.isalnum())


class ExclusionV54:
    """RouterArena exclusion across ALL RouterArena datasets: (1) arena_sets' exact identity
    (context + question, word-normalised); (2) any 12-word shingle of the candidate's context +
    question shared with any RouterArena question; (3) letters-only question equal to a
    RouterArena question's (at least LETTERS_MIN_CHARS letters: catches whitespace-only
    differences such as merged words)."""

    def __init__(self, ra_rows):
        self.text = {A._identity(r) for r in ra_rows}
        self.sh: set[str] = set()
        self.letters: set[str] = set()
        for r in ra_rows:
            self.sh |= A._shingles(r["Question"])
            lo = letters_only(r["Question"])
            if len(lo) >= LETTERS_MIN_CHARS:
                self.letters.add(lo)

    def hit(self, context: str, question: str) -> str | None:
        if A._identity({"Context": context, "Question": question}) in self.text:
            return "text"
        if self.sh & A._shingles((context or "") + "\n" + (question or "")):
            return "shingle"
        if letters_only(question) in self.letters:
            return "letters"
        return None


def base_row_text(item: dict) -> tuple[str, str]:
    """(context, question) of a stored-pool item; code items: ("", route_text)."""
    r = A.stored_row(item)
    return (r["Context"], r["Question"]) if r else ("", item["route_text"])


def base_exclusions(stored: list[dict], excl: ExclusionV54) -> dict[str, str]:
    """{v5.2 id: reason} of the v5.2 rows the v5.4 rules find in RouterArena. They stay in the
    file (the published history is by id); the v5.4 exam view leaves them out. Every rule hit
    counts, except a code task whose shared shingles are under CODE_COPY_SHARE of its own
    (input-format boilerplate)."""
    out = {}
    for q in stored:
        ctx, ques = base_row_text(q)
        hit = excl.hit(ctx, ques)
        if hit is None:
            continue
        if A.dataset_key(q) == "LiveCodeBench" and hit == "shingle":
            own = A._shingles(q["route_text"])
            if not own or len(own & excl.sh) / len(own) < CODE_COPY_SHARE:
                continue
        out[q["question_id"]] = f"{A.dataset_key(q)}:{hit}"
    for k in KNOWN_NEAR_DUPLICATES:
        out.setdefault(k, "known")
    return dict(sorted(out.items()))


# --- substitute converters (pure functions of pinned rows) ------------------------------------
def _rev(repo):
    return SOURCES_V5_4[repo]["revision"]


def supergpqa(fx):
    path = fx.path("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", revision=_rev("m-a-p/SuperGPQA"))
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            opts = [str(o) for o in (r.get("options") or [])]
            letter = str(r.get("answer_letter") or "").strip().upper()
            if not 2 <= len(opts) <= 10 or letter not in A._LETTERS[:len(opts)]:
                continue
            field = str(r.get("field") or "")
            fam = ("GeoBench" if field in SUPERGPQA_GEO else
                   "MusicTheoryBench" if field in SUPERGPQA_MUSIC else "MMLUPro")
            yield fam, "SuperGPQA", A._row(
                f"{fam}_SuperGPQA_{field.replace(' ', '-')}", "m-a-p/SuperGPQA", str(r["uuid"]),
                r["question"], A._LETTERS.index(letter), options=opts,
                meta={"discipline": r.get("discipline", ""), "field": field,
                      "subfield": r.get("subfield", ""), "difficulty": r.get("difficulty", "")})


def mmlu_cf(fx):
    for fn in ("val.parquet", "dev.parquet"):
        for i, r in enumerate(fx.parquet("microsoft/MMLU-CF", fn, revision=_rev("microsoft/MMLU-CF"))):
            opts = [str(r[k]).strip() for k in "ABCD"]
            ans = str(r["Answer"]).strip().upper()
            if ans not in "ABCD" or not ans or any(not o for o in opts):
                continue
            yield "MMLUPro", "MMLU-CF", A._row(
                "MMLUPro_MMLU-CF", "microsoft/MMLU-CF", f"{fn}/{i}", str(r["Question"]).strip(),
                "ABCD".index(ans), options=opts)


def mmlu_all(fx):
    """cais/mmlu, all 57 subjects. Family decided later (allocate_mmlu), except geography."""
    for split in ("test", "validation", "dev"):
        for i, r in enumerate(fx.parquet("cais/mmlu", f"all/{split}-00000-of-00001.parquet")):
            subject = str(r.get("subject") or "general")
            fam = "GeoBench" if subject == "high_school_geography" else "MMLU*"
            yield fam, "cais/mmlu", A._row(
                f"{'GeoBench' if fam == 'GeoBench' else 'MMLU'}_MMLU_{subject}", "cais/mmlu",
                f"all/{subject}/{split}/{i}", r["question"], r["answer"],
                options=[str(c) for c in r["choices"]], meta={"subject": subject})


def arc_challenge(fx):
    for split in ("test", "validation", "train"):
        fn = f"ARC-Challenge/{split}-00000-of-00001.parquet"
        for r in fx.parquet("allenai/ai2_arc", fn, revision=_rev("allenai/ai2_arc")):
            labels = list(r["choices"]["label"])
            if r["answerKey"] not in labels or len(labels) < 3:
                continue
            yield "MMLU", "ARC-Challenge", A._row(
                "MMLU_ARC-Challenge", "allenai/ai2_arc", f"ARC-Challenge/{r['id']}", r["question"],
                labels.index(r["answerKey"]), options=[str(t) for t in r["choices"]["text"]])


_NPEE_OPT = re.compile(r"^\s*([A-Z])\.\s*(.*)$")


def geobench_npee(fx):
    d = fx.json("daven3/geobench", "geobenchmark_npee.json")
    qs, ans = d["choice"]["question"], d["choice"]["answer"]
    for i, (q, a) in enumerate(zip(qs, ans)):
        stem, _, rest = q.partition("\nChoose from:")
        opts, letters = [], []
        for line in rest.splitlines():
            m = _NPEE_OPT.match(line)
            if m:
                letters.append(m.group(1))
                opts.append(m.group(2).strip())
        a = str(a).strip().upper()
        if len(opts) < 2 or letters != list(A._LETTERS[:len(opts)]) or a not in letters:
            continue
        yield "GeoBench", "GeoBench-NPEE", A._row(
            "GeoBench_NPEE", "daven3/geobench", f"npee/choice/{i}", stem.strip(),
            letters.index(a), options=opts)


def _num(s) -> str:
    v = float(s)
    return str(int(v)) if v == int(v) else repr(v)


def svamp(fx):
    for split in ("train", "test"):
        for r in fx.parquet("ChilleD/SVAMP", f"data/{split}-00000-of-00001.parquet",
                            revision=_rev("ChilleD/SVAMP")):
            q = f"{str(r['Body']).strip()} {str(r['Question']).strip()}".strip()
            yield "AsDiv", "SVAMP", A._row("AsDiv_SVAMP", "ChilleD/SVAMP", str(r["ID"]), q,
                                           _num(r["Answer"]))


def asdiv(fx):
    """The original ASDiv (CC BY-NC 4.0): GitHub, pinned commit. Only with --include-asdiv."""
    import xml.etree.ElementTree as ET
    rev = _rev("chaochun/nlu-asdiv-dataset")
    url = f"https://raw.githubusercontent.com/chaochun/nlu-asdiv-dataset/{rev}/dataset/ASDiv.xml"
    cache = os.path.join(fx.cache_dir or os.path.expanduser("~/.cache"), f"asdiv-{rev}.xml")
    if not os.path.exists(cache):
        with urllib.request.urlopen(url, timeout=120) as r:
            data = r.read()
        with open(cache, "wb") as f:
            f.write(data)
    root = ET.parse(cache).getroot()
    for p in root.iter("Problem"):
        body, ques = (p.findtext("Body") or "").strip(), (p.findtext("Question") or "").strip()
        ans = (p.findtext("Answer") or "").strip().split(" (")[0].strip()
        try:
            gold = _num(ans)
        except ValueError:
            continue
        yield "AsDiv", "ASDiv", A._row("AsDiv", "chaochun/nlu-asdiv-dataset", p.get("ID"),
                                       f"{body} {ques}".strip(), gold)


def originals(fx):
    """Headroom of the v5.1 sources (arena_sets.CONVERTERS), each under its own key."""
    for conv in A.CONVERTERS:
        for row in conv(fx):
            key = A.ra_dataset_of(row["ra_name"])
            yield FOLD_INTO.get(key, key), None, row


# --- items ------------------------------------------------------------------------------------
def substitute_id(family: str, source_dataset: str, row: dict) -> str:
    h = hashlib.sha256(f"{row['source']}:{row['source_id']}:{A.route_text(row)}".encode()).hexdigest()
    tag = re.sub(r"[^A-Za-z0-9-]", "-", source_dataset)
    return f"arena_{family}_{tag}_{h[:16]}"


def make_item(family: str, source_dataset: str | None, row: dict) -> dict:
    """An added question in the STORED form (arena_sets.to_item: the row kept in metadata.mc
    or metadata.row; the v5.4 view re-renders the prompt), its stored prompt already in the
    v5.2 Fugal wording so the published file carries no RouterArena template. Original-source
    headroom keeps arena_sets.question_id and names its source repo; substitutes get
    arena_<family>_<source tag>_<16 hex of sha256(source:source_id:route_text)>.
    `metadata.source_dataset` never equals the family key (loader.verify_v5_4)."""
    if row["ra_name"] in REGRADED:
        raise ValueError(f"{row['ra_name']} is a regraded subset (not added in v5.4)")
    item = A.to_item(row)
    meta = dict(item["metadata"])
    if source_dataset is not None:
        item["question_id"] = substitute_id(family, source_dataset, row)
        meta["source_dataset"] = source_dataset
    else:
        meta["source_dataset"] = row["source"]
    meta["family"] = family
    if meta["ra_dataset"] != family or meta["source_dataset"] == family:
        raise ValueError(f"{item['question_id']}: family/source labels")
    item["metadata"] = meta
    if A._renders(item):
        item["prompt"] = A.format_prompt(A.stored_row(item), A.ERA_V5_2)
    return item


def gold_self_grades(item: dict) -> bool:
    """A reply that is exactly the gold (boxed) earns a non-zero grade: the gold is usable."""
    metric = graders_arena.METRIC_BY_DATASET[item["metadata"]["ra_dataset"]]
    if metric == graders_arena.CODE:
        return True
    gold = (graders_arena._gold_letter(item["gold"]) if metric == graders_arena.MCQ
            else str(item["gold"]))
    return graders_arena.grade(item, "\\boxed{" + gold + "}") > 0


def route_key(item: dict) -> str:
    return norm_text(item["route_text"])


def stem_of(item: dict) -> str | None:
    mc = (item.get("metadata") or {}).get("mc")
    return norm_text(mc["question"]) if isinstance(mc, dict) else None


# --- family weights ---------------------------------------------------------------------------
def family_weights(ra_rows) -> tuple[dict[str, int], dict[str, int]]:
    """({family: ppm}, {RouterArena dataset: row count}) from RouterArena's full split: every
    dataset's share of the 8,400 rows, FOLD_INTO folded, exact sum 1,000,000 (as arena_sets.shares)."""
    c = Counter(r["Global Index"].split("_")[0] for r in ra_rows)
    fam = Counter()
    for k, v in c.items():
        fam[FOLD_INTO.get(k, k)] += v
    total = sum(fam.values())
    out = {k: (v * 1_000_000) // total for k, v in sorted(fam.items())}
    out[sorted(out)[0]] += 1_000_000 - sum(out.values())
    return out, dict(sorted(c.items()))


def ra_rows_full(fx) -> list[dict]:
    repo, rev = A.ROUTERARENA
    return fx.parquet(repo, "data/full-00000-of-00001.parquet", revision=rev,
                      columns=["Dataset name", "Global Index", "Context", "Question"])


def write_gz(path: str, obj) -> str:
    raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    buf = io.BytesIO()
    with gzip.GzipFile(filename="", mode="wb", fileobj=buf, mtime=0, compresslevel=9) as g:
        g.write(raw)
    data = buf.getvalue()
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "wb") as f:
        f.write(data)
    return hashlib.sha256(data).hexdigest()


# --- build ------------------------------------------------------------------------------------
def build(fx, stored: list[dict], *, include_asdiv: bool, extra_total: int, log=print):
    v52 = A.view_v5_2(stored)
    m52 = A.manifest_v5_2()
    if len(v52) != int(m52["n_questions"]) or A.content_hash(v52) != m52["content_hash"]:
        raise SystemExit("--v52-pool does not match the pinned pool_manifest_v5_2.json")
    ra = ra_rows_full(fx)
    weights, ra_counts = family_weights(ra)
    excl = ExclusionV54(ra)
    del ra
    base_excluded = base_exclusions(stored, excl)

    base_ids = {q["question_id"] for q in v52}
    seen_route = {route_key(q) for q in v52}
    mmlupro_stems = {s for q in v52 if A.dataset_key(q) == "MMLUPro"
                     for s in [stem_of(q)] if s and len(s.split()) >= STEM_MIN_WORDS}
    need = {f: math.ceil(extra_total * w / 1_000_000) for f, w in weights.items()}

    stats = {"loaded": Counter(), "excluded_routerarena": defaultdict(Counter),
             "dup_route_text": Counter(), "dup_mmlupro_stem": Counter(), "already_in_base": Counter(),
             "invalid": Counter(), "added": Counter()}
    # family -> [(order, item)]: original-source headroom (bounded) and substitutes
    origin: dict[str, list] = defaultdict(list)
    subs: dict[str, list] = defaultdict(list)
    mmlu_rows: list[tuple[str, dict]] = []

    def consider(fam, src, row):
        label = src or BASE_SOURCE_LABEL.get(fam, fam)
        if not row["Question"] or row["Answer"] in ("", "None") or (fam not in weights
                                                                   and fam != "MMLU*"):
            stats["invalid"][label] += 1
            return
        stats["loaded"][label] += 1
        hit = excl.hit(row["Context"], row["Question"])
        if hit:
            stats["excluded_routerarena"][label][hit] += 1
            return
        if fam == "MMLU*":                  # family decided after all hard supply is known
            mmlu_rows.append((A._order(f"{row['source']}:{row['source_id']}"), row))
            return
        try:
            item = make_item(fam, src, row)
        except (ValueError, KeyError) as e:
            stats["invalid"][label] += 1
            log(f"  invalid {label}: {e}")
            return
        if item["question_id"] in base_ids:
            stats["already_in_base"][label] += 1
            return
        if not gold_self_grades(item):
            stats["invalid"][label] += 1
            return
        bucket = origin if src is None else subs
        bucket[fam].append((A._order(item["question_id"]), item))
        if src is None and len(origin[fam]) > 4 * need[fam] + 2000:
            origin[fam].sort(key=lambda e: e[0])                # bounded memory
            del origin[fam][2 * need[fam] + 1000:]

    gens = [("originals", originals), ("SuperGPQA", supergpqa), ("MMLU-CF", mmlu_cf),
            ("MMLU", mmlu_all), ("ARC-Challenge", arc_challenge), ("GeoBench-NPEE", geobench_npee),
            ("SVAMP", svamp)]
    if include_asdiv:
        gens.append(("ASDiv", asdiv))
    for name, gen in gens:
        log(f"loading {name}")
        for fam, src, row in gen(fx):
            consider(fam, src, row)

    # Selection, family by family: originals first (pool order), then substitutes (pool order),
    # skipping duplicates of the pool or of an earlier pick.
    added: list[dict] = []

    def take(entries, fam, limit):
        n = 0
        for _o, item in sorted(entries, key=lambda e: (e[0], e[1]["question_id"])):
            if limit is not None and n >= limit:
                break
            src = item["metadata"]["source_dataset"]
            rk = route_key(item)
            if rk in seen_route:
                stats["dup_route_text"][src] += 1
                continue
            st = stem_of(item)
            if src == "cais/mmlu" and st and st in mmlupro_stems:
                stats["dup_mmlupro_stem"][src] += 1
                continue
            seen_route.add(rk)
            base_ids.add(item["question_id"])
            added.append(item)
            stats["added"][src] += 1
            n += 1
        return n

    # Hard families take every substitute they have. cais/mmlu rows are split between the
    # MMLU and MMLUPro families (in pool order) so both last equally long at their shares.
    hard = ("MMLUPro", "MMLU")
    hard_supply = sum(len(origin[f]) + len(subs[f]) for f in hard) + len(mmlu_rows)
    mmlu_target = hard_supply * weights["MMLU"] // sum(weights[f] for f in hard)
    mmlu_rows.sort(key=lambda e: e[0])
    k = max(0, min(len(mmlu_rows), mmlu_target - len(origin["MMLU"]) - len(subs["MMLU"])))
    for i, (_o, row) in enumerate(mmlu_rows):
        fam = "MMLU" if i < k else "MMLUPro"
        row = {**row, "ra_name": fam + row["ra_name"][len("MMLU"):]}
        item = make_item(fam, "cais/mmlu", row)
        subs[fam].append((A._order(item["question_id"]), item))
    short = hard + ("GeoBench", "MusicTheoryBench", "AsDiv")     # take all they have
    for fam in sorted(weights):
        limit = None if fam in short else need[fam]
        got = take(origin[fam], fam, limit)
        if limit is not None:
            limit = max(0, limit - got)
        take(subs[fam], fam, limit)
    return v52, added, weights, ra_counts, stats, need, base_excluded


def summarise(view, weights):
    per_source, per_family = Counter(), Counter()
    for q in view:
        fam = A.dataset_key(q)
        per_family[fam] += 1
        per_source[f"{fam}/{A.source_of(q)}"] += 1
    return dict(sorted(per_source.items())), dict(sorted(per_family.items()))


SUB_WEIGHT_FAMILIES = ("AsDiv", "GeoBench", "MMLU", "MMLUPro", "MusicTheoryBench")
ORIGINAL_FIRST_PPM = 500_000


def _split(total: int, counts: dict[str, int]) -> dict[str, int]:
    """`total` over `counts` in proportion, largest remainder (ties by name), exact sum."""
    n = sum(counts.values())
    out = {k: total * v // n for k, v in counts.items()}
    rest = total - sum(out.values())
    for k in sorted(counts, key=lambda k: (-(total * counts[k] % n), k))[:rest]:
        out[k] += 1
    return out


def family_sub_weights(view) -> dict[str, dict[str, int]]:
    """{family: {source: ppm}} for SUB_WEIGHT_FAMILIES: the original source (the family key:
    the v5.2 rows, arena_sets.source_of) ORIGINAL_FIRST_PPM when it has exam-part questions,
    the substitutes the rest in proportion to their exam-part questions. Every source of the
    family is named (an unnamed source would never be drawn)."""
    counts: dict[str, Counter] = defaultdict(Counter)
    for q in view:
        if A.dataset_key(q) in SUB_WEIGHT_FAMILIES and not A.in_coverage(q["question_id"]):
            counts[A.dataset_key(q)][A.source_of(q)] += 1
    out = {}
    for fam, c in sorted(counts.items()):
        subs = {k: v for k, v in c.items() if k != fam}
        if not subs:
            continue
        orig = ORIGINAL_FIRST_PPM if c.get(fam) else 0
        w = _split(1_000_000 - orig, subs)
        if fam in c:
            w[fam] = orig
        out[fam] = dict(sorted(w.items()))
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--v52-pool", required=True, help="The pinned v5.2 stored pool (.json.gz)")
    ap.add_argument("--cache-dir", default=None, help="Hugging Face cache dir")
    ap.add_argument("--extra-total", type=int, default=EXTRA_TOTAL_V5_4)
    ap.add_argument("--include-asdiv", action="store_true",
                    help="Add the original ASDiv (CC BY-NC 4.0: an owner decision)")
    ap.add_argument("--out-added", required=True, help="Output: the added questions .json.gz")
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()

    with gzip.open(args.v52_pool, "rt", encoding="utf-8") as f:
        stored = json.load(f)
    stored = stored["pool"] if isinstance(stored, dict) else stored
    fx = A.Fetcher(args.cache_dir)
    v52, added, weights, ra_counts, stats, need, base_excluded = build(
        fx, stored, include_asdiv=args.include_asdiv, extra_total=args.extra_total)
    added.sort(key=lambda q: q["question_id"])
    ids = [q["question_id"] for q in added]
    if len(set(ids)) != len(ids):
        raise SystemExit("duplicate question ids")
    sha = write_gz(args.out_added, added)
    view = A.view_v5_4(stored, added, sorted(base_excluded))
    del stored
    chash = A.content_hash(view)
    per_source, per_family = summarise(view, weights)
    sub_weights = family_sub_weights(view)

    srcs = {repo: dict(v) for repo, v in sorted(SOURCES_V5_4.items())
            if args.include_asdiv or repo != "chaochun/nlu-asdiv-dataset"}
    m52 = A.manifest_v5_2()
    manifest = {
        "protocol": "5.4",
        "format": "added questions, stored form (loader.verify_v5_4)",
        "n_questions": len(view),
        "n_added": len(added),
        "added_sha256": sha,
        "content_hash": chash,
        "sub_weights": sub_weights,
        "sub_weights_rule": (f"families {list(SUB_WEIGHT_FAMILIES)}: the original source "
                             f"{ORIGINAL_FIRST_PPM} ppm, substitutes the rest in proportion to "
                             "their exam-part questions; other families draw as one stratum"),
        "v5_2_base": {"n_questions": len(v52), "content_hash": m52["content_hash"],
                      "rule": "every v5.2 item present, byte-identical by question id"},
        "excluded_from_v5_4": sorted(base_excluded),
        "excluded_from_v5_4_by_reason": dict(sorted(Counter(base_excluded.values()).items())),
        "weights_ppm": weights,
        "folded_into": dict(sorted(FOLD_INTO.items())),
        "routerarena_counts": ra_counts,
        "routerarena_revision": A.ROUTERARENA[1],
        "per_family": per_family,
        "per_source": per_source,
        "added_v5_4": {
            "total": len(added),
            "extra_total": args.extra_total,
            "target_new_rows": dict(sorted(need.items())),
            "loaded": dict(sorted(stats["loaded"].items())),
            "excluded_routerarena": {k: dict(sorted(v.items())) for k, v in
                                     sorted(stats["excluded_routerarena"].items())},
            "duplicates_route_text": dict(sorted(stats["dup_route_text"].items())),
            "duplicates_mmlupro_stem": dict(sorted(stats["dup_mmlupro_stem"].items())),
            "already_in_base": dict(sorted(stats["already_in_base"].items())),
            "invalid": dict(sorted(stats["invalid"].items())),
            "added": dict(sorted(stats["added"].items())),
        },
        "sources_v5_4": srcs,
        "sources_v5_1": dict(sorted(A.SOURCES.items())),
        "item_fields_added": {
            "metadata.family": "RouterArena family the row is weighted and graded under "
                               "(= metadata.ra_dataset); absent on v5.2 rows: use ra_dataset",
            "metadata.source_dataset": "the dataset the row really comes from (never the family "
                                       "key); absent on v5.2 rows, whose source is the family "
                                       "key (arena_sets.source_of)",
        },
        "v5_2_stand_ins": BASE_SOURCE_LABEL,
        "exclusion": {"rules": ["exact: arena_sets._identity (context + question)",
                                "shingle: any 12-word shingle of context + question shared "
                                "with any RouterArena question, all datasets",
                                f"letters: letters-only question equal, >= {LETTERS_MIN_CHARS} chars"]},
        "dedup": {"rules": ["normalised route_text (NFKC, casefold, punctuation stripped, "
                            "whitespace collapsed) equal to a pool row or an earlier new row",
                            f"MMLU-sourced row whose normalised stem (>= {STEM_MIN_WORDS} words) "
                            "equals an MMLU-Pro stem"]},
        "wording": m52["wording"],
        "grader_hash": graders_arena.grader_hash(),
        "licences_to_review": m52.get("licences_to_review", {}),
    }
    if args.write_manifest:
        mpath = os.path.join(PKG, MANIFEST_V5_4)
        with open(mpath, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=1, sort_keys=True, ensure_ascii=False)
            f.write("\n")
        print(f"wrote {mpath}")
    print(f"v5.4 view: {len(view)} ({len(v52)} v5.2 + {len(added)} added - "
          f"{len(base_excluded)} excluded)")
    print(f"  content_hash {chash}")
    print(f"  added_sha256 {sha}")
    print(f"  per_family {per_family}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
