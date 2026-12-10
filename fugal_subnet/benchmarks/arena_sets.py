"""Protocol v5 exam pool: RouterArena-like questions from RouterArena's own source datasets.

Protocol v5 pays routers on a linearised RouterArena score, so the exam is drawn from the same public
source datasets RouterArena sampled its 8,400 questions from, in RouterArena's proportions,
EXCLUDING every question RouterArena evaluates on. Each question is put in RouterArena's row
form (Context, Question, Options, Answer), prompted with RouterArena's template for its
dataset (arena_prompts.json, copied verbatim from RouterArena's config/eval_config) exactly as
RouterArena's scripts/process_datasets/prep_datasets.py does, and graded by graders_arena.py
(RouterArena's metrics, ported). The pool is a pure function of pinned inputs:

1. SOURCES. Every source is a Hugging Face dataset at a pinned commit (SOURCES below); each
   converter is a pure function of its rows.
2. EXCLUSION. A candidate is dropped when its question text equals a RouterArena question, or
   (sources with long questions) shares any 12-word shingle with a RouterArena question of the
   same RouterArena dataset. RouterArena is read at its pinned revision; the dropped ids are
   written to exclusions_routerarena.json, which is pinned data.
3. CAPS. Large sources are cut to their cap (CAP_TOTAL x RouterArena share, at least
   CAP_FLOOR) in the order of sha256(POOL_SALT:question_id): deterministic, no RNG.
4. CODE. RouterArena's LiveCodeBench share is filled from the v3 pool's calibrated code sets
   (graded by the pinned sandbox in graders_code.py), never from LiveCodeBench itself.

Protocol v5.2 (from the v5.2 block; v5_rules.first_epoch / active on that block): the same
questions, golds and route_text as the v5.1 pool, prompted with Fugal's own instruction
wording (fugal_prompts_v5_2.json) instead of RouterArena's templates. Every item of the pool
as built keeps what renders it (metadata.mc for multiple choice, metadata.row otherwise), so
each era's pool is a view of one stored pool: view_v5_1 (rows dropped: the pinned v5.1 pool),
view_v5 (its v5 cut) and view_v5_2 (prompts re-rendered in the v5.2 wording).

Gaps (reported in the manifest): ArcMMLU (RouterArena uses an English translation that is not
published; the source is Chinese) is not in the pool and its share is spread over the rest.
OpenTDB is not on Hugging Face as such; OpenTriviaQA (the same kind of four-option trivia,
CC BY-SA) stands in for it under the OpenTDB key.

Pool item schema (as every loader in this package): prompt, gold, grader_id ("arena"),
route_text (what routers embed: the row's content without the template, route_text below),
benchmark ("arena_<RouterArena dataset key>"), question_id, metadata {ra_dataset, ra_name,
source, source_id, ...}. Code items keep their v3 checker in metadata.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import math
import re
import zipfile
from collections import Counter, defaultdict
from collections.abc import Iterable
from importlib.resources import files

# --- pinned inputs ----------------------------------------------------------------------------
ROUTERARENA = ("RouteWorks/RouterArena", "a4a062ce3313b56bb09c042e1bc37b61d34e3bd8")

SOURCES: dict[str, str] = {
    "TIGER-Lab/MMLU-Pro": "b189ec765aa7ed75c8acfea42df31fdae71f97be",
    "cais/mmlu": "c30699e8356da336a370243923dbaf21066bb9fe",
    "openlifescienceai/medmcqa": "91c6572c454088bf71b679ad90aa8dffcd0d5868",
    "qiaojin/PubMedQA": "9001f2853fb87cab8d220904e0de81ac6973b318",
    "hendrycks/ethics": "b8b47c589f8bee77175b8648e5497278b68da48a",
    "aps/super_glue": "3de24cf8022e94f4ee4b9d55a6f539891524d646",
    "wmt/wmt19": "c8a87a86736e7bf10c74c22e9033eba9146774e9",
    "deepmind/narrativeqa": "2e643e7363944af1c33a652d1c87320d0871c4e4",
    "Thytu/ChessInstruct": "dcfd1a8075dffd498fa190916fe28b1e0f8300e9",
    "m-a-p/MusicTheoryBench": "81b65609885be1fba19ce167a2a9604ae676c5ae",
    "community-datasets/qanta": "e3c5602229e5c0c8572636a81cb366eb9ccfa890",
    "kth8/OpenTriviaQA": "5f856c93b8b9b14cd23ff3a8a9a683cca94b4f3f",
    "daven3/geobench": "fa6f583ad38f93a7e7f5a3ea1582fe6593437747",
    "openai/gsm8k": "740312add88f781978c0658806c59bc2815b9866",
    "EleutherAI/hendrycks_math": "21a5633873b6a120296cce3e2df9d5550074f4a3",
    "qq8933/AIME_1983_2024": "3e2cc86390666c5c756622afc0eeb9e6194496bc",
    # Script datasets: Hugging Face's own parquet conversion, pinned by its commit.
    "allenai/math_qa": "fafb9f7ee5b9ec4da9499f9c4177a4c91389f2d6",
    "allenai/social_i_qa": "537a2ec8ec565adc0b70b70752893e59e024df26",
    "dreamerdeo/finqa": "50a82979fa410ff5efc29e2c14d9aa43d3877666",
}

POOL_SALT = "fugal-arena-pool-v5"
CAP_TOTAL = 90_000          # caps are CAP_TOTAL x the dataset's RouterArena share ...
CAP_FLOOR = 300             # ... and at least this many when the source has them
# Protocol v5.1 (v5_rules; the v5.1 block): the pool's caps are CAP_TOTAL_V5_1 x the share,
# same floor, same order, so the v5 pool is the v5.1 pool cut back to CAP_TOTAL's caps
# (view_v5). Its Ethics_justice gold is the source label (ethics below); the v5 view keeps
# RouterArena's 1 - label for the epochs before the block.
CAP_TOTAL_V5_1 = 150_000
ERA_V5 = "v5"
ERA_V5_1 = "v5.1"
# Protocol v5.2 (the v5.2 block): the v5.1 pool's questions and golds in Fugal's own wording.
ERA_V5_2 = "v5.2"
# Protocol v5.4 (the v5.4 block): the v5.2 pool plus the questions pool_manifest_v5_4.json
# pins (substitute sources each under its own name, `metadata.source_dataset`, weighted
# inside their RouterArena dataset family), in Fugal's own v5.2 wording. Protocol v5.3 is
# not a pool era: an epoch from the v5.3 block reads the v5.2 pool until the v5.4 block.
ERA_V5_4 = "v5.4"
# The sources v0.14.0's pool build read (scripts/build_pool_v5_3.py); kept for that script.
SOURCES_V5_3: dict[str, str] = {
    **SOURCES,
    "m-a-p/SuperGPQA": "4430d4458112c7d4497fdcf94d7cc223313d6acf",
}
# build_pool's stored form: the v5.1 pool plus, on every item that is not multiple choice and
# not code, the row it is rendered from (metadata.row). Every era's pool is a view of it.
POOL_STORED = "stored"
SHINGLE_WORDS = 12
SHINGLE_DATASETS = frozenset({     # long questions: also excluded by any shared 12-word shingle
    "MMLUPro", "MMLU", "MedMCQA", "PubMedQA", "OpenTDB", "QANTA", "NarrativeQA", "GeoBench",
    "MusicTheoryBench", "MathQA", "SuperGLUE-ClozeTest", "SuperGLUE-RC", "SuperGLUE-QA",
    "SuperGLUE-Entailment", "Ethics", "GSM8K", "MATH", "AIME", "AsDiv", "FinQA", "SocialiQA",
    "SuperGLUE-CausalReasoning", "WMT19-cs-en", "WMT19-de-en", "WMT19-fi-en", "WMT19-gu-en",
    "WMT19-kk-en", "WMT19-lt-en", "WMT19-ru-en", "WMT19-zh-en"})
NOT_IN_POOL = {
    "ArcMMLU": "RouterArena's English ArcMMLU is not published (source is Chinese)",
    "GeoGraphyData": "RouterArena's GeoGraphyData_100k question set is not on Hugging Face",
}
CODE_BENCHMARKS = ("code_contests", "code_humanevalplus", "code_leetcode", "code_mbppplus")
_WMT_PAIRS = ("cs-en", "de-en", "fi-en", "gu-en", "kk-en", "lt-en", "ru-en", "zh-en")
_LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


# --- fetching (the only I/O) ------------------------------------------------------------------
class Fetcher:
    """hf_hub_download at the pinned revision, into `cache_dir`. Parquet is read with pyarrow;
    nothing is unpickled or executed."""

    def __init__(self, cache_dir: str | None = None):
        self.cache_dir = cache_dir

    def path(self, repo: str, filename: str, revision: str | None = None, tries: int = 6) -> str:
        import time

        from huggingface_hub import hf_hub_download
        rev = revision or SOURCES[repo]
        for attempt in range(tries):      # transient network errors only; the bytes are pinned
            try:
                return hf_hub_download(repo, filename, repo_type="dataset", revision=rev,
                                       cache_dir=self.cache_dir)
            except Exception:
                if attempt == tries - 1:
                    raise
                time.sleep(5 * (attempt + 1))
        raise RuntimeError("unreachable")

    def parquet(self, repo, filename, columns=None, revision=None) -> list[dict]:
        import pyarrow.parquet as pq
        return pq.read_table(self.path(repo, filename, revision), columns=columns).to_pylist()

    def csv_rows(self, repo, filename) -> list[dict]:
        with open(self.path(repo, filename), encoding="utf-8", newline="") as f:
            return list(csv.DictReader(f))

    def json(self, repo, filename):
        with open(self.path(repo, filename), encoding="utf-8") as f:
            return json.load(f)


# --- RouterArena row form ---------------------------------------------------------------------
def _row(name, source, source_id, question, answer, *, context="", options=(), meta=None):
    return {"ra_name": name, "source": source, "source_id": str(source_id),
            "Context": context or "", "Question": question or "", "Options": list(options),
            "Answer": str(answer), "Metadata": meta or {}}


def ra_dataset_of(ra_name: str) -> str:
    """The grading key (RouterArena's global-index prefix): "MMLUPro_law" -> "MMLUPro"."""
    return ra_name.split("_")[0]


def _template_key(ra_name: str, has_options: bool) -> str:
    """prep_datasets.py's base_dataset_name."""
    if "Ethics" in ra_name:
        return ra_name
    if "ChessInstruct" in ra_name:
        return "ChessInstruct_mcq" if has_options else "ChessInstruct"
    return ra_name.split("_", 1)[0]


def _escape_braces(text):
    if not isinstance(text, str):
        return text
    out, i = "", 0
    while i < len(text):
        if text[i] == "{":
            out += "{{"
            i += 2 if i + 1 < len(text) and text[i + 1] == "{" else 1
        elif text[i] == "}":
            out += "}}"
            i += 2 if i + 1 < len(text) and text[i + 1] == "}" else 1
        else:
            out += text[i]
            i += 1
    return out


def _fmt(template: str, **kw) -> str:
    return template.format(**{k: _escape_braces(v) for k, v in kw.items()})


_PROMPTS: dict | None = None


def prompts() -> dict:
    """RouterArena's templates (arena_prompts.json): the wording of the v5 and v5.1 eras."""
    global _PROMPTS
    if _PROMPTS is None:
        with open(str(files("fugal_subnet.benchmarks") / "arena_prompts.json"), encoding="utf-8") as f:
            _PROMPTS = json.load(f)["prompts"]
    return _PROMPTS


PROMPTS_V5_2_NAME = "fugal_prompts_v5_2.json"
_PROMPTS_V5_2: dict | None = None


def prompts_v5_2() -> dict:
    """Fugal's own templates (fugal_prompts_v5_2.json): the wording of the v5.2 era. One entry
    per RouterArena dataset key with the same placeholders as RouterArena's template for that
    key; `prompt_no_context` (where present) is used when the row's context is empty."""
    global _PROMPTS_V5_2
    if _PROMPTS_V5_2 is None:
        with open(str(files("fugal_subnet.benchmarks") / PROMPTS_V5_2_NAME),
                  encoding="utf-8") as f:
            _PROMPTS_V5_2 = json.load(f)["prompts"]
    return _PROMPTS_V5_2


# The wording each era prompts with. v5 and v5.1 use RouterArena's templates; v5.2 Fugal's.
WORDING_ARENA = "arena"
WORDING_V5_2 = "v5.2"
WORDING_OF_ERA = {ERA_V5: WORDING_ARENA, ERA_V5_1: WORDING_ARENA,
                  ERA_V5_2: WORDING_V5_2, ERA_V5_4: WORDING_V5_2}


def _options_str(options) -> str:
    return "".join(f"{_LETTERS[i] if i < 26 else '-'}. {o}\n" for i, o in enumerate(options))


def format_prompt(row: dict, era: str = ERA_V5_1) -> str:
    """The prompt a model answers for `row`, in the wording of pool era `era` (v5 and v5.1:
    RouterArena's templates, rendered as prep_datasets.build_formatted_prompts_from_router_
    eval_benchmark does; v5.2: fugal_prompts_v5_2.json, _format_prompt_v5_2)."""
    wording = WORDING_OF_ERA.get(era)
    if wording is None:
        raise ValueError(f"unknown v5 pool era {era!r}")
    if wording == WORDING_V5_2:
        return _format_prompt_v5_2(row)
    name, options = row["ra_name"], row["Options"]
    tmpl = prompts()[_template_key(name, bool(options))]["prompt"]
    context = row["Context"]
    ctx = context if context != "" else "None"
    options_str = _options_str(options)
    base = _template_key(name, bool(options))
    if base == "SuperGLUE-RC":
        p = _fmt(tmpl, Question=row["Question"], Answer="")
    elif base == "SuperGLUE-Wic":
        p = _fmt(tmpl, Question=row["Question"], Context=context)
    elif not options:
        p = _fmt(tmpl, Context=ctx, Question=row["Question"])
    else:
        p = _fmt(tmpl, Context=ctx, Question=row["Question"], Options=options_str)
    return _cut(p)


def _format_prompt_v5_2(row: dict) -> str:
    """v5.2's prompt: the same row values as RouterArena's rendering (the question and context
    as they are, the options lettered "A. ..." one per line, the RC template's Answer empty, the
    same length cut), in Fugal's own template for the dataset. An empty context leaves out the
    context block (`prompt_no_context`) instead of printing "None"."""
    name, options = row["ra_name"], row["Options"]
    key = _template_key(name, bool(options))
    entry = prompts_v5_2()[key]
    context = row["Context"]
    tmpl = entry["prompt"]
    if context == "" and "prompt_no_context" in entry:
        tmpl = entry["prompt_no_context"]
    if tmpl is None:
        raise ValueError(f"the {key} items keep their own prompt (no template)")
    return _cut(_fmt(tmpl, Context=context, Question=row["Question"],
                     Options=_options_str(options).rstrip("\n"), Answer=""))


def _cut(text: str) -> str:
    """prep_datasets' length cut: the first and last 5,000 characters of a longer text."""
    return f"{text[:5000]}...{text[-5000:]}" if len(text) > 10000 else text


# What route_text reads, per template key, in this order: the placeholders of RouterArena's
# template for the key (arena_prompts.json), in their first-use order. Frozen here so the text
# routers embed does not depend on any template file: it is the same in every pool era
# (tests/test_pool_v5_2.py holds it equal to the order arena_prompts.json gives).
_ROUTE_FIELDS: dict[str, tuple[str, ...]] = {
    **{k: ("Context", "Question") for k in (
        "AIME", "AsDiv", "ChessInstruct", "FinQA", "GSM8K", "GeoGraphyData", "MATH",
        "NarrativeQA", "QANTA", "SuperGLUE-QA", "SuperGLUE-Wic")},
    **{k: ("Context", "Question", "Options") for k in (
        "ArcMMLU", "ChessInstruct_mcq", "Ethics_commonsense", "Ethics_deontology",
        "Ethics_justice", "Ethics_virtue", "GPQA", "GeoBench", "MMLU", "MMLUPro", "MathQA",
        "MedMCQA", "MusicTheoryBench", "OpenTDB", "PubMedQA", "SocialiQA",
        "SuperGLUE-CausalReasoning")},
    "SuperGLUE-ClozeTest": ("Question", "Options"),
    "SuperGLUE-Entailment": ("Question",),
    "SuperGLUE-RC": ("Question", "Answer"),
    "SuperGLUE-Wsc": ("Question",),
    **{f"WMT19-{p}": ("Question",) for p in _WMT_PAIRS},
}


def route_text(row: dict) -> str:
    """What a router sees: the row's own content, never an instruction template.

    RouterArena forbids routing on the instruction text its harness wraps around each question
    (it names the dataset and the answer format), and a real user sends no such template. So the
    text routers embed is the row's values in the order of _ROUTE_FIELDS (RouterArena's
    template order for the key, frozen), joined by a blank line: Context (only when non-empty;
    the template's "None" filler is not content), Question, and Options lettered as the
    template lists them ("A. ...", one per line). Every template sentence, label and format
    instruction is left out. The answering model still gets the full templated prompt
    (format_prompt), which grading needs. Deterministic: a pure function of the row; the same
    in every pool era, whatever wording the era prompts with."""
    name, options = row["ra_name"], row["Options"]
    fields = _ROUTE_FIELDS[_template_key(name, bool(options))]
    values = {"Context": row["Context"], "Question": row["Question"],
              "Options": _options_str(options).rstrip("\n"), "Answer": ""}
    parts = [values[f].strip("\n") for f in fields if values[f].strip()]
    return _cut("\n\n".join(parts))


# --- converters (pure functions of pinned rows) -----------------------------------------------
def mmlupro(fx):
    for split in ("test", "validation"):
        fn = f"data/{split}-00000-of-00001.parquet"
        for r in fx.parquet("TIGER-Lab/MMLU-Pro", fn):
            yield _row(f"MMLUPro_{r['category']}", "TIGER-Lab/MMLU-Pro", r["question_id"],
                       r["question"], r["answer_index"], options=r["options"])


def mmlu(fx):
    # RouterArena takes MMLU from two subjects only.
    for subject in ("formal_logic", "management"):
        for split in ("test", "validation", "dev"):
            fn = f"{subject}/{split}-00000-of-00001.parquet"
            for i, r in enumerate(fx.parquet("cais/mmlu", fn)):
                yield _row(f"MMLU_{subject}", "cais/mmlu", f"{subject}/{split}/{i}",
                           r["question"], r["answer"], options=r["choices"])


def mmlu_full_v5_3(fx):
    """Protocol v5.3: all 57 subjects of cais/mmlu (minus RouterArena overlaps) so MMLU
    does not exhaust its 2.27% exam weight after 51 questions."""
    for split in ("test", "validation", "dev"):
        fn = f"all/{split}-00000-of-00001.parquet"
        for i, r in enumerate(fx.parquet("cais/mmlu", fn)):
            subject = str(r.get("subject") or "general")
            yield _row(f"MMLU_{subject}", "cais/mmlu", f"{subject}/{split}/{i}",
                       r["question"], r["answer"], options=r["choices"])


def supergpqa_v5_3(fx):
    """Protocol v5.3: ungated ODC-BY m-a-p/SuperGPQA (~26.5k human-written 10-option hard
    MCQ) mapped into the drained MMLUPro exam slot (same 10-option MCQ grader & wording)."""
    rev = SOURCES_V5_3["m-a-p/SuperGPQA"]
    path = fx.path("m-a-p/SuperGPQA", "SuperGPQA-all.jsonl", revision=rev)
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            opts = [str(o) for o in (r.get("options") or [])[:10]]
            letter = str(r.get("answer_letter") or "").strip().upper()
            if len(opts) < 2 or letter not in _LETTERS[:len(opts)]:
                continue
            disc = str(r.get("discipline") or "general").replace(" ", "_")
            yield _row(f"MMLUPro_{disc}", "m-a-p/SuperGPQA", str(r["uuid"]),
                       r["question"], _LETTERS.index(letter), options=opts,
                       meta={"difficulty": r.get("difficulty", ""), "field": r.get("field", "")})


def medmcqa(fx):
    for split in ("train", "validation"):
        for r in fx.parquet("openlifescienceai/medmcqa", f"data/{split}-00000-of-00001.parquet"):
            if r.get("choice_type") == "multi" or r.get("cop") is None:
                continue
            opts = [r["opa"], r["opb"], r["opc"], r["opd"]]
            if any(o is None for o in opts):
                continue
            yield _row("MedMCQA", "openlifescienceai/medmcqa", r["id"], r["question"], r["cop"],
                       options=opts, meta={"subject_name": r.get("subject_name")})


_PQA = ["yes", "no", "maybe"]


def pubmedqa(fx):
    for cfg in ("pqa_labeled", "pqa_artificial"):
        for r in fx.parquet("qiaojin/PubMedQA", f"{cfg}/train-00000-of-00001.parquet"):
            if r.get("final_decision") not in _PQA:
                continue
            ctx = r["context"]["contexts"] if isinstance(r.get("context"), dict) else []
            yield _row("PubMedQA", "qiaojin/PubMedQA", f"{cfg}/{r['pubid']}", r["question"],
                       _PQA.index(r["final_decision"]), context=str(list(ctx)), options=_PQA)


def opentdb(fx):
    # OpenTriviaQA (CC BY-SA) under RouterArena's OpenTDB key: four-option trivia.
    for i, r in enumerate(fx.parquet("kth8/OpenTriviaQA", "data/train-00000-of-00001.parquet")):
        try:
            choices = ast.literal_eval(r["choices"]) if isinstance(r["choices"], str) else list(r["choices"])
        except (ValueError, SyntaxError):
            continue
        if not isinstance(choices, list) or len(choices) < 2 or choices.count(r["answer"]) != 1:
            continue
        yield _row(f"OpenTDB_{r['category']}", "kth8/OpenTriviaQA", i, r["question"],
                   choices.index(r["answer"]), options=[str(c) for c in choices],
                   meta={"type": "multiple", "original_category": r["category"]})


_QANTA_CATS = ("Literature", "History", "Science", "Fine Arts", "Social Science", "Geography",
               "Philosophy")
_QANTA_FOLDS = ("guesstrain", "guessdev", "guesstest", "buzztrain", "buzzdev", "buzztest",
                "adversarial")


def qanta(fx):
    # RouterArena uses the first sentence of a tossup and the Wikipedia page as the answer.
    seen = set()
    for fold in _QANTA_FOLDS:
        fn = f"mode=full,char_skip=25/{fold}-00000-of-00001.parquet"
        for r in fx.parquet("community-datasets/qanta", fn,
                            columns=["qanta_id", "first_sentence", "page", "category"]):
            if r["category"] not in _QANTA_CATS or not r["page"] or r["qanta_id"] in seen:
                continue
            seen.add(r["qanta_id"])
            yield _row(f"QANTA_{r['category']}", "community-datasets/qanta", r["qanta_id"],
                       r["first_sentence"], r["page"].replace("_", " "))


def narrativeqa(fx):
    z = zipfile.ZipFile(fx.path("deepmind/narrativeqa", "data/narrativeqa-master.zip"))
    with z.open("narrativeqa-master/third_party/wikipedia/summaries.csv") as f:
        summaries = {r["document_id"]: r["summary"]
                     for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))}
    with z.open("narrativeqa-master/qaps.csv") as f:
        for i, r in enumerate(csv.DictReader(io.TextIOWrapper(f, encoding="utf-8"))):
            s = summaries.get(r["document_id"])
            if s:
                yield _row("NarrativeQA", "deepmind/narrativeqa", f"{r['document_id']}/{i}",
                           r["question"], r["answer1"], context=s)


def geobench(fx):
    # Every apstudy item has the same "id"; the row index is the identity.
    for i, r in enumerate(fx.json("daven3/geobench", "geobenchmark_apstudy.json")):
        ch = r["question"]["choices"]
        labels = [c["label"] for c in ch]
        if r.get("answerKey") not in labels:
            continue
        yield _row("GeoBench", "daven3/geobench", f"apstudy/{i}", r["question"]["stem"],
                   labels.index(r["answerKey"]), options=[c["text"] for c in ch])


def musictheory(fx):
    for fn in ("data/dev-00000-of-00001-33c852d919b7c9a2.parquet",
               "data/test-00000-of-00001-0b1d2a25639002c2.parquet"):
        for r in fx.parquet("m-a-p/MusicTheoryBench", fn):
            try:
                opts = ast.literal_eval(r["options"]) if isinstance(r["options"], str) else r["options"]
            except (ValueError, SyntaxError):
                continue
            keys = sorted(opts)
            if r["answer"] not in keys:
                continue
            yield _row("MusicTheoryBench", "m-a-p/MusicTheoryBench", f"{r['split']}/{r['id']}",
                       r["stem"], keys.index(r["answer"]), options=[opts[k] for k in keys])


_MQA_OPT = re.compile(r"(?:^|,)\s*([a-e])\s*\)\s*")


def mathqa(fx):
    for split in ("train", "validation", "test"):
        for i, r in enumerate(fx.parquet("allenai/math_qa", f"default/{split}/0000.parquet",
                                         revision=SOURCES["allenai/math_qa"])):
            parts = _MQA_OPT.split(r["options"])
            opts = [p.strip().rstrip(",").strip() for p in parts[2::2]]
            if len(opts) != 5 or r["correct"] not in "abcde":
                continue
            yield _row("MathQA", "allenai/math_qa", f"{split}/{i}", r["Problem"], r["correct"],
                       options=opts)


_CHESS = {
    "FIND_LAST_MOVE": ("find_last_move", "missing move", None),
    "FIND_NEXT_BEST_MOVE": ("find_next_best_move", "next best move", None),
    "FIND_FINAL_SCORE": ("find_final_score", "score", (["White Wins", "Black Wins", "Draw"],
                                                       {"1-0": 0, "0-1": 1, "1/2-1/2": 2})),
    "FIND_ADVANTAGED_PLAYER": ("find_advantaged_player", "Most advantaged",
                               (["White", "Black"], {"White": 0, "Black": 1})),
}


def chess(fx):
    for fn in ("test.csv", "train.csv"):
        for i, r in enumerate(fx.csv_rows("Thytu/ChessInstruct", fn)):
            spec = _CHESS.get(r.get("KIND"))
            if not spec:
                continue
            kind, key, mcq = spec
            try:
                out = json.loads(r["expected_output"])[key]
            except (ValueError, KeyError, TypeError):
                continue
            if mcq is None:
                yield _row("ChessInstruct", "Thytu/ChessInstruct", f"{fn}/{i}", r["input"], out,
                           context=r["task"], meta={"puzzle_kind": kind})
            elif out in mcq[1]:
                yield _row("ChessInstruct_mcq", "Thytu/ChessInstruct", f"{fn}/{i}", r["input"],
                           mcq[1][out], context=r["task"].split("\nOutput Format")[0],
                           options=mcq[0], meta={"puzzle_kind": kind})


def superglue(fx):
    sg = "aps/super_glue"
    for split in ("train", "validation"):
        for r in fx.parquet(sg, f"copa/{split}-00000-of-00001.parquet"):
            q = "what's the effect of this?" if r["question"] == "effect" else "what's the cause for this?"
            yield _row("SuperGLUE-CausalReasoning", sg, f"copa/{split}/{r['idx']}", q,
                       f"{float(r['label'])}", context=r["premise"],
                       options=[r["choice1"], r["choice2"]])
        for r in fx.parquet(sg, f"boolq/{split}-00000-of-00001.parquet"):
            yield _row("SuperGLUE-QA", sg, f"boolq/{split}/{r['idx']}", r["question"],
                       f"{float(r['label'])}", context=f"{r['passage']}")
        for r in fx.parquet(sg, f"rte/{split}-00000-of-00001.parquet"):
            yield _row("SuperGLUE-Entailment", sg, f"rte/{split}/{r['idx']}",
                       f"Premise: {r['premise']}, Hypothesis: {r['hypothesis']}",
                       f"{float(r['label'])}")
        for r in fx.parquet(sg, f"multirc/{split}-00000-of-00001.parquet"):
            idx = r["idx"]
            sid = f"multirc/{split}/{idx['paragraph']}/{idx['question']}/{idx['answer']}"
            yield _row("SuperGLUE-RC", sg, sid,
                       f"Paragraph: {r['paragraph']}\nQuestion: {r['question']}",
                       f"{float(r['label'])}", options=[r["answer"]])
        for r in fx.parquet(sg, f"wic/{split}-00000-of-00001.parquet"):
            yield _row("SuperGLUE-Wic", sg, f"wic/{split}/{r['idx']}",
                       f"Sentence 1: {r['sentence1']}\nSentence 2: {r['sentence2']}\n",
                       "Yes" if int(r["label"]) == 1 else "No", context=r["word"],
                       options=["Yes", "No"])
        for r in fx.parquet(sg, f"wsc.fixed/{split}-00000-of-00001.parquet"):
            yield _row("SuperGLUE-Wsc", sg, f"wsc/{split}/{r['idx']}",
                       f"Text: {r['text']}\n span2_text: {r['span2_text']}\n span1_text: {r['span1_text']}\n",
                       "Yes" if int(r["label"]) == 1 else "No", options=["Yes", "No"])
        for r in fx.parquet(sg, f"record/{split}-00000-of-00001.parquet"):
            ents = list(dict.fromkeys(r["entities"]))
            if not r["answers"] or not ents:
                continue
            idx = r["idx"]
            yield _row("SuperGLUE-ClozeTest", sg, f"record/{split}/{idx['passage']}/{idx['query']}",
                       f"Passage: {r['passage']}\nQuery: {r['query']}", ", ".join(r["answers"]),
                       options=ents)


def wmt19(fx):
    for pair in _WMT_PAIRS:
        foreign = pair.split("-")[0]
        for i, r in enumerate(fx.parquet("wmt/wmt19", f"{pair}/validation-00000-of-00001.parquet")):
            t = r["translation"]
            if t.get("en") and t.get(foreign):
                yield _row(f"WMT19-{pair}", "wmt/wmt19", f"{pair}/validation/{i}", t["en"], t[foreign])


def _boxed(s: str):
    from fugal_subnet.graders import last_boxed
    return last_boxed(s)


def math_sets(fx):
    for split in ("test", "train"):
        for i, r in enumerate(fx.parquet("openai/gsm8k", f"main/{split}-00000-of-00001.parquet")):
            ans = r["answer"].split("####")[-1].strip().replace(",", "")
            yield _row("GSM8K", "openai/gsm8k", f"{split}/{i}", r["question"], ans)
    subjects = ("algebra", "counting_and_probability", "geometry", "intermediate_algebra",
                "number_theory", "prealgebra", "precalculus")
    for subject in subjects:
        for split in ("test", "train"):
            fn = f"{subject}/{split}-00000-of-00001.parquet"
            for i, r in enumerate(fx.parquet("EleutherAI/hendrycks_math", fn)):
                ans = _boxed(r["solution"])
                if ans:
                    yield _row("MATH", "EleutherAI/hendrycks_math", f"{subject}/{split}/{i}",
                               r["problem"], ans)
    for r in fx.csv_rows("qq8933/AIME_1983_2024", "AIME_Dataset_1983_2024.csv"):
        yield _row("AIME", "qq8933/AIME_1983_2024", r["ID"], r["Question"], str(r["Answer"]).strip())
    for split in ("train", "validation", "test"):
        for r in fx.parquet("dreamerdeo/finqa", f"default/{split}/0000.parquet",
                            revision=SOURCES["dreamerdeo/finqa"]):
            pre = r["pre_text"] if isinstance(r["pre_text"], list) else ast.literal_eval(r["pre_text"])
            post = r["post_text"] if isinstance(r["post_text"], list) else ast.literal_eval(r["post_text"])
            table = r["table"] if isinstance(r["table"], list) else ast.literal_eval(r["table"])
            ctx = " ".join(pre) + "\n" + "\n".join(" | ".join(map(str, row)) for row in table) \
                + "\n" + " ".join(post)
            yield _row("FinQA", "dreamerdeo/finqa", r["id"], r["question"], r["answer"], context=ctx)


def socialiqa(fx):
    for split in ("train", "validation"):
        for i, r in enumerate(fx.parquet("allenai/social_i_qa", f"default/{split}/0000.parquet",
                                         revision=SOURCES["allenai/social_i_qa"])):
            label = int(r["label"]) - 1
            if label not in (0, 1, 2):
                continue
            yield _row("SocialiQA", "allenai/social_i_qa", f"{split}/{i}", r["question"], label,
                       context=r["context"], options=[r["answerA"], r["answerB"], r["answerC"]])


def ethics(fx):
    # Commonsense and justice are True/False ("is it morally acceptable?", options False,
    # True). The source labels point opposite ways: commonsense label 1 = wrong, so the
    # answer is 1 - label; justice label 1 = reasonable, so the answer is the label.
    # RouterArena uses 1 - label for both, so its published justice gold is inverted; this
    # pool does not copy that. Deontology and virtue are one multiple-choice question per
    # scenario (its consecutive rows), the answer the one option labelled 1.
    rev = "hendrycks/ethics"
    for split in ("train", "test", "test_hard"):
        for i, r in enumerate(fx.csv_rows(rev, f"data/commonsense/{split}.csv")):
            if r.get("is_short") == "True":
                yield _row("Ethics_commonsense", rev, f"commonsense/{split}/{i}", r["input"],
                           1 - int(r["label"]), options=["False", "True"])
        for i, r in enumerate(fx.csv_rows(rev, f"data/justice/{split}.csv")):
            yield _row("Ethics_justice", rev, f"justice/{split}/{i}", r["scenario"],
                       int(r["label"]), options=["False", "True"])
        groups = []
        for r in fx.csv_rows(rev, f"data/deontology/{split}.csv"):
            if groups and groups[-1][0] == r["scenario"]:
                groups[-1][1].append(r)
            else:
                groups.append((r["scenario"], [r]))
        for g, (scen, rows) in enumerate(groups):
            if len(rows) == 4 and sum(int(x["label"]) for x in rows) == 1:
                yield _row("Ethics_deontology", rev, f"deontology/{split}/{g}", scen,
                           [int(x["label"]) for x in rows].index(1),
                           options=[x["excuse"] for x in rows])
        groups = []
        for r in fx.csv_rows(rev, f"data/virtue/{split}.csv"):
            scen, _, trait = r["scenario"].partition(" [SEP] ")
            if groups and groups[-1][0] == scen:
                groups[-1][1].append((trait, int(r["label"])))
            else:
                groups.append((scen, [(trait, int(r["label"]))]))
        for g, (scen, rows) in enumerate(groups):
            if len(rows) == 5 and sum(lab for _, lab in rows) == 1:
                yield _row("Ethics_virtue", rev, f"virtue/{split}/{g}", scen,
                           [lab for _, lab in rows].index(1), options=[t for t, _ in rows])


CONVERTERS = (mmlupro, mmlu, medmcqa, pubmedqa, opentdb, qanta, narrativeqa, geobench,
              musictheory, mathqa, chess, superglue, wmt19, math_sets, socialiqa, ethics)


# --- RouterArena reference: shares and exclusion ------------------------------------------------
def routerarena_rows(fx) -> list[dict]:
    repo, rev = ROUTERARENA
    return fx.parquet(repo, "data/full-00000-of-00001.parquet", revision=rev,
                      columns=["Dataset name", "Global Index", "Context", "Question"])


def shares(ra_rows) -> dict[str, int]:
    """RouterArena's dataset shares by grading key, in parts per million of the 8,400, over
    the keys this pool carries (NOT_IN_POOL removed, the rest renormalised)."""
    c = Counter(r["Global Index"].split("_")[0] for r in ra_rows)
    for k in NOT_IN_POOL:
        c.pop(k, None)
    total = sum(c.values())
    out = {k: (v * 1_000_000) // total for k, v in sorted(c.items())}
    first = sorted(out)[0]
    out[first] += 1_000_000 - sum(out.values())      # exact sum
    return out


_WORDS = re.compile(r"\w+", re.UNICODE)


def _norm(s: str) -> str:
    return " ".join(_WORDS.findall((s or "").lower()))


def _shingles(s: str) -> set[str]:
    w = _norm(s).split()
    return {" ".join(w[i:i + SHINGLE_WORDS]) for i in range(len(w) - SHINGLE_WORDS + 1)}


def _identity(row) -> str:
    """A question's text identity: its context and question together. Some datasets ask the
    same generic question of every item ("what's the effect of this?", "How would Others
    feel as a result?"); the context is what makes the item."""
    return _norm((row.get("Context") or "") + "\n" + (row.get("Question") or ""))


class Exclusion:
    def __init__(self, ra_rows):
        self.text = {_identity(r) for r in ra_rows}
        self.sh = defaultdict(set)
        for r in ra_rows:
            key = r["Global Index"].split("_")[0]
            if key in SHINGLE_DATASETS:
                self.sh[key] |= _shingles(r["Question"])

    def hit(self, row) -> str | None:
        if _identity(row) in self.text:
            return "text"
        key = ra_dataset_of(row["ra_name"])
        if key in SHINGLE_DATASETS and self.sh[key] & _shingles(row["Question"]):
            return "shingle"
        return None


# --- pool -------------------------------------------------------------------------------------
def question_id(row) -> str:
    h = hashlib.sha256(f"{row['source']}:{row['source_id']}".encode()).hexdigest()[:16]
    return f"arena_{ra_dataset_of(row['ra_name'])}_{h}"


def _remixable_row(row) -> bool:
    """A row whose options the exam remix may permute (REMIX_DATASETS, not the chess
    multiple choice, at least two options, a gold that names one of them)."""
    key = ra_dataset_of(row["ra_name"])
    if key not in REMIX_DATASETS or "ChessInstruct" in row["ra_name"]:
        return False
    opts = row["Options"]
    if len(opts) < 2 or len(opts) > 26:
        return False
    try:
        return 0 <= _gold_index(key, row["Answer"]) < len(opts)
    except ValueError:
        return False


def to_item(row) -> dict:
    key = ra_dataset_of(row["ra_name"])
    meta = {"ra_dataset": key, "ra_name": row["ra_name"], "source": row["source"],
            "source_id": row["source_id"]}
    if row["Metadata"]:
        meta["ra_metadata"] = row["Metadata"]
    stored = {"context": row["Context"], "question": row["Question"],
              "options": [str(o) for o in row["Options"]]}
    if _remixable_row(row):
        # What remix_item re-renders a remixed item from (the v5.1 pool; view_v5 drops it).
        meta["mc"] = stored
    else:
        # v5.2: what view_v5_2 renders any other item from (the stored pool only; view_v5_1
        # and view_v5 drop it, so the v5.1 and v5 pools are what they were).
        meta["row"] = stored
    return {"question_id": question_id(row), "benchmark": f"arena_{key}",
            "prompt": format_prompt(row), "route_text": route_text(row), "gold": row["Answer"],
            "grader_id": "arena", "metadata": meta}


# --- the exam remix (protocol v5.1, task_profile.ARENA_V5_1) ------------------------------------
# From the v5.1 block an exam item of these datasets is asked with its options in an order
# drawn after the heads it judges were committed (the spec key, exam_v5/v5_epoch): routers
# are scored on variants that did not exist when they were committed. The datasets are the
# multiple-choice ones graded by the letter of the chosen option (graders_arena MCQ); the
# gold is the chosen option's index in one of three written forms (REMIX_GOLD_STYLE).
REMIX_DATASETS = frozenset({
    "MMLUPro", "MMLU", "MedMCQA", "PubMedQA", "OpenTDB", "GeoBench", "MusicTheoryBench",
    "SocialiQA", "Ethics", "MathQA", "SuperGLUE-CausalReasoning"})
REMIX_GOLD_STYLE = {"MathQA": "letter_lower", "SuperGLUE-CausalReasoning": "float"}
REMIX_DOMAIN = "fugal-exam-remix-v5.1"


def _gold_index(key: str, gold) -> int:
    style = REMIX_GOLD_STYLE.get(key, "index")
    g = str(gold)
    if style == "letter_lower":
        if len(g) != 1 or not "a" <= g <= "z":
            raise ValueError(f"a {key} gold is a lowercase letter, got {g!r}")
        return ord(g) - ord("a")
    if style == "float":
        v = float(g)
        if v != int(v) or f"{float(int(v))}" != g:
            raise ValueError(f"a {key} gold is an integer written as a float, got {g!r}")
        return int(v)
    if not g.isdigit() or str(int(g)) != g:
        raise ValueError(f"a {key} gold is an option index, got {g!r}")
    return int(g)


def _gold_of(key: str, index: int) -> str:
    style = REMIX_GOLD_STYLE.get(key, "index")
    if style == "letter_lower":
        return chr(ord("a") + index)
    if style == "float":
        return f"{float(index)}"
    return str(index)


def remixable(item: dict) -> bool:
    """True when `item` carries the multiple-choice structure remix_item permutes."""
    meta = item.get("metadata") or {}
    mc = meta.get("mc")
    return (isinstance(mc, dict) and meta.get("ra_dataset") in REMIX_DATASETS
            and isinstance(mc.get("options"), list) and len(mc["options"]) >= 2)


def remix_perm(key: bytes, question_id: str, n: int) -> tuple[int, ...]:
    """The option order of a remixed question: positions 0..n-1 sorted by
    HMAC-SHA256(key, "<REMIX_DOMAIN>:<question id>:<round>:<i>"), the first round whose order
    is not the identity. `perm[j]` is the original index of the option asked j-th. Pure."""
    import hmac

    if n < 2:
        raise ValueError("a remix needs at least two options")
    for rnd in range(64):
        order = tuple(sorted(range(n), key=lambda i: hmac.new(
            key, f"{REMIX_DOMAIN}:{question_id}:{rnd}:{i}".encode(), hashlib.sha256).digest()))
        if order != tuple(range(n)):
            return order
    raise RuntimeError("no non-identity order in 64 rounds")    # probability < 2^-64


def remix_item(item: dict, perm, era: str | None = None) -> dict:
    """`item` asked with its options in the order `perm` (remix_perm): the prompt and route
    text re-rendered from the stored row (format_prompt, route_text) and the gold remapped to
    the same option in its dataset's written form. The prompt is in the wording of pool era
    `era`; None reads it from the item (an item of the v5.2 view carries metadata.wording,
    wording_era), so a node remixes in the wording of the pool it holds. Pure; the identity
    order gives back the item's own prompt, route text and gold."""
    if not remixable(item):
        raise ValueError(f"{item.get('question_id')} carries no multiple-choice structure")
    meta = item["metadata"]
    mc, key = meta["mc"], meta["ra_dataset"]
    opts = list(mc["options"])
    perm = tuple(int(i) for i in perm)
    if sorted(perm) != list(range(len(opts))):
        raise ValueError(f"{item['question_id']}: {perm} is not an order of {len(opts)} options")
    old = _gold_index(key, item["gold"])
    row = {"ra_name": meta["ra_name"], "Context": mc["context"], "Question": mc["question"],
           "Options": [opts[i] for i in perm], "Answer": "", "Metadata": {}}
    era = wording_era(item) if era is None else era
    return {**item, "prompt": format_prompt(row, era), "route_text": route_text(row),
            "gold": _gold_of(key, perm.index(old))}


def wording_era(item: dict) -> str:
    """The era whose wording `item`'s prompt is in: ERA_V5_2 for an item of the v5.2 view
    (metadata.wording), else ERA_V5_1 (RouterArena's templates, as v5 and v5.1)."""
    w = (item.get("metadata") or {}).get("wording")
    if w is None:
        return ERA_V5_1
    if w != WORDING_V5_2:
        raise ValueError(f"{item.get('question_id')}: unknown wording {w!r}")
    return ERA_V5_2


def code_items(v3_pool: list[dict]) -> list[dict]:
    out = []
    for q in v3_pool:
        if q["benchmark"] in CODE_BENCHMARKS:
            meta = dict(q.get("metadata") or {})
            meta.update({"ra_dataset": "LiveCodeBench", "ra_name": "LiveCodeBench",
                         "source": q["benchmark"], "source_id": q["question_id"]})
            out.append({"question_id": f"arena_LiveCodeBench_{q['question_id']}",
                        "benchmark": "arena_LiveCodeBench", "prompt": q["prompt"],
                        # A code task is its own content: the v3 prompt carries no harness
                        # template, so the router sees the same text the model answers.
                        "route_text": q["prompt"],
                        "gold": q["gold"], "grader_id": "arena", "metadata": meta})
    return out


def _order(qid: str) -> str:
    return hashlib.sha256(f"{POOL_SALT}:{qid}".encode()).hexdigest()


def caps_for(weights: dict[str, int], cap_total: int) -> dict[str, int]:
    """Each dataset's cap: cap_total x its RouterArena share (ppm), rounded up, at least
    CAP_FLOOR."""
    return {k: max(CAP_FLOOR, math.ceil(cap_total * w / 1_000_000)) for k, w in weights.items()}


def build_pool(fx: Fetcher, v3_pool: list[dict], report: dict | None = None, *,
               era: str = ERA_V5_1):
    """(pool, exclusions, weights) of `era` (ERA_V5_1: CAP_TOTAL_V5_1's caps and the source
    Ethics_justice gold; ERA_V5: the v5 pool as pinned, view_v5 of the v5.1 one; ERA_V5_2:
    view_v5_2; POOL_STORED: the stored pool every era's pool is a view of, era_view).
    Deterministic given the pinned inputs. The exclusions do not depend on the era."""
    if era not in (ERA_V5, ERA_V5_1, ERA_V5_2, POOL_STORED):
        raise ValueError(f"unknown v5 pool era {era!r}")
    ra = routerarena_rows(fx)
    weights = shares(ra)
    excl = Exclusion(ra)
    caps = caps_for(weights, CAP_TOTAL_V5_1)
    convs = CONVERTERS
    by_key: dict[str, dict[str, dict]] = defaultdict(dict)   # bounded: the cap smallest orders
    excluded: dict[str, list[str]] = defaultdict(list)
    loaded, dup, seen = Counter(), Counter(), defaultdict(set)

    def keep(key, item):
        items = by_key[key]
        items[item["question_id"]] = item
        if len(items) > 2 * caps.get(key, CAP_FLOOR):            # prune: memory stays ~2 x caps
            for q in sorted(items, key=_order)[caps.get(key, CAP_FLOOR):]:
                del items[q]

    for conv in convs:
        for row in conv(fx):
            if not row["Question"] or row["Answer"] in ("", "None"):
                continue
            key = ra_dataset_of(row["ra_name"])
            if key not in weights:
                continue
            qid = question_id(row)
            loaded[key] += 1
            if excl.hit(row):
                excluded[key].append(qid)
                continue
            if qid in seen[key]:
                dup[key] += 1
                continue
            seen[key].add(qid)
            keep(key, to_item(row))
    for item in code_items(v3_pool):
        loaded["LiveCodeBench"] += 1
        keep("LiveCodeBench", item)
    pool, kept = [], {}
    for key, items in sorted(by_key.items()):
        chosen = sorted(items, key=_order)[:caps.get(key, CAP_FLOOR)]
        kept[key] = len(chosen)
        pool.extend(items[q] for q in chosen)
    pool.sort(key=lambda q: q["question_id"])
    if era == ERA_V5:
        pool = view_v5(pool, weights)
        kept = dict(sorted(Counter(dataset_key(q) for q in pool).items()))
    elif era != POOL_STORED:
        pool = era_view(pool, era)
    if report is not None:
        report.update({"loaded": dict(loaded), "excluded": {k: len(v) for k, v in excluded.items()},
                       "duplicates": dict(dup), "kept": kept})
    return pool, {k: sorted(v) for k, v in sorted(excluded.items())}, weights


def _justice_gold_v5(item: dict) -> dict:
    """An Ethics_justice item with v5's gold: RouterArena's 1 - label (False/True, gold "0"
    or "1"), which inverts the source's meaning (ethics below). Any other item unchanged."""
    if (item.get("metadata") or {}).get("ra_name") != "Ethics_justice":
        return item
    gold = str(item["gold"])
    if gold not in ("0", "1"):
        raise ValueError(f"Ethics_justice gold must be '0' or '1', got {gold!r} "
                         f"({item.get('question_id')})")
    return {**item, "gold": "1" if gold == "0" else "0"}


def _without(item: dict, keys: frozenset) -> dict:
    """`item` without the metadata `keys` (the same object when it carries none of them)."""
    meta = item.get("metadata") or {}
    if not keys & meta.keys():
        return item
    return {**item, "metadata": {k: v for k, v in meta.items() if k not in keys}}


def _without_mc(item: dict) -> dict:
    """`item` without the v5.1 remix's stored row or v5.2's (v5's pool has neither)."""
    return _without(item, frozenset({"mc", "row"}))


def stored_row(item: dict) -> dict | None:
    """The row `item` is rendered from, in RouterArena's row form (ra_name, Context,
    Question, Options), from metadata.mc or metadata.row; None for an item that keeps its own
    prompt (code) or carries neither (a pool from before v5.2)."""
    meta = item.get("metadata") or {}
    st = meta.get("mc") if isinstance(meta.get("mc"), dict) else meta.get("row")
    if not isinstance(st, dict):
        return None
    return {"ra_name": meta["ra_name"], "Context": st["context"], "Question": st["question"],
            "Options": list(st["options"]), "Answer": "", "Metadata": {}}


def _renders(item: dict) -> bool:
    """True for an item whose prompt a template renders (every dataset but code)."""
    return dataset_key(item) != "LiveCodeBench"


def has_rows(pool) -> bool:
    """True when every templated item of `pool` keeps the row it is rendered from (the stored
    pool, POOL_STORED): the pool v5.2's view can be built from. A v5.1 pool file from before
    v5.2 has rows only on its multiple-choice items."""
    return all(stored_row(q) is not None for q in pool if _renders(q))


def view_v5_1(pool: list[dict]) -> list[dict]:
    """The v5.1 pool from the stored pool: the same items without metadata.row. Pure; equals
    pool_manifest_v5_1.json's pool for the pinned stored pool, and gives a v5.1 pool back
    item for item (same objects)."""
    return [_without(q, frozenset({"row"})) for q in pool]


def view_v5_2(pool: list[dict]) -> list[dict]:
    """The v5.2 pool from the stored pool: every item of the v5.1 pool with the same question
    id, gold, grader, benchmark, route_text and metadata (metadata.row dropped), its prompt
    re-rendered in the v5.2 wording (format_prompt(row, ERA_V5_2)) from its stored row, and
    metadata.wording = WORDING_V5_2 (remix_item reads it). Code items keep their prompt.
    Raises when an item has no stored row, or when its route_text is not the one its row gives
    (route_text is the same in every era). Pure."""
    out = []
    for q in pool:
        item = _without(q, frozenset({"row"}))
        meta = dict(item.get("metadata") or {})
        meta["wording"] = WORDING_V5_2
        if _renders(q):
            row = stored_row(q)
            if row is None:
                raise ValueError(f"{q.get('question_id')}: no stored row, so no v5.2 prompt "
                                 "(a pool from before v5.2: rebuild it, scripts/build_pool_v5.py)")
            if route_text(row) != q["route_text"]:
                raise ValueError(f"{q.get('question_id')}: its route_text is not its row's")
            item = {**item, "prompt": format_prompt(row, ERA_V5_2)}
        out.append({**item, "metadata": meta})
    return out


def era_view(pool: list[dict], era: str, added: list[dict] | None = None,
             excluded: Iterable[str] = ()) -> list[dict]:
    """Pool era `era`'s pool from the stored pool (or a v5.1 pool, for ERA_V5 and ERA_V5_1).
    ERA_V5_4 also needs the v5.4 pool's added questions (`added`) and the stored pool's ids
    its view leaves out (`excluded`), view_v5_4."""
    if era == ERA_V5_1:
        return view_v5_1(pool)
    if era == ERA_V5:
        return view_v5(view_v5_1(pool))
    if era == ERA_V5_2:
        return view_v5_2(pool)
    if era == ERA_V5_4:
        if added is None:
            raise ValueError("the v5.4 pool view needs the v5.4 pool's added questions")
        return view_v5_4(pool, added, excluded)
    raise ValueError(f"unknown v5 pool era {era!r}")


def source_of(item: dict) -> str:
    """The source a pool item was drawn from, by its own name: `metadata.source_dataset`
    on a question the v5.4 pool added (a substitute is never named after the RouterArena
    dataset it is weighted under), else its RouterArena dataset key (the original source)."""
    meta = item.get("metadata") or {}
    return str(meta.get("source_dataset") or dataset_key(item))


def view_v5_4(pool: list[dict], added: list[dict], excluded: Iterable[str] = ()) -> list[dict]:
    """The v5.4 pool from the stored pool (`pool`, the v5.2 stored pool), the questions the
    v5.4 pool adds (`added`, stored form: every templated item keeps its row) and the
    stored pool's ids it leaves out (`excluded`): view_v5_2 of the stored pool plus the
    added questions, less `excluded`, in id order. Every v5.2 question but the excluded
    keeps its id, prompt, gold and route_text (so `used` and the published set carry over
    by id). Raises when an added id is already in the pool or repeats. Pure."""
    base_ids = {str(q["question_id"]) for q in pool}
    seen: set[str] = set()
    for q in added:
        qid = str(q["question_id"])
        if qid in base_ids or qid in seen:
            raise ValueError(f"{qid}: a v5.4 question reuses an existing question id")
        seen.add(qid)
    drop = {str(q) for q in excluded}
    unknown = drop - base_ids
    if unknown:
        raise ValueError(f"the v5.4 exclusions name {len(unknown)} id(s) not in the v5.2 "
                         f"pool, e.g. {sorted(unknown)[0]}")
    out = [q for q in view_v5_2(list(pool) + list(added))
           if str(q["question_id"]) not in drop]
    out.sort(key=lambda q: q["question_id"])
    return out


def view_v5(pool: list[dict], weights: dict[str, int] | None = None) -> list[dict]:
    """The v5 pool from the v5.1 pool: per dataset the first CAP_TOTAL caps in the pool's
    order (sha256(POOL_SALT:question_id)), Ethics_justice with v5's gold. Pure; equals
    pool_manifest_v5.json's pool (n_questions, content_hash) for the pinned v5.1 pool."""
    weights = weights_ppm() if weights is None else weights
    caps = caps_for(weights, CAP_TOTAL)
    by_key: dict[str, list[dict]] = defaultdict(list)
    for q in pool:
        by_key[dataset_key(q)].append(q)
    out = []
    for key, items in sorted(by_key.items()):
        chosen = sorted(items, key=lambda q: _order(q["question_id"]))[:caps.get(key, CAP_FLOOR)]
        out.extend(_justice_gold_v5(_without_mc(q)) for q in chosen)
    out.sort(key=lambda q: q["question_id"])
    return out


def era_of(epoch: int, v51_block: int | None, v52_block: int | None = None,
           v54_block: int | None = None) -> str:
    """The pool era of epoch `epoch` (the epoch whose calls are made and graded on it):
    ERA_V5_4 from the v5.4 block, else ERA_V5_2 from the v5.2 block, else ERA_V5_1 from the
    v5.1 block, else ERA_V5. (v5.3 changed no pool: its epochs read the v5.2 pool.)"""
    from fugal_subnet import v5_rules
    if v54_block is not None and v5_rules.active(epoch, v54_block, name="v5.4"):
        return ERA_V5_4
    if v5_rules.active(epoch, v52_block):
        return ERA_V5_2
    return ERA_V5_1 if v5_rules.active(epoch, v51_block) else ERA_V5


class EraPools:
    """The v5.1 pool, its v5 view and (with a v5.2 block) its v5.2 view, served by era
    (era_of): every epoch's calls, coverage draw, exam reserve and gold read the pool of their
    own epoch's era, so a node on this release agrees with one on v5's before the v5.1 block
    and with one on v5.1's before the v5.2 block. `pool` is the stored pool (loader.load_pool(5,
    v52_block=...)) or, without a v5.2 block, the v5.1 pool."""

    def __init__(self, pool: list[dict], v51_block: int | None, v52_block: int | None = None,
                 v54_block: int | None = None, added_v5_4: list[dict] | None = None,
                 excluded_v5_4: Iterable[str] = ()):
        self.v51_block = v51_block
        self.v52_block = v52_block
        self.v54_block = v54_block
        pool_v5_1 = view_v5_1(pool)
        self.pools = {ERA_V5_1: pool_v5_1, ERA_V5: view_v5(pool_v5_1)}
        if v52_block is not None:
            self.pools[ERA_V5_2] = view_v5_2(pool)
        if v54_block is not None:
            # v0.15.0 (v5.4): the v5.4 view, from the v5.4 block. It never replaces an
            # older era's view: those stay their manifests' pools (replay).
            if v52_block is None or added_v5_4 is None:
                raise ValueError("protocol v5.4 needs the stored v5.2 pool and the v5.4 "
                                 "pool's added questions (loader.load_pool_v5_4_added)")
            self.pools[ERA_V5_4] = view_v5_4(pool, added_v5_4, excluded_v5_4)

    def era(self, epoch: int) -> str:
        return era_of(epoch, self.v51_block, self.v52_block, self.v54_block)

    def weights(self, epoch: int) -> tuple[dict[str, int], dict[str, dict[str, int]] | None]:
        """(the exam mix by dataset family, the sources' sub-weights inside each family or
        None) of epoch `epoch`'s era: pool_manifest_v5_4.json's from the v5.4 block,
        RouterArena's shares (weights_ppm) with no sub-weights before it."""
        if self.era(epoch) == ERA_V5_4:
            return weights_ppm_v5_4(), sub_weights_v5_4()
        return weights_ppm(), None

    def pool(self, epoch: int) -> list[dict]:
        return self.pools[self.era(epoch)]

    def view(self, epoch: int) -> tuple[list[dict], dict[str, dict], dict[str, list[str]]]:
        """(pool, its items by question id, its exam part by dataset) of epoch `epoch`'s era,
        computed once per era."""
        era = self.era(epoch)
        cache = self.__dict__.setdefault("_views", {})
        if era not in cache:
            pool = self.pools[era]
            cache[era] = (pool, {q["question_id"]: q for q in pool}, partition(pool)[0])
        return cache[era]


MANIFEST_NAME = "pool_manifest_v5.json"
_MANIFEST: dict | None = None


def manifest() -> dict:
    """The pinned pool manifest (pool_manifest_v5.json, pinned by check_safety_invariants)."""
    global _MANIFEST
    if _MANIFEST is None:
        with open(str(files("fugal_subnet.benchmarks") / MANIFEST_NAME), encoding="utf-8") as f:
            _MANIFEST = json.load(f)
    return _MANIFEST


MANIFEST_NAME_V5_1 = "pool_manifest_v5_1.json"
_MANIFEST_V5_1: dict | None = None


def manifest_v5_1() -> dict:
    """The pinned v5.1 pool manifest (pool_manifest_v5_1.json, pinned by
    check_safety_invariants): the pool every v5 node loads from v0.11.0. Its v5 view
    (view_v5) is pool_manifest_v5.json's pool."""
    global _MANIFEST_V5_1
    if _MANIFEST_V5_1 is None:
        with open(str(files("fugal_subnet.benchmarks") / MANIFEST_NAME_V5_1),
                  encoding="utf-8") as f:
            _MANIFEST_V5_1 = json.load(f)
    return _MANIFEST_V5_1


MANIFEST_NAME_V5_2 = "pool_manifest_v5_2.json"
_MANIFEST_V5_2: dict | None = None


def manifest_v5_2() -> dict:
    """The v5.2 pool manifest (pool_manifest_v5_2.json): the v5.2 view's count and content
    hash, the sha256 of the wording file, and the v5.1 and v5 views it was checked against."""
    global _MANIFEST_V5_2
    if _MANIFEST_V5_2 is None:
        with open(str(files("fugal_subnet.benchmarks") / MANIFEST_NAME_V5_2),
                  encoding="utf-8") as f:
            _MANIFEST_V5_2 = json.load(f)
    return _MANIFEST_V5_2


MANIFEST_NAME_V5_4 = "pool_manifest_v5_4.json"
_MANIFEST_V5_4: dict | None = None


def manifest_v5_4() -> dict | None:
    """The v5.4 pool manifest (pool_manifest_v5_4.json), or None when this build ships none
    (then no node can run protocol v5.4: loader.load_pool_v5_4_added refuses)."""
    global _MANIFEST_V5_4
    if _MANIFEST_V5_4 is None:
        path = files("fugal_subnet.benchmarks") / MANIFEST_NAME_V5_4
        if not path.is_file():
            return None
        with open(str(path), encoding="utf-8") as f:
            _MANIFEST_V5_4 = json.load(f)
    return _MANIFEST_V5_4


def _v5_4_manifest_or_raise() -> dict:
    m = manifest_v5_4()
    if m is None:
        raise ValueError(f"{MANIFEST_NAME_V5_4} is not in this build: protocol v5.4 cannot run")
    return m


def weights_ppm_v5_4() -> dict[str, int]:
    """The v5.4 exam mix: each RouterArena dataset family's share in ppm (the v5.4
    manifest's `weights_ppm`)."""
    return {str(k): int(v) for k, v in sorted(_v5_4_manifest_or_raise()["weights_ppm"].items())}


def sub_weights_v5_4() -> dict[str, dict[str, int]]:
    """{family: {source: ppm inside the family}} (the v5.4 manifest's `sub_weights`). A
    family it does not name draws from its questions as one stratum."""
    raw = _v5_4_manifest_or_raise().get("sub_weights") or {}
    return {str(f): {str(s): int(w) for s, w in sorted(ws.items())}
            for f, ws in sorted(raw.items())}


def weights_ppm() -> dict[str, int]:
    """The exam mix: each RouterArena dataset's share of RouterArena, in ppm (the manifest's).
    A dataset with no questions in the pool (ArcMMLU) simply draws nothing; the draw spreads
    its share over the rest (exam_v5.draw_exam)."""
    return {str(k): int(v) for k, v in sorted(manifest()["weights_ppm"].items())}


def dataset_key(item: dict) -> str:
    """A pool item's RouterArena dataset key: the exam's stratum and its mix key."""
    return str((item.get("metadata") or {}).get("ra_dataset", ""))


def in_coverage(question_id: str) -> bool:
    """True when the question is in the coverage part of the v5 pool, False when in the exam
    part: sha256("<POOL_SALT>:partition:<id>")'s first 8 bytes, as an integer h, against
    config.COVERAGE_PARTITION_V5 (a fraction p): coverage iff h < p * 2^64. Fixed per id."""
    from fractions import Fraction

    from fugal_subnet import config
    p = Fraction(config.COVERAGE_PARTITION_V5)
    h = int.from_bytes(hashlib.sha256(f"{POOL_SALT}:partition:{question_id}".encode()).digest()[:8],
                       "big")
    return h * p.denominator < p.numerator * (1 << 64)


def partition(pool) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """({dataset: exam-part ids}, {dataset: coverage-part ids}), ids sorted."""
    exam: dict[str, list[str]] = defaultdict(list)
    cover: dict[str, list[str]] = defaultdict(list)
    for q in pool:
        qid = str(q["question_id"])
        (cover if in_coverage(qid) else exam)[dataset_key(q)].append(qid)
    return ({k: sorted(v) for k, v in sorted(exam.items())},
            {k: sorted(v) for k, v in sorted(cover.items())})


def content_hash(pool: list[dict]) -> str:
    """Every field the grader, the prompt or the router reads, in id order (as
    loader.content_hash_v3)."""
    h = hashlib.sha256()
    for q in sorted(pool, key=lambda x: x["question_id"]):
        meta = q.get("metadata") or {}
        h.update(json.dumps([q["question_id"], q["prompt"], q["route_text"],
                             json.dumps(q["gold"], sort_keys=True, default=str), q["grader_id"],
                             q["benchmark"], meta.get("ra_dataset", ""),
                             json.dumps(meta.get("checker"), sort_keys=True, default=str)]
                            # v5.1: the remix's stored row, only on items that carry one (v5's
                            # pool has none, so its hash is what it was)
                            + ([json.dumps(meta["mc"], sort_keys=True)] if "mc" in meta else [])
                            # v5.2: the wording, only on items that carry one (the v5.2 view)
                            + ([str(meta["wording"])] if "wording" in meta else []),
                            separators=(",", ":"), sort_keys=True).encode("utf-8"))
        h.update(b"\n")
    return h.hexdigest()
