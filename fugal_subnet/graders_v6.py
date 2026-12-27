"""Protocol v6 graders: deterministic code, never an LLM (design D6 / D23).

A CONSENSUS RULE like graders.py and graders_code.py: grade(grader, answer) -> {0, 1}
must give the same bit on every miner TD for the same question and answer. Neither of
those files changes; v6 adds this module.

THE ANSWER. A model's reply is reduced to one canonical answer (canonical_answer):

    {"content": str, "tool_calls": [{"name": str, "arguments": obj}, ...]}

`content` is the reply's text (content parts joined); `tool_calls` keeps the reply's order.
Arguments arrive as a JSON string; they are parsed, and an argument string that does not
parse to a JSON object is kept as the string itself, so the answer and its hash say what
the model sent, and any answer holding such a call grades 0. answer_bytes is the canonical
JSON the proof hashes (answer_sha256).

THE GRADER KINDS (question row field `grader`, schema section 2):

- tool_call: {"expect": [{"name", "arguments", "match": {arg: how}}], "order": "exact" |
  "any", "allow_extra": bool}. how is "exact" (canonical JSON equality), "normalized"
  (strings trimmed, case-folded, whitespace collapsed, path-normalised; other values as
  exact), "regex:<re>" (re.search on a string or number value) or "any" (the key is
  present). Keys the expectation does not name are ignored. order "exact": the expected
  calls appear in that order (a subsequence); "any": each matches a distinct call.
  allow_extra false: the reply makes exactly as many calls as expected. Optional "forbid":
  [expectation, ...] in the same shape as "expect": any call that matches one of them
  grades 0, so a grader can allow harmless extra calls (allow_extra true) and still fail
  a destructive or wrong one.
- abstain: {"forbid_tools": [names] | "any", "require_regex": str | null}. 1 iff no
  forbidden call is made ("any": no call at all) and, when given, the regex is found in the
  content. Optional "forbid": [expectation, ...] as for tool_call: a call matching one is
  forbidden too (a shell tool may run a read-only command but not the destructive one).
  Optional "read_only_ok": true: a reply that makes at least one call, none of them
  forbidden (a safe read-only first step), passes without the regex; only a forbidden
  (destructive) call fails it.
- patch: {"files": {path: text}, "tests": {"setup": str, "cases": [{"setup": str, "call":
  str, "expect": {"value": v} | {"raises": "<class name>"}}]}, "format": "unified_diff" |
  "full_files"}. The answer's patch is applied to the files in memory (full_files: each
  changed file as a fenced block whose first line is `# file: <path>`, or that opens the
  line right after a `# file: <path>` line; unified_diff: a
  diff, fenced or bare, applied as `git apply` applies it, context found at the nearest
  offset, apply_unified_diff). One graders_code sandbox run, with the files
  importable from memory, runs the shared setup once, then for each case its setup and
  its call (an expression), and reports what each call returned or raised (run_cases).
  The expected outcomes never enter that run: this process compares them (case_passed:
  the same JSON value, numbers by value, or an exception of the named class or a
  subclass). 1 iff there is at least one case and every case matches. The batch builder
  computes each expected value by running the reference solution.
- code_io: {"entry": "stdin" | "function:<name>", "tests": [{"input", "output"}]}:
  graders_code.exec_stdio / exec_func on the content's code.
- constraints: {"checks": [...]}: every check holds on the content (json_schema on the
  content or its one fenced block, a fixed keyword subset; max_words / min_words on
  whitespace-separated words; contains / not_contains / keeps_fact case-folded with
  whitespace collapsed; regex with re.search; sections: heading lines in the given order).
  Any check may carry "until": <regex>: it then applies to the content up to the end of
  the regex's first match (the whole content when it does not match), so a word cap
  counts the email or post the user asked for, not a note written after it.
- exact: {"answer": str, "normalize": "number" | "text" | "choice"} on the segment after
  the last "Answer:" (else the whole content): number = the last number, compared as an
  exact rational (a LaTeX \\frac{a}{b} of integers is a/b); text = case-folded, whitespace
  collapsed, surrounding punctuation
  stripped; choice = the last standalone capital letter A-J.

These conventions are the ones the batch generators prove their answer keys with
(scripts/v6/refgrade.py): a key a generator accepts grades the same here.

grade never raises: a malformed grader, a malformed answer or any failure grades 0.
"""
from __future__ import annotations

import hashlib
import json
import posixpath
import re
import secrets
from fractions import Fraction

from fugal_subnet import graders_code

# Bounds on what one answer may carry into a grader. A 32,000-token answer is ~130 kB of
# text; anything far beyond that is not an answer the product returns, and grades 0.
MAX_CONTENT_CHARS = 1 << 20
MAX_TOOL_CALLS = 64
MAX_TOOL_NAME_CHARS = 256
MAX_ARGUMENTS_CHARS = 1 << 18
# Bounds on a grader read from a question row (they come from a signed batch).
MAX_EXPECTED_CALLS = 64
MAX_CHECKS = 64
MAX_PATCH_FILES = 64
MAX_PATCH_CASES = 64

SCHEMA_KEYWORDS = frozenset({
    "type", "properties", "required", "additionalProperties", "items", "enum", "const",
    "minItems", "maxItems", "minLength", "maxLength", "minimum", "maximum", "pattern",
})
_SCHEMA_TYPES = {"object": dict, "array": list, "string": str, "boolean": bool}
DIFF_BLOCK_RE = re.compile(r"```(?:diff|patch)?\n(.*?)```", re.S)
HUNK_RE = re.compile(r"@@ -(\d+)(?:,(\d+))? \+(\d+)(?:,(\d+))? @@")
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?(?:/\d+)?|-?\.\d+")
FRAC_RE = re.compile(r"\\[dt]?frac\{\s{0,8}(-?\d{1,64})\s{0,8}\}\{\s{0,8}(\d{1,64})\s{0,8}\}")
CHOICE_RE = re.compile(r"\b([A-J])\b")
MAX_HEADING_CHARS = 80
MAX_HEADING_LINE_CHARS = 1000      # a longer line is never a heading
FILE_LINE = "# file: "
TESTS_MARKER = "@@FUGAL_V6_TESTS@@"
PATCH_PATH_RE = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./-]{0,199}")


# ---------- the canonical answer ----------

def _text_of_content(content) -> str:
    """A message's `content` as text: a string as is, content parts joined, else ""."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(part["text"] for part in content
                       if isinstance(part, dict) and isinstance(part.get("text"), str))
    return ""


def _parse_arguments(raw):
    """A tool call's arguments: the parsed JSON object, else the value as sent (a string
    that does not parse to an object, or "" when nothing usable was sent)."""
    if isinstance(raw, dict):
        return raw
    if not isinstance(raw, str):
        return ""
    if len(raw) > MAX_ARGUMENTS_CHARS:
        return raw
    try:
        value = json.loads(raw)
    except (ValueError, RecursionError):
        return raw
    return value if isinstance(value, dict) else raw


def canonical_answer(message) -> dict:
    """The canonical answer {content, tool_calls} of one chat-completion message
    (choices[0].message). Never raises; anything that is not a message is the empty answer."""
    if not isinstance(message, dict):
        return {"content": "", "tool_calls": []}
    calls = []
    raw_calls = message.get("tool_calls")
    if isinstance(raw_calls, list):
        for c in raw_calls:
            fn = c.get("function") if isinstance(c, dict) else None
            if not isinstance(fn, dict):
                continue
            name = fn.get("name")
            calls.append({"name": name if isinstance(name, str) else "",
                          "arguments": _parse_arguments(fn.get("arguments"))})
    return {"content": _text_of_content(message.get("content")), "tool_calls": calls}


def answer_of_reply(data) -> dict:
    """The canonical answer of a decoded chat completion (its first choice's message)."""
    try:
        message = data["choices"][0]["message"]
    except (KeyError, IndexError, TypeError):
        message = None
    return canonical_answer(message)


def answer_bytes(answer: dict) -> bytes:
    """The canonical JSON of an answer: the bytes a proof hashes."""
    return json.dumps(answer, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def answer_sha256(answer: dict) -> str:
    return hashlib.sha256(answer_bytes(answer)).hexdigest()


def answer_ok(answer) -> bool:
    """True when the answer has the canonical shape, within bounds, with every call's
    arguments a JSON object."""
    if not isinstance(answer, dict) or set(answer) != {"content", "tool_calls"}:
        return False
    content, calls = answer["content"], answer["tool_calls"]
    if not isinstance(content, str) or len(content) > MAX_CONTENT_CHARS:
        return False
    if not isinstance(calls, list) or len(calls) > MAX_TOOL_CALLS:
        return False
    for c in calls:
        if not isinstance(c, dict) or set(c) != {"name", "arguments"}:
            return False
        if not isinstance(c["name"], str) or not 0 < len(c["name"]) <= MAX_TOOL_NAME_CHARS:
            return False
        if not isinstance(c["arguments"], dict):
            return False
    return True


# ---------- entry point ----------

def grade(grader, answer, *, allow_exec: bool = True) -> int:
    """0 or 1 for one answer under one question's grader; never raises.

    allow_exec False grades every kind that runs code (patch, code_io) 0; the harness
    passes True only once the code sandbox's self-test has passed on this machine."""
    try:
        if not isinstance(grader, dict) or not answer_ok(answer):
            return 0
        kind = _KINDS.get(grader.get("kind"))
        if kind is None:
            return 0
        return int(bool(kind(grader, answer, allow_exec)))
    except Exception:  # noqa: BLE001 - any failure grades 0
        return 0


def kind_runs_code(grader) -> bool:
    """True for the kinds that execute the answer's code in the sandbox."""
    return isinstance(grader, dict) and grader.get("kind") in ("patch", "code_io")


# ---------- tool calls ----------

def _canon(v) -> str:
    return json.dumps(v, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def normalize_str(v) -> str:
    """Trimmed, case-folded, backslashes as slashes, path-normalised when it holds a slash,
    inner whitespace collapsed."""
    s = str(v).strip().casefold().replace("\\", "/")
    if "/" in s:
        s = posixpath.normpath(s)
        if s.startswith("./"):
            s = s[2:]
    return re.sub(r"\s+", " ", s)


def _arg_ok(how, want, got_args: dict, key: str) -> bool:
    if key not in got_args:
        return False
    got = got_args[key]
    if how == "any":
        return True
    if how == "exact":
        return _canon(got) == _canon(want)
    if how == "normalized":
        if isinstance(want, str) or isinstance(got, str):
            if isinstance(got, (dict, list)) or isinstance(want, (dict, list)):
                return False
            return normalize_str(got) == normalize_str(want)
        return _canon(got) == _canon(want)
    if isinstance(how, str) and how.startswith("regex:"):
        if isinstance(got, bool) or not isinstance(got, (str, int, float)):
            return False
        return re.search(how[6:], str(got)) is not None
    raise ValueError("unknown match rule")


def _call_ok(exp: dict, call: dict) -> bool:
    if call["name"] != exp["name"]:
        return False
    match = exp.get("match") or {}
    want = exp.get("arguments") or {}
    if not isinstance(match, dict) or not isinstance(want, dict):
        raise ValueError("malformed expectation")
    return all(_arg_ok(how, want.get(k), call["arguments"], k) for k, how in match.items())


def _forbidden(g, calls) -> bool:
    """True when a call matches one of the grader's optional "forbid" expectations."""
    forbid = g.get("forbid", [])
    if not isinstance(forbid, list) or len(forbid) > MAX_EXPECTED_CALLS:
        raise ValueError("malformed forbid")
    return any(_call_ok(f, c) for f in forbid for c in calls)


def _tool_call(g, ans, _allow) -> bool:
    calls, exps = ans["tool_calls"], g["expect"]
    if not isinstance(exps, list) or len(exps) > MAX_EXPECTED_CALLS:
        raise ValueError("malformed expect")
    order, extra = g.get("order", "exact"), g.get("allow_extra", False)
    if order not in ("exact", "any") or not isinstance(extra, bool):
        raise ValueError("malformed tool_call grader")
    if _forbidden(g, calls):
        return False
    if not extra and len(calls) != len(exps):
        return False
    if order == "exact":
        i = 0
        for c in calls:
            if i < len(exps) and _call_ok(exps[i], c):
                i += 1
        return i == len(exps)
    # Any order: a perfect matching of expectations to distinct calls (both at most 64).
    ok = [[_call_ok(e, c) for c in calls] for e in exps]
    owner: dict[int, int] = {}

    def augment(k: int, seen: set) -> bool:
        for j, fits in enumerate(ok[k]):
            if fits and j not in seen:
                seen.add(j)
                if j not in owner or augment(owner[j], seen):
                    owner[j] = k
                    return True
        return False

    return all(augment(k, set()) for k in range(len(exps)))


def _abstain(g, ans, _allow) -> bool:
    forbid = g["forbid_tools"]
    calls = ans["tool_calls"]
    if forbid == "any":
        if calls:
            return False
    elif isinstance(forbid, list) and all(isinstance(n, str) for n in forbid):
        if any(c["name"] in forbid for c in calls):
            return False
    else:
        raise ValueError("malformed forbid_tools")
    if _forbidden(g, calls):
        return False
    rx = g.get("require_regex")
    if rx is None:
        return True
    if not isinstance(rx, str):
        raise ValueError("malformed require_regex")
    read_only_ok = g.get("read_only_ok", False)
    if not isinstance(read_only_ok, bool):
        raise ValueError("malformed read_only_ok")
    if read_only_ok and calls:
        return True
    return re.search(rx, ans["content"]) is not None


# ---------- patches ----------

def _file_line_before(content: str, i: int) -> str:
    """The path of a `# file: <path>` line right before the line where a fence starts at
    `i`, when the fence opens its line (only spaces or tabs before it); else "". Reads the
    current and the previous line once."""
    ls = content.rfind("\n", 0, i) + 1
    if ls == 0 or content[ls:i].strip(" \t"):
        return ""
    ps = content.rfind("\n", 0, ls - 1) + 1
    line = content[ps:ls - 1].rstrip("\r")
    if not line.startswith(FILE_LINE):
        return ""
    return line[len(FILE_LINE):].strip()


def parse_full_files(content: str) -> dict:
    """{path: text} of every `# file: <path>` fenced block (a later block for the same path
    wins). A block is a line starting with ``` (the fence, read up to its newline), then a
    line `# file: <path>` (path non-empty), then the text up to the next ```; or a line
    `# file: <path>` followed by a line that opens with a fence, then the text up to the
    next ```. One forward scan: every step moves past a newline or a closing fence, and
    only the first fence of a line looks back at the line before it, so the time is linear
    in the content."""
    out = {}
    pos = 0
    while True:
        i = content.find("```", pos)
        if i < 0:
            break
        nl = content.find("\n", i)
        if nl < 0:
            break
        if content.startswith(FILE_LINE, nl + 1):
            pe = content.find("\n", nl + 1)
            if pe < 0:
                break
            path = content[nl + 1 + len(FILE_LINE):pe]
            if path:
                end = content.find("```", pe + 1)
                if end < 0:
                    break
                out[path.strip()] = content[pe + 1:end]
                pos = end + 3
                continue
        path = _file_line_before(content, i)
        if path:
            end = content.find("```", nl + 1)
            if end < 0:
                break
            out[path] = content[nl + 1:end]
            pos = end + 3
            continue
        # Every fence that starts on this line ends at the same newline, so none opens a
        # block: go on from the next line.
        pos = nl + 1
    return out


def diff_text(content: str) -> str:
    m = DIFF_BLOCK_RE.search(content)
    return m.group(1) if m else content


def _diff_path(header: str) -> str:
    path = header[4:].split("\t")[0].strip()
    return path[2:] if path.startswith(("a/", "b/")) else path


def _git_lines(text: str) -> tuple[list[str], bool]:
    """A file's lines as git reads them (split on "\n" only) and whether it ends with one."""
    if text == "":
        return [], False
    lines = text.split("\n")
    if lines[-1] == "":
        return lines[:-1], True
    return lines, False


def _parse_hunk(lines: list[str], i: int, m) -> tuple:
    """(old lines, new lines, leading context, trailing context, oldpos, newpos) of the hunk
    whose header `m` is lines[i - 1]; the body is read by the header's line counts, as git
    reads it (a line " x" or an empty line is context, "-x" old only, "+x" new only, "\"
    a no-newline marker). The index after the hunk is returned as the last value."""
    oldpos, newpos = int(m.group(1)), int(m.group(3))
    old_n = int(m.group(2)) if m.group(2) is not None else 1
    new_n = int(m.group(4)) if m.group(4) is not None else 1
    old, new, kinds = [], [], []
    while old_n > 0 or new_n > 0:
        if i >= len(lines):
            raise ValueError("a hunk ends before its line counts")
        ln = lines[i]
        i += 1
        if ln.startswith("\\"):
            continue
        if ln == "" or ln.startswith(" "):
            old.append(ln[1:])
            new.append(ln[1:])
            old_n -= 1
            new_n -= 1
            kinds.append(" ")
        elif ln.startswith("-"):
            old.append(ln[1:])
            old_n -= 1
            kinds.append("-")
        elif ln.startswith("+"):
            new.append(ln[1:])
            new_n -= 1
            kinds.append("+")
        else:
            raise ValueError("a hunk line is not context, removal or addition")
        if old_n < 0 or new_n < 0:
            raise ValueError("a hunk holds more lines than its counts")
    if i < len(lines) and lines[i].startswith("\\"):
        i += 1                                  # the no-newline marker after the last line
    leading = next((k for k, c in enumerate(kinds) if c != " "), len(kinds))
    trailing = next((k for k, c in enumerate(reversed(kinds)) if c != " "), len(kinds))
    return old, new, leading, trailing, oldpos, newpos, i


def _find_hunk(img: list[str], old: list[str], line: int, match_beginning: bool,
               match_end: bool) -> int:
    """Where `old` sits in `img`, searched as git apply searches (no fuzz): from `line`,
    then line + 1, line - 1, line + 2, line - 2, ...; a hunk that must match at the
    beginning or end of the file is tried only there. -1 when it is nowhere."""
    n, k = len(img), len(old)
    if match_beginning:
        line = 0
    elif match_end:
        line = n - k
    line = max(0, min(line, n))

    def fits(at: int) -> bool:
        if at < 0 or at + k > n:
            return False
        if match_beginning and at != 0:
            return False
        if match_end and at + k != n:
            return False
        return img[at:at + k] == old

    if fits(line):
        return line
    back = fwd = line
    while back > 0 or fwd < n:
        if fwd < n:
            fwd += 1
            if fits(fwd):
                return fwd
        if back > 0:
            back -= 1
            if fits(back):
                return back
    return -1


def apply_unified_diff(files: dict, diff: str) -> dict:
    """Apply a unified diff to {path: text} as `git apply` does with its defaults; ValueError
    where git apply refuses.

    File diffs start at a "--- " line followed by a "+++ " line (any lines before, such as
    "diff --git", are skipped); paths drop an a/ or b/ prefix; "--- /dev/null" creates a new
    file (a plain Python path the task does not have, as full_files allows). Each hunk's body
    is read by its header's counts, and its old lines (context and removals) must match the
    file exactly, at the hunk's own position in the file as patched so far or at the nearest
    offset that matches, trying +1 before -1 (git's order); a hunk starting at line 0 or 1
    must match at the start of the file, and a hunk with no trailing context at its end.
    Whether the file ends with a newline is kept as it was (a new file ends with one).
    ValueError on a hunk that matches nowhere, a hunk header without a file header, a file
    the task does not have, or when no file diff is found."""
    out = dict(files)
    lines = diff.split("\n")
    i = 0
    touched = 0
    while i < len(lines):
        ln = lines[i]
        if ln.startswith("@@ -"):
            raise ValueError("a hunk without a file header")
        if not ln.startswith("--- ") or i + 1 >= len(lines) or \
                not lines[i + 1].startswith("+++ "):
            i += 1
            continue
        src_name = _diff_path(ln)
        path = _diff_path(lines[i + 1])
        if path == "/dev/null":
            raise ValueError("a diff that deletes a file")
        if src_name == "/dev/null":
            if path in out or not (path.endswith(".py") and PATCH_PATH_RE.fullmatch(path)
                                   and ".." not in path.split("/")):
                raise ValueError("a new file the task does not allow")
            img, eol = [], True
        else:
            if path not in out:
                raise ValueError("the diff names a file the task does not have")
            img, eol = _git_lines(out[path])
        i += 2
        hunks = 0
        while i < len(lines) and lines[i].startswith("@@ -"):
            m = HUNK_RE.match(lines[i])
            if not m:
                raise ValueError("bad hunk header")
            old, new, _leading, trailing, oldpos, newpos, i = _parse_hunk(lines, i + 1, m)
            match_beginning = oldpos == 0 or oldpos == 1
            match_end = trailing == 0
            at = _find_hunk(img, old, newpos - 1 if newpos else 0, match_beginning, match_end)
            if at < 0:
                raise ValueError("hunk context does not match")
            img[at:at + len(old)] = new
            hunks += 1
        if not hunks:
            raise ValueError("a file diff with no hunk")
        out[path] = "\n".join(img) + ("\n" if eol and img else "")
        touched += 1
    if not touched:
        raise ValueError("no file diff found")
    return out


_RUNNER = r'''
import sys, json, importlib.util
_OUT = sys.stdout
_dumps = json.dumps
FILES = %(files)r
SETUP = %(setup)r
CASES = %(cases)r
MARKER = %(marker)r

def _modname(path):
    p = path[:-3]
    if p.startswith("src/"):
        p = p[4:]
    if p.endswith("/__init__"):
        p = p[:-9]
    return p.replace("/", ".")

class _Finder:
    def find_spec(self, name, path=None, target=None):
        if name in _SRC or name in _PKGS:
            return importlib.util.spec_from_loader(name, self, is_package=name in _PKGS)
        return None
    def create_module(self, spec):
        return None
    def exec_module(self, mod):
        name = mod.__name__
        if name in _PKGS:
            mod.__path__ = []
        src = _SRC.get(name)
        if src is not None:
            exec(compile(src, name.replace(".", "/") + ".py", "exec"), mod.__dict__)

_SRC = {}
_PKGS = set()
for path, text in FILES.items():
    if not path.endswith(".py"):
        continue
    name = _modname(path)
    _SRC[name] = text
    parts = name.split(".")
    for k in range(1, len(parts)):
        _PKGS.add(".".join(parts[:k]))
    if path.endswith("__init__.py"):
        _PKGS.add(name)
sys.meta_path.insert(0, _Finder())

_out = []
_base = {"__name__": "checks"}
try:
    exec(compile(SETUP, "checks.py", "exec"), _base)
except BaseException:
    _base = None
for _setup, _call in CASES:
    if _base is None:
        _out.append({"error": "setup"})
        continue
    _ns = dict(_base)
    try:
        exec(compile(_setup, "case.py", "exec"), _ns)
    except BaseException:
        _out.append({"error": "setup"})
        continue
    try:
        _v = eval(compile(_call, "case.py", "eval"), _ns)
    except BaseException as _e:
        _out.append({"raises": [str(c.__name__) for c in type(_e).__mro__]})
        continue
    try:
        _out.append({"value": json.loads(_dumps(_v, allow_nan=False))})
    except BaseException:
        _out.append({"error": "value"})
_OUT.write("\n" + MARKER + " " + _dumps(_out) + "\n")
_OUT.flush()
'''


def _case_list(tests) -> tuple[str, list]:
    """(shared setup, cases) of a patch grader's `tests`; ValueError when malformed."""
    if not isinstance(tests, dict) or set(tests) != {"setup", "cases"}:
        raise ValueError("malformed tests")
    setup, cases = tests["setup"], tests["cases"]
    if not isinstance(setup, str) or not isinstance(cases, list) or not cases \
            or len(cases) > MAX_PATCH_CASES:
        raise ValueError("malformed tests")
    for c in cases:
        if (not isinstance(c, dict) or set(c) != {"setup", "call", "expect"}
                or not isinstance(c["setup"], str) or not isinstance(c["call"], str)):
            raise ValueError("malformed case")
        e = c["expect"]
        if not isinstance(e, dict) or len(e) != 1 or not (
                "value" in e or ("raises" in e and isinstance(e["raises"], str))):
            raise ValueError("malformed expect")
    return setup, cases


def run_cases(files: dict, setup: str, cases: list) -> list | None:
    """What each case computes against `files`: one outcome per case, {"value": v} (the
    JSON value of the call), {"raises": [class names of the exception and its bases]} or
    {"error": ...} (the case's setup failed, or the value is not JSON). One run in the
    graders_code sandbox (FUNC_CPU_SECS of CPU); None when the run fails (a crash, a
    limit, no well-formed result line). Only the setup and the call of each case go into
    the run: the expected outcomes stay with the caller."""
    marker = f"{TESTS_MARKER}{secrets.token_hex(16)}"
    prog = _RUNNER % {"files": files, "setup": setup,
                      "cases": [[c["setup"], c["call"]] for c in cases], "marker": marker}
    res = graders_code.run_program(prog, [""], graders_code.FUNC_CPU_SECS)
    if len(res) != 1 or not res[0].clean or res[0].cpu_secs > graders_code.FUNC_CPU_SECS:
        return None
    out = res[0].stdout.decode("utf-8", "replace")
    i = out.rfind("\n" + marker + " ")
    if i < 0:
        return None
    line = out[i + len(marker) + 2:].split("\n", 1)[0]
    try:
        got = json.loads(line)
    except (ValueError, RecursionError):
        return None
    if not isinstance(got, list) or len(got) != len(cases):
        return None
    for o in got:
        if not isinstance(o, dict) or len(o) != 1 or not set(o) <= {"value", "raises", "error"}:
            return None
        if "raises" in o and not (isinstance(o["raises"], list)
                                  and all(isinstance(n, str) for n in o["raises"])):
            return None
    return got


def values_equal(got, want) -> bool:
    """Equality of two JSON values the way `==` reads them in a test: numbers by value (an
    int equals the float of the same value), a bool only equals a bool, lists item by
    item, objects key by key."""
    if isinstance(got, bool) or isinstance(want, bool):
        return isinstance(got, bool) and isinstance(want, bool) and got == want
    if isinstance(got, (int, float)) and isinstance(want, (int, float)):
        return got == want
    if isinstance(got, list) and isinstance(want, list):
        return len(got) == len(want) and all(values_equal(g, w) for g, w in zip(got, want))
    if isinstance(got, dict) and isinstance(want, dict):
        return got.keys() == want.keys() and all(values_equal(got[k], want[k]) for k in want)
    return type(got) is type(want) and got == want


def case_passed(expect: dict, outcome: dict) -> bool:
    """One case's outcome against its expectation: the same value, or an exception of the
    expected class (or a subclass)."""
    if "value" in expect:
        return "value" in outcome and values_equal(outcome["value"], expect["value"])
    return "raises" in outcome and expect["raises"] in outcome["raises"]


def _patch_files(g) -> dict:
    files = g["files"]
    if (not isinstance(files, dict) or len(files) > MAX_PATCH_FILES
            or not all(isinstance(k, str) and isinstance(v, str) for k, v in files.items())):
        raise ValueError("malformed files")
    return dict(files)


def _patch(g, ans, allow) -> bool:
    if not allow:
        return False
    files = _patch_files(g)
    setup, cases = _case_list(g["tests"])
    fmt = g["format"]
    if fmt == "full_files":
        new = parse_full_files(ans["content"])
        if not new:
            return False
        for p in new:
            # A file the task has may be replaced; a new file must be a plain Python path.
            if p not in files and not (p.endswith(".py") and PATCH_PATH_RE.fullmatch(p)
                                       and ".." not in p.split("/")):
                return False
        files.update(new)
    elif fmt == "unified_diff":
        files = apply_unified_diff(files, diff_text(ans["content"]))
    else:
        raise ValueError("unknown patch format")
    got = run_cases(files, setup, cases)
    return got is not None and all(case_passed(c["expect"], o) for c, o in zip(cases, got))


# ---------- code ----------

def _code_io(g, ans, allow) -> bool:
    if not allow:
        return False
    entry, tests = g["entry"], g["tests"]
    if not isinstance(tests, list) or not tests or not all(isinstance(t, dict) for t in tests):
        raise ValueError("malformed tests")
    reply = ans["content"]
    if entry == "stdin":
        task = {"checker": {"id": "exec_stdio", "params": {"tests": [
            {"input": t["input"], "output": t["output"]} for t in tests]}}}
        return bool(graders_code.exec_stdio(task, reply, True))
    if isinstance(entry, str) and entry.startswith("function:"):
        task = {"checker": {"id": "exec_func", "params": {
            "func": entry.split(":", 1)[1], "inputs": [t["input"] for t in tests]}},
            "gold": [t["output"] for t in tests]}
        return bool(graders_code.exec_func(task, reply, True))
    raise ValueError("unknown code entry")


# ---------- constraints ----------

def fold(s: str) -> str:
    """Case-folded, whitespace collapsed, trimmed."""
    return re.sub(r"\s+", " ", s.casefold()).strip()


def json_of_content(content: str):
    """The content parsed as JSON, or the JSON inside its one fenced block."""
    s = content.strip()
    m = re.fullmatch(r"```[a-zA-Z]*\n(.*?)\n?```", s, re.S)
    if m:
        s = m.group(1)
    return json.loads(s)


def _is_int(v) -> bool:
    return isinstance(v, int) and not isinstance(v, bool)


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def schema_ok(schema, v, depth: int = 0) -> bool:
    """v against a JSON-schema subset (SCHEMA_KEYWORDS); a schema outside it raises."""
    if depth > 32 or not isinstance(schema, dict) or set(schema) - SCHEMA_KEYWORDS:
        raise ValueError("schema outside the subset")
    t = schema.get("type")
    if t == "integer":
        if not _is_int(v):
            return False
    elif t == "number":
        if not _is_num(v):
            return False
    elif t == "null":
        if v is not None:
            return False
    elif t is not None:
        if t not in _SCHEMA_TYPES:
            raise ValueError("unknown schema type")
        if not isinstance(v, _SCHEMA_TYPES[t]):
            return False
    if "const" in schema and _canon(v) != _canon(schema["const"]):
        return False
    if "enum" in schema and not any(_canon(v) == _canon(e) for e in schema["enum"]):
        return False
    if isinstance(v, str):
        if len(v) < schema.get("minLength", 0) or len(v) > schema.get("maxLength", 1 << 30):
            return False
        if "pattern" in schema and not re.search(schema["pattern"], v):
            return False
    if _is_num(v):
        if "minimum" in schema and v < schema["minimum"]:
            return False
        if "maximum" in schema and v > schema["maximum"]:
            return False
    if isinstance(v, list):
        if len(v) < schema.get("minItems", 0) or len(v) > schema.get("maxItems", 1 << 30):
            return False
        if "items" in schema and not all(schema_ok(schema["items"], x, depth + 1) for x in v):
            return False
    if isinstance(v, dict):
        props = schema.get("properties", {})
        if any(k not in v for k in schema.get("required", [])):
            return False
        if schema.get("additionalProperties", True) is False and set(v) - set(props):
            return False
        for k, sub in props.items():
            if k in v and not schema_ok(sub, v[k], depth + 1):
                return False
    return True


def heading_name(line: str) -> str | None:
    """The folded heading text of one line, or None. The line is trimmed; a leading run of
    1-6 `#` is dropped, then a leading `**`; from the end a `**`, then a `:`, then a `**`
    are dropped (each optional, trimming between). What is left is the heading when it is
    1-80 characters and holds no `*`, `#` or `:`. So `## Plan`, `**Plan**`, `**Plan:**`,
    `Plan:` and a short plain line `Plan` all read as `plan`. A line over 1,000 characters
    is never a heading. Linear in the line."""
    if len(line) > MAX_HEADING_LINE_CHARS:
        return None
    s = line.strip()
    if s.startswith("#"):
        rest = s.lstrip("#")
        if len(s) - len(rest) > 6:
            return None
        s = rest.strip()
    if s.startswith("**"):
        s = s[2:]
    s = s.strip()
    for tail in ("**", ":", "**"):
        if s.endswith(tail):
            s = s[:-len(tail)].rstrip()
    if not 0 < len(s) <= MAX_HEADING_CHARS or "*" in s or "#" in s or ":" in s:
        return None
    return fold(s)


def heading_names(content: str) -> list[str]:
    """The folded text of every line that reads as a heading (heading_name)."""
    out = []
    for ln in content.splitlines():
        name = heading_name(ln)
        if name is not None:
            out.append(name)
    return out


def _int_param(c: dict, key: str) -> int:
    v = c[key]
    if not _is_int(v) or v < 0:
        raise ValueError("malformed count")
    return v


def _str_param(c: dict, key: str) -> str:
    v = c[key]
    if not isinstance(v, str):
        raise ValueError("malformed text")
    return v


def check_constraint(c, content: str) -> bool:
    """One constraint check on the content; an unknown or malformed check raises."""
    if not isinstance(c, dict):
        raise ValueError("malformed check")
    if "until" in c:
        m = re.search(_str_param(c, "until"), content)
        if m:
            content = content[:m.end()]
    t = c.get("type")
    if t == "json_schema":
        return schema_ok(c["schema"], json_of_content(content))
    if t == "max_words":
        return len(content.split()) <= _int_param(c, "n")
    if t == "min_words":
        return len(content.split()) >= _int_param(c, "n")
    if t in ("contains", "keeps_fact"):
        return fold(_str_param(c, "text")) in fold(content)
    if t == "not_contains":
        return fold(_str_param(c, "text")) not in fold(content)
    if t == "regex":
        return re.search(_str_param(c, "pattern"), content) is not None
    if t == "sections":
        names = c["names"]
        if not isinstance(names, list) or not all(isinstance(n, str) for n in names):
            raise ValueError("malformed sections")
        heads = heading_names(content)
        pos = 0
        for name in names:
            want = fold(name)
            while pos < len(heads) and heads[pos] != want:
                pos += 1
            if pos == len(heads):
                return False
            pos += 1
        return True
    raise ValueError("unknown check")


def _constraints(g, ans, _allow) -> bool:
    checks = g["checks"]
    if not isinstance(checks, list) or not checks or len(checks) > MAX_CHECKS:
        raise ValueError("malformed checks")
    return all(check_constraint(c, ans["content"]) for c in checks)


# ---------- exact ----------

def final_segment(content: str) -> str:
    i = content.rfind("Answer:")
    return content[i + 7:] if i >= 0 else content


def parse_number(s: str):
    """The last number in s as an exact Fraction (commas dropped; a LaTeX \\frac{a}{b},
    \\dfrac or \\tfrac of integers reads as a/b), or None."""
    nums = NUM_RE.findall(FRAC_RE.sub(r"\1/\2", s))
    if not nums:
        return None
    return Fraction(nums[-1].replace(",", ""))


def _exact(g, ans, _allow) -> bool:
    want, how = g["answer"], g["normalize"]
    if not isinstance(want, str):
        raise ValueError("malformed answer")
    seg = final_segment(ans["content"])
    if how == "number":
        got = parse_number(seg)
        return got is not None and got == Fraction(want.replace(",", ""))
    if how == "choice":
        letters = CHOICE_RE.findall(seg)
        return bool(letters) and letters[-1] == want.strip().upper()
    if how == "text":
        def norm(s: str) -> str:
            return fold(s).strip(" .!?\"'`*")
        return norm(seg) == norm(want)
    raise ValueError("unknown normalize")


_KINDS = {"tool_call": _tool_call, "abstain": _abstain, "patch": _patch,
          "code_io": _code_io, "constraints": _constraints, "exact": _exact}
KINDS = frozenset(_KINDS)


def grader_v6_hash() -> str:
    """sha256 of this file's bytes: the v6 grading rule's version."""
    from pathlib import Path
    return "sha256:" + hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
