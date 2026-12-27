"""Protocol v6 open recipes, the verification and publishing side (D31, Publishing).

A head can hold a paid seat slot only if the miner's TD trained it with the miner's
`train.py` on public inputs (the signed D28 dataset, which the TD checks before training;
optionally a published winner as --init; optionally day-0 labels). Every epoch a head is a
contender, its TD timelock-encrypts the recipe (train.py, day-0 labels) to the drand round
RECIPE_DELAY_S after the start of that epoch and sends a TD quote over a BINDING:

    {"format": "fugal-recipe-v6", "head_sha256", "train_py_sha256", "matrix_sha256",
     "init_head_sha256" ("" without --init), "day0_sha256" ("" without day-0 labels),
     "ciphertext_sha256", "target_round", "hotkey"}

The quote's report_data is sha256(canonical binding) || sha256("fugal-recipe-v6"): the
second half is a domain tag, so a recipe quote is never read as any other quote the TD
makes. The proof carries a RELEASE document, {"binding", "quote_b64", "ciphertext_b64"}:
the ciphertext empty until the plan names the head in a slot, then the recorded binding's
(the plan carries that binding's ciphertext_sha256 for the TD to send it).

VALIDATORS (`verify_release`) check the quote only: it verifies as a quote of an approved
measurement (`verify_quote`, the same check every proof's quote passes), its report_data is
this binding's, the binding names the seated head and the hotkey that served it, and its
target round is RECIPE_DELAY_S after the seat epoch's start (within RECIPE_ROUND_SLACK_S).
No network beyond the quote's own check, and no decryption: the ciphertext is not read in
scoring at all. A verified binding is recorded with the head (`RecipeBook`), so a seated
head sends its release once; a slot is paid only with a recorded binding.

THE PUBLISHER (not the score path) posts the ciphertext, checked against the binding's
hash (`check_ciphertext`), and decrypts it once the round has passed (`open_recipe`,
checked against the binding's train.py and day-0 hashes).

WINNER-ONLY PUBLISHING. A head that wins a paid slot is published (its bytes, by hash) once
PUBLISH_HOLD_EPOCHS epochs have passed since the first epoch it was paid (the reveal's
hold); a head that is never paid is never published (`PublishBook`, `due`). A head that
never holds a slot has its bindings verified and dropped: its ciphertext is never sent.

Nothing on the v1-v5 path imports this module.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import hmac
import json
from collections.abc import Callable, Iterable, Mapping
from dataclasses import asdict, dataclass

from fugal_subnet.v6 import constants as K

FORMAT = "fugal-recipe-v6"
PLAIN_FORMAT = "fugal-recipe-v6-plain"
BOOK_FORMAT = "fugal-recipe-book-v6"
PUBLISH_FORMAT = "fugal-publish-book-v6"
REPORT_TAG = hashlib.sha256(FORMAT.encode()).digest()
MAX_RELEASE_BYTES = 256 * 1024       # train.py <= 16 KB and day-0 labels: far below
MAX_QUOTE_BYTES = 64 * 1024

_HEX = frozenset("0123456789abcdef")
_HEX_FIELDS = ("head_sha256", "train_py_sha256", "matrix_sha256", "ciphertext_sha256")
_OPT_HEX_FIELDS = ("init_head_sha256", "day0_sha256")
BINDING_KEYS = frozenset({"format", *_HEX_FIELDS, *_OPT_HEX_FIELDS, "target_round", "hotkey"})


class RecipeRefused(ValueError):
    """A binding, quote, round or ciphertext outside the rule."""


def _hex64(v, name: str, optional: bool = False) -> None:
    if optional and v == "":
        return
    if not isinstance(v, str) or len(v) != 64 or not set(v) <= _HEX:
        raise RecipeRefused(f"{name} is 64 lowercase hex characters")


@dataclass(frozen=True)
class RecipeBinding:
    head_sha256: str
    train_py_sha256: str
    matrix_sha256: str
    init_head_sha256: str
    day0_sha256: str
    ciphertext_sha256: str
    target_round: int
    hotkey: str

    def __post_init__(self):
        for f in _HEX_FIELDS:
            _hex64(getattr(self, f), f)
        for f in _OPT_HEX_FIELDS:
            _hex64(getattr(self, f), f, optional=True)
        r = self.target_round
        if type(r) is not int or r <= 0:
            raise RecipeRefused("target_round is a positive integer")
        if not isinstance(self.hotkey, str) or not 1 <= len(self.hotkey) <= 64 \
                or not self.hotkey.isascii():
            raise RecipeRefused("hotkey is an ss58 address")

    def doc(self) -> dict:
        return {"format": FORMAT, **asdict(self)}


def binding_bytes(b: RecipeBinding) -> bytes:
    return json.dumps(b.doc(), sort_keys=True, separators=(",", ":")).encode("utf-8")


def binding_digest(b: RecipeBinding) -> bytes:
    return hashlib.sha256(binding_bytes(b)).digest()


def report_data(b: RecipeBinding) -> bytes:
    """The 64 bytes a recipe quote carries: sha256 of the binding, then REPORT_TAG."""
    return binding_digest(b) + REPORT_TAG


def parse_binding(doc) -> RecipeBinding:
    if not isinstance(doc, dict) or doc.get("format") != FORMAT or set(doc) != BINDING_KEYS:
        raise RecipeRefused(f"a recipe binding has exactly the keys {sorted(BINDING_KEYS)}")
    return RecipeBinding(**{k: v for k, v in doc.items() if k != "format"})


# --- drand rounds ------------------------------------------------------------------------------


def drand_round_at(unix_s: int) -> int:
    """The quicknet round published at `unix_s` (round 1 at genesis)."""
    if type(unix_s) is not int or unix_s < K.DRAND_GENESIS_UNIX:
        raise RecipeRefused("a time at or after drand quicknet's genesis")
    return (unix_s - K.DRAND_GENESIS_UNIX) // K.DRAND_PERIOD_S + 1


def target_round(seat_epoch_start_unix: int) -> int:
    """The round a recipe opens at: RECIPE_DELAY_S after the start of its first seat epoch."""
    return drand_round_at(int(seat_epoch_start_unix) + K.RECIPE_DELAY_S)


def target_round_ok(r: int, seat_epoch_start_unix: int) -> bool:
    lo = target_round(seat_epoch_start_unix)
    return type(r) is int and lo <= r <= lo + K.RECIPE_ROUND_SLACK_S // K.DRAND_PERIOD_S


# --- the release and its check -------------------------------------------------------------------


@dataclass(frozen=True)
class RecipeRelease:
    """What a seated TD hands over: the binding, the quote and the ciphertext."""

    binding: RecipeBinding
    quote: bytes
    ciphertext: bytes = b""

    def doc(self) -> dict:
        return {"binding": self.binding.doc(),
                "quote_b64": base64.b64encode(self.quote).decode(),
                "ciphertext_b64": base64.b64encode(self.ciphertext).decode()}


def _b64(v, name: str, limit: int) -> bytes:
    if not isinstance(v, str) or len(v) > 4 * limit // 3 + 4:
        raise RecipeRefused(f"{name} is base64 of at most {limit} bytes")
    try:
        return base64.b64decode(v, validate=True)
    except (binascii.Error, ValueError):
        raise RecipeRefused(f"{name} is not base64") from None


def parse_release(doc) -> RecipeRelease:
    if not isinstance(doc, dict) or set(doc) != {"binding", "quote_b64", "ciphertext_b64"}:
        raise RecipeRefused("a recipe release is {binding, quote_b64, ciphertext_b64}")
    return RecipeRelease(parse_binding(doc["binding"]),
                         _b64(doc["quote_b64"], "quote_b64", MAX_QUOTE_BYTES),
                         _b64(doc["ciphertext_b64"], "ciphertext_b64", MAX_RELEASE_BYTES))


QuoteCheck = Callable[[bytes], bytes]
"""`verify_quote(quote) -> report_data`: raises unless the quote verifies as a quote of an
approved measurement (signature chain and measurement, the check every proof passes);
returns its 64-byte report_data."""


def verify_release(rel: RecipeRelease, *, head_sha256: str, hotkey: str,
                   seat_epoch_start_unix: int, verify_quote: QuoteCheck,
                   published_winners: Iterable[str] = ()) -> RecipeBinding:
    """The binding of a head's release, or RecipeRefused (module docstring). The ciphertext,
    when sent, must be the one the binding names; it is never decrypted here. An --init head
    must be a published winner (`published_winners`: heads published after a paid slot)."""
    b = rel.binding
    if b.head_sha256 != head_sha256:
        raise RecipeRefused("the binding names another head")
    if b.init_head_sha256 and b.init_head_sha256 not in set(published_winners):
        raise RecipeRefused("the --init head is not a published winner")
    if b.hotkey != hotkey:
        raise RecipeRefused("the binding names another hotkey")
    if not target_round_ok(b.target_round, seat_epoch_start_unix):
        raise RecipeRefused("the target round is not RECIPE_DELAY_S after the seat epoch")
    if rel.ciphertext and hashlib.sha256(rel.ciphertext).hexdigest() != b.ciphertext_sha256:
        raise RecipeRefused("the ciphertext is not the one the binding names")
    if not isinstance(rel.quote, (bytes, bytearray)) or not rel.quote:
        raise RecipeRefused("no quote")
    try:
        data = verify_quote(bytes(rel.quote))
    except RecipeRefused:
        raise
    except Exception as e:  # noqa: BLE001 - any failure of the quote's own check refuses
        raise RecipeRefused(f"the quote does not verify ({type(e).__name__})") from None
    if not isinstance(data, (bytes, bytearray)) or not hmac.compare_digest(
            bytes(data)[:64], report_data(b)):
        raise RecipeRefused("the quote's report_data is not this binding's")
    return b


def check_ciphertext(ciphertext: bytes, b: RecipeBinding) -> None:
    """Publisher: the ciphertext it posts is the one the binding names."""
    if hashlib.sha256(bytes(ciphertext)).hexdigest() != b.ciphertext_sha256:
        raise RecipeRefused("the ciphertext is not the one the binding names")


def parse_plaintext(data: bytes) -> tuple[bytes, bytes | None]:
    try:
        doc = json.loads(data)
        if not isinstance(doc, dict) or doc.get("format") != PLAIN_FORMAT:
            raise ValueError
        train_py = base64.b64decode(doc["train_py_b64"], validate=True)
        d = doc["day0_b64"]
        day0 = None if d is None else base64.b64decode(d, validate=True)
    except (ValueError, KeyError, TypeError, RecursionError, binascii.Error):
        raise RecipeRefused("not a v6 recipe plaintext") from None
    return train_py, day0


def open_recipe(ciphertext: bytes, b: RecipeBinding, decrypt: Callable[[bytes], bytes | None]
                ) -> tuple[bytes, bytes | None]:
    """Publisher, once the round has passed: `decrypt(ciphertext)` (bittensor_drand with the
    round's signature; None before the round) and the (train.py, day-0 labels) inside,
    checked against the binding."""
    check_ciphertext(ciphertext, b)
    plain = decrypt(bytes(ciphertext))
    if plain is None:
        raise RecipeRefused("the round has not passed")
    train_py, day0 = parse_plaintext(bytes(plain))
    if hashlib.sha256(train_py).hexdigest() != b.train_py_sha256:
        raise RecipeRefused("train.py does not match the binding")
    got = hashlib.sha256(day0).hexdigest() if day0 is not None else ""
    if got != b.day0_sha256:
        raise RecipeRefused("the day-0 labels do not match the binding")
    return train_py, day0


# --- the recorded bindings and the publish book ------------------------------------------------


@dataclass(frozen=True)
class RecipeBook:
    """{head: (the epoch its binding was verified, the binding)}: heads with a valid quote."""

    entries: tuple[tuple[str, int, RecipeBinding], ...] = ()

    def heads(self) -> frozenset[str]:
        return frozenset(h for h, _e, _b in self.entries)

    def get(self, head: str) -> RecipeBinding | None:
        for h, _e, b in self.entries:
            if h == head:
                return b
        return None

    def add(self, epoch: int, b: RecipeBinding) -> RecipeBook:
        if self.get(b.head_sha256) is not None:
            return self
        return RecipeBook(tuple(sorted(self.entries + ((b.head_sha256, int(epoch), b),),
                                       key=lambda x: x[0])))

    def keep(self, heads: Iterable[str]) -> RecipeBook:
        """Only the bindings of `heads` (the heads holding a slot)."""
        hs = set(heads)
        return RecipeBook(tuple(x for x in self.entries if x[0] in hs))

    def to_dict(self) -> dict:
        return {"format": BOOK_FORMAT,
                "entries": [[h, e, b.doc()] for h, e, b in self.entries]}

    @classmethod
    def from_dict(cls, d) -> RecipeBook:
        if not isinstance(d, dict) or set(d) != {"format", "entries"} \
                or d["format"] != BOOK_FORMAT:
            raise ValueError(f"not a {BOOK_FORMAT} document")
        out = []
        for h, e, b in d["entries"]:
            binding = parse_binding(b)
            if binding.head_sha256 != h or type(e) is not int:
                raise ValueError("a recipe book entry names its own head")
            out.append((h, e, binding))
        book = cls(tuple(out))
        if [x[0] for x in book.entries] != sorted({x[0] for x in book.entries}):
            raise ValueError("recipe book entries must be unique and sorted")
        return book


@dataclass(frozen=True)
class PublishBook:
    """{head: the first epoch it was paid}: the heads that won a paid slot."""

    first_paid: tuple[tuple[str, int], ...] = ()

    def record(self, epoch: int, paid_heads: Iterable[str]) -> PublishBook:
        have = dict(self.first_paid)
        for h in paid_heads:
            have.setdefault(str(h), int(epoch))
        return PublishBook(tuple(sorted(have.items())))

    def due(self, epoch: int) -> tuple[str, ...]:
        """The heads to publish by `epoch`: paid at least PUBLISH_HOLD_EPOCHS epochs ago."""
        return tuple(h for h, e in self.first_paid if e + K.PUBLISH_HOLD_EPOCHS <= int(epoch))

    def to_dict(self) -> dict:
        return {"format": PUBLISH_FORMAT, "first_paid": [list(x) for x in self.first_paid]}

    @classmethod
    def from_dict(cls, d) -> PublishBook:
        if not isinstance(d, dict) or set(d) != {"format", "first_paid"} \
                or d["format"] != PUBLISH_FORMAT:
            raise ValueError(f"not a {PUBLISH_FORMAT} document")
        rows = tuple((str(h), int(e)) for h, e in d["first_paid"])
        if [h for h, _e in rows] != sorted({h for h, _e in rows}):
            raise ValueError("publish book heads must be unique and sorted")
        return cls(rows)


def quote_verifier(approved: Mapping[str, Iterable[str]], *,
                   verify_signature: Callable[[bytes], None],
                   unwrap: Callable[[bytes], tuple[bytes, list | None]] | None = None
                   ) -> QuoteCheck:
    """A `verify_quote` over a TD attestation (the bytes TEERuntime.generate_attestation
    returns: a bare quote or a dstack blob with its event log), held to the release's
    approved list as every proof is (tee/verify.parse_approved: {base: {compose hash}}): not
    a debug TD, an approved base measurement, the RTMR3 event log replaying to the quote and
    naming an approved compose hash, and `verify_signature(quote)` (the DCAP check) passing.
    Returns the quote's report_data."""
    from fugal_subnet.tee import attestation
    from fugal_subnet.tee.verify import _HEX64, unwrap_attestation

    table = {str(b): {str(a) for a in apps} for b, apps in dict(approved).items()}
    unwrap = unwrap or unwrap_attestation

    def check(blob: bytes) -> bytes:
        quote_bytes, events_log = unwrap(bytes(blob))
        q = attestation.parse_quote(quote_bytes)
        if attestation.td_is_debug(q):
            raise RecipeRefused("a debug TD")
        base = attestation.measurement_id(q)
        apps = {a for a in table.get(base, ()) if _HEX64.fullmatch(a)}
        if base not in table or not apps:
            raise RecipeRefused("the quote's image is not approved with a compose hash")
        if not events_log:
            raise RecipeRefused("no event log: the application cannot be checked")
        replayed, events = attestation.replay_event_log(events_log, imr=3)
        if replayed != q.rtmr3:
            raise RecipeRefused("the event log does not reproduce RTMR3")
        if events.get("compose-hash", b"").hex() not in apps:
            raise RecipeRefused("the quote's application is not approved")
        verify_signature(quote_bytes)
        return attestation.extract_report_data(quote_bytes)

    return check
