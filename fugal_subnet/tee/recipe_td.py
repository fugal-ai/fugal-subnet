"""Protocol v6 open recipes, the TD's side (design D31).

The first epoch a head holds a seat, its TD:

1. packs the recipe, (train.py, day-0 labels), into one plaintext (recipe_plaintext);
2. timelock-encrypts it to the drand round RECIPE_DELAY_S after the start of that seat
   epoch (target_round, seal; bittensor-drand, quicknet), so anyone can read it once the
   round has passed and nobody before;
3. binds, in a TD quote, the head's sha256, the recipe's sha256 (train.py), every input's
   sha256 (the D28 dataset, the --init head, the day-0 labels), the ciphertext's sha256,
   the target round and the miner's hotkey (RecipeBinding, report_data).

Validators check only the quote and the binding (v6/recipe.verify_release): no network, no
decryption in scoring. Every epoch the TD's served head is a contender, it sends the
binding and quote of a recipe sealed to that epoch's round (RecipeSource.release_for); the
ciphertext goes only with the binding the plan names as recorded for a slot head, and the
publisher opens it when the round passes (open_recipe checks the plaintext against the
binding). A head that never holds a slot never sends a ciphertext.
"""
from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field

from fugal_subnet.v6.constants import DRAND_GENESIS_UNIX, DRAND_PERIOD_S, RECIPE_DELAY_S  # noqa: F401

# The binding, its report_data, the drand rounds and the plaintext's format are the
# validators' own (v6/recipe.py): imported, never copied.
from fugal_subnet.v6.recipe import (  # noqa: F401
    FORMAT,
    PLAIN_FORMAT,
    REPORT_TAG,
    RecipeBinding,
    RecipeRefused,
    RecipeRelease,
    binding_bytes,
    binding_digest,
    drand_round_at,
    parse_binding,
    parse_plaintext,
    report_data,
    target_round,
    target_round_ok,
)


def verify_report_data(b: RecipeBinding, data: bytes) -> bool:
    """True when a quote's report_data is exactly this binding's (no network)."""
    import hmac
    return isinstance(data, bytes | bytearray) and hmac.compare_digest(bytes(data[:64]),
                                                                       report_data(b))


# ---------- the recipe ----------

def recipe_plaintext(train_py: bytes, day0: bytes | None) -> bytes:
    """The plaintext a recipe ciphertext opens to (canonical JSON, base64 payloads)."""
    doc = {"format": PLAIN_FORMAT, "train_py_b64": base64.b64encode(train_py).decode(),
           "day0_b64": base64.b64encode(day0).decode() if day0 is not None else None}
    return json.dumps(doc, sort_keys=True, separators=(",", ":")).encode("utf-8")


def seal(train_py: bytes, day0: bytes | None, round_: int, encrypt=None) -> bytes:
    """The recipe timelock-encrypted to drand round `round_` (bittensor_drand.encrypt_at_round;
    offline: encrypting needs no network)."""
    if encrypt is None:
        from bittensor_drand import encrypt_at_round as encrypt
    ciphertext, got = encrypt(recipe_plaintext(train_py, day0), round_)
    if got != round_:
        raise RecipeRefused("the ciphertext is for another round")
    return bytes(ciphertext)


def make_binding(*, head: bytes, train_py: bytes, matrix_sha256: str, init_head: bytes | None,
                 day0: bytes | None, ciphertext: bytes, round_: int, hotkey: str) -> RecipeBinding:
    sha = lambda b: hashlib.sha256(b).hexdigest()  # noqa: E731
    return RecipeBinding(
        head_sha256=sha(head), train_py_sha256=sha(train_py), matrix_sha256=matrix_sha256,
        init_head_sha256=sha(init_head) if init_head is not None else "",
        day0_sha256=sha(day0) if day0 is not None else "",
        ciphertext_sha256=sha(ciphertext), target_round=round_, hotkey=hotkey)


def build_release(*, head: bytes, train_py: bytes, matrix_sha256: str, init_head: bytes | None,
                  day0: bytes | None, seat_epoch_start_unix: int, hotkey: str, attest,
                  encrypt=None) -> RecipeRelease:
    """Seal the recipe to its round, bind everything, and ask the TD for a quote over the
    binding (`attest(report_data) -> quote bytes`: TEERuntime.generate_attestation)."""
    from fugal_subnet.tee.trainer import check_script

    check_script(train_py)
    round_ = target_round(seat_epoch_start_unix)
    ciphertext = seal(train_py, day0, round_, encrypt)
    b = make_binding(head=head, train_py=train_py, matrix_sha256=matrix_sha256,
                     init_head=init_head, day0=day0, ciphertext=ciphertext, round_=round_,
                     hotkey=hotkey)
    return RecipeRelease(b, quote=bytes(attest(report_data(b))), ciphertext=ciphertext)


def release_due(head_sha256: str, paid_heads, released) -> bool:
    """True only for a head that holds a paid seat slot this epoch and has not released
    its recipe yet: a head that never wins sends nothing, and a winner sends once."""
    return head_sha256 in set(paid_heads) and head_sha256 not in set(released)


def check_release(rel: RecipeRelease) -> RecipeBinding:
    """The binding, when the ciphertext is the one it names (no decryption, no network)."""
    if hashlib.sha256(rel.ciphertext).hexdigest() != rel.binding.ciphertext_sha256:
        raise RecipeRefused("the ciphertext is not the one the binding names")
    return rel.binding


def open_recipe(ciphertext: bytes, binding: RecipeBinding, signature_hex: str | None = None,
                decrypt=None) -> tuple[bytes, bytes | None]:
    """Publisher side, once the round has passed: decrypt (with the round's drand signature
    when given) and return (train.py, day-0 labels), checked against the binding."""
    if hashlib.sha256(ciphertext).hexdigest() != binding.ciphertext_sha256:
        raise RecipeRefused("the ciphertext is not the one the binding names")
    if decrypt is None:
        import bittensor_drand as bd
        decrypt = ((lambda c: bd.decrypt_with_signature(c, signature_hex)) if signature_hex
                   else (lambda c: bd.decrypt(c, no_errors=False)))
    plain = decrypt(ciphertext)
    if plain is None:
        raise RecipeRefused("the round has not passed")
    train_py, day0 = parse_plaintext(bytes(plain))
    if hashlib.sha256(train_py).hexdigest() != binding.train_py_sha256:
        raise RecipeRefused("train.py does not match the binding")
    want = binding.day0_sha256
    got = hashlib.sha256(day0).hexdigest() if day0 is not None else ""
    if got != want:
        raise RecipeRefused("the day-0 labels do not match the binding")
    return train_py, day0


@dataclass
class RecipeSource:
    """The TD's recipe for the head it serves, once its trainer made that head from these
    inputs (tee/trainer.collect_head): what the miner's proofs carry (v6/miner_epoch).

    `release_for(epoch_start_unix, recorded)` seals the recipe to the round RECIPE_DELAY_S
    after that epoch's start and quotes its binding (one release per epoch, kept): without
    `recorded` it returns the binding and quote only; with `recorded` (the ciphertext_sha256
    the plan names for this head) it returns that earlier release with its ciphertext, or
    None when this TD did not make it.

    `state_dir` (the TD's encrypted results volume) keeps every release made, one file per
    epoch start under <state_dir>/<head sha256>/, so a restarted TD still holds the release
    whose binding validators recorded; a kept file is used only when its binding names this
    head, hotkey and these inputs and its ciphertext is the one the binding names."""

    head: bytes
    train_py: bytes
    matrix_sha256: str
    hotkey: str
    attest: object
    init_head: bytes | None = None
    day0: bytes | None = None
    encrypt: object = None
    keep: int = 64
    state_dir: str = ""
    _made: dict = field(default_factory=dict)        # ciphertext sha256 -> release
    _by_start: dict = field(default_factory=dict)    # epoch start -> release
    _loaded: bool = False
    _asked: set = field(default_factory=set)         # recorded bindings a plan named: kept

    @property
    def head_sha256(self) -> str:
        return hashlib.sha256(self.head).hexdigest()

    def _ours(self, rel: RecipeRelease) -> bool:
        sha = lambda b: hashlib.sha256(b).hexdigest() if b is not None else ""  # noqa: E731
        b = rel.binding
        return (b.head_sha256, b.hotkey, b.train_py_sha256, b.matrix_sha256,
                b.init_head_sha256, b.day0_sha256, b.ciphertext_sha256) == (
            self.head_sha256, self.hotkey, sha(self.train_py), self.matrix_sha256,
            sha(self.init_head), sha(self.day0), sha(rel.ciphertext))

    def _dir(self) -> str:
        import os
        return os.path.join(self.state_dir, self.head_sha256)

    def _load(self) -> None:
        import os
        self._loaded = True
        if not self.state_dir:
            return
        try:
            names = sorted(os.listdir(self._dir()))
        except OSError:
            return
        from fugal_subnet.v6.recipe import parse_release
        for name in names:
            if not name.endswith(".json") or not name[:-5].isdigit():
                continue
            try:
                with open(os.path.join(self._dir(), name), encoding="utf-8") as f:
                    rel = parse_release(json.load(f))
            except (OSError, ValueError, RecipeRefused):
                continue
            if rel.ciphertext and self._ours(rel):
                self._by_start[int(name[:-5])] = rel
                self._made[rel.binding.ciphertext_sha256] = rel

    def _save(self, start: int, rel: RecipeRelease) -> None:
        import os
        if not self.state_dir:
            return
        try:
            os.makedirs(self._dir(), mode=0o700, exist_ok=True)
            path = os.path.join(self._dir(), f"{int(start)}.json")
            with open(path + ".tmp", "w", encoding="utf-8") as f:
                json.dump(rel.doc(), f, sort_keys=True)
            os.replace(path + ".tmp", path)
        except OSError:
            pass                    # kept in memory; only a restart would lose it

    def _forget(self, start: int) -> None:
        import os
        if self.state_dir:
            try:
                os.unlink(os.path.join(self._dir(), f"{int(start)}.json"))
            except OSError:
                pass

    def release_for(self, epoch_start_unix: int, recorded: str = "") -> RecipeRelease | None:
        if not self._loaded:
            self._load()
        if recorded:
            self._asked.add(recorded)
            return self._made.get(recorded)
        rel = self._by_start.get(int(epoch_start_unix))
        if rel is None:
            rel = build_release(head=self.head, train_py=self.train_py,
                                matrix_sha256=self.matrix_sha256, init_head=self.init_head,
                                day0=self.day0, seat_epoch_start_unix=int(epoch_start_unix),
                                hotkey=self.hotkey, attest=self.attest, encrypt=self.encrypt)
            self._by_start[int(epoch_start_unix)] = rel
            self._made[rel.binding.ciphertext_sha256] = rel
            self._save(int(epoch_start_unix), rel)
            spare = [t for t in sorted(self._by_start)
                     if self._by_start[t].binding.ciphertext_sha256 not in self._asked]
            for old in spare[:max(0, len(self._by_start) - self.keep)]:
                gone = self._by_start.pop(old)
                self._made.pop(gone.binding.ciphertext_sha256, None)
                self._forget(old)
        return RecipeRelease(rel.binding, rel.quote)          # no ciphertext before a slot
