"""Protocol v6 on a chain: the adapters that give v6/node.py and v6/miner_epoch.py the chain,
the public store and the miners' axons. neurons/validator.py and neurons/miner.py call only
`ValidatorV6` and `MinerV6` from the v6 activation block on; v5 runs untouched before it.

THE STORE (the reveal bucket, public reads), content-addressed:

    <netuid>/v6/plans/<plan sha256>.json         a plan (v6/plan.py)
    <netuid>/v6/releases/<release sha256>.json   its released rows and embeddings
    <netuid>/v6/batches/<batch id>/manifest.json the signed batch manifest
    <netuid>/v6/batches/<batch id>/table.bin     its H[i] table (hash in the manifest)
    <netuid>/<epoch id>/reveal.json              the epoch's reveal (reveal_publisher, held)
    heads/<netuid>/<sha256>.npz                  a published head (winner-only)
    recipes/<netuid>/<head sha256>/train.py      a winner's opened recipe (D31), once its
    recipes/<netuid>/<head sha256>/day0.jsonl    drand round has passed (`open_due_recipes`),
    recipes/<netuid>/<head sha256>/binding.json  with the binding its TD quoted

THE ROOT'S COMMITMENT: [reveal pointer, plan:<epoch id>:<sha256>], always written together
(chain_proposals.set_commitment_fields), so publishing a reveal never drops the plan field
and committing a plan never drops the reveal pointer.

Operational wiring, not consensus: every decision is in the pure modules it calls.
"""
from __future__ import annotations

import base64
import hashlib
import json
import logging
import os
import tempfile
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace

from fugal_subnet.benchmarks.slicer import epoch_id_for_block
from fugal_subnet.v6 import batch as B
from fugal_subnet.v6 import constants as K
from fugal_subnet.v6 import epoch as EP
from fugal_subnet.v6 import head as H
from fugal_subnet.v6 import menu as M
from fugal_subnet.v6 import miner_epoch as ME
from fugal_subnet.v6 import node as N
from fugal_subnet.v6 import plan as P

logger = logging.getLogger(__name__)

MAX_PLAN_FETCH = P.MAX_PLAN_BYTES
MAX_RELEASE_FETCH = 256 * 1024 * 1024
MAX_TABLE_FETCH = 32 * 4_000_000 + 1


def plan_key(netuid: int, sha: str) -> str:
    return f"{int(netuid)}/v6/plans/{sha}.json"


def release_key(netuid: int, sha: str) -> str:
    return f"{int(netuid)}/v6/releases/{sha}.json"


def batch_key(netuid: int, batch_id: str, name: str) -> str:
    if not batch_id.replace("-", "").replace("_", "").isalnum():
        raise ValueError("a batch id is letters, digits, '-' and '_'")
    return f"{int(netuid)}/v6/batches/{batch_id}/{name}"


def active(v6_block: int | None, boundary_block: int) -> bool:
    """Whether the epoch whose boundary is `boundary_block` is a v6 epoch."""
    return v6_block is not None and int(boundary_block) >= int(v6_block)


@dataclass
class Store:
    """Content-addressed reads (`fetch(key, limit, check)`) and writes (`put(key, data)`)."""

    fetch: Callable[[str, int, Callable[[bytes], bool]], bytes | None]
    put: Callable[[str, bytes], None] | None = None

    def get_hashed(self, key: str, sha: str, limit: int) -> bytes | None:
        return self.fetch(key, limit, lambda b: hashlib.sha256(b).hexdigest() == sha)


def bucket_store(bucket: str, uploader=None) -> Store:
    """A Store over the public reveal bucket (reveal_sync.fetch_object) and, for the root,
    its uploader (reveal_publisher.GcsUploader.upload_if_absent)."""
    from fugal_subnet import reveal_sync

    def fetch(key, limit, check):
        return reveal_sync.fetch_object(key, bucket=bucket, limit=limit, check=check)

    put = None
    if uploader is not None:
        def put(key, data):
            fd, path = tempfile.mkstemp(prefix=".v6-")
            try:
                with os.fdopen(fd, "wb") as f:
                    f.write(data)
                uploader.upload_if_absent(path, key)
            finally:
                os.unlink(path)
    return Store(fetch=fetch, put=put)


def root_plan_field(fields_of: Mapping[str, Sequence[str]], root_hotkey: str,
                    epoch: int) -> str | None:
    f = fields_of.get(root_hotkey) or ()
    return P.parse_plan_field(f[1], epoch) if len(f) >= 2 else None


# --- open recipes (D31, Publishing): the root's publisher, never the score path ----------------


def recipe_key(netuid: int, head: str, name: str) -> str:
    return f"recipes/{int(netuid)}/{head}/{name}"


def drand_decrypt(ciphertext: bytes) -> bytes | None:
    """bittensor_drand's decryption with the round's published signature (network: the
    drand beacon), None before the round."""
    import bittensor_drand as bd
    try:
        return bd.decrypt(bytes(ciphertext), no_errors=False)
    except Exception:  # noqa: BLE001 - not yet decryptable (or the beacon unreachable)
        return None


def open_due_recipes(pending: Mapping[str, Mapping], *, netuid: int, now_unix: int,
                     upload: Callable[[str, bytes], None],
                     decrypt: Callable[[bytes], bytes | None] = drand_decrypt
                     ) -> tuple[dict[str, dict], list[str], dict[str, str]]:
    """Open the recipes whose drand round has passed and publish them.

    `pending` is {head: {"binding": <binding doc>, "ciphertext_b64": str}} (the reveal's
    recipe_ciphertexts with the bindings the carry recorded). A recipe is opened only once
    its target round is at or before `now_unix`'s round; `recipe.open_recipe` checks the
    ciphertext and the plaintext against the binding, then train.py, the day-0 labels (when
    the recipe has any) and the binding are put under recipes/<netuid>/<head>/. Returns
    (still pending, opened heads, {head: why dropped}): a recipe whose round has not passed,
    or that the beacon cannot decrypt yet, stays pending; one that does not match its
    binding is dropped. Nothing here is read by scoring."""
    from fugal_subnet.v6 import recipe as R

    left: dict[str, dict] = {}
    opened: list[str] = []
    dropped: dict[str, str] = {}
    now_round = R.drand_round_at(int(now_unix))
    for head in sorted(pending):
        rec = dict(pending[head])
        try:
            b = R.parse_binding(rec["binding"])
            ct = base64.b64decode(rec["ciphertext_b64"], validate=True)
            if b.head_sha256 != head:
                raise R.RecipeRefused("the binding names another head")
        except (KeyError, TypeError, ValueError) as e:
            dropped[head] = f"unreadable: {e}"
            continue
        if b.target_round > now_round:
            left[head] = rec
            continue
        try:
            train_py, day0 = R.open_recipe(ct, b, decrypt)
        except R.RecipeRefused as e:
            if "not passed" in str(e):
                left[head] = rec
            else:
                dropped[head] = str(e)
            continue
        upload(recipe_key(netuid, head, "train.py"), train_py)
        if day0 is not None:
            upload(recipe_key(netuid, head, "day0.jsonl"), day0)
        upload(recipe_key(netuid, head, "binding.json"), R.binding_bytes(b))
        opened.append(head)
    return left, opened, dropped


def read_plan(store: Store, netuid: int, plan_sha: str) -> tuple[bytes, bytes] | None:
    raw = store.get_hashed(plan_key(netuid, plan_sha), plan_sha, MAX_PLAN_FETCH)
    if raw is None:
        return None
    try:
        doc = json.loads(raw)
        rsha = doc["release_sha256"]
    except (ValueError, KeyError, TypeError):
        return None
    rel = store.get_hashed(release_key(netuid, rsha), rsha, MAX_RELEASE_FETCH)
    return None if rel is None else (raw, rel)


def read_table(store: Store, netuid: int, batch_id: str) -> B.Table | None:
    raw = store.fetch(batch_key(netuid, batch_id, "manifest.json"), B.MAX_MANIFEST_BYTES,
                      lambda b: True)
    if raw is None:
        return None
    try:
        man = B.parse_manifest(raw)
    except B.BatchRefused as e:
        logger.error("v6 batch %s: the manifest does not verify (%s)", batch_id, e)
        return None
    data = store.get_hashed(batch_key(netuid, batch_id, "table.bin"), man.table_sha256,
                            MAX_TABLE_FETCH)
    return None if data is None else B.load_table(man, data)


def _pico(v) -> int:
    """A listing's dollar-per-token string as integer picodollars, rounded half up (the one
    rounding rule for sub-picodollar list prices)."""
    from decimal import ROUND_HALF_UP, Decimal

    return int((Decimal(str(v)) * 10**12).quantize(Decimal(1), rounding=ROUND_HALF_UP))


def endpoint_live(doc, allowlist=None) -> bool:
    """Whether OpenRouter's endpoints listing of one model (GET
    /api/v1/models/<id>/endpoints, `{"data": {"id", ..., "endpoints": [...]}}`) shows an
    available endpoint with a price on an allowed host. LIVE = at least one endpoint whose
    host tag is on the signed allowlist (menu.host_allowed: `tag` without its quantization),
    whose `status` is an integer >= 0 (the listing gives every endpoint a status: 0 when it
    is serving, negative when degraded or down; an endpoint without one is not counted) and
    whose prompt and completion prices are both positive (a free endpoint is not a priced
    one). Checked against captured real listings (tests/fixtures/openrouter_v6_2026-12-27)."""
    data = doc.get("data") if isinstance(doc, dict) else None
    eps = data.get("endpoints") if isinstance(data, dict) else None
    for ep in eps if isinstance(eps, list) else []:
        if not isinstance(ep, dict) or not M.host_allowed(ep.get("tag"), allowlist):
            continue
        st = ep.get("status")
        if type(st) is not int or st < 0:
            continue
        pr = ep.get("pricing") or {}
        try:
            if _pico(pr.get("prompt", "0")) > 0 and _pico(pr.get("completion", "0")) > 0:
                return True
        except (ArithmeticError, ValueError):
            continue
    return False


def listing_from_pages(raw: bytes, models: set[str],
                       endpoints: Mapping[str, bytes] | None = None) -> dict[str, M.Listing]:
    """The listing of `models` from OpenRouter's public models page (GET /api/v1/models) and
    each model's endpoints listing: per model, list prices in picodollars per token (the
    page's dollar strings, rounded half up), context length, whether "tools" and "reasoning"
    are supported parameters, and live = its endpoints listing shows an available endpoint
    with a price (`endpoint_live`; a model with no endpoints listing read is not live). A
    model the page does not list, or whose id is not a model id, is absent (the entry rule
    refuses it)."""
    from decimal import InvalidOperation

    doc = json.loads(raw)
    endpoints = endpoints or {}
    out = {}
    for m in doc.get("data", []) if isinstance(doc, dict) else []:
        mid = m.get("id") if isinstance(m, dict) else None
        if mid not in models:
            continue
        try:
            M.check_model(mid)
            pr = m.get("pricing") or {}
            pin, pout = _pico(pr.get("prompt", "0")), _pico(pr.get("completion", "0"))
        except (InvalidOperation, ValueError):
            continue
        try:
            live = mid in endpoints and endpoint_live(json.loads(endpoints[mid]))
        except ValueError:
            live = False
        params = set(m.get("supported_parameters") or [])
        ctx = m.get("context_length")
        out[mid] = M.Listing(model=mid, live=live, price_in=max(pin, 0), price_out=max(pout, 0),
                             context_length=int(ctx) if type(ctx) is int and ctx > 0 else 0,
                             tools="tools" in params, reasoning="reasoning" in params)
    return out


# The root's listing read is bounded: every page is fetched in parallel, and whatever has not
# answered when LISTING_DEADLINE_S has passed is not read (the model is not live in this
# listing). The plan records the listing, so every follower decides on the same one.
LISTING_DEADLINE_S = 90.0
LISTING_WORKERS = 8


def openrouter_listing(models: set[str], *, timeout: float = 30.0,
                       deadline_s: float = LISTING_DEADLINE_S, fetch=None
                       ) -> dict[str, M.Listing]:
    """The root's listing read: the public models page and each model's endpoints listing
    (unauthenticated GETs; no key, no spend), in parallel, within `deadline_s`."""
    import concurrent.futures as cf
    import urllib.request

    def fetch_page(url: str) -> bytes:
        req = urllib.request.Request(url, headers={"User-Agent": "fugal-subnet-v6"})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read(32 * 1024 * 1024)
    fetch = fetch or fetch_page
    ids = []
    for mid in sorted(models):
        try:
            M.check_model(mid)
            ids.append(mid)
        except ValueError:
            logger.warning("v6: %r is not a model id; not read", mid)
    pool = cf.ThreadPoolExecutor(max_workers=LISTING_WORKERS)
    try:
        page_f = pool.submit(fetch, "https://openrouter.ai/api/v1/models")
        ep_f = {pool.submit(fetch, f"https://openrouter.ai/api/v1/models/{mid}/endpoints"): mid
                for mid in ids}
        done, _late = cf.wait([page_f, *ep_f], timeout=deadline_s)
        if page_f not in done:
            raise TimeoutError("the models page did not answer within the listing deadline")
        page = page_f.result()
        endpoints = {}
        for f, mid in ep_f.items():
            if f in done and f.exception() is None:
                endpoints[mid] = f.result()
            else:
                logger.warning("v6: the endpoints listing of %s was not read in time", mid)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return listing_from_pages(page, set(models), endpoints)


def head_picks(data: bytes, rows: Sequence[B.Released], menu: M.MenuState
               ) -> list[str | None]:
    """A v6 head's picks on released rows: its odds on each row's features (the released
    embedding, plus the extra inputs when the release ships them) and the per-question cost."""
    import numpy as np

    from fugal_subnet.v6 import backbone

    head = H.load(data)
    if not rows:
        return []
    X = np.stack([backbone.features(dict(r.row), r.emb, r.in_tokens) for r in rows])
    return list(H.picks(head, menu.prices(), X, [r.in_tokens for r in rows]).picks)


def is_serving(axon) -> bool:
    """Whether a metagraph axon serves (a public address and a port)."""
    ip = str(getattr(axon, "ip", "0.0.0.0") or "0.0.0.0")
    try:
        port = int(getattr(axon, "port", 0) or 0)
    except (TypeError, ValueError):
        port = 0
    return ip not in ("0.0.0.0", "") and port > 0


def valid_head(data: bytes) -> bool:
    """Whether head bytes load as a v6 head (head.load: shape, rows, caps, input spec)."""
    try:
        H.load(data)
    except ValueError:
        return False
    return True


class PrivateBatch:
    """The root's private copy of the current batch (FUGAL_V6_BATCH_DIR): manifest.json,
    rows.jsonl (one canonical row per line, index order), emb.f32 (count x EMB_DIM
    little-endian float32) and salts.bin (count x SALT_LEN bytes), as
    scripts/v6/build_batch.py writes them. Rows are read on demand by line offset."""

    def __init__(self, directory: str):
        import numpy as np

        with open(os.path.join(directory, "manifest.json"), "rb") as f:
            self.manifest = B.parse_manifest(f.read())
        self.batch_id, self.count = self.manifest.batch_id, self.manifest.count
        self._rows_path = os.path.join(directory, "rows.jsonl")
        self._emb = np.memmap(os.path.join(directory, "emb.f32"), dtype="<f4", mode="r",
                              shape=(self.count, K.EMB_DIM))
        with open(os.path.join(directory, "salts.bin"), "rb") as f:
            self._salts = f.read()
        if len(self._salts) != B.SALT_LEN * self.count:
            raise B.BatchRefused("salts.bin does not hold the manifest's count")
        self._offsets = []
        with open(self._rows_path, "rb") as f:
            pos = 0
            for line in f:
                self._offsets.append(pos)
                pos += len(line)
        if len(self._offsets) != self.count:
            raise B.BatchRefused("rows.jsonl does not hold the manifest's count")

    def rows(self, indices: Sequence[int]) -> list[B.Released]:
        import numpy as np

        out = []
        with open(self._rows_path, "rb") as f:
            for i in indices:
                f.seek(self._offsets[int(i)])
                row = json.loads(f.readline())
                k = int(i)
                out.append(B.Released(index=k, row=row,
                                      emb=np.array(self._emb[k], dtype=np.float32),
                                      salt=self._salts[B.SALT_LEN * k: B.SALT_LEN * (k + 1)]))
        return out


# --- the validator -------------------------------------------------------------------------------


@dataclass
class ValidatorV6:
    """A validator's v6 epochs (neurons/validator.py calls `run` once per v6 epoch)."""

    subtensor: object
    wallet: object
    netuid: int
    dendrite: object
    store: Store
    root_hotkey: str
    is_root: bool
    state_path: str
    epoch_dir: str
    blocks_per_epoch: int
    v6_block: int
    seed_menu: Callable[[int], M.MenuState]          # the seed menu for epoch first - 1
    verify_quote: Callable[[bytes], bytes]
    burn_uid: Callable[[int, object], int]           # (boundary block, metagraph) -> uid
    listing: Callable[[set], Mapping[str, M.Listing]] | None = None  # root only
    batch: PrivateBatch | None = None                                # root only
    repo_dir: str = "."
    reveal_bucket: str = ""                          # the root's reveals (catch-up)
    heads: dict = field(default_factory=dict)        # head sha -> bytes (axon answers)
    _plans: dict = field(default_factory=dict)       # plan sha -> (plan, release), last two
    _reveal_pointer: str = ""
    _plan_field: str = ""
    pending: tuple = ((), ())
    last_result: object = None
    _bstar_base: object = None                       # seat.Coverage, read once

    def bstar_base(self):
        """B*'s fixed base: the pinned pilot labels (node.bstar_base), read once."""
        if self._bstar_base is None:
            self._bstar_base = N.bstar_base(self.first_epoch, self.repo_dir)
        return self._bstar_base

    @property
    def first_epoch(self) -> int:
        return int(self.v6_block) // int(self.blocks_per_epoch)

    def active(self, epoch_index: int) -> bool:
        return active(self.v6_block, int(epoch_index) * int(self.blocks_per_epoch))

    def _state(self) -> N.NodeState:
        st = N.load(self.state_path)
        if st is None:
            first = self.first_epoch
            try:
                seed = self.seed_menu(first - 1)
            except (OSError, ValueError) as e:
                if self.is_root:
                    raise
                logger.info("v6: no seed menu here (%s); the first plan's menu is used", e)
                seed = None
            st = N.first_state(first, seed, N.load_pilot(self.repo_dir))
        return st

    # --- IO -------------------------------------------------------------------------------
    def _fields_at(self, block: int):
        from fugal_subnet import chain_proposals
        return chain_proposals.read_fields_at(self.subtensor, self.netuid, block)

    def plan_sha_at(self, epoch: int) -> str | None:
        fields = self._fields_at(int(epoch) * self.blocks_per_epoch)
        return root_plan_field(fields, self.root_hotkey, epoch)

    def plan_at(self, epoch: int):
        """(plan bytes, release bytes) the root's field names for `epoch` (the last two read
        are held, so the heads, the audit and the scoring of one epoch fetch them once)."""
        sha = self.plan_sha_at(epoch)
        if sha is None:
            return None
        if sha in self._plans:
            return self._plans[sha]
        got = read_plan(self.store, self.netuid, sha)
        if got is not None:
            self._plans = {k: v for k, v in list(self._plans.items())[-1:]}
            self._plans[sha] = got
        return got

    def cutoff_hash(self, epoch: int) -> tuple[int, str]:
        block = P.cutoff_block(epoch, self.blocks_per_epoch)
        return block, str(self.subtensor.get_block_hash(block))

    # --- head files: memory, then disk beside the state, then the published copy ---------
    @property
    def heads_dir(self) -> str:
        return self.state_path + ".heads"

    def keep_head(self, data: bytes) -> str | None:
        """Hold head bytes that load (head.load), in memory and on disk; their hash, or
        None for a file that does not load (never held)."""
        if not data or not valid_head(data):
            return None
        sha = hashlib.sha256(data).hexdigest()
        self.heads[sha] = bytes(data)
        try:
            os.makedirs(self.heads_dir, exist_ok=True)
            path = os.path.join(self.heads_dir, f"{sha}.npz")
            if not os.path.exists(path):
                tmp = path + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(data)
                os.replace(tmp, path)
        except OSError as e:
            logger.warning("v6: head %s not kept on disk (%s)", sha[:16], e)
        return sha

    def head_bytes(self, head: str) -> bytes | None:
        """A head's bytes, checked by hash: held, on disk, or its published copy
        (heads/<netuid>/<sha>.npz); None when none of them has it."""
        data = self.heads.get(head)
        if data is not None:
            return data
        if not P._HEX64.fullmatch(str(head)):
            return None
        try:
            with open(os.path.join(self.heads_dir, f"{head}.npz"), "rb") as f:
                data = f.read()
        except OSError:
            data = None
        if data is None or hashlib.sha256(data).hexdigest() != head:
            from fugal_subnet.config import HEAD_MAX_BYTES
            data = self.store.get_hashed(f"heads/{self.netuid}/{head}.npz", head,
                                         HEAD_MAX_BYTES)
        if data is None or self.keep_head(data) != head:
            return None
        return data

    def prune_heads(self, keep: set[str], older_than_s: float = 2 * 86400) -> None:
        """Drop disk copies of heads that hold no slot and were written long ago."""
        import time
        try:
            names = os.listdir(self.heads_dir)
        except OSError:
            return
        now = time.time()
        for n in names:
            h = n.removesuffix(".npz")
            path = os.path.join(self.heads_dir, n)
            try:
                if h not in keep and now - os.path.getmtime(path) > older_than_s:
                    os.unlink(path)
            except OSError:
                continue

    def table(self, batch_id: str):
        return read_table(self.store, self.netuid, batch_id) if batch_id else None

    def _metagraph(self, block: int):
        from fugal_subnet import chain_reads
        return chain_reads.pinned(self.subtensor, block,
                                  lambda s: s.metagraph(self.netuid, block=block),
                                  what="v6 metagraph")

    _embedder: object = None

    def _check_key(self) -> bytes:
        """This validator's own secret key for the embedding check's sample (32 random bytes
        kept beside its state, made once): the root cannot know which rows it re-embeds."""
        import secrets

        path = self.state_path + ".embed-check-key"
        try:
            with open(path, "rb") as f:
                key = f.read()
            if len(key) == 32:
                return key
        except FileNotFoundError:
            pass
        key = secrets.token_bytes(32)
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            os.write(fd, key)
        finally:
            os.close(fd)
        return key

    def check_rows(self, epoch: int, rows) -> str | None:
        """The embedding check (batch.check_sample / check_embeddings): EMBED_CHECK_ROWS of the
        epoch's released rows, chosen by this validator's own key, re-embedded on CPU with the
        pinned backbone; why they do not match, or None. A node that cannot run the check
        refuses the epoch (it cannot vouch for the released embeddings)."""
        if not rows:
            return None
        try:
            if self._embedder is None:
                self._embedder = B.cpu_embedder()
            sample = B.check_sample(self._check_key(), int(epoch), list(rows))
            return B.check_embeddings(sample, self._embedder)
        except Exception as e:  # noqa: BLE001 - logged; the epoch is refused
            logger.error("v6: the embedding check of %d could not run: %s", epoch, e)
            return f"the check could not run ({type(e).__name__})"

    def wait_for_collection(self, epoch: int, sleep=None) -> None:
        """Wait for the epoch's collection block: the TDs answer the plan's cells during the
        epoch, so no proof exists at the boundary (the collection point every protocol uses,
        config.EPOCH_COLLECT_FRACTION)."""
        import time

        from fugal_subnet.benchmarks.slicer import collect_block_for_epoch
        from fugal_subnet.config import EPOCH_COLLECT_FRACTION

        block = collect_block_for_epoch(int(epoch), self.blocks_per_epoch, EPOCH_COLLECT_FRACTION)
        while int(self.subtensor.get_current_block()) < block:
            (sleep or time.sleep)(6)

    def collect_proofs(self, epoch: int, plan: P.Plan):
        """The epoch's proofs from EVERY serving axon of the metagraph at the boundary: the
        ring's work and the presence of hotkeys outside it (epoch.check_proof), each quote
        checked, the coldkey the metagraph's."""
        from fugal_subnet.protocol import FugalProofSynapse

        self.wait_for_collection(epoch)

        mg = self._metagraph(int(epoch) * self.blocks_per_epoch)
        idx = [i for i, ax in enumerate(mg.axons) if is_serving(ax)]
        syn = FugalProofSynapse(epoch_id=epoch_id_for_block(epoch), nonce=plan.plan_hash())
        answers = self.dendrite.query([mg.axons[i] for i in idx], syn, timeout=120)
        out = []
        for i, a in zip(idx, answers):
            hk = mg.hotkeys[i]
            text = getattr(a, "proof_json", "") or ""
            if not text:
                continue
            try:
                p = EP.unwrap_proof(text, self.verify_quote, coldkey=str(mg.coldkeys[i]))
            except EP.ProofRefused as e:
                logger.info("v6 proof from %s refused: %s", hk[:12], e)
                continue
            if p.hotkey != hk:
                continue
            try:
                data = base64.b64decode(getattr(a, "head_npz_b64", "") or "")
            except ValueError:
                data = b""
            if data and hashlib.sha256(data).hexdigest() == p.head_sha256:
                self.keep_head(data)
            out.append(p)
        return out

    def uids(self, epoch: int):
        block = int(epoch) * self.blocks_per_epoch
        mg = self._metagraph(block)
        return ({hk: i for i, hk in enumerate(mg.hotkeys)}, int(self.burn_uid(block, mg)))

    def epoch_start_unix(self, epoch: int, *, tries: int = 4, sleep=None) -> int:
        """The time of the epoch's boundary block, read again on a failure; 0 when every
        try failed (the epoch is then void here: node.run_epoch)."""
        import time

        block = int(epoch) * self.blocks_per_epoch
        for k in range(int(tries)):
            try:
                ms = self.subtensor.substrate.query("Timestamp", "Now", block_hash=(
                    self.subtensor.get_block_hash(block))).value
                return int(ms) // 1000
            except Exception:  # noqa: BLE001 - read again; logged
                logger.warning("v6: could not read the time of block %d (try %d)", block, k + 1)
                if k + 1 < int(tries):
                    (sleep or time.sleep)(3 * (k + 1))
        return 0

    def consensus_digest(self) -> str:
        """This node's consensus digest with the v6 section (fingerprint.consensus_digest):
        two validators whose digests agree run the same v6 code and constants."""
        from fugal_subnet import fingerprint
        return fingerprint.consensus_digest(fingerprint.environment_fingerprint(v6=True))

    def publish_reveal(self, epoch: int, data: bytes) -> None:
        folder = os.path.join(self.epoch_dir, epoch_id_for_block(epoch))
        os.makedirs(folder, exist_ok=True)
        tmp = os.path.join(folder, ".reveal.json.tmp")
        with open(tmp, "wb") as f:
            f.write(data)
        os.replace(tmp, os.path.join(folder, "reveal.json"))

    def publish_heads(self, heads: Sequence[str]) -> None:
        if self.store.put is None:
            return
        for h in heads:
            data = self.head_bytes(h)
            if data is not None and hashlib.sha256(data).hexdigest() == h:
                self.store.put(f"heads/{self.netuid}/{h}.npz", data)

    def open_recipes(self, res, *, now_unix: int | None = None, decrypt=None) -> list[str]:
        """The root, after scoring: queue the winners' recipe ciphertexts this epoch posted
        (with the bindings the carry recorded) and publish every queued recipe whose drand
        round has passed (`open_due_recipes`). The queue and the heads already opened are
        kept in <state>.recipes.json, so a recipe is put once. Returns the heads opened now."""
        import time

        if not self.is_root or self.store.put is None:
            return []
        path = self.state_path + ".recipes.json"
        try:
            with open(path, encoding="utf-8") as f:
                book = json.load(f)
        except (OSError, ValueError):
            book = {"pending": {}, "opened": []}
        pending, done = dict(book.get("pending") or {}), set(book.get("opened") or [])
        posted = (getattr(res, "reveal", None) or {}).get("recipe_ciphertexts") or {}
        carry = getattr(res, "carry", None)
        for head, ct in sorted(posted.items()):
            b = carry.recipes.get(head) if carry is not None else None
            if head in done or head in pending or b is None:
                continue
            pending[head] = {"binding": b.doc(), "ciphertext_b64": ct}
        now = int(time.time()) if now_unix is None else int(now_unix)
        left, opened, dropped = open_due_recipes(
            pending, netuid=self.netuid, now_unix=now, upload=self.store.put,
            decrypt=decrypt or drand_decrypt)
        for head, why in dropped.items():
            logger.warning("v6: recipe of %s dropped: %s", head[:16], why)
        book = {"pending": left, "opened": sorted(done | set(opened) | set(dropped))}
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(book, f, sort_keys=True)
        os.replace(tmp, path)
        return opened

    def commit_fields(self) -> bool:
        from fugal_subnet import chain_proposals
        fields = [f for f in (self._reveal_pointer or "v6", self._plan_field) if f]
        return chain_proposals.set_commitment_fields(self.subtensor, self.wallet, self.netuid,
                                                     fields)

    def commit_reveal_pointer(self, data: str) -> bool:
        """reveal_publisher's `commit`: the root keeps its plan field beside the pointer."""
        self._reveal_pointer = str(data)
        return self.commit_fields() if self.is_root else False

    # --- the root -------------------------------------------------------------------------
    def cutoff_read(self, epoch: int) -> P.CutoffRead:
        from fugal_subnet import chain_reads
        block = P.cutoff_block(epoch, self.blocks_per_epoch)
        fields = self._fields_at(block)
        mg = self._metagraph(block)
        ck = dict(zip(mg.hotkeys, mg.coldkeys))
        blocks = chain_reads.pinned(
            self.subtensor, block,
            lambda s: dict(s.get_all_commitments_blocks(self.netuid, block=block))
            if hasattr(s, "get_all_commitments_blocks") else {}, what="v6 commit blocks")
        commits = []
        for hk, f in sorted(fields.items()):
            if hk not in ck:
                continue
            head = f[0] if f and len(f[0]) == 64 else ""
            commits.append(P.Commit(hotkey=hk, coldkey=ck[hk], block=int(blocks.get(hk, block)),
                                    head=head, second=f[1] if len(f) >= 2 else ""))
        bh = self.subtensor.get_block_hash(block)
        return P.CutoffRead(epoch=int(epoch), block=block, block_hash=str(bh),
                            commits=tuple(commits),
                            registered=tuple(sorted((str(h), str(c)) for h, c in ck.items())))

    def rows(self, indices):
        if self.batch is None:
            raise RuntimeError("only the root holds the batch rows")
        return self.batch.rows(indices)

    def picks(self, head, rows, menu):
        data = self.head_bytes(head)
        if data is None:
            raise KeyError(head)
        return head_picks(data, rows, menu)

    def publish_plan(self, epoch: int, plan: bytes, release: bytes) -> None:
        if self.store.put is None:
            raise RuntimeError("the root needs a store it can write")
        self.store.put(release_key(self.netuid, hashlib.sha256(release).hexdigest()), release)
        self.store.put(plan_key(self.netuid, hashlib.sha256(plan).hexdigest()), plan)

    def commit_plan(self, epoch: int, field_text: str) -> bool:
        self._plan_field = field_text
        return self.commit_fields()

    # --- one epoch ------------------------------------------------------------------------
    def set_weights(self, uids: list, weights: list) -> bool:
        """The node's weights are held here; neurons/validator.py submits them
        (set_weights_with_retry) right after `score` returns them."""
        self.pending = (list(uids), list(weights))
        return True

    def audit_plan(self, epoch_index: int, state: N.NodeState) -> list[str] | None:
        """A follower, before scoring `epoch_index`: its own recomputation of the root's plan
        of that epoch from its own pinned cutoff read and saved state (node.audit), the
        differences logged and written beside the state (None on the root). What every node
        can check exactly is enforced when the epoch is read (node.read_plan); the rest
        depends on what each node collected and is how an operator sees a root that does
        not follow the rules."""
        if self.is_root:
            return None
        got = self.plan_at(epoch_index)
        if got is None:
            return ["no plan published"]
        try:
            batch_id = json.loads(got[0])["batch_id"]
        except (ValueError, KeyError, TypeError):
            return ["the plan is not JSON"]
        table = self.table(batch_id)
        if table is None:
            return ["no batch table verifies"]
        try:
            read = self.cutoff_read(epoch_index)
            self.observe_copies(read)
            self.fetch_heads(read)
            diffs = N.audit(state, self, int(epoch_index), batch_count=table.manifest.count,
                            bstar_base=self.bstar_base())
        except Exception as e:  # noqa: BLE001 - an audit failure is logged, never fatal
            diffs = [f"the audit could not run ({type(e).__name__}: {e})"]
        path = self.state_path + ".audit.jsonl"
        with open(path, "a", encoding="utf-8") as f:
            f.write(json.dumps({"epoch": int(epoch_index), "differences": diffs}) + "\n")
        if diffs:
            logger.error("v6: this node's plan of %d differs from the root's: %s",
                         epoch_index, "; ".join(diffs))
        else:
            logger.info("v6: the root's plan of %d agrees with this node's", epoch_index)
        return diffs

    def plan_heads(self, epoch_index: int) -> None:
        """Every head the plan of the epoch lists, held before it is scored (the exam check
        of node.read_plan picks with them): held, on disk, published, or from its hotkey's
        axon."""
        from fugal_subnet.protocol import FugalProofSynapse

        got = self.plan_at(epoch_index)
        if got is None:
            return
        try:
            plan = P.parse(got[0])
        except P.PlanRefused:
            return
        want = {h.hotkey: h.head for h in plan.heads if self.head_bytes(h.head) is None}
        if not want:
            return
        mg = self._metagraph(int(epoch_index) * self.blocks_per_epoch)
        idx = [i for i, hk in enumerate(mg.hotkeys) if hk in want and is_serving(mg.axons[i])]
        answers = self.dendrite.query([mg.axons[i] for i in idx], FugalProofSynapse(),
                                      timeout=60)
        for i, a in zip(idx, answers):
            try:
                data = base64.b64decode(getattr(a, "head_npz_b64", "") or "")
            except ValueError:
                continue
            if data and hashlib.sha256(data).hexdigest() == want[mg.hotkeys[i]]:
                self.keep_head(data)

    # --- catch-up -------------------------------------------------------------------------
    def reveal_at(self, epoch: int):
        """The root's published reveal of `epoch` (its commitment's pointer names it), or
        None while it is not published (its hold) or cannot be read."""
        from fugal_subnet import reveal_sync

        try:
            fields = self._fields_at(int(self.subtensor.get_current_block()))
        except Exception as e:  # noqa: BLE001 - not readable now: try again later
            logger.warning("v6: the root's commitment could not be read (%s)", e)
            return None
        f = fields.get(self.root_hotkey) or ()
        ptr = reveal_sync.parse_pointer(f[0]) if f else None
        if ptr is None or ptr[0] != epoch_id_for_block(int(epoch)):
            return None
        bucket = self.reveal_bucket or None
        try:
            raw = reveal_sync.fetch_reveal_bytes(ptr[0], ptr[1], bucket=bucket,
                                                 netuid=self.netuid)
            doc = json.loads(raw) if raw is not None else None
        except (ValueError, TypeError):
            return None
        if not isinstance(doc, dict) or doc.get("format") != EP.REVEAL_FORMAT or \
                doc.get("epoch") != int(epoch):
            return None
        return doc

    def catch_up(self, state: N.NodeState, epoch_index: int, sleep=None,
                 poll_s: float = 30.0) -> N.NodeState:
        """A follower behind the root (it did not score epoch_index - 1, or it is stale):
        the state after epoch_index - 1 from the root's reveal of it, polled until three
        quarters into the epoch; still behind (`stale`) when it does not arrive."""
        import time

        until = int(epoch_index) * self.blocks_per_epoch + 3 * self.blocks_per_epoch // 4
        while True:
            doc = self.reveal_at(int(epoch_index) - 1)
            if doc is not None:
                try:
                    new = N.caught_up(state, doc, int(epoch_index))
                except (ValueError, KeyError, TypeError) as e:
                    logger.error("v6: the root's reveal of %d does not load (%s)",
                                 epoch_index - 1, e)
                    break
                logger.info("v6: caught up from the root's reveal of %d", epoch_index - 1)
                return new
            if int(self.subtensor.get_current_block()) >= until:
                break
            (sleep or time.sleep)(poll_s)
        logger.error("v6: behind the root and its reveal of %d did not arrive; scoring from "
                     "this node's state", epoch_index - 1)
        return replace(state, stale=True)

    def score(self, epoch_index: int) -> tuple[list, list]:
        """Score v6 epoch `epoch_index`: its reveal written and its state saved; returns the
        weight vector (uids, weights) for the caller to submit. A follower first catches up
        when it is behind, holds the plan's heads, and audits the root's plan."""
        state = self._state()
        if not self.is_root and (state.stale or state.last_epoch < int(epoch_index) - 1):
            state = self.catch_up(state, int(epoch_index))
        self.plan_heads(int(epoch_index))
        self.audit_plan(int(epoch_index), state)
        new, res = N.run_epoch(state, self, int(epoch_index))
        N.save(self.state_path, new)
        self.last_result = res
        try:
            self.open_recipes(res)
        except Exception:  # noqa: BLE001 - operational publishing never stops scoring
            logger.exception("v6: opening recipes after epoch %d failed", epoch_index)
        self.prune_heads({s.head for c in (new.carry, new.revealed)
                          for s in c.seat.slots() if s is not None})
        logger.info("v6 epoch %d: %s, holder %s, weights %s", epoch_index,
                    "void" if res.void else res.decision.event,
                    (res.carry.seat.holder.head[:16] if res.carry.seat.holder else "none"),
                    {u: str(w) for u, w in res.weights.items()})
        return self.pending

    def plan_due(self, epoch_index: int, block: int) -> bool:
        """Whether the cutoff of the plan after `epoch_index` has been reached."""
        return int(block) >= P.cutoff_block(int(epoch_index) + 1, self.blocks_per_epoch)

    def cutoff_block_of(self, epoch: int) -> int:
        return P.cutoff_block(int(epoch), self.blocks_per_epoch)

    def plan_committed(self, epoch: int) -> bool:
        """Whether the root's commitment already names a plan for `epoch`: the field this
        process committed, else the chain's commitment now."""
        if P.parse_plan_field(self._plan_field, int(epoch)) is not None:
            return True
        fields = self._fields_at(int(self.subtensor.get_current_block()))
        return root_plan_field(fields, self.root_hotkey, int(epoch)) is not None

    def plan_due_at_start(self, block: int) -> int | None:
        """The root, starting at `block`: the epoch whose next plan is still to be built (the
        value the epoch loop holds as `v6_plan_due`), or None. The next epoch is a v6 epoch,
        its boundary is still ahead by more than the commit slack, and no plan for it is
        committed: a root restarted after scoring an epoch still builds the next plan."""
        if not self.is_root:
            return None
        epoch = int(block) // self.blocks_per_epoch
        nxt = epoch + 1
        if not self.active(nxt):
            return None
        if int(block) >= nxt * self.blocks_per_epoch - P.commit_blocks(self.blocks_per_epoch):
            return None
        if self.plan_committed(nxt):
            return None
        return epoch

    def next_plan(self, epoch_index: int, *, copy_state=None):
        """The root, after scoring `epoch_index`: the plan of epoch_index + 1 at its cutoff,
        its ring THE RING of the saved state (node.ring_for). Nothing on a follower. A plan
        that fails or is not committed by the boundary leaves epoch_index + 1 void."""
        if not self.is_root:
            return None
        try:
            return self.cutoff(int(epoch_index) + 1, None, copy_state=copy_state)
        except Exception:  # noqa: BLE001 - logged; the next epoch is void without a plan
            logger.exception("v6: the plan of %d failed", int(epoch_index) + 1)
            return None

    def cutoff(self, epoch: int, ring, *, copy_state=None, sleep=None):
        """The root: wait for the cutoff block of `epoch`, then build, publish and commit its
        plan from the state after epoch - 1. `ring` None: the saved state's ring; the first
        v6 plan is given the last v5 epoch's verified hotkeys. Not built once the epoch's
        boundary has passed (the commitment could no longer name it)."""
        import time

        if self.batch is None:
            logger.error("v6: the root has no batch (FUGAL_V6_BATCH_DIR): no plan for %d", epoch)
            return None
        if P.parse_plan_field(self._plan_field, int(epoch)) is not None:
            logger.info("v6: the plan of %d is already committed", epoch)
            return None
        self.copy_state = copy_state if copy_state is not None else self.copy_state
        block = P.cutoff_block(epoch, self.blocks_per_epoch)
        while int(self.subtensor.get_current_block()) < block:
            (sleep or time.sleep)(6)
        if int(self.subtensor.get_current_block()) >= int(epoch) * self.blocks_per_epoch:
            logger.error("v6: the boundary of %d has passed: no plan (the epoch is void)", epoch)
            return None
        read = self.cutoff_read(epoch)
        self.observe_copies(read)
        self.fetch_heads(read)
        state = self._state()
        built = N.cutoff(state, self, int(epoch), ring, batch_id=self.batch.batch_id,
                         batch_count=self.batch.count, bstar_base=self.bstar_base())
        late = int(self.subtensor.get_current_block()) >= int(epoch) * self.blocks_per_epoch
        logger.info("v6: plan of %d %s (%s): %d exam questions, B* %s", epoch,
                    "committed LATE (the epoch is void)" if late else "committed",
                    built.plan_hash()[:16], len(built.spec.questions), built.spec.bstar or "none")
        return built

    def fetch_heads(self, read: P.CutoffRead) -> None:
        """The head bytes of every committing hotkey (its axon's answer), checked by hash
        and kept only when they load as a v6 head (head.load)."""
        from fugal_subnet.protocol import FugalProofSynapse

        want = {c.hotkey: c.head for c in read.commits
                if c.head and self.head_bytes(c.head) is None}
        if not want:
            return
        mg = self._metagraph(read.block)
        idx = [i for i, hk in enumerate(mg.hotkeys) if hk in want and is_serving(mg.axons[i])]
        answers = self.dendrite.query([mg.axons[i] for i in idx], FugalProofSynapse(),
                                      timeout=60)
        for i, a in zip(idx, answers):
            try:
                data = base64.b64decode(getattr(a, "head_npz_b64", "") or "")
            except ValueError:
                continue
            if data and hashlib.sha256(data).hexdigest() == want[mg.hotkeys[i]]:
                if self.keep_head(data) is None:
                    logger.info("v6: head %s of %s does not load; left out",
                                want[mg.hotkeys[i]][:16], mg.hotkeys[i][:12])

    # copy_rule state for head ownership (the root's cutoff)
    copy_state: object = None

    def observe_copies(self, read: P.CutoffRead) -> None:
        """Fold the cutoff read's commitments into the copy rule's state (who first committed
        each head, and when), kept beside the v6 state. A head whose owner stopped committing
        it is remembered for PAIR_RESET_EPOCHS epochs."""
        from fugal_subnet import copy_rule

        path = self.state_path + ".copy"
        cs = self.copy_state
        if cs is None:
            try:
                with open(path, encoding="utf-8") as f:
                    cs = copy_rule.CopyState.from_reveal(json.load(f))
            except FileNotFoundError:
                cs = copy_rule.CopyState()
        if cs.epoch is None or read.epoch > cs.epoch:
            cs = copy_rule.observe(cs, read.epoch, read.block, [
                copy_rule.Commitment(c.hotkey, c.coldkey, c.head, c.block)
                for c in read.commits if c.head], ghost_retire=K.PAIR_RESET_EPOCHS)
            tmp = path + ".tmp"
            with open(tmp, "w", encoding="utf-8") as f:
                json.dump(cs.to_reveal(), f, sort_keys=True)
            os.replace(tmp, path)
        self.copy_state = cs

    def head_known(self, head: str):
        from fugal_subnet import copy_rule
        cs = self.copy_state
        own = copy_rule.owner(cs, head) if cs is not None else None
        fb = copy_rule.first_commit_block(cs, head) if cs is not None else None
        return own, fb, self.head_bytes(head) is not None

    def is_copy(self, coldkey: str, head: str, hotkey: str) -> bool:
        from fugal_subnet import copy_rule
        cs = self.copy_state
        return bool(cs is not None and copy_rule.is_exact_copy(cs, coldkey, head, hotkey))


# --- the miner -----------------------------------------------------------------------------------


@dataclass
class _Served:
    """What the axon's _serve_proof reads of a held proof."""

    proof_json: str

    def content_hash(self) -> str:
        return hashlib.sha256(self.proof_json.encode()).hexdigest()


@dataclass
class MinerV6:
    """A miner's v6 epochs (neurons/miner.py calls `run_epoch` once per v6 epoch)."""

    subtensor: object
    netuid: int
    hotkey: str
    root_hotkey: str
    store: Store
    blocks_per_epoch: int
    v6_block: int
    head_data: bytes
    run_cells: Callable
    attest: Callable[[bytes], bytes]
    # The TD's recipe for the head it serves (tee/recipe_td.RecipeSource), once its trainer
    # made that head: its proofs then carry the recipe release (v6/miner_epoch). None: the
    # served head was not trained in this TD, so it can hold no paid slot (D31).
    recipe: object | None = None
    # The entry this miner proposes ("" for none): its second commitment field,
    # `propose:<model>@<effort>` (v6/plan.propose_field), beside the head hash.
    propose: str = ""

    def __post_init__(self):
        if self.propose:
            P.propose_field(self.propose)

    def active(self, boundary_block: int) -> bool:
        return active(self.v6_block, boundary_block)

    def adopt(self, head: bytes, recipe=None) -> None:
        """Serve `head` from now on, with the recipe source the TD's trainer made it with
        (tee/train_v6.recipe_source; None for a head not trained in this TD)."""
        if recipe is not None and recipe.head_sha256 != hashlib.sha256(head).hexdigest():
            raise ValueError("the recipe source is another head's")
        self.recipe = recipe
        self.head_data = bytes(head)

    def commitment_fields(self) -> list[str]:
        """The hotkey's v6 commitment: [head sha256] and, with a proposal, its `propose:`
        field (the root reads both at the cutoff)."""
        fields = [hashlib.sha256(self.head_data).hexdigest()]
        if self.propose:
            fields.append(P.propose_field(self.propose))
        return fields

    def epoch_start_unix(self, epoch: int) -> int:
        """The time of the epoch's boundary block (the recipe's round is keyed on it)."""
        block = int(epoch) * self.blocks_per_epoch
        try:
            ms = self.subtensor.substrate.query("Timestamp", "Now", block_hash=(
                self.subtensor.get_block_hash(block))).value
            return int(ms) // 1000
        except Exception:  # noqa: BLE001 - no recipe this epoch; logged
            logger.warning("v6: could not read the time of block %d", block)
            return 0

    def run_epoch(self, epoch_index: int, current_proof: dict) -> bool:
        from fugal_subnet import chain_proposals
        fields = chain_proposals.read_fields_at(self.subtensor, self.netuid,
                                                int(epoch_index) * self.blocks_per_epoch)
        sha = root_plan_field(fields, self.root_hotkey, epoch_index)
        got = read_plan(self.store, self.netuid, sha) if sha else None
        if got is None:
            logger.warning("v6 epoch %d: no plan to answer", epoch_index)
            return False
        raw, release = got
        table = read_table(self.store, self.netuid, json.loads(raw)["batch_id"])
        if table is None:
            logger.error("v6 epoch %d: the batch table does not verify", epoch_index)
            return False
        recipe = None
        src = self.recipe
        if src is not None and src.head_sha256 == hashlib.sha256(self.head_data).hexdigest():
            recipe = src.release_for
        start = self.epoch_start_unix(epoch_index) if recipe is not None else 0
        text = ME.run(epoch=int(epoch_index), hotkey=self.hotkey, plan_bytes=raw,
                      plan_sha256=sha, release=release, table=table,
                      head_sha256=hashlib.sha256(self.head_data).hexdigest(),
                      run_cells=self.run_cells, attest=self.attest,
                      recipe=recipe if start else None, epoch_start_unix=start)
        with current_proof["lock"]:
            current_proof["proof"] = _Served(text)
            current_proof["proof_json"] = text
            current_proof["epoch_id"] = epoch_id_for_block(int(epoch_index))
        return True


SEED_MENU_FILE = "data/v6/menu_v6_seed.json"


def seed_menu_from_file(path: str, listing: Callable[[set], Mapping[str, M.Listing]] | None
                        ) -> Callable[[int], M.MenuState]:
    """The seed menu (D19: data/v6/menu_v6_seed.json, {"entries": [{id, out_mean}]}) priced
    from the root's listing at the first cutoff."""
    def make(epoch: int) -> M.MenuState:
        with open(path, encoding="utf-8") as f:
            doc = json.load(f)
        rows = doc["entries"] if isinstance(doc, dict) else doc
        if listing is None:
            raise ValueError("only the root prices the seed menu")
        models = {M.split_id(r["id"])[0] for r in rows}
        return M.seed_state(epoch, rows, listing(models))
    return make


def build_validator(*, subtensor, wallet, netuid: int, dendrite, root: bool, root_hotkey: str,
                    reveal_bucket: str, uploader, state_path: str, epoch_dir: str,
                    blocks_per_epoch: int, v6_block: int, approved, burn_uid,
                    repo_dir: str, batch_dir: str = "") -> ValidatorV6:
    """The validator's v6 runner from its configuration (neurons/validator.py `_v6_setup`).
    `approved` is the release's approved measurement list (TEE_APPROVED_MEASUREMENTS)."""
    from fugal_subnet.tee import attestation
    from fugal_subnet.tee.verify import parse_approved
    from fugal_subnet.v6 import recipe as R

    def dcap(q: bytes) -> None:
        if not attestation.verify_dcap(q):
            raise R.RecipeRefused("the quote's signature does not verify")
    verify_quote = R.quote_verifier(parse_approved(approved), verify_signature=dcap)
    listing = openrouter_listing if root else None
    store = bucket_store(reveal_bucket, uploader if root else None) if reveal_bucket else \
        Store(fetch=lambda key, limit, check: None)
    return ValidatorV6(
        subtensor=subtensor, wallet=wallet, netuid=int(netuid), dendrite=dendrite, store=store,
        root_hotkey=root_hotkey, is_root=bool(root), state_path=state_path + ".v6",
        epoch_dir=epoch_dir, blocks_per_epoch=int(blocks_per_epoch), v6_block=int(v6_block),
        seed_menu=seed_menu_from_file(os.path.join(repo_dir, SEED_MENU_FILE), listing),
        verify_quote=verify_quote, burn_uid=burn_uid,
        listing=listing, batch=PrivateBatch(batch_dir) if (root and batch_dir) else None,
        repo_dir=repo_dir, reveal_bucket=reveal_bucket or "")


__all__ = ["ValidatorV6", "MinerV6", "active", "bucket_store", "Store", "K"]
