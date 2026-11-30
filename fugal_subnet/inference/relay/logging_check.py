"""Is the provider recording buyers' content in the miner's own account?

The relay cannot stop a provider account's owner (the miner) from switching
on a provider's content logging. Where the provider exposes that switch
through a documented call the relay's own credential can make, the relay
reads it, and serves a model only while the switch reads off.

Per (provider, model) the state is one of

    verified_off     the documented switch read off at `checked_at`
    enabled          it read on: the model is refused (403 provider_logging_enabled)
    unknown          the read was refused, failed or unreadable, or is too old:
                     the model is refused (503 provider_logging_unknown)
    not_verifiable   this provider has no switch the relay's credential can
                     read (every entry without a `logging_check`): served,
                     and reported as such so the gateway can keep the route
                     away from buyers who ask for privacy

What a `verified_off` proves, and does not: the switch was off when read. A
miner can switch it on between two reads (the entry's baked interval), the
provider itself always sees content, and other capture paths the provider
offers are not covered (docs/INFERENCE_UPSTREAMS.md lists those found).

Nothing here logs or returns a credential, a token or a provider's reply.
Standard library only.
"""
from __future__ import annotations

import asyncio
import json
import time

VERIFIED_OFF = "verified_off"
ENABLED = "enabled"
UNKNOWN = "unknown"
NOT_VERIFIABLE = "not_verifiable"
STATES = (VERIFIED_OFF, ENABLED, UNKNOWN, NOT_VERIFIABLE)
MAX_REPLY_BYTES = 64 * 1024
# How long a read that came back UNKNOWN stands before a request reads again,
# and the least time between two reads of one model that an upstream error
# can cause: a buyer sending requests that provoke errors cannot turn each
# into a read on the miner's quota.
RETRY_S = 30
MIN_REREAD_S = 30


def _google_not_found(body: bytes) -> bool:
    try:
        doc = json.loads(body)
    except (ValueError, RecursionError):
        return False
    error = doc.get("error") if isinstance(doc, dict) else None
    return isinstance(error, dict) and error.get("code") == 404 \
        and error.get("status") == "NOT_FOUND"


# The fields Google documents for a PublisherModelConfig and its logging
# config (v1beta1 endpoint.proto). A reply naming any other field is UNKNOWN:
# the relay counts as off only shapes it understands.
_CONFIG_FIELDS = frozenset({"loggingConfig", "dataSharingEnabledProvider"})
_LOGGING_FIELDS = frozenset({"enabled", "samplingRate", "bigqueryDestination",
                             "requestResponseLoggingSchemaVersion", "enableOtelLogging"})


def read_vertex_config(status: int, body: bytes) -> str:
    """The state a Vertex `fetchPublisherModelConfig` reply shows. Only the
    documented "off" shapes are VERIFIED_OFF:

      - 404 whose body is Google's NOT_FOUND error. Google: "If
        request-response logging hasn't been configured for the model in the
        specified location, the request returns a 404 NOT_FOUND error ...
        request-response logging is in its default disabled state."
      - 200 with a JSON object holding `loggingConfig` (and at most
        `dataSharingEnabledProvider` beside it, equal to
        "MODEL_PROVIDER_UNSPECIFIED"), where `loggingConfig` is `{}` (what
        Google returns when only data sharing was ever set) or has
        `enabled: false`, no `enableOtelLogging` other than false, and no
        field Google does not document.

    ENABLED: `loggingConfig.enabled` or `loggingConfig.enableOtelLogging`
    true, or `dataSharingEnabledProvider` naming a provider (content shared
    with the model's maker), in an otherwise understood reply.

    Everything else is UNKNOWN: another status, another 404, a 200 without
    `loggingConfig`, a field the relay does not know at either level, a flag
    that is not a boolean."""
    if status == 404:
        return VERIFIED_OFF if _google_not_found(body) else UNKNOWN
    if status != 200:
        return UNKNOWN
    try:
        doc = json.loads(body)
    except (ValueError, RecursionError):
        return UNKNOWN
    if not isinstance(doc, dict) or not set(doc) <= _CONFIG_FIELDS or "loggingConfig" not in doc:
        return UNKNOWN
    sharing = doc.get("dataSharingEnabledProvider", "MODEL_PROVIDER_UNSPECIFIED")
    config = doc["loggingConfig"]
    if not isinstance(sharing, str) or not isinstance(config, dict) \
            or not set(config) <= _LOGGING_FIELDS:
        return UNKNOWN
    flags = {name: config[name] for name in ("enabled", "enableOtelLogging") if name in config}
    if not all(isinstance(v, bool) for v in flags.values()):
        return UNKNOWN
    if sharing != "MODEL_PROVIDER_UNSPECIFIED" or any(flags.values()):
        return ENABLED
    if config and flags.get("enabled") is not False:
        # Settings without an explicit "enabled": false: not a documented off.
        return UNKNOWN
    return VERIFIED_OFF


class LoggingMonitor:
    """The last state read for each (provider, model) the relay serves.

    `check(provider, model) -> state` reads the switch (a network call made
    by the server). A state older than `max_age_s` counts as UNKNOWN until it
    is read again. Reads of one pair are made one at a time; concurrent
    requests wait for the read in flight."""

    def __init__(self, check, *, clock=time.time) -> None:
        self._check, self._clock = check, clock
        self._states: dict[tuple[str, str], tuple[str, int]] = {}
        self._max_age: dict[str, float] = {}
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    def watch(self, provider: str, models, interval_s: float) -> None:
        """Start tracking `models` of `provider`; until first read, UNKNOWN.
        A read counts for twice the interval, so one late loop does not
        refuse a model, and two do."""
        self._max_age[provider] = 2 * float(interval_s)
        for model in models:
            self._states.setdefault((provider, model), (UNKNOWN, 0))

    def watched(self) -> list[tuple[str, str]]:
        return sorted(self._states)

    def state(self, provider: str, model: str) -> str:
        held = self._states.get((provider, model))
        if held is None:
            return UNKNOWN
        state, at = held
        if state != UNKNOWN and self._clock() - at > self._max_age.get(provider, 0):
            return UNKNOWN
        return state

    async def refresh(self, provider: str, model: str) -> str:
        lock = self._locks.setdefault((provider, model), asyncio.Lock())
        async with lock:
            try:
                state = await self._check(provider, model)
            except asyncio.CancelledError:
                raise
            except Exception:  # noqa: BLE001 - any failure to read is "unknown"
                state = UNKNOWN
            if state not in (VERIFIED_OFF, ENABLED, UNKNOWN):
                state = UNKNOWN
            self._states[(provider, model)] = (state, int(self._clock()))
            return state

    async def ensure(self, provider: str, model: str) -> str:
        """The state to serve on: the held one while fresh, else a new read.
        A read that came back UNKNOWN is not repeated for RETRY_S, so a
        refused read does not turn every request into another one."""
        state = self.state(provider, model)
        held = self._states.get((provider, model))
        if state == UNKNOWN and (held is None or held[0] != UNKNOWN or not held[1]
                                 or self._clock() - held[1] >= RETRY_S):
            state = await self.refresh(provider, model)
        return state

    def invalidate(self, provider: str, model: str) -> None:
        """Forget a state after an error that could mean the configuration
        changed: the next request reads the switch again before it is
        served. At most once per MIN_REREAD_S per model."""
        held = self._states.get((provider, model))
        if held is not None and self._clock() - held[1] >= MIN_REREAD_S:
            self._states[(provider, model)] = (UNKNOWN, 0)

    async def refresh_all(self) -> None:
        await asyncio.gather(*(self.refresh(p, m) for p, m in self.watched()))

    def report(self, provider: str) -> dict:
        """{"state", "checked_at", "models": [{"model", "state", "checked_at"}]}
        for a watched provider: its state is the worst of its models'."""
        rows = []
        for (p, model), (_s, at) in sorted(self._states.items()):
            if p == provider:
                rows.append({"model": model, "state": self.state(p, model),
                             "checked_at": at or None})
        order = {ENABLED: 0, UNKNOWN: 1, VERIFIED_OFF: 2}
        worst = min((r["state"] for r in rows), key=order.__getitem__, default=UNKNOWN)
        times = [r["checked_at"] for r in rows if r["checked_at"]]
        return {"state": worst, "checked_at": min(times) if times else None, "models": rows}
