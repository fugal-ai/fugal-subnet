"""Menu entry lint (v0.15.0; operational, read by no consensus path).

An entry pinned to a single host with fallbacks off has nowhere to go when that host
fails: every call to it fails until the menu drops it. Seeds and proposals should list at
least two hosts. This is a lint, not a menu rule: the compiled rules (menu_rules) still
admit such an entry, so nothing here changes what any node derives.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping

MIN_HOSTS = 2


def single_host_entries(entries: Iterable[Mapping]) -> list[str]:
    """The ids of the seed or menu entries (dicts with `provider: {order,
    allow_fallbacks}`) pinned to fewer than MIN_HOSTS distinct hosts with fallbacks off."""
    out = []
    for e in entries:
        prov = e.get("provider") or {}
        order = [str(h) for h in (prov.get("order") or ())]
        if not prov.get("allow_fallbacks") and len(set(order)) < MIN_HOSTS:
            out.append(str(e.get("id", "")))
    return sorted(out)


def proposal_problem(provider_order: Iterable[str]) -> str | None:
    """Why a proposal's pinned host order is a single point of failure, or None."""
    hosts = [str(h) for h in provider_order]
    if len(set(hosts)) < MIN_HOSTS:
        return (f"it pins {len(set(hosts))} host ({', '.join(hosts) or 'none'}) with fallbacks "
                f"off: when that host fails every call to the entry fails. List at least "
                f"{MIN_HOSTS} hosts in provider_order")
    return None
