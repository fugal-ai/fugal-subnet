"""Mechanism 1 (inference) on a subnet that runs more than one mechanism.

A Bittensor subnet can run several incentive mechanisms. Each has its own
weights and its own share of the subnet's emission; miners keep one UID for
all of them. The router is mechanism 0 and everything outside this package is
about it. Mechanism 1 pays miners for serving inference, and this package is
the validator's whole part in it.

Today that part is one rule: while the inference score does not exist, every
epoch's mechanism-1 weight goes to the burn UID (`scoring.burn_everything`),
so the mechanism's miner emission burns instead of being paid by a rule
nobody chose. A real scoring function replaces that one callable; the
submission, the idempotency and the isolation from mechanism 0 (`mech1`) stay.

The second scorer is built and off: the gateway's signed per-epoch ledger of
dollars served, verified (`artifact`), held to the chain's own pool (`pool`)
and turned into an integer vector (`ledger_scorer`). Whether an epoch runs it
is decided by block from the release's data (`activation`); no release sets
an activation block. `attacks` is its attack suite.

Nothing here is read by mechanism 0: no score, no weight, no reveal, no
consensus constant. It runs when the router's epoch has ended and cannot fail
it (docs/INVARIANTS.md, "Mechanism 1").

The names below load their module on first use, not when the package is
imported: the relay (`relay/`, a separate program in its own image) imports
this package on its way to its own modules, and its image carries this file
and `relay/` only, none of the validator's side.
"""

__all__ = ["INFERENCE_MECHID", "InferenceEpoch", "Outcome", "burn_everything", "epoch_step",
           "weight_vector"]


def __getattr__(name: str):
    if name in ("INFERENCE_MECHID", "Outcome", "epoch_step"):
        from fugal_subnet.inference import mech1

        return getattr(mech1, name)
    if name in ("InferenceEpoch", "burn_everything", "weight_vector"):
        from fugal_subnet.inference import scoring

        return getattr(scoring, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
