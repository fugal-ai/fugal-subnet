"""The inference relay: what a mechanism-1 miner runs.

A relay is a small server inside a TDX confidential VM. It holds its miner's
own model-provider API keys, takes requests only from the gateway, and
forwards each to one host of a fixed list that ships inside the image
(`upstreams.json`), with the miner's key put in. Through attestation it proves
which image it runs, which hotkey it serves and which TLS key it speaks with.

    contract.py   the few lines both sides of the relay protocol must agree
                  on (header names, report_data, slot ids, canonical JSON),
                  held equal to the gateway's by a shared test vector
    upstreams.py  the measured upstream list (each entry's supply class and
                  any body fields forced on it) and what a path, a query and
                  a model name must look like to be forwarded
    keys.py       the sealed push that brings the miner's keys in, with its
                  own closed list of fields (and, for a cloud entry whose host
                  is per customer, the values its template is bound to)
    google_auth.py  access tokens for Vertex AI, made in the relay from the
                  miner's service-account key
    identity.py   the keys the relay makes at boot and its attestation
    receipt.py    the signed receipt of a reply (a whole JSON reply's headers,
                  or a stream's last event)
    server.py     the two listeners and the request path

Mechanism 0 imports nothing from here, and this package reads nothing a
mechanism-0 score, proof or digest depends on.
"""

RELAY_VERSION = "2.0.0"
