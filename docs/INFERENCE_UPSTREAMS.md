# Inference relay: the upstream list and its status

The relay calls only the hosts in
`fugal_subnet/inference/relay/upstreams.json`, which is built into the relay
image and covered by its measurement (`deploy/relay/README.md`). This page is
the status of each entry: where its API facts come from, what has and has not
been checked, and what was left out. It is not part of the image, so it can be
corrected without a new image; the list itself cannot.

> **Relay 2.1 (image 4) ships four entries: image 3's three, now with
> reasoning settings on `saygm` and `venice`, plus `saygm_gemini`** (owner
> decision 2026-12-29). `saygm_gemini` is SayGM's Gemini-shaped API
> (`POST /v1beta/models/{model}:generateContent`, and
> `:streamGenerateContent?alt=sse`) on the same host as `saygm`: SayGM serves
> its Gemini models on that shape only. The two SayGM entries are one service
> on one host, with the same class and auth style and disjoint paths, the one
> kind of host sharing the list allows besides Vertex's (`upstreams.py`,
> `_same_service_fixed`); every path on the host belongs to exactly one entry.
> A miner pushes its SayGM key under both ids to serve both. Live probe
> 2026-12-29 (the miner's own keys, outside any relay): every SayGM Gemini
> text model answered on the Gemini wire with the key as a bearer token;
> `reasoning_effort` with a value outside the provider's set is a 400 at
> SayGM and at Venice (so the field is read, not dropped), and a higher effort
> spent more reasoning tokens at both; SayGM refuses the nested `reasoning`
> object ("fields the buyer codec cannot preserve"); SayGM's generateContent
> refuses an unknown `thinkingLevel`. The real request through an attested
> relay running image 4 is recorded with the release.
>
> **Relay 2.0 (image 3) ships three entries: `venice` (aggregator), `saygm`
> (marketplace) and `openrouter` (marketplace)** (owner decision 2026-12-14).
> Every other entry is out of the image, including image 2's `openai`,
> `anthropic`, `google`, `engy`, `chutes` and `cheaperinference`; their rows
> stay in the reference list. Each shipped row is copied byte for byte from
> the reference list, and each passes a real request through a real attested
> relay running image 3 before the image is approved ("What must happen at
> release"). SayGM and OpenRouter each passed a real request through an
> attested relay on earlier images (OpenRouter on 2026-11-28, SayGM on
> 2026-11-30 UTC); Venice is new in image 3: Venice's OpenAI-compatible API
> at `api.venice.ai/api/v1/chat/completions`, with
> `venice_parameters: {"include_venice_system_prompt": false}` forced whole
> on every request (the same rule the gateway applies to its own Venice
> calls).
>
> Images 1 and 2 (`inference-image-v2026.11.29`, `inference-image-v2026.12.01`)
> are retired: the gateway refuses a relay older than 2.0.0 for billed traffic,
> because only relay 2.0 signs a receipt on streamed replies (see "Receipts").
>
> Every row below that is not in image 3 is **not in the image**. Those rows
> are kept, byte for byte, in `tests/fixtures/inference_upstreams_reference.json`,
> the reference list the relay's request-path tests run against; a provider
> joins the image by copying its row back after its own real test (a new image
> and a new approved entry). The reference list also holds one fictitious
> row, `otherreseller` (a plain reseller), which exists only for the tests and
> is not a provider. The facts were read from each provider's public
> documentation on **2026-11-28**; a provider can
> change them at any time.

## Classes

Each entry carries one class. The gateway reads it from the same file and uses
it as a label buyers act on, so it is held to what the provider is, and to the
stricter class when in doubt.

| Class | Meaning | "Direct only" buyers | "Best price" buyers |
|---|---|---|---|
| `maker` | the model's own maker, called directly | yes | yes |
| `cloud` | a cloud platform's hosted model service | yes | yes |
| `host` | runs open-weight models under its own name, without attestation | yes | yes |
| `attested_host` | runs models inside attested hardware under its own name | yes | yes |
| `aggregator` | routes each request on to one of many hosts | no, behind a miner (the miner's account chooses the routing) | yes |
| `reseller` | resells other companies' capacity | no | yes |
| `marketplace` | the model behind a public model id is run by independent operators, or reached through other people's accounts or keys. (Customers being able to host private models on the same API does not by itself make a provider a marketplace: the class answers who runs a public model, and the gateway sends only catalog model ids.) | no | yes |

`attested_host` describes the provider. The relay does not check an attested
host's attestation itself (see "Left out"); a buyer who needs that proof should
not rely on this class alone.

## Forced body fields

An entry may carry `force_body`: fields every request to that upstream must
carry with exactly that value. A plain name fixes a top-level field's whole
value; a dotted name (`provider.data_collection`) fixes one key inside a
top-level object and leaves its siblings as sent, or, where the entry has
`force_body_siblings`, allows only the siblings listed there. A request that leaves one out has
it added as the first member of the JSON object (the rest of the body goes on
byte for byte); a request that sets it to anything else is refused with 400
`forced_field`. So is a request whose top-level field names include one that
equals a forced name only when case or width is ignored (`"ZDR"` for
`"zdr"`), and one with two top-level names that differ only in case: an
upstream that reads names without regard to case could take the other value
(addressed in v0.10.0; tests `test_a_forced_field_under_another_case_is_refused`).
Six entries use it: four for the provider's own per-request no-retention or
no-store switch, `venice` to keep Venice's own system prompt out of the
request, and `vertex_anthropic` for the API version Vertex requires in the
body:

| Provider | Forced | Why |
|---|---|---|
| `engy` | `"provider": {"zdr": true}` | Without it a request may go to a worker run by an independent operator; with it, "only workers with zero data retention serve the request", and the request fails with 503 when none is available. https://engy.ai/docs/using-the-api/data-retention |
| `openai` | `"store": false` | "Whether or not to store the output of this chat completion request for use in our model distillation or evals products"; default false, so forcing it changes nothing a request did not ask for. https://developers.openai.com/api/reference/resources/chat |
| `openrouter` | `provider.data_collection: "deny"` (nested) | "use only providers which do not collect user data". The key is added inside the request's own `provider` object (or a `provider` object is added), and the other routing keys (`order`, `allow_fallbacks`, ...) go on as sent. Siblings allowed: `order`, `allow_fallbacks`, `require_parameters`, `zdr`, `enforce_distillable_text`, `quantizations`, `sort`, `preferred_min_throughput`, `preferred_max_latency`, `max_price`; any other key in `provider` is refused, `only`, `ignore` and `options` among them (they would let the account choose where a public model id runs). (`provider.zdr` is stricter and not forced: it cannot override account settings and narrows the models sharply.) https://openrouter.ai/docs/guides/routing/provider-selection |
| `venice` | `"venice_parameters": {"include_venice_system_prompt": false}` | Venice adds a system prompt of its own unless told not to; forcing it off keeps the request the buyer sent. Source recorded with the real test at release. |
| `vertex_anthropic` | `"anthropic_version": "vertex-2023-10-16"` | Claude on Vertex takes the version in the body, not a header. https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/use-claude |
| `cheaperinference` | `"zdr": true` | "Unless zero data retention is on, Cheaper Inference may retain the content of your requests." The field is stripped before it is forwarded on. https://www.cheaperinference.com/docs |

So a request through `engy` that sets its own `provider` object (for example
routing preferences) is refused unless that object is exactly `{"zdr": true}`.

## The list

Wire is the request shape the relay forwards (OpenAI chat completions,
Anthropic messages, or Google `generateContent`). "Bearer" is
`Authorization: Bearer <key>`. Every entry in this table is configuration
only. The two Vertex AI entries, whose host names a region, are in the next
section. Classes were re-read on 2026-11-28 with one question: who actually
runs the model, and can customers stand up their own models on the same host
and path?

| Provider id | Class | Host | Path prefix | Auth | Wire | Status | Source (read 2026-11-28) |
|---|---|---|---|---|---|---|---|
| `anthropic` | maker | `api.anthropic.com` | `/v1/messages` | x-api-key | anthropic | untested | unchanged from the first list |
| `openai` | maker | `api.openai.com` | `/v1/chat/completions` | bearer | openai | untested; `store: false` forced; `ft:` models refused | unchanged from the first list; https://developers.openai.com/api/docs/guides/supervised-fine-tuning |
| `google` | maker | `generativelanguage.googleapis.com` | `/v1beta/models` | x-goog-api-key | gemini | untested | unchanged from the first list |
| `deepseek` | maker | `api.deepseek.com` | `/chat/completions` | bearer | openai | untested | https://api-docs.deepseek.com/ (no `/v1` in the documented path) |
| `mistral` | maker | `api.mistral.ai` | `/v1/chat/completions` | bearer | openai | untested; `ft:` models refused | https://docs.mistral.ai/inference/quickstarts/send-your-first-request, https://docs.mistral.ai/fr/api/endpoint/models |
| `xai` | maker | `api.x.ai` | `/v1/chat/completions` | bearer | openai | untested; **xAI marks this path deprecated** ("delivers strictly worse performance than the Responses API"), and the relay does not forward the Responses API | https://docs.x.ai/developers/model-capabilities/legacy/chat-completions.md |
| `zai` | maker | `api.z.ai` | `/api/paas/v4/chat/completions` | bearer | openai | untested | https://docs.z.ai/api-reference/introduction |
| `moonshot` | maker | `api.moonshot.ai` | `/v1/chat/completions` | bearer | openai | untested | https://platform.kimi.ai/docs/guide/kimi-k3-1-pro-quickstart.md |
| `minimax` | maker | `api.minimax.io` | `/v1/chat/completions` | bearer | openai | untested; the page gives the base URL `https://api.minimax.io/v1` and OpenAI SDK use, not the full path or the header, so both are **inferred** from the SDK's defaults | https://platform.minimax.io/docs/api-reference/text-openai-api |
| `bedrock` | cloud | `bedrock-mantle.us-east-1.api.aws` | `/anthropic/v1/messages` | x-api-key (a Bedrock API key) | anthropic | untested; ARNs refused (imported, custom, provisioned models and application inference profiles are named by ARN); one region only (another region is another entry and another image); the model id is Bedrock's (for example `anthropic.claude-...`), which the gateway's route must name so the relay's model check sees it | https://docs.aws.amazon.com/bedrock/latest/userguide/inference-messages-api.html, https://docs.aws.amazon.com/bedrock/latest/userguide/endpoints.html, https://docs.aws.amazon.com/bedrock/latest/userguide/api-keys.html |
| `deepinfra` | host | `api.deepinfra.com` | `/v1/openai/chat/completions` | bearer | openai | untested. "DeepInfra runs on our own GPUs in secure US-based data centers" (https://deepinfra.com/, read 2026-11-28). Its Anthropic and Gemini models are forwarded to those companies ("We do not share data you submit to our APIs with any third party, except when using Google or Anthropic models", https://docs.deepinfra.com/account/data-privacy), so `anthropic/` and `google/gemini` model ids are refused here, as are customers' own `deploy_id:` deployments. A model id must be `<org>/<name>` with `<org>` one of the 20 organisations of DeepInfra's active public text-generation models (https://api.deepinfra.com/models/list, read 2026-11-28: ByteDance, deepseek-ai, google, ibm-granite, inclusionAI, meta-llama, meta-models, microsoft, MiniMaxAI, mistralai, moonshotai, nvidia, openai, Qwen, RadixArk, Sao10K, tencent, thinkingmachines, XiaomiMiMo, zai-org; case-sensitive), so a customer's `USERNAME/model` is refused unless the username is one of those. A new public organisation needs a new image; the gateway's catalog remains the real guard | https://docs.deepinfra.com/chat/overview, https://docs.deepinfra.com/private-models/custom-llms.md |
| `engy` | marketplace | `api.engy.ai` | `/v1/chat/completions` | bearer | openai | untested; ZDR forced. **Class changed from `host`**: requests go to "a GPU worker" on "an open GPU network", and without ZDR to workers run by independent operators; no operator is named | https://engy.ai/docs/using-the-api/overview, https://engy.ai/docs |
| `chutes` | marketplace | `llm.chutes.ai` | `/v1/chat/completions` | bearer | openai | untested. **Class changed from `host`**: inference runs on independent GPU operators (miners on a Bittensor subnet), and users deploy their own chutes | https://chutes.ai/docs/miner-resources/overview, https://chutes.ai/docs/core-concepts/chutes |
| `moonmath` | marketplace | `zro.moonmath.ai` | `/v1/chat/completions` | bearer | openai | untested. **Class changed from `host`**: its own documentation does not name the operator, and it falls back to "third-party infrastructure providers acting on our instructions" | https://zro.moonmath.ai/technology, https://zro.moonmath.ai/docs/privacy |
| `redpill` | aggregator | `tee.redpill.ai` | `/v1/chat/completions` | bearer | openai | untested. **Class changed from `attested_host`**: the TEE gateway "verifies the upstream provider and enforces a channel binding before forwarding" to upstream providers it does not name. The host `tee.redpill.ai` is from the TEE-endpoint guide; the overview pages name only `api.redpill.ai` (re-check at release) | https://docs.redpill.ai/guides/tee-endpoint.md, https://docs.redpill.ai/confidential-ai/how-it-works.md |
| `nearai` | aggregator | `cloud-api.near.ai` | `/v1/chat/completions` | bearer | openai | untested. **Class changed from `attested_host`**: "The LLM Gateway routes your request to the appropriate Private LLM Node"; models run on NEAR AI's own TEEs, third parties' TEEs ("3P Confidential TEE"), or, for "Incognito" models, are proxied to OpenAI, Anthropic, Google and others outside any TEE | https://docs.near.ai/cloud/private-inference.md, https://docs.near.ai/cloud/models.md |
| `tinfoil` | attested_host | `inference.tinfoil.sh` | `/v1/chat/completions` | bearer | openai | untested; the host is Tinfoil's "confidential model router", which "only forwards to enclaves it has verified against a fixed model-to-repository mapping"; customer containers get their own hostnames, not this path. Tinfoil says direct access "skips the automatic attestation verification our SDKs perform" | https://docs.tinfoil.sh/verification/attestation-architecture, https://docs.tinfoil.sh/sdk/direct-api-access.md |
| `openrouter` | marketplace | `openrouter.ai` | `/api/v1/chat/completions` | bearer | openai | **in image 3**; real request through an attested relay 2026-11-28. **Class changed from `aggregator`**: behind a miner it is the miner's own keys and account configuration (its own provider keys, presets, routing settings) behind one API. Replies served with the account's own provider key are refused (below); `preset`, `models`, `route` and `@preset/` model ids refused; `provider.data_collection: "deny"` forced | https://openrouter.ai/docs/api/reference/overview, https://openrouter.ai/docs/guides/overview/auth/byok |
| `cheaperinference` | reseller | `api.cheaperinference.com` | `/v1/chat/completions` | bearer | openai | untested; ZDR forced | https://www.cheaperinference.com/docs |
| `saygm` | marketplace | `api.saygm.com` | `/v1/chat/completions` | bearer | openai | **in images 3 and 4**; real request through an attested relay 2026-11-30; miners' own provider keys behind one routing gateway. Image 4: `reasoning_effort` carried (below) | https://docs.saygm.com/api/overview/, https://docs.saygm.com/mining/overview/, https://saygm.com/llms.txt, https://saygm.com/openapi.json |
| `saygm_gemini` | marketplace | `api.saygm.com` | `/v1beta/models/` | bearer | gemini | **in image 4**; new; SayGM's Gemini-compatible API ("Gemini uses `generateContent`", `POST https://api.saygm.com/v1beta/models/{model}:generateContent`; streaming needs `alt=sse`); the same service and key as `saygm`, on paths `saygm` does not cover. Gemini models on SayGM list only `generateContent`/`streamGenerateContent` as their API shapes (`GET /v1/models`, 2026-12-29). The relay forwards only `generateContent` and `streamGenerateContent` on one model (no model list, no `countTokens`) | https://saygm.com/llms.txt, https://saygm.com/openapi.json (read 2026-12-29) |
| `venice` | aggregator | `api.venice.ai` | `/api/v1/chat/completions` | bearer | openai | **in images 3 and 4**; `venice_parameters.include_venice_system_prompt: false` forced (the object forced whole). Image 3 forwarded no reasoning settings; image 4 carries `reasoning_effort` (below). Venice runs some models itself and routes others on to other hosts, so it is labelled by the stricter class | the gateway's own Venice supplier entry (base URL `https://api.venice.ai/api/v1`, OpenAI wire); `GET /api/v1/models` (`reasoningEffortOptions` per model) |

## Vertex AI: a host that names a region

> **Written from documentation, not yet run against the real service.** No
> request has been sent to Google from this code, with any key. Every fact
> below was read on **2026-11-28** from the pages cited; the tests run against
> a local stand-in only.

Vertex AI does not fit "one fixed host plus one key": the host names a region,
the path names the customer's project, and the credential is a service-account
key from which short-lived tokens are made. It is listed as two **templated**
entries:

| Provider id | Class | Host | Path | Auth | Wire |
|---|---|---|---|---|---|
| `vertex` | cloud | by region (below) | `/v1/projects/<project>/locations/<region>/publishers/google/models/<model>:generateContent` (or `:streamGenerateContent`, `?alt=sse`) | Bearer access token, made in the relay from a service-account key | gemini |
| `vertex_anthropic` | cloud | by region (below) | `/v1/projects/<project>/locations/<region>/publishers/anthropic/models/<model>:rawPredict` (or `:streamRawPredict`) | the same | anthropic, with `anthropic_version: "vertex-2023-10-16"` forced |

Hosts: `aiplatform.googleapis.com` for `global`,
`aiplatform.us.rep.googleapis.com` and `aiplatform.eu.rep.googleapis.com` for
the `us` and `eu` multi-regions, `<region>-aiplatform.googleapis.com` for one
region. `vertex` lists 32 regions (`global`, `us`, `eu` and 29 single regions
where Gemini models are offered); `vertex_anthropic` lists `global`, `us`,
`eu`, `us-east5`, `europe-west1`, `asia-southeast1`. Token service:
`oauth2.googleapis.com` (`/token`).

### The schema change

An entry has either `host` (unchanged, exactly as strict as before) or
`host_template`: `{"kind": "vertex_region", "suffix", "regions"}`. The region
must be one of the entry's own list, so every host the entry can reach follows
from the file alone; paths hold `{project}` and `{region}` once each and end in
`/models/`. At load, a list is refused if a template could make a fixed host,
the token host, or a host another template makes, except two `vertex_region`
entries of one service (same suffix, class, auth, token host and scope).

New entry fields: `host_template`, `token_host` and `token_scope` (both given
exactly when the auth style is `google-service-account`; the scope must be one
`https://www.googleapis.com/auth/...` scope), and, for any entry,
`refuse_model_prefixes` (below). The scope is a baked value of the measured
list, not a setting. The schema is re-pinned
(`tests/test_inference_relay_contract.py`).

The sealed push takes one new optional field, `provider_targets`, required for
each templated provider the miner pushed keys for and refused for any other:
`{"region": "<a region of the file's list>", "models": ["<publisher model id>", ...]}`
(1 to 32 models; the relay serves no other model, 400 `model_not_offered`, and
checks each one's provider-side logging, below). The project is the
service-account key's own `project_id`; every key of one provider must be of
the same project. The relay checks the region itself (`keys.validate_payload`,
then again in `upstreams.bind`); a second push is refused as before, so it
cannot change without a restart. The attestation document's `providers` rows
gain an optional `target`, `{"host", "models", "project", "region"}`, and a
`logging` state (below), served over the TLS
key the quote binds; receipts name the bound host as `upstream_host`. The
`attestation_info` and `worker_registration` schemas gain the same optional
`target` and are re-pinned.

```bash
python scripts/inference_provision.py ... \
    --key-file vertex=<0600 service-account JSON key> --region vertex=us-central1 \
    --models vertex=gemini-2.5-pro,gemini-2.5-flash \
    --key-file vertex_anthropic=<the same or another key> --region vertex_anthropic=us-east5 \
    --models vertex_anthropic=claude-haiku-4-5@20251001
```

### Sources (read 2026-11-28)

https://developers.google.com/identity/protocols/oauth2/service-account (the JWT, the token endpoint, its errors),
https://github.com/googleapis/googleapis/blob/master/google/cloud/aiplatform/v1/prediction_service.proto (`oauth_scopes`: `cloud-platform`, `cloud-platform.read-only`),
https://docs.cloud.google.com/iam/docs/keys-create-delete (key file fields),
https://docs.cloud.google.com/resource-manager/docs/creating-managing-projects (project id rules),
https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest (regional hosts),
https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/rest/v1/GenerateContentResponse (`modelVersion`, `usageMetadata`),
https://docs.cloud.google.com/gemini-enterprise-agent-platform/resources/locations and the per-model pages (regions; `us`/`eu` multi-region hosts),
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/partner-models/claude/use-claude (rawPredict, `anthropic_version: vertex-2023-10-16`, no `model` in the body),
https://docs.cloud.google.com/gemini-enterprise-agent-platform/machine-learning/general/access-control (a custom role with `aiplatform.endpoints.predict`),
https://docs.cloud.google.com/gemini-enterprise-agent-platform/models/start/express-mode/overview and https://docs.cloud.google.com/docs/authentication/api-keys (API-key modes),
https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/request-response-logging (request-response logging),
https://docs.cloud.google.com/gemini-enterprise-agent-platform/reference/models/api-errors (statuses).
Vertex AI is now documented under the name "Gemini Enterprise Agent
Platform"; the API host is unchanged.

### The credential and the token

The service-account key file arrives only in the sealed push and is parsed in
the relay (`google_auth.py`): every field checked, an unknown field refused,
`token_uri` and `universe_domain` held to Google's public values (the relay
never uses the file's `token_uri`), the account required to be of the key's
own project, the private key an unencrypted RSA key of at least 2048 bits.
Only the parsed key object is kept, in memory.

RS256 JWT (header `alg`, `typ`, `kid`; claims `iss`, `scope`, `aud` =
`https://oauth2.googleapis.com/token`, `iat`, `exp` = `iat` + 1 hour), signed
with `cryptography`'s RSA PKCS#1 v1.5 SHA-256, which the image already carries
(no new dependency), exchanged at the baked token host. The token is cached per
key and scope, refreshed 5 minutes before it runs out, made once for concurrent
requests, never logged, never returned, and sent only as the bound Vertex
host's `Authorization` header. A refused request never makes a token.

**Scope: UNVERIFIED.** The list bakes
`https://www.googleapis.com/auth/cloud-platform.read-only`, the narrower of
the two scopes the prediction service's published configuration lists.
Google's prose examples all use `https://www.googleapis.com/auth/cloud-platform`.
If the release check is refused with the read-only scope, the list's
`token_scope` becomes `https://www.googleapis.com/auth/cloud-platform` in a new
image (`google_auth.FALLBACK_SCOPE`); nothing else changes.

The token service's answers map to fixed relay answers: 400, 401 or 403
(`invalid_grant`, a disabled or deleted key, a far-off clock) to **401
`provider_credential_refused`**, which the gateway reads as the provider
refusing the miner's key; 429 to 429 `token_rate_limited`; anything else,
including a redirect or a malformed reply, to 502 `token_endpoint_failed`.
Vertex's own statuses (401, 403 API not enabled or role missing, 404, 429
`RESOURCE_EXHAUSTED`) pass through unchanged.

### What the relay checks, and what proves the usage

The host (a region of the file's list). The path: exactly the bound prefix
(the key's project, the pushed region, the entry's publisher), one model
segment, then `:generateContent` or `:streamGenerateContent` (`vertex`) or
`:rawPredict` or `:streamRawPredict` (`vertex_anthropic`); the model must equal
the upstream-model header, and a body that names a model must name the same
one. **Only publisher-model paths are forwarded.** Tuned models and a
customer's own deployed models are served under
`projects/<p>/locations/<r>/endpoints/<id>`, where the model is whatever the
customer put there; every `endpoints/` path, the OpenAI-compatible
`endpoints/openapi` path, `tunedModels`, other publishers and the projectless
form are refused (`test_vertex_forwards_only_publisher_model_paths_never_endpoints`).
A query other than `alt`, and a body naming a context cache of the miner's
project (`cachedContent`, any case), are refused.

The reply comes over TLS checked for the exact Google host, under a token only
Google issues, and the model is a publisher model id that Google resolves from
the path. **The gateway must still compare the reply's own model** (Gemini
`modelVersion`, Claude `model`) with the publisher model it asked for, as it
does for every entry; the receipt carries that echo.

### API keys

Google documents two API-key modes. Express mode fits the fixed-host model
(`aiplatform.googleapis.com/v1/publishers/google/models/...` with
`x-goog-api-key`) but covers only some Gemini models with low rate limits and a
free tier, so it is not sufficient for supply and is not listed. API keys bound
to a service account are blocked by a default organisation policy and Google
advises against them in production; not listed.

### Threats considered

A region that names another host (refused; only the file's list); a key file
that points the relay at another token service (`token_uri` refused unless
Google's); the token reaching another host (one bound host; tested); the token
in a reply or a log (never; tested); a leaked token (it lives an hour; the
miner should give the account only `aiplatform.endpoints.predict`); a buyer
reading the miner's data through grounding on the miner's own data stores (the
least-privilege role denies it); a buyer calling another project the account
can reach (the path's project is the key's own, bound at the push); a customer
model behind an `endpoints/` path (refused); clock skew in the VM (the token
service refuses; 401, no security effect); the miner recording buyers' content
with Vertex request-response logging (the relay cannot see it; see "What the
sealed relay does and does not protect").

## Azure OpenAI and Microsoft Foundry: built, reviewed, not shipped

Both were built (a per-customer `<resource>.openai.azure.com`
or `<resource>.services.ai.azure.com` host, an `api-key`/`x-api-key`
credential, deployment names fixed at the push, and a relay-side check that a
reply's `model` names the deployment's model) and taken out after an
independent review. The template kind and the auth style were removed with
them: a list that names `azure_resource` or `api-key` does not load
(`test_azure_and_foundry_are_not_shipped`).

**Why Azure is out.** A Foundry resource also answers on
`<resource>.openai.azure.com`, and Foundry lets a customer import full custom
weights with their own tokenizer, name the model and the deployment anything,
and serve it on the OpenAI v1 chat path (learn.microsoft.com,
`azure/foundry/how-to/fireworks/import-custom-models` and
`azure/foundry/how-to/fireworks/enable-fireworks-models`). A miner could
then run a cheap model under an expensive model's name, with a tokenizer that
inflates token counts, at a flat hourly cost, and every reply-side check (the
relay's and the gateway's model echo) would pass, since the service reports
whatever the customer named. No check on the reply can catch that.

**The only design that could bring it back:** bind each deployment through the
management plane before it is served, and periodically after. The relay would
read `Microsoft.CognitiveServices/accounts/<resource>/deployments/<name>` from
`management.azure.com` and require the deployment's `properties.model.format`,
`name` and `version` to be exactly a catalog model (for example `OpenAI`,
`gpt-4o`, `2024-08-06`), and the account's `customSubDomainName` to be the
pushed resource. That needs a second credential in the sealed push: an Entra
ID service principal (tenant id, client id, and a client secret or, better, a
certificate) with read access to the account (the Reader role on the resource
or its resource group), and two more hosts in the list
(`login.microsoftonline.com` for the token, `management.azure.com` for the
read), with the same no-redirect, exact-host rules and no following of
`nextLink` to any other host. **It is not built.**

**Why Foundry (Claude) is out.** The same resource can serve custom weights,
and Microsoft's Claude page says the deployment name can differ from the model
id and shows no reply `model` field
(https://learn.microsoft.com/en-us/azure/ai-foundry/foundry-models/how-to/use-foundry-models-claude).
Before it could return, two real tests must pass through a relay with the
owner's approval: (1) a Claude deployment named differently from its model
replies with the deployed model's own id in `model`; (2) a non-Claude
deployment (for example an imported model) named like a Claude model is
refused, by the relay or by a management-plane binding as above.

## OpenRouter behind a miner: replies served with the account's own key

OpenRouter lets an account serve requests with its own provider keys
("bring your own key", BYOK;
https://openrouter.ai/docs/guides/overview/auth/byok.md, read 2026-11-28).
Behind a miner, a reply served that way is not accepted. What the relay
does:

- **It asks OpenRouter to say.** Every request carries the baked header
  `x-openrouter-metadata: enabled`, with which the reply carries
  `openrouter_metadata`, whose `is_byok` is a required field "delivered on
  the final chunk before `data: [DONE]`" in a stream
  (https://openrouter.ai/docs/guides/routing/routers/router-metadata.md).
  `usage.is_byok` ("Whether a request was made using a Bring Your Own Key
  configuration", optional in the `ChatUsage` schema,
  https://openrouter.ai/docs/openapi/openapi.yaml) is read too; usage is
  always included and its old request flags "are deprecated and have no
  effect" (https://openrouter.ai/docs/cookbook/administration/usage-accounting.md).
- **A whole reply** with either marker true is answered 502
  `own_key_reply_refused`; one with neither marker (OpenRouter says cache
  hits carry no `openrouter_metadata`) is answered 502 `own_key_unverified`.
  It is not delivered or signed.
- **A stream** is passed on line by line. OpenRouter documents the marker
  only on the final chunk before `data: [DONE]`, so from the first line that
  ends the answer (a chunk with a `finish_reason` in any choice, a `usage`
  object, the `openrouter_metadata` object, or `data: [DONE]`) every line is
  held back, in order, until a chunk says how the reply was served. What a
  buyer sees:
  - **marked not BYOK**: the whole stream, byte for byte and in order,
    finish reason, usage and `[DONE]` included;
  - **marked BYOK**: the text that streamed before the first ending line,
    then the connection is cut: no finish reason, no usage, no metadata, no
    `[DONE]`;
  - **never marked** (for example a cache hit): the same as BYOK.
  Immediately before closing a stream it cuts on its verdict, and only then,
  the relay writes exactly one SSE event and nothing else:

      event: fugal_relay_cut
      data: {"reason": "own_key_reply_refused"}

  with `reason` `own_key_reply_refused` (the marker said BYOK) or
  `own_key_unverified` (no marker arrived, the held tail hit its bound, or
  the upstream ended first). It is preceded by a lone newline only when the
  text before it ended inside an event. It is never sent on a stream that
  completes, never after a `[DONE]` (held, so never sent on a cut), and not
  when the upstream breaks mid-stream or the caller goes. The gateway
  consumes it, never forwards it to the buyer, and can count it toward
  suspending the worker. The name is reserved: on every route the relay
  drops any upstream SSE event whose `event` field is `fugal_relay_cut`
  (after SSE field parsing: one optional space after the colon; CR, LF or
  CRLF line ends), with all that event's lines, so the only such event a
  gateway can see is the relay's own; every other byte goes on unchanged
  (tests `test_an_upstreams_own_cut_event_is_dropped_on_an_ordinary_route`,
  `test_an_upstreams_own_cut_event_is_dropped_on_the_verdict_route`,
  `test_the_reserved_event_filter_keeps_every_other_byte`; and
  `test_the_relays_cut_event_has_exactly_these_bytes`,
  `test_a_cut_event_closes_an_unfinished_event_first`,
  `test_no_cut_event_on_a_completed_stream_or_another_route`).
  Text already streamed cannot be called back. A cut stream has no receipt,
  so **the gateway must also refuse to pay**: on this route a stream without
  `[DONE]` is "not complete, no charge, no earning", whatever finish reason
  or usage it saw (tests
  `test_an_openrouter_stream_that_says_it_was_not_byok_arrives_byte_for_byte`,
  `test_an_openrouter_stream_that_is_byok_or_never_says_shows_no_end`).
- **Fields that let the account choose the model** are refused: `preset`,
  `models` (a fallback list), `route`, a model id carrying `@preset/`, and
  `provider.only` / `provider.ignore`.

OpenRouter supply is offered only under Best price; Fugal applies additional
checks to it at the gateway.

## Receipts and cached input

From relay 2.0 the relay signs a receipt (schema `fugal.inference.receipt/2`,
`receipt.py`, signed over the domain `fugal-inference-receipt/2\n` and the
payload) on every reply it relays to completion: on a whole JSON reply in the
`x-fugal-receipt` and `x-fugal-receipt-payload` headers, on a stream as one
final `fugal_relay_receipt` event, a reserved name like `fugal_relay_cut` (an
upstream event of that name is dropped, so the only one a gateway sees is the
relay's). It carries the hotkey and the relay's TD key, the usage below, the
provider and host, the requested and reported model, whether the reply was
streamed, the gateway's request id and epoch (`x-fugal-epoch`), and the
SHA-256 and length of the reply bytes relayed before it. It is signed with
the relay's attested TD key. The relay adds `stream_options.include_usage:
true` to a streamed OpenAI-wire chat request (a request that sets it to
anything else is refused), so the stream ends with a usage chunk to sign. A
reply that is cut, fails midway or reports no usage has no receipt. The
gateway publishes every receipt with the epoch's ledger, with one Merkle root
per miner, and from the receipts block (`FINNEY_INFERENCE_RECEIPTS_ON_BLOCK`,
None in validator v0.17.0, so not active yet) validators pay only
receipt-backed earnings ([INFERENCE_MINING.md](INFERENCE_MINING.md),
"Receipts"; [VALIDATOR_GUIDE.md](VALIDATOR_GUIDE.md)).

`input_tokens` in a receipt is the whole billable input, cache reads and
writes included, and two counts are reported beside it: the part read from
the cache and the part written to it (`receipt.py`; test
`test_usage_is_read_per_wire_shape_or_not_at_all`):

- Anthropic wire (`anthropic`, `bedrock`, `vertex_anthropic`):
  Anthropic reports `input_tokens` without the cached part;
  `input_tokens` = `input_tokens` + `cache_creation_input_tokens` +
  `cache_read_input_tokens`, exactly the gateway's own Anthropic adapter rule, with
  `cache_creation_input_tokens` and `cache_read_input_tokens` also signed on
  their own. The gateway strips buyers' `cache_control`, so these are
  normally zero; the receipt no longer under-counts if one gets through.
- Gemini (`google`, `vertex`): `promptTokenCount` (which includes cached
  content) + `toolUsePromptTokenCount`, defined as "Number of tokens present
  in tool-use prompt(s)" and outside the prompt count
  (https://ai.google.dev/api/generate-content), "charged at the input token
  rate" for server-side tools (https://ai.google.dev/gemini-api/docs/pricing).
  Exception: for Google Search grounding Google says retrieved context "is
  not charged as input tokens", so the receipt over-counts such a request;
  the gateway should not enable search grounding on miner routes. Output is
  `candidatesTokenCount` + `thoughtsTokenCount`. The cache read count is
  `cachedContentTokenCount`, inside `promptTokenCount`.
- OpenAI-shaped (all three image 3 providers): cached tokens are inside
  `prompt_tokens`; the cache read count is
  `prompt_tokens_details.cached_tokens` (or
  `input_tokens_details.cached_tokens`) and the cache write count
  `prompt_tokens_details.cache_write_tokens`, each 0 when absent. On a stream
  the relay asks for usage (`stream_options.include_usage`) and reads the
  last chunk that carries it.

## Customers' own models on shared hosts

Several providers serve a customer's own model on the same host and path as
their public models: DeepInfra custom LLMs (`USERNAME/model-name`,
`deploy_id:<id>`), Chutes user chutes, Bedrock imported and custom models,
OpenAI and Mistral fine-tunes, OpenRouter presets. The relay's model-name
alphabet takes `:` and `/`, so it cannot tell every such name from a public
one. What the relay does, from `refuse_model_prefixes` in the measured list,
where the provider documents an unambiguous shape (400 `model_not_public`,
case ignored; `test_a_model_the_provider_documents_as_a_customers_own_is_refused`):

| Provider | Refused prefix | Source (read 2026-11-28) |
|---|---|---|
| `bedrock` | `arn:` (imported, custom, custom-deployment and provisioned models, application inference profiles, prompts and routers are named by ARN with an account number; system profiles also have plain ids such as `us.anthropic.claude-...`) | https://docs.aws.amazon.com/bedrock/latest/APIReference/API_runtime_Converse.html, https://docs.aws.amazon.com/bedrock/latest/userguide/inference-profiles-use.html |
| `deepinfra` | `deploy_id:` (a customer's deployment); `anthropic/`, `google/gemini` (forwarded to those companies, not run by DeepInfra; the prefixes are DeepInfra's catalog naming) | https://docs.deepinfra.com/private-models/custom-llms.md, https://docs.deepinfra.com/account/data-privacy |
| `openai` | `ft:` | https://developers.openai.com/api/docs/guides/supervised-fine-tuning |
| `mistral` | `ft:` | https://docs.mistral.ai/fr/api/endpoint/models |

OpenRouter's `@preset/...` cannot pass the model-name rule (it must start with
a letter or digit). Everything else (DeepInfra `USERNAME/...`, Chutes,
Bedrock Marketplace endpoint ids, `<model>@preset/...`) is **the gateway's
job**: on miner routes it sends only exact catalog model ids per provider.

## Gemini: one name, one spelling

Google's JSON parsers take a field under its camelCase or its snake_case
name ("Protobuf JSON parsers are required to accept both the converted
lowerCamelCase name and the proto field name", https://protobuf.dev/programming-guides/json/),
and Gemini's documentation is silent on a body that carries both. So on the
Gemini wire (`google`, `vertex`) the relay refuses (400 `bad_body`) a body
in which two names at the same level are one name once case and underscores
are ignored, at the request's own level and in the Google-defined objects
under it (`generationConfig`, its `thinkingConfig`, `toolConfig` and its
`functionCallingConfig`, each `safetySettings` item). It does not enter
user-defined content, where such names are legitimate: `contents` and
`systemInstruction` parts (function call arguments and responses),
`tools` (function parameter schemas), response schemas and `labels`
(test `test_user_defined_names_in_a_gemini_body_are_not_spelling_checked`).
It takes the fields the gateway's cap and the
reasoning rule rest on (`generationConfig`, `maxOutputTokens`,
`thinkingConfig`, `thinkingLevel`, `thinkingBudget`, `includeThoughts`) only
under those camelCase names (test
`test_a_gemini_body_with_two_spellings_of_one_field_is_refused`, with the
reviewer's example). Every body must also be UTF-8 without a byte-order mark.

## Reasoning settings

The router's menu pins a reasoning setting on every entry (on the epoch-26640
v5 menu: 60 entries, efforts `high` 23, `low` 19, `max` 9, `medium` 4, `xhigh`
2, and `enabled: true` 3), spelled as OpenRouter's `reasoning` object with one
key: `{"effort": "low"|"medium"|"high"|"xhigh"|"max"}` or `{"enabled": true}`
(the router's v4 menu format, as the gateway reads it).
The relay carries each provider's **own** field for that, unchanged, and
nothing else: each entry's `reasoning` in the measured list names the fields
and values its provider documents (a value list or an integer range); a
request may set only those. Any other value, any other field under a
reasoning name of the wire, a reasoning name under another case, two names in
a reasoning object that differ only in case, or any reasoning field on an
entry that documents none, is refused with 400 `reasoning_not_allowed` (or
`bad_body` for a duplicate). The relay never translates. Reasoning names per
wire (anything under these is a reasoning field): openai `reasoning_effort`,
`reasoning`, `thinking`, `include_reasoning`, `reasoning_format`,
`enable_thinking`, `thinking_token_budget`, `chat_template_kwargs`;
anthropic `thinking`, `output_config.effort`; gemini
`generationConfig.thinkingConfig` (and its snake_case spellings). Sources read
2026-11-28. Tests: `test_the_reasoning_allowlists_are_the_reviewed_ones`,
`test_an_allowlisted_reasoning_field_goes_on_byte_for_byte`,
`test_a_reasoning_field_outside_the_allowlist_is_refused`,
`test_a_gemini_reasoning_field_outside_the_allowlist_is_refused`,
`test_reasoning_and_forced_fields_go_together`,
`test_reasoning_tokens_are_counted_once_where_the_provider_bills_them`,
`test_vertex_carries_its_documented_reasoning_fields_only`.

| Wire / entries | Field and values the relay carries | Unsupported by a model | Cap includes reasoning? | Where reasoning tokens are counted (what the receipt reads) |
|---|---|---|---|---|
| openai: `openai` | `reasoning_effort`: none, minimal, low, medium, high, xhigh, max (not every model takes every value) | 400 (for example `none` on some models) | yes: `max_completion_tokens` includes reasoning; `max_tokens` is deprecated and not accepted by o-series | inside `usage.completion_tokens` (`completion_tokens_details.reasoning_tokens` is a subset); billed as output |
| anthropic: `anthropic`, `bedrock` | `thinking.type`: enabled, adaptive, disabled; `thinking.budget_tokens`: 1024 to 128000 (must be below `max_tokens`); `output_config.effort`: low, medium, high, xhigh, max | 400 per model (`enabled` refused from 4.7 on, `adaptive` on 4.5, `disabled` on always-on models) | yes: thinking counts toward `max_tokens` | inside `usage.output_tokens` (`output_tokens_details.thinking_tokens` is a subset); billed as output |
| anthropic: `vertex_anthropic` | `thinking.type`, `thinking.budget_tokens` as above; **no effort** (not documented for Claude on Vertex) | as above | yes | as above |
| gemini: `google`, `vertex` | `generationConfig.thinkingConfig.thinkingLevel`: MINIMAL, LOW, MEDIUM, HIGH, XHIGH (Gemini 3 and later); `.thinkingBudget`: -1 to 32768 (0 off, -1 dynamic; Gemini 2.5; ranges per model); `.includeThoughts`: true, false | 400 (a level on 2.5, a budget on 4, both together) | yes per the thinking page (`max_output_tokens` includes thoughts); the generateContent reference is silent | `usageMetadata.thoughtsTokenCount`, **separate** from `candidatesTokenCount`: the receipt adds them; billed at the output rate |

OpenAI-shaped third parties, each entry's own field (same receipt rule as
openai: reasoning inside `completion_tokens`, where documented):

| Entry | Field and values carried |
|---|---|
| `openrouter` | `reasoning.effort` (none, minimal, low, medium, high, xhigh, max), `reasoning.max_tokens` (1 to 128000), `reasoning.exclude`, `reasoning.enabled`; nearest supported level on unsupported values; the menu's own spelling, so a pick goes as sent |
| `deepseek` | `thinking.type` (enabled, disabled); `reasoning_effort` (none, low, high, max) |
| `xai` | `reasoning_effort` (none, low, medium, high, xhigh); `none` refused by some models |
| `mistral` | `reasoning_effort` (none, low, medium, high, max: the union over Mistral's models, per model a subset; Mistral Large 4 "does not accept none, minimal, xhigh, or max"); no reasoning count in usage |
| `zai` | `thinking.type` (enabled, disabled), `thinking.clear_thinking` |
| `moonshot` | `reasoning_effort` (low, high, max) |
| `minimax` | `reasoning_effort` (low, medium, high, xhigh, max: "`effort` accepts `low`, `medium`, `high`, `xhigh`, and `max`"; `none` is a 400, thinking cannot be turned off) |
| `deepinfra` | `reasoning_effort` and `reasoning.effort` (none, low, medium, high), `reasoning.enabled`; no effect on non-reasoning models |
| `engy` | `reasoning_effort` and `reasoning.effort` (none to max) |
| `redpill` | `reasoning_effort` and `reasoning.effort` (none to max), `reasoning.max_tokens`, `reasoning.exclude` |
| `tinfoil` | `reasoning_effort` (low, medium, high; values are per model, unsupported is 400) |
| `cheaperinference` | `reasoning_effort` and `reasoning.effort` (low, medium, high), `reasoning.max_tokens` (1024 to 128000) |
| `saygm` (image 4) | `reasoning_effort` (none, minimal, low, medium, high, xhigh, max: the union over SayGM's models; per model a subset, and SayGM maps some values on some models, for example GLM-5.3-Flash "minimal and medium map to low; xhigh maps to max", listed per model as `reasoning_efforts` and `reasoning_effort_aliases` in `GET /v1/models`); the nested `reasoning` object is refused by SayGM itself |
| `venice` (image 4) | `reasoning_effort` (none, minimal, low, medium, high, xhigh, max: Venice's own enum, from its 400 on another value; per model `reasoningEffortOptions` in `GET /api/v1/models`) |
| `saygm_gemini` (image 4, gemini wire) | Gemini's own fields, as `google`: `generationConfig.thinkingConfig.thinkingLevel` (MINIMAL, LOW, MEDIUM, HIGH, XHIGH), `.thinkingBudget` (-1 to 32768), `.includeThoughts`; reasoning tokens in `usageMetadata.thoughtsTokenCount` as for `google` |
| `chutes`, `moonmath`, `nearai` | **cannot carry a reasoning setting**: none documented (Chutes), or values not documented (Moonmath), or model-specific fields with undocumented values (NEAR AI); the gateway keeps effort-pinned entries off them. (SayGM was here until relay 2.1.) |

**Observed against the labs' own APIs (first relay run, 2026-11-29), for the
gateway and for miners; no relay change was needed:**
- OpenAI direct refused `reasoning_effort: "max"` on a current reasoning
  model (400 `unsupported_value`); an aggregator rounds it down, the lab does
  not. The relay keeps `max` in the `openai` allowlist because OpenAI's
  reference documents it ("Currently supported values are `none`, `minimal`,
  `low`, `medium`, `high`, `xhigh`, and `max`" and "Not all reasoning models
  support every value", https://developers.openai.com/api/reference/resources/chat,
  read 2026-11-29); the gateway must send per model only the values that
  model takes (the reasoning guide lists per-model limits).
- OpenAI direct requires `max_completion_tokens`; plain `max_tokens` is
  refused (`unsupported_parameter`).
- One OpenAI model accepts tools only with effort `none`.
- Anthropic refuses `thinking: {"type": "enabled", "budget_tokens": N}` on a
  model that takes `adaptive`.
- Gemini's newer models think before the first token (a one-token request
  can take over a minute) and refuse a minimal-thinking setting.
Other values re-read 2026-11-29: xAI none/low/medium/high/xhigh
(https://docs.x.ai/docs/guides/reasoning), DeepSeek none/low/high/max
(https://api-docs.deepseek.com/api/create-chat-completion), Moonshot
low/high/max (https://platform.kimi.ai/docs/guide/use-kimi-k2-thinking-model),
Mistral (https://docs.mistral.ai/capabilities/reasoning/) and MiniMax
(https://platform.minimax.io/docs/guides/text-generation) as in the table.

**Mapping for the gateway** (the menu's `reasoning.effort` E or `enabled`
to each wire; the relay checks the result, it does not make it): openai
`reasoning_effort: E`; anthropic `output_config.effort: E` (not on
`vertex_anthropic`, where only a `thinking` budget can carry it), `enabled` →
`thinking: {"type": "adaptive"}` or `{"type": "enabled", "budget_tokens": N}`
per model; gemini `thinkingLevel: upper(E)` on Gemini 3 and later (`max` has
no level: refuse such a pick or choose per model), `enabled` →
`thinkingBudget: -1` on 2.5; OpenRouter as sent; each third party per the
table; an entry absent above or marked "cannot carry" takes no effort-pinned
pick. A provider rejects a value its model does not support (400), which the
gateway's equivalence test will show; an OpenRouter-style rounding happens
only at OpenRouter.

Sources: https://developers.openai.com/api/reference/resources/chat,
https://developers.openai.com/api/docs/guides/reasoning,
https://platform.claude.com/docs/en/build-with-claude/extended-thinking,
https://platform.claude.com/docs/en/build-with-claude/effort,
https://platform.claude.com/docs/en/build-with-claude/thinking-steering-and-cost,
https://aistudio.google.com/api-reference/generate-content,
https://aistudio.google.com/docs/thinking,
https://docs.cloud.google.com/vertex-ai/generative-ai/docs/thinking,
https://platform.claude.com/docs/en/build-with-claude/claude-models-on-google-cloud/google-managed,
https://platform.claude.com/docs/en/build-with-claude/claude-in-amazon-bedrock,
https://openrouter.ai/docs/use-cases/reasoning-tokens,
https://api-docs.deepseek.com/guides/thinking_mode, https://docs.x.ai/docs/guides/reasoning,
https://docs.mistral.ai/capabilities/reasoning/, https://docs.z.ai/guides/capabilities/thinking-mode,
https://platform.kimi.ai/docs/guide/use-kimi-k2-thinking-model,
https://platform.minimax.io/docs/guides/text-generation, https://docs.deepinfra.com/chat/reasoning.md,
https://engy.ai/docs/using-the-api/reasoning, https://docs.redpill.ai/guides/reasoning.md,
https://docs.tinfoil.sh/guides/reasoning, https://www.cheaperinference.com/llms-full.txt,
https://chutes.ai/docs/guides/reasoning-models, https://zro.moonmath.ai/docs/api,
https://docs.near.ai/cloud/reasoning-models.md.

## Provider-side content logging: what the relay checks

A provider account's owner (the miner) can switch on content capture in its
own cloud account. Where the provider documents a call that reads that switch
with the credential the relay already holds, the relay reads it and serves a
model only while it reads off. Each provider row of the attestation document
carries `logging: {"state", "checked_at"[, "models"]}`, state one of
`verified_off`, `enabled`, `unknown`, `not_verifiable` (code:
`logging_check.py`). Sources read 2026-11-28.

**Vertex AI (`vertex`, `vertex_anthropic`): checked.** The relay calls
`GET https://<bound host>/v1beta1/projects/<project>/locations/<region>/publishers/<google|anthropic>/models/<model>:fetchPublisherModelConfig`
(the path is baked per entry in `logging_check` and pinned by
`test_the_logging_read_is_the_one_baked_call_on_the_bound_host`; no broader
pattern) for every pushed model: right after the push (`/healthz` answers 503
`checking_provider_logging` until the first round is done), then every 300
seconds (baked `interval_s`), and again before serving a model after Vertex
answered it 400, 401, 403, 404 or 412. A reading counts for two intervals.
- 404 with Google's `NOT_FOUND` error is **off**: "If request-response logging
  hasn't been configured for the model in the specified location, the request
  returns a 404 NOT_FOUND error ... request-response logging is in its default
  disabled state" (https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/request-response-logging).
- 200 is **off** only in the documented shapes: `loggingConfig` present and
  either `{}` (what Google returns when only data sharing was ever set) or
  with `enabled: false` and no `enableOtelLogging` other than false, no field
  Google does not document inside it or beside it, and
  `dataSharingEnabledProvider` absent or `MODEL_PROVIDER_UNSPECIFIED`.
- 200 with `loggingConfig.enabled` or `loggingConfig.enableOtelLogging` true,
  or `dataSharingEnabledProvider` naming a provider (content shared with the
  model's maker, set by the same call), is **enabled**: the model is answered
  403 `provider_logging_enabled`.
- Anything else (a 200 without `loggingConfig`, a field the relay does not
  know, permission refused, another status, a malformed reply, a token that
  could not be made) is **unknown**: 503 `provider_logging_unknown`, re-read
  at most every 30 seconds. An upstream error causes at most one re-read per
  model per 30 seconds (`MIN_REREAD_S`), so requests that provoke errors
  cannot spend the miner's quota on reads.
- Method and shape: `rpc FetchPublisherModelConfig`, `get:
  "/v1beta1/{name=projects/*/locations/*/publishers/*/models/*}:fetchPublisherModelConfig"`
  in https://github.com/googleapis/googleapis/blob/master/google/cloud/aiplatform/v1beta1/endpoint_service.proto
  (v1beta1 only; the v1 protos have no such call), response
  `PublisherModelConfig{logging_config, data_sharing_enabled_provider}`.
- **Token scope for this read: `https://www.googleapis.com/auth/cloud-platform`**
  (baked as `logging_check.scope`), the only scope EndpointService declares;
  the read-only inference scope is not listed for it. The token is made and
  used for this read only, sent only to the bound Vertex host.
- **Unverified**: which IAM permission the read needs is not documented (the
  page names only `aiplatform.endpoints.setPublisherModelConfig` for the
  setter). A miner whose role does not allow the read gets `unknown` and
  serves nothing; the release check must establish the smallest role.

**Its real strength: it catches logging left on, not a miner who toggles it
between reads.** Reads are 300 seconds apart, a result is trusted for 600
seconds, and Google says changes take minutes to apply.

What `verified_off` proves: the documented switch read off at `checked_at`.
It does not prove: that it stays off until the next read (up to 300 seconds,
counted as fresh for 600); anything about other capture paths, among them
Data Access audit logs on `generateContent`/`rawPredict` (off by default;
whether they carry payloads is not stated, https://docs.cloud.google.com/vertex-ai/docs/general/audit-logging),
batch prediction outputs (a destination the caller picks per job, not used
by the relay), and logging on tuned-model endpoints (not reachable through
the relay); and nothing about what Google itself sees.

**Amazon Bedrock (`bedrock`): not verifiable by the relay.** The switch the
review asked about, model invocation logging, does not cover this entry:
"Model invocation logging is only supported for calls made through the
`bedrock-runtime` endpoint ... Calls made through other endpoints, such as the
same APIs on `bedrock-mantle`, are not currently captured by invocation
logging" (https://docs.aws.amazon.com/bedrock/latest/userguide/model-invocation-logging.html).
Reading it (`GET /logging/modelinvocations` on `bedrock.<region>.amazonaws.com`,
https://docs.aws.amazon.com/bedrock/latest/APIReference/API_GetModelInvocationLoggingConfiguration.html)
would very likely work with the Bedrock API key (keys are "limited to Amazon
Bedrock and Amazon Bedrock Runtime actions", and the managed policy a
long-term key gets, `AmazonBedrockLimitedAccess`, includes `bedrock:Get*`;
inferred, not stated), but it would add a control-plane host and report a
setting that does not apply to `bedrock-mantle` calls; showing it as
`verified_off` would mislead. The capture setting that does apply on
`bedrock-mantle` is the account's data retention mode (`none`, `default`,
`aws_review`, `provider_data_share`, `inherit`; readable on the same host at
`GET /v1/data_retention` and per model at `GET /v1/models/{model}`,
https://docs.aws.amazon.com/bedrock/latest/userguide/data-retention.html).
Its response shape and what each mode captures are not documented closely
enough to gate on, so it is not built. The row reports `not_verifiable`;
the gateway keeps such a route away from buyers who ask for privacy. Making
it verifiable: read `/v1/models/{model}` on `bedrock-mantle` with the same key
and serve only when `data_retention.mode` is `none`, once the release check
has recorded a real reply. No extra credential is needed for that path; for
invocation logging the smallest extra credential would be SigV4 access keys of
an IAM user allowed only `bedrock:GetModelInvocationLoggingConfiguration`.

**Every other entry: no readable switch, `not_verifiable`.**
- OpenAI: data controls (ZDR, abuse-monitoring settings) are set in the
  dashboard; no API reads them, and the Admin API needs an admin key
  (https://developers.openai.com/api/docs/guides/your-data). `store: false` is
  forced per request instead.
- Anthropic: retention is contractual or set in the Console; the Admin API
  needs an admin key and `/v1/organizations/me` returns only id, type and
  name (https://platform.claude.com/docs/en/manage-claude/admin-api).
- Google AI Studio (`google`): logs are stored by default for paid projects
  created on or after 2026-10-26, set in AI Studio; no API reads the setting
  (https://aistudio.google.com/docs/logs-datasets).
- OpenRouter: `GET /api/v1/key` returns no privacy field
  (https://openrouter.ai/docs/api/api-reference/api-keys/get-current-key);
  `provider.data_collection: "deny"` is forced per request instead.
- DeepSeek, Mistral, xAI, Z.ai, Moonshot, MiniMax, DeepInfra, Engy, Chutes,
  Moonmath, RedPill, NEAR AI, Tinfoil, Cheaper Inference, SayGM:
  no documented account-setting read with the inference key was found.

## What the sealed relay does and does not protect

The relay protects two things: **the miner's key** (it is only ever sent to
the provider it belongs to, and never leaves the sealed VM otherwise) and **the
usage report** (the reply and its token counts come from the provider's own
host over verified TLS, and the receipt is signed inside the VM).

It **cannot** stop a provider, or the owner of the provider account (the
miner), from seeing buyers' content. Every provider sees the requests it
serves. An account owner can also turn on account-level capture the relay
cannot see: Amazon Bedrock model invocation logging records "full request
data, response data, and metadata" to the owner's CloudWatch Logs or S3 (off
by default; per the page, calls on `bedrock-mantle` "are not currently
captured", which may change;
https://docs.aws.amazon.com/bedrock/latest/userguide/model-invocation-logging.html);
Vertex AI request-response logging writes full requests and responses for
Gemini and partner models to a BigQuery table the owner names (off by default;
https://docs.cloud.google.com/vertex-ai/generative-ai/docs/multimodal/request-response-logging);
other providers keep stored completions, dashboards or logs under the
account. What stands against that is: the relay's own reading of Vertex AI's
logging switch (above; every other provider is `not_verifiable`); the
per-request no-store switches the
list forces where a provider documents one (`openai` `store: false`,
`openrouter` `provider.data_collection: "deny"`, `engy` and `cheaperinference`
zero retention); the miner terms (version 3, section 3: no provider-side
logging, storage or review of content, no-retention settings on where they
exist, removal on breach); and the class label, which tells a buyer who
actually runs the model.

## What the gateway must do with relay traffic

The gateway is not part of this repository. These are the rules the relay
assumes on the other side:

- Send only exact catalog model ids per provider (no presets, customer-model
  shapes or endpoint ids); the relay refuses some, the catalog is the real
  guard.
- Never send a forced field with another value, or a top-level field that
  differs from a forced one only in case.
- Treat a miner route whose upstream class is `aggregator` or `marketplace` as
  "Best price" supply: behind a miner only `maker`, `cloud`, `host` and
  `attested_host` are "Direct only".
- Always send a token cap on relay requests, and carry router picks'
  reasoning settings per "Reasoning settings".
- Bill and pay only on a valid receipt from a relay of version 2.0.0 or later:
  no receipt, or one that does not verify, means no charge and no earning for
  that request. Strip the receipt event before the buyer sees the stream.
- Consume `fugal_relay_cut`, never forward it, and pay nothing for a cut
  stream.
- Probe outcomes: a 401 with `{"error": "provider_credential_refused"}` is the
  provider refusing the miner's key; 502 `token_endpoint_failed` and 429
  `token_rate_limited` are transient; 400 `model_not_public` is a route error,
  not a worker fault.

## Key prefixes the provisioning script refuses under another provider

`scripts/inference_provision.py` refuses, before anything is sent, a key whose
prefix the issuer documents as its own when it is filed under another
provider:

| Prefix | Provider | Source |
|---|---|---|
| `sk-or-` | `openrouter` | "`sk-or-v1-` followed by 64 lowercase hexadecimal characters", https://openrouter.ai/docs/api/reference/authentication |
| `sk-ant-` | `anthropic` | unchanged from the first list |
| `sk-engy-` | `engy` | "keys start with sk-engy-", https://engy.ai/docs/using-the-api/overview |
| `cpk_` | `chutes` | "Keys carry the prefix `cpk_`", https://chutes.ai/docs/guides/starter-guide |
| `ci_live_` | `cheaperinference` | `Bearer ci_live_...`, https://www.cheaperinference.com/docs |

Not refused, because no format is documented or the prefix is shared: OpenAI,
DeepSeek and Moonshot (`sk-...` or none stated), Google, Mistral,
xAI, Z.ai, MiniMax, DeepInfra, Moonmath, RedPill, NEAR AI, Tinfoil, SayGM and
Bedrock (no format stated on the pages read). A Vertex key
is a service-account JSON file, checked field by field by the relay.

## Left out

| Upstream | Why | What it would take | Size (estimate) |
|---|---|---|---|
| Azure OpenAI and Microsoft Foundry | A customer's custom weights can be served under any model and deployment name on the same host and path; no reply-side check catches it (see above) | Management-plane binding of every deployment to a catalog model, with an Entra ID reader credential and two more hosts; real tests for Foundry's Claude echo | 3 to 5 days plus review, after a decision |
| Vertex AI API-key modes, `claude.googleapis.com`, the OpenAI-compatible Vertex endpoint | Not sufficient for supply, or another path and body shape (above) | One entry each | hours each, after a decision |
| Chutes as anything but `marketplace` | Inference runs on independent GPU operators and users deploy their own chutes; the relay verifies no TEE instance | A verifier for the TEE instance (TDX quote against Chutes' published releases, GPU attestation) and end-to-end encryption to the admitted instance, before any prompt is sent | 1 to 2 weeks, new dependencies |
| KubeTEE | Its documentation could not be read (the host answers with an API explorer page only), so neither its class nor its paths are confirmed; its value is its attestation, which the relay cannot check | A per-connection attestation verifier bound to the TLS key, and readable documentation | about 1 week, once documented |
| NEAR AI per-model confidential hosts | One host per model, and the value is the attestation | One entry per host (configuration) plus a verifier (TDX quote, model identity, TLS key, GPU attestation) | about 1 week |
| A second Bedrock region, or Bedrock's OpenAI-shaped path | Not needed for day one | One more entry each (configuration only) | an hour, plus a new image |
| Model-list paths for the new entries | The gateway reads a model list before it spends a token only where the list names one; only `google` has one today | One more path per entry (configuration only); each widens what a GET may read | an hour, plus a new image |

## What must happen at release

The list is measured with the image, so any change to it, including a
correction found below, is a new image and a new approved entry.

1. Build the relay image from the release commit and measure it
   (`deploy/relay/README.md`).
2. For each entry, before the image is approved: one real request of a few
   cents through a relay running that image, with a key the owner provides,
   approved by the owner for that run. It checks the host answers on that path
   with that auth style, the model echo and usage the gateway reads, the
   signed receipt (whole reply and stream), and, for `venice`, `engy` and
   `cheaperinference`, that the forced field is accepted. An entry that fails is corrected (a new image) or removed.
   For `vertex` and `vertex_anthropic` also: a token made with the read-only
   scope is accepted (else the fallback scope, in a new image), and the reply's
   `modelVersion` / `model` names the requested publisher model. For `openai`
   and `openrouter`, that the forced no-store field is accepted.
3. The real tests the security review requires before release, each run
   once with an owner-approved key and recorded here:
   - Vertex: a token with the read-only scope is accepted for
     generateContent and rawPredict (else the fallback scope, a new image).
   - Vertex: logging switched on for a versioned model id is caught when the
     request uses the alias, and the reverse.
   - Vertex: what Google does with a body carrying both `generationConfig`
     and `generation_config` (the relay refuses it either way).
   - Every forced field is accepted by its provider (`store`, `zdr`,
     `provider.zdr`, `provider.data_collection`, `anthropic_version`).
4. Record the result of each check in this page, with the date.
