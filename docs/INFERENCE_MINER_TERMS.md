# Inference miner terms (acceptable use)

> **Draft, version 1.** This text is adapted from the miner terms of the gm
> subnet, which are published under the Apache-2.0 licence at
> <https://github.com/taostat/gm-miner>. It is not legal advice and it has not
> yet been reviewed by counsel. Do not rely on it as a final agreement. The
> mechanism these terms cover is not live.

These terms are between you (the "miner") and the operator of the Fugal
gateway (the "operator"), whose legal name will be stated here before these
terms are in force. The operator runs the gateway that sends buyer requests to
miners' relays.

You accept these terms before your provider API keys are first pushed into a
relay: the provisioning script (`scripts/inference_provision.py --registry
https://<gateway> ...`) shows the version the gateway publishes and pushes no
key until you accept it (typed at a terminal, or `--accept-terms <version>`).
The acceptance is recorded on your machine, and your worker registration
(`scripts/inference_miner.py register`, which takes no terms flag) sends that
recorded version; the gateway records it against your hotkey. When the version
of this document changes, you are asked to accept again, without pushing
anything (`scripts/inference_provision.py --terms-only --registry
https://<gateway> --hotkey-ss58 <your hotkey's address>`), and to register
again.

## 1. Provider-account compliance (your representation)

By accepting, you confirm that your provider accounts and API keys permit you
to supply capacity this way, and that doing so does not breach the provider's
terms. You alone are responsible for your accounts' compliance. The operator is
not liable for any action a provider takes against your account.

## 2. What "supplying capacity" means

A relay is a small sealed virtual machine that you run on a confidential
computing host (Intel TDX). It holds your own model-provider API keys. When the
gateway sends it a buyer request, the relay adds one of your keys and forwards
the request to a permitted upstream host. You pay your provider for the tokens
that request uses. The operator pays you, in the way set out in section 5.

Your keys are sent to the relay over an attested channel and are meant to stay
inside it. You, not the operator, hold the commercial relationship with each
provider.

## 3. Acceptable use

- Supply only capacity you are authorised to supply under your own provider
  agreements.
- Do not present capacity you do not control as your own.
- Keep your provider accounts in good standing for as long as you offer their
  models.
- Use only the permitted upstream classes for version 1:
  - model makers called directly, and
  - the fixed list of attested hosts built into the relay image.

  Resellers and aggregators are not permitted as your upstream. A relay can
  only call the hosts built into its image, so a key for any other host will
  not work.
- For version 1, provider beta features and server-side tool features are
  not passed through: the relay drops the providers' beta headers
  (`anthropic-beta`, `openai-beta`) and does not forward the Responses API
  (`/v1/responses`). The relay does not read or filter the request body, so
  a tool a provider runs on an allowed path without a beta header is not
  stopped by the relay.
- Keep to the discounts you have declared. Do not declare an offer for a model
  you cannot serve.

## 4. No warranty from the operator on your provider relationship

The operator does not state that supplying capacity this way is allowed under
any particular provider's terms. That judgement is yours. The operator is not a
party to your provider agreements. It is not liable if a provider suspends,
rate-limits or closes your account.

## 5. Payment is in alpha, not dollars

For each request your relay serves, you earn the model's list price less your
declared discount, on the tokens used, scaled by the part of the buyer's bill
the operator actually collected. A request the operator could not charge at all
earns nothing. This earning is measured in dollars, but you are not paid in
dollars. It is paid in the subnet's alpha token through mechanism-1 emission.

Each epoch, your weight is your earned dollars divided by the larger of two
numbers: the epoch's emission pool (in dollars) and the total earned by all
miners. This has three effects you accept:

- If miners together earned less than the pool, the unearned part is burned.
- If miners together earned more than the pool, every miner is scaled down in
  proportion.
- The pool is converted to dollars using the alpha price. When the alpha price
  or the size of the emission changes, what you receive changes with it.

You also pay your provider bill yourself, whatever you receive. Your earnings
can be lower than your costs. Nothing here is a promise of dollars, of any
amount of alpha, or of any profit. You carry the price and scaling risk.

## 6. Suspension

The operator may suspend a worker that fails its checks. These include
attestation, the model-identity check on responses, and reachability. A
suspended worker is not sent requests and earns nothing while suspended. The
operator may also remove a hotkey that breaks section 3.

## 7. Changes

These terms are versioned. A material change raises the version number, and
you must accept the new version before the next time your keys are pushed or
your worker is registered. The accepted version is recorded against your
hotkey, so the version in force at each acceptance can be checked later.
