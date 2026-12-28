"""Protocol v6: the chat and agent router (mechanism 0).

v6 is a separate package selected by its own activation block
(config.v6_activation_block; None on finney until a release compiles it). Nothing on the
v1-v5 path imports it, so every pre-v6 epoch replays byte for byte as published.

    constants.py      every v6 constant, in one place (the pilot sets L, W and the head inputs)
    router_input.py   the canonical router input: [TOOLS: names] + the messages, tokenised
                      with the pinned tokenizer, ids[:512] + ids[-(W - 512):]; in_tokens
    backbone.py       the pinned Qwen3.5-0.8B backbone and the pooling of its hidden states
    head.py           the one head shape (one hidden layer, up to 36 rows), its loader, and
                      the pick with a per-question cost, in exact integer arithmetic
    items.py          the integer utility of a cell and the paired item of two heads
    menu.py           the menu (model@effort entries, the entry rule) and its epoch step:
                      listing prices, health, joins with displacement, cooldowns
    batch.py          signed question batches: the manifest, the H[i] table, the epoch's
                      draw by block hash, the released rows, the 4-row CPU embedding check
    exam.py           the exam spec (differing picks + B*, the dollar budget, challengers
                      paying their own share, votes, coverage) and the items read from votes
"""
