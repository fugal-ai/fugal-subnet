# The protocol v5.4 exam pool

Status: data built, not yet wired or activated. The pool file is not uploaded and no URL or hash
constant points at it yet.

## Why

The exam draws each RouterArena dataset in RouterArena's proportion, and a question whose outcome
has been published is never asked again. The hard multiple-choice datasets (MMLU-Pro, MMLU,
GeoBench, MusicTheoryBench) ran out of unpublished questions, so their weight was spread over the
rest and the exam stopped matching RouterArena's mix. `scripts/pool_reserve.py` measures this from
the public reveals: per dataset, the questions in the pool, those already published, those left,
and how many days they last at the current exam size.

## What the v5.4 pool is

`scripts/build_pool_v5_4.py` writes the **added questions** (a gzipped JSON list, stored form:
every templated item keeps its row in `metadata.mc` or `metadata.row`, its stored prompt already in
Fugal's v5.2 wording) and `fugal_subnet/benchmarks/pool_manifest_v5_4.json`. The v5.4 pool is
`arena_sets.view_v5_4(v5.2 stored pool, added, excluded_from_v5_4)`, checked by
`loader.verify_v5_4`.

1. **Every v5.2 question, unchanged.** The base is the pinned v5.2 stored pool itself, so all
   95,464 questions keep their id and bytes and the published-question history carries over by id.
   Only the v5.2 ids in `excluded_from_v5_4` (near-copies of RouterArena questions, see 5) leave
   the v5.4 view.
2. **Families at RouterArena's share.** `family_weights_ppm` is each RouterArena dataset's share of
   its 8,400 questions (recomputed from RouterArena's data at the pinned revision). ArcMMLU's share
   is folded into the MMLU family and GeoGraphyData's into the GeoBench family (neither has a
   public English source); AsDiv now has questions.
3. **Original source first, then named substitutes.** A family takes more questions from its own
   source dataset where the source has them (the questions the v5.1 caps left out, in the pool's
   own order). Where the source is exhausted, other public datasets of the same format stand in,
   each under its own name:

   | Family | Substitutes | Licence |
   |---|---|---|
   | MMLUPro | SuperGPQA (outside geography/geology and musicology), MMLU-CF validation, part of MMLU (all 57 subjects) | ODC-BY, CDLA-Permissive-2.0, MIT |
   | MMLU (+ ArcMMLU's share) | MMLU (all 57 subjects), ARC-Challenge | MIT, CC-BY-SA-4.0 |
   | GeoBench (+ GeoGraphyData's share) | SuperGPQA geography, geology and geophysics fields; GeoBench's NPEE multiple-choice file; MMLU high_school_geography | ODC-BY, Apache-2.0, MIT |
   | MusicTheoryBench | SuperGPQA musicology | ODC-BY |
   | AsDiv | SVAMP | MIT |

   The original ASDiv is CC BY-NC 4.0 and is left out by default (`--include-asdiv` adds it).
4. **Labels on added questions:**
   - `metadata.ra_dataset` (and `metadata.family`, the same value): the RouterArena family the
     row is weighted, graded and worded under.
   - `metadata.source_dataset`: the dataset the row really comes from, never the family key
     (`SuperGPQA`, `MMLU-CF`, `cais/mmlu`, `ARC-Challenge`, `GeoBench-NPEE`, `SVAMP`; headroom
     from an original source names its repository, e.g. `kth8/OpenTriviaQA`). A v5.2 question
     has none: its source is its family key (`arena_sets.source_of`).
   - Substitute ids are `arena_<family>_<source tag>_<16 hex of sha256(source:source_id:route_text)>`,
     so the source name is bound by `content_hash` through the id. Headroom keeps
     `arena_sets.question_id`. `Ethics_justice` rows are not added (regraded subset).
5. **Never RouterArena's questions.** A new row is dropped when its context and question equal a
   RouterArena question (normalised words), when any 12-word shingle of it appears in ANY
   RouterArena question (all datasets, since substitutes cross datasets), or when its question
   equals a RouterArena question letter for letter (catches whitespace-only differences). The
   counts removed per source are in `added_v5_4.excluded_routerarena`.
   `excluded_from_v5_4` lists v5.2 ids that are near-copies of a RouterArena question; they stay in
   the file (the v5.2 history is by id) and the v5.4 exam view must leave them out.
6. **No duplicates.** A new row whose normalised route text (NFKC, casefold, punctuation stripped,
   whitespace collapsed) equals any pool row or an earlier new row is dropped, and so is an MMLU
   row whose stem (8+ words) equals an MMLU-Pro stem (MMLU-Pro was built from MMLU).
7. **Deterministic.** Same inputs, same bytes (gzip mtime 0) and the same content hash.

`sub_weights` (read by `exam_v5.draw_exam_v54`) is set for the families with substitutes
(MMLUPro, MMLU, GeoBench, MusicTheoryBench, AsDiv): the original source 500,000 ppm, the
substitutes the rest in proportion to their exam-part questions. A source short of its share
spills to the family's other sources, so the original goes first while it lasts. Other families
draw as one stratum.

No per-question precomputed input is added: from v5.1 the exam's picks are made on embeddings
computed for each epoch, so a routing-embeddings file for the new rows is a miner aid, not a
consensus input.

## Checking it

`scripts/check_pool_v5_4.py` checks the file against the manifest: counts, unique sorted ids,
every v5.2 item present and identical, RouterArena overlap over every row (base and new), every
new row valid for the grader (an exact-answer reply grades full marks, multiple choice remixes),
and a dry draw of simulated epochs with the real exam rule from the published set, reporting the
family mix next to RouterArena's.

```
python scripts/pool_reserve.py --pool pool_v5_stored.json.gz --v52-view --cache-dir REVEALS \
    --out-json reserve.json --out-md reserve.md
python scripts/build_pool_v5_4.py --v52-pool pool_v5_stored.json.gz \
    --out-added pool_v5_4_added.json.gz --write-manifest
python scripts/check_pool_v5_4.py --added pool_v5_4_added.json.gz --v52-pool pool_v5_stored.json.gz \
    --reveals-cache REVEALS --out-json check.json --out-md check.md
```

The build needs about 5 GB of RAM and ten minutes, plus the Hugging Face downloads.
