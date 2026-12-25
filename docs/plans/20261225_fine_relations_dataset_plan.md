# A public dataset where the rule decides what "the same" means

Status: a great candidate to work on (David, 2026-12-25), on the roadmap, not started. It began with his
question whether we can derive a dataset from OpenAlex.

## The gap

Public matching datasets answer one question per pair: same or not. We found none with real records that
says **how** two records are related at a fine level ("same work, other version"). Amazon has such data for
products and does not release it (MERGED). [FlexER](https://arxiv.org/abs/2209.07569) has several labels
per pair, but broad ones (brand, category). See [Datasets we have and want](../DATASETS.md).

With the relation known, every rule gives its own label, and the same pair gets different right answers:

| Relation of the two records | "same work" | "same publication" |
|---|---|---|
| The same article in two databases | yes | yes |
| Preprint and published article | yes | no |
| Article and its translation | depends on the rule | no |
| Article and its correction, or a review of it | no | no |
| Two papers by the same authors on the same topic | no | no |

A model that only looks at similarity cannot get this right. That is the test we want.

## Publications first

**Where the relation comes from.** Publishers and preprint servers declare it in Crossref. Counted there on
2026-12-25:

| Declared relation | Records |
|---|---:|
| is preprint of | 736,151 |
| is version of | 180,789 |
| corrects or updates | 495,984 |
| is review of | 1,429,778 |
| is translation of | 81,968 |

These are what the publishers say; how clean each one is has not been checked.

**What OpenAlex adds.** 301 million works under CC0, of which 104 million are found in more than one place,
and 11.4 million authors with an ORCID. It has already grouped the versions of a work, so its current
labels can be used directly for scale.

**How good are those labels?** First check, 100 random declared preprint pairs
(`examples/research/fine_relations/openalex_check.py`; one sample, so roughly plus or minus 7 points):

- 85 are merged into one work, 8 are two separate works, 7 could not be decided.
- A second sample of 39 pairs gave the same picture: 31 merged, 2 separate, 6 undecided.
- 56 have the same title, 36 a similar one, and 8 a clearly different one. Those 8 are the interesting ones.

**The trap: OpenAlex's labels are partly the output of a matching program.** A model trained on them learns
to copy that program, mistakes included, and a test on them measures agreement with OpenAlex, not truth.
Therefore:

- **Training:** OpenAlex's labels are fine, marked as "by a program".
- **Test:** only relations declared by a publisher or author, plus a part that people check by hand.
- Where the two disagree (the 8 above) are the first pairs to look at.

**Hard pairs that are not the same:** papers by the same authors with similar titles, "Part I" and
"Part II", corrections, reviews, the conference and the journal version. Random pairs are too easy.

**Records must look like real ones.** An OpenAlex work has one title for all its versions, so the two
texts have to come from the two sources (Crossref, DataCite, PubMed), each with its own spelling.

## People

"Same name, same person?" has the same shape: the author ID of OpenAlex as the label, tested on people who
gave their ORCID themselves. OpenAlex also reads those ORCIDs, so agreement between the two proves little
(266 of 274 in our sample). S2AND exists already, and these are personal data of living people, so this comes
second.

## After that

The same idea works where a catalogue already keeps the levels apart. Licences to be checked:

- MusicBrainz: song, recording, release.
- Open Library: work and edition.
- Chemistry: levels follow from the structure.
- Products: no public source with relations; WDC groups offers by product number only.

## Steps

1. Read the terms of Crossref, DataCite and OpenAlex; look for existing work on version matching.
2. Collect 2,000 pairs over the relations, with hard non-matches, and check 200 by hand.
3. Ask today's models the same pairs under two rules. **Stop if they already get it right**, or if a plain
   comparison of titles and types does.
4. Only then scale up, add a second field, and write it up.

What would make it a contribution: several rules per pair, relations declared by people instead of
guessed, more than one field, a test that no similarity score can solve, and an open licence.
