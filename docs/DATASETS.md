# Datasets we have and want

We collect labelled matching datasets wherever we can, for tests and for training our own model.
What counts most is variety: new kinds of records, and above all **new meanings of "the same"**.
More product pairs with the same rule teach a model little.

What ships with langres is described in [Benchmarks](BENCHMARKS.md).

## Before a dataset is added

1. **Licence.** Written down with its source. No licence stated means: langres may offer a loader that
   downloads it, but does not contain it, and we do not publish the records.
2. **What "the same" means there**, in one sentence, checked against some of its labels.
3. **Where the pairs come from.** Easy random pairs give high scores that say nothing.
4. **Overlap** with the datasets we have. The same source in training and test is a leak.
5. **A fixed test part**, set aside before anything is trained.
6. **Size.** With fewer than about 100 matches in the test, one pair moves the score visibly.

## To add next

| Dataset | Records | Labelled pairs (matches) | Why | Status |
|---|---|---:|---|---|
| Zomato-Yelp | restaurants | 444 (90) | In the later AnyMatch study (`ZOYE`), so we can compare | wanted, not built |
| RottenTomatoes-IMDB | movies | 600 (190) | The same (`ROIM`); first film data | wanted, not built |

Both come from the "784" collection below, as `restaurants2` and `movies1`. The
[study's repository](https://github.com/Jantory/cross-dataset-em-study) splits them into train,
validation and test. The test parts hold 21 and 38 matches, so single scores will jump.

## The "784" collection

[24 small datasets](https://sites.google.com/site/anhaidgroup/useful-stuff/the-magellan-data-repository)
that students at the University of Wisconsin-Madison made in 2015: two websites each, with 370 to 600
labelled pairs. The page asks to be cited and states **no licence**; the records come from commercial
websites. Counted by us on 2026-12-25 from the files with the labels:

| Kind | Names | Labelled pairs | Matches |
|---|---|---:|---:|
| Films | `movies1` to `movies5` | 2,184 | 909 |
| Books | `books1` to `books5` | 2,069 | 790 |
| Restaurants | `restaurants1` to `restaurants4` | 1,694 | 432 |
| E-books | `ebooks1`, `ebooks2` | 800 | 208 |
| Motorbikes | `bikes` | 450 | 130 |
| Cosmetics | `cosmetics` | 408 | 128 |
| Baby products | `baby_products` | 400 | 108 |
| Publications | `citations` | 400 | 92 |
| Electronics | `electronics` | 395 | 58 |
| Anime | `anime` | 393 | 161 |
| Music, beer | `music`, `beer` | 989 | 200 |

`music` and `beer` are the source of iTunes-Amazon and Beer, which we already use. The labels were made
by students for a class, and several sets share a website (IMDB, Amazon, Yelp), so check labels and
overlap first.

## Other candidates

Not checked for licence, size or labels unless stated.

| Source | Records | What it would add |
|---|---|---|
| OpenAlex authors, S2AND | people in science | Same name, different person |
| GeoER | places | Used for tests already; no licence, so not for release |
| Overture, OpenStreetMap | places, addresses | Large and open, but needs labels |
| OpenSanctions Pairs | people, companies | 755,540 labelled pairs in many languages; CC BY-NC, so not for a model under a free licence |
| GLEIF, ROR | companies, organisations | Mergers, renaming, branch or parent |
| MusicBrainz | music | Levels: song, recording, release |
| Chemistry (UniChem, PubChem) | compounds | Levels with exact labels from the structure |
| MERGED | products with images | Written relation per pair; data not released |
