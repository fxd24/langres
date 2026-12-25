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
| Zomato-Yelp | restaurants | 444 (90) | In the later AnyMatch study (`ZOYE`), so we can compare | loader in review |
| RottenTomatoes-IMDB | movies | 600 (190) | The same (`ROIM`); first film data, but too easy | loader in review |

Both come from the "784" collection below, as `restaurants2` and `movies1`. The
[study's repository](https://github.com/Jantory/cross-dataset-em-study) splits them into train,
validation and test. The test parts hold 21 and 38 matches, so single scores will jump.

## Newer and bigger, best first

Searched on 2026-12-25. Sizes and licences are what the sources state. FlexER and Billiger.de
are audited below; we have not opened the others.

| Dataset | What it holds | Size | Licence | Use for us |
|---|---|---:|---|---|
| [FlexER / AmazonMI](https://github.com/BarGenossar/FlexER) (2023) | Products. **The same pair judged under several meanings of "the same"**: same product, same brand, same category | 15,404 pairs with 5 meanings; also Walmart-Amazon with 4 and WDC with 3 | Repository Apache-2.0; terms of the Amazon source open | Closest to our main idea: test whether a model follows the rule. The meanings are broad, none is about details such as colour or size |
| [WDC product corpus](https://webdatacommons.org/largescaleproductcorpus/v2/) (2017 crawl) | Offers from 79,000 shops, grouped by product numbers | 26 million offers, 16 million groups | Common Crawl terms | Training in bulk. Labels come from product numbers, so they contain mistakes |
| [GLAMI](https://huggingface.co/datasets/zidcenek/GLAMI-Entity-Matching-Dataset) | Fashion in 8 languages, **with images** | about 1.3 million images | Apache-2.0 | Images and languages. The page says "TODO" where the origin of the labels should stand |
| [Billiger.de Products](https://github.com/wbsg-uni-mannheim/billiger-de-products) (2026) | Offers from a German price comparison site, German and English | 13,568 offers, 2,168 products | None stated; released with the owner's permission | A hard, new test with controlled difficulty, also across languages |
| [S2AND](https://github.com/allenai/S2AND) | Authors of papers: same name, same person? | about 10 GB | ODC-BY for the data | A new kind of question: names are equal, the rest decides |
| [OpenSanctions Pairs](https://arxiv.org/abs/2603.11051) (2026) | People and companies, many languages and scripts, judged by analysts | 755,540 pairs | CC BY-NC | Testing only, or a model that is not for commercial use |
| [Shopping Queries (ESCI)](https://github.com/amazon-science/esci-data) | Search text and product: exact, substitute, complement, irrelevant | 2.6 million judgements | Apache-2.0 | Levels of fit, but between a search and a product, not two records |
| [Retail-786k](https://github.com/retail786k/retail786k-dataset) | Product images from leaflets | 786,000 images, 3,298 products | Not stated on GitHub | Images only |
| [Turkish products](https://huggingface.co/datasets/opdullah/turkish-product-matching-706k) | Offers in Turkish | 706,000 by its name | Research only | Labels made by a program, not for release |
| Amazon ML Challenge 2026 | Company records, US and India | about 26 million records | Unclear: copies by participants, one behind a login | Look for the official terms first |
| [MaChAmp](https://github.com/megagonlabs/machamp) (2021) | Tables against free text | 7 tasks | Differs per source | Mostly our datasets in another form |

**Opened and audited on 2026-12-26** (loaders on the branch `feat/magellan-784`):

- **FlexER:** the counts match the paper. AmazonMI is inconsistent: 240 of 2,730 "same product" pairs are
  labelled as different brands, and size, colour or flavour sometimes counts and sometimes does not. In WDC,
  1,382 of 6,137 test pairs also occur in train or valid. Its Walmart-Amazon is the set we already have,
  with brand and category labels added. Good for asking whether a model follows a broad rule ("same brand"),
  not for fine details or as a clean score.
- **Billiger.de:** really hard. Name similarity reaches an F1 of 24.7, the best trained model of the paper
  58.0, GPT-5.2 with rules 78.0 (German). The authors corrected test labels only where a GPT matcher
  disagreed, which may favour GPT models, and left the training labels as they were: of the test pairs with
  equal product numbers, 117 of 444 turned out to be different products.

**What nobody has published, as far as we found:** pairs of real records with fine-grained relations, such
as "same model, other colour" or "same work, other edition". A 2024 paper on product variants
[says the same](https://arxiv.org/abs/2410.02779), and MERGED (Amazon, 2026), which trains on exactly such
relations, states: "Our dataset is proprietary and is not released". It does publish its prompts. That gap
is what our own dataset should fill.
First plan, starting with publications from Crossref and OpenAlex:
[A dataset where the rule decides](plans/20261225_fine_relations_dataset_plan.md).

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

**Checked on 2026-12-26** (loader and audit on the branch `feat/magellan-784`):

- **Leave out `electronics`:** about 47 of its 58 matches are similar but different products.
- **Too easy:** a comparison of titles alone reaches an F1 above 97 on `anime`, `ebooks2`, `movies1`,
  `movies2` and `movies3`. RottenTomatoes-IMDB (`movies1`) therefore hardly tells good matchers apart.
- **Hard for simple rules:** `baby_products`, `cosmetics`, `bikes`.
- **The rule differs between sets of one kind:** in `books3` and `books5` another edition is another book;
  in `books2` and `books4` it is sometimes the same. These four are the closest thing to pairs with
  different rules that we have, once their labels are checked.
- **Shared records:** `movies1` with `movies2`, `ebooks1` with `ebooks2`, `restaurants1` with `restaurants2`.

## Other candidates

Not checked for licence, size or labels unless stated.

| Source | Records | What it would add |
|---|---|---|
| OpenAlex authors | people in science | Same name, different person |
| GeoER | places | Used for tests already; no licence, so not for release |
| Overture, OpenStreetMap | places, addresses | Large and open, but needs labels |
| GLEIF, ROR | companies, organisations | Mergers, renaming, branch or parent |
| MusicBrainz | music | Levels: song, recording, release |
| Chemistry (UniChem, PubChem) | compounds | Levels with exact labels from the structure |
