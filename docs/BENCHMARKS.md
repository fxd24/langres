# The benchmark portfolio (and scoring your own data)

langres ships a **portfolio** of entity-resolution datasets behind one
discoverable, serializable registry, plus a one-liner to score **your own**
labeled pairs with the same honest pair-level metrics. This doc covers both:

1. [Discover + race the portfolio](#1-discover-and-race-the-portfolio) — the
   `data/registry` manifest and the `portfolio_race` example.
2. [The datasets, and why each is a target](#2-the-datasets-and-why-each-is-a-target).
3. [Score your own data](#3-score-your-own-data) — `evaluate(judge, candidates,
   gold_pairs)`.
4. [Replicate a published LLM benchmark, offline](#4-replicate-a-published-llm-benchmark-offline)
   — the Peeters et al. (EDBT 2025) LLM-EM replay at $0.
5. [Link records as they arrive](#5-link-records-as-they-arrive) — the 80
   online-linking blocks of the profile-accretion paper, also at $0.
6. [Match places](#6-match-places) — labelled pairs from OpenStreetMap, Foursquare
   and Yelp, with free baselines.

> **Entry point:** `langres.eval` is the curated evaluation surface. It
> re-exports `evaluate`, `list_benchmarks` / `get_benchmark`, and the ER metrics
> (`reduction_ratio`, BCubed/pairwise, …) so you import them from one place
> instead of reaching into `core.benchmark` / `core.metrics` / `data.registry`.
> The ranking metrics (MRR/NDCG/MAP, via
> `core.metrics.evaluate_blocking_with_ranking`) additionally need the opt-in
> `[eval]` extra: `pip install 'langres[eval]'`.

---

## 1. Discover and race the portfolio

The datasets live behind a static, import-light manifest in
`langres.data.registry` (re-exported through the curated `langres.eval` facade)
— a **name → benchmark** map you can list without importing any loader (so it is
safe in a core-only install and never pulls the `[semantic]` stack into
`sys.modules`):

```python
from langres.eval import list_benchmarks, get_benchmark

for entry in list_benchmarks():           # metadata only, no dataset load
    print(entry.name, entry.task, entry.domain, "loadable" if entry.loadable else "external")

bench = get_benchmark("dblp_acm")         # imports ONLY the selected loader, lazily
```

`get_benchmark(name)` returns a ready benchmark conforming to
`langres.core.benchmark.Benchmark` (and the `langres.methods.BlockingBenchmark`
contract), so it drops straight into the race harness. A non-loadable entry
(`opensanctions`, `geoer`, `magellan_784`, `flexer` and `billiger`, below) raises a clear external-only
error instead of a broken load.

**Race the whole portfolio** with the offline, zero-spend methods via
[`examples/research/portfolio_race.py`](https://github.com/fxd24/langres/blob/main/examples/research/portfolio_race.py) —
it iterates the registry so a newly-registered dataset appears automatically,
with no edit to the script:

```bash
uv run python examples/research/portfolio_race.py           # full portfolio
uv run python examples/research/portfolio_race.py --fast     # FZ + DBLP-ACM only
uv run python examples/research/portfolio_race.py --fast --paid --budget 5   # + a capped LLM row
```

> **What the registry actually buys you — honestly.** `run_methods` already
> collapsed the per-method racing boilerplate into one call; the registry adds the
> missing half — **name → benchmark discoverability** and a serializable manifest
> — replacing the scattered, hand-maintained `_BENCHMARKS = (FodorsZagatBenchmark(),
> …)` tuples each race script used to carry. The `--paid` LLM row is graded
> **judged-once** (via `evaluate_judge_on_candidates` under a `BudgetedModuleRunner`
> + one `SpendMonitor`), never through `run_methods` — see the KISS warning in
> [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) about re-judging a paid judge per grid
> threshold.

---

## 2. The datasets, and why each is a target

Entries carry a `task`. Most are **cross-source linkage** (find the pairs across
two sources that refer to the same entity); `febrl_dedup` is the **single-source
deduplication** entry (partition one record set into entities — what `dedupe()`
does). All ship in-repo (`loadable=True`) except OpenSanctions, GeoER,
Magellan 784, FlexER and Billiger.de Products. The licence is what the source states, also in
`entry.license` and `entry.source_url`; `not stated` means we found none.

| Benchmark | Task | Domain | Licence of the data | Why it's in the portfolio |
| --- | --- | --- | --- | --- |
| `febrl_dedup` | **dedup** | person | [ANUOS License 1.1](https://github.com/J535D165/recordlinkage) | **The deduplication target (FEBRL3).** The only **single-source** entry: one 5000-record table, 2000 entities, clusters of size 1–6 (835 singletons). Other benchmarks also have clusters > 2 (`dblp_scholar` reaches 37, `amazon_google` 6), but theirs come from the transitive closure of a cross-source link file; here gold is entity **membership** read directly from the generator, so the multi-record clusters are real entities rather than closure artifacts. Blocking PC 0.9552 at the pinned `k=50`. **Caveat:** synthetic (ANU generator + injected corruptions), so its corruptions are typo/OCR/field-swap shaped and do not stand in for real-world messiness; and the entity/record ratio puts the all-singletons sanity floor at BCubed F1 0.5721 — read `delta_above_floor`, not the raw BCubed. |
| `fodors_zagat` | linkage | restaurant | [not stated](https://github.com/qcri/DeepER) | **Saturated regression guard.** Tiny, easy, blocking Pair-Completeness ≥ 0.99 — the "nothing should ever regress here" floor. |
| `abt_buy` | linkage | product | [CC BY 4.0](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) | **Product regression guard.** Short, noisy product titles; a standard DeepMatcher band to hold the line against. |
| `amazon_google` | linkage | product | [CC BY 4.0](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) | **Hard product guard.** Unsaturated — blocking PC ~0.84 caps recall, so it separates weak from strong scorers (used as the discrimination check). |
| `dblp_acm` | linkage | bibliographic | [CC BY 4.0](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) | **Clean, 1:1, gate-passing.** High-quality bibliographic records; blocking PC saturates early. The "does the honest pipeline pass a clean gate" check. |
| `dblp_scholar` | linkage | bibliographic | [CC BY 4.0](https://dbs.uni-leipzig.de/research/projects/benchmark-datasets-for-entity-resolution) | **Many-to-many bibliographic.** Match graph has clusters > 2 records. **Caveat:** ~60% of gold pairs are *intra-source*, so the cross-source blocking PC reads ~0.39 — a many-to-many closure artifact, **not** a blocking failure (true cross-source recall is ~0.99). Read the loader header before concluding "blocking is bad". |
| `walmart_amazon` | linkage | product | [not stated](https://huggingface.co/datasets/matchbench/Walmart-Amazon) | **Harder product.** Long, structured product records; blocking honestly *misses* — highest measured PC ~0.877 (gate not met), recorded in `WALMART_AMAZON_ACHIEVED_PC`. A dataset where the ceiling is a real, documented shortfall. |
| `wdc_computers` | linkage | product | [not stated](https://huggingface.co/datasets/matchbench/WDC-computers) | **Title-only, textually hard** — each record is one noisy free-text `title` blob (specs + brand + multilingual retailer fragments). Also exposes a derived **seen/unseen slice** (`wdc_slice_map`) to demonstrate the honest seen → unseen F1 drop at a fixed threshold. |
| `febrl_person` | linkage | person | [ANUOS License 1.1](https://github.com/J535D165/recordlinkage) | **Synthetic person set (FEBRL4).** A *second entity type* (not a product/bibliographic record) — the generality check that the pipeline isn't product-shaped. |
| `opensanctions` | linkage | person/org | [CC BY-NC 4.0](https://www.opensanctions.org/licensing/) | **External baseline only — not bundled.** CC-BY-NC 4.0 is incompatible with langres's Apache-2.0 license, so it is never vendored; `get_benchmark` raises `ExternalBenchmarkError` pointing at where to fetch it and the published matcher F1 baselines. |
| `geoer` | linkage | place | [not stated](https://github.com/PasqualeTurin/Geo-ER) | **External, pairs only — not bundled.** The source has no licence, and it labels pairs, not entities, so it cannot be a `Benchmark`. Read it with `langres.data.geoer`; see [Match places](#6-match-places). |
| `magellan_784` | linkage | mixed | [not stated](https://sites.google.com/site/anhaidgroup/useful-stuff/the-magellan-data-repository) | **External, pairs only — not bundled.** 24 small datasets on 12 topics; the source states no licence. Read them with `langres.data.magellan_784`; see [24 small datasets](#7-24-small-datasets-on-many-topics). |
| `flexer` | linkage | product | [Apache-2.0 (repository; data not mentioned)](https://github.com/BarGenossar/FlexER) | **External, pairs only — not bundled.** 56,319 product pairs in three datasets, each pair with one label per meaning of "the same" (same product, same brand, same category). Read them with `langres.data.flexer`; see [Several meanings of "the same"](#8-several-meanings-of-the-same). |
| `billiger` | linkage | product | [not stated](https://github.com/wbsg-uni-mannheim/billiger-de-products) | **External, pairs only — not bundled.** German product offers with an English translation; half of the test products do not occur in training. Read them with `langres.data.billiger`; see [German and English offers](#9-german-and-english-offers). |

### 2a. Deduplication, scored on clusters

`dedupe()` is langres's primary shipped verb, and every benchmark above it is a
linkage task — so until `febrl_dedup` landed, none of the published numbers were
about deduplication. It races through the *same* harness, with two differences
that matter:

- **Nothing can filter its candidates by source.** `_benchmark_utils.cross_source`
  is used by the linkage adapters' **blocking-recall measurement** (`sweep_blocking_k`,
  Pair-Completeness) — *not* by `run_methods`, which scores whatever the blocker
  emits on every dataset. So the difference here is not that dedup scoring stopped
  filtering; it is that FEBRL3 records carry no `source` field at all, so the
  linkage *diagnostic* is inapplicable and `sweep_blocking_k` must be passed
  `cross_source_only=False`. Its reported PC is therefore over all pairs, which is
  the honest denominator for a dedup task and not directly comparable to a linkage
  benchmark's cross-source-filtered PC.
- **Cluster metrics, not a pair proxy.** Read `bcubed_f1` /
  `cluster_pairwise_f1`, never a pair-level F1 relabelled as a dedup score.

```bash
uv run python -c "
from langres.benchmarks.runner import run_methods
from langres.data.registry import get_benchmark
print(run_methods(get_benchmark('febrl_dedup'), ['rapidfuzz'], seed=0).results[0])"
```

Measured on the held-out test split (1490 records / 597 gold clusters, `seed=0`),
$0 and offline — clusterer threshold tuned on **train** only:

| method | threshold | BCubed P | BCubed R | BCubed F1 | cluster-pairwise F1 | pair F1 |
| --- | --- | --- | --- | --- | --- | --- |
| `rapidfuzz` | 0.6 | 0.9977 | 0.9935 | **0.9956** | 0.9923 | 0.9777 |
| `embedding_cosine` | 0.8 | 0.5551 | 0.9415 | 0.6984 | **0.0247** | 0.7240 |

Two things to read here:

1. **The sanity floor is 0.5721** — a resolver that merges *nothing* scores that.
   All-singletons BCubed precision is 1.0 and its recall is exactly
   `n_clusters / n_records`, so the floor is `2r/(1+r)` with `r = 597/1490 =
   0.4007` on this split. `rapidfuzz`'s `delta_above_floor` is +0.4235;
   `embedding_cosine`'s is only +0.1263. The raw BCubed number alone would
   flatter both. (The ratio is high because 835 of the 2000 entities — 42% of
   *entities*, 17% of *records* — are genuinely non-duplicated people.)
2. **`embedding_cosine` collapses under transitive closure** — BCubed F1 0.6984
   but cluster-pairwise F1 **0.0247**. Its pair-level F1 (0.7240) looks merely
   mediocre; what the cluster view exposes is that its false positives *chain*
   records into giant components, which the pair track cannot price.

   To be precise about what gold-cluster size does and does not buy: over-merging
   is **not** hidden by pair-sized gold — a false edge joining two size-2 entities
   still yields an oversized predicted component that BCubed and cluster-pairwise
   both penalise. What multi-record *gold* adds is the opposite direction:
   **under**-merging. Only a benchmark that contains a 6-record entity can charge
   a matcher for finding 3 of its 15 within-entity pairs and stopping. On
   pair-only gold there is no such entity to under-assemble.

`rapidfuzz` scoring 0.9956 is a property of the dataset, not a langres result to
brag about: FEBRL3 is synthetic, and its ten fields include `date_of_birth` and
`soc_sec_id`, which are near-unique and only lightly corrupted. It is a *floor*
("this must never regress"), not a hard target. Note also the blocking ceiling —
Pair-Completeness 0.9552 at `k=50` — which caps recall before any matcher runs.

---

## 3. Score your own data

Have your own records plus some labeled `(id_a, id_b, match?)` pairs? Score any
judge over them at honest pair-level Precision/Recall/F1 with the one-liner
`evaluate(judge, candidates, gold_pairs)` (`langres.eval`, re-exported from
`langres.core.benchmark`) — no blocking-recall ceiling, no clustering
amplification, so the number is directly comparable to pairwise-F1 SOTA. By
default (`threshold=None`) it sweeps a grid and returns `best_threshold`, the
best-F1 cut — but that argmax is fitted to the very `gold_pairs` it then reports
F1 against, so the number is optimistically biased (an upper bound, not a
held-out estimate), and the call emits a one-shot `UserWarning` saying exactly
that. Pass `threshold=<float>` to grade once at a fixed, honest cut instead:
`graded_threshold` records the cut used and `best_threshold` is `None`. The sweep
stays the default deliberately — there is no single fixed cut that serves every
judge, because an embedding judge's cosine non-matches sit well above 0.5 (around
0.70–0.80), so a global 0.5 would call them all matches and wreck its F1, while a
binary LLM judge wants 0.5. Honesty comes from the warning and the `threshold=`
opt-out, not from imposing one universal default.

The reusable bridge from raw `(id_a, id_b, label)` rows to scored candidates is
`FixedSplitPairBenchmark.from_loaders` (`langres.data.fixed_split_pair_benchmark`):
give it your schema and two loaders, and `build(split)` returns the
`ERCandidate`s (each carrying a comparison vector) and the gold pair set.

```python
from pydantic import BaseModel

from langres.eval import evaluate
from langres.core.matchers.weighted_average import WeightedAverageMatcher
from langres.data.fixed_split_pair_benchmark import FixedSplitPairBenchmark


class Product(BaseModel):
    id: str
    title: str | None = None
    brand: str | None = None


# Your data: a corpus of records + labeled pairs (1 = match, 0 = non-match).
records = [Product(id="a1", title="Canon EOS 80D"), Product(id="b1", title="canon eos 80d dslr"), ...]
labeled_pairs = [("a1", "b1", 1), ("a1", "b2", 0), ...]

bench = FixedSplitPairBenchmark.from_loaders(
    name="my_products",
    schema=Product,
    corpus_loader=lambda: (records, None, None),   # only element 0 (the corpus) is used
    pair_split_loader=lambda: {"test": labeled_pairs},
)
data = bench.build("test")                          # candidates (comparison attached) + gold

# Any Matcher works as the judge; WeightedAverageMatcher scores the attached
# comparison vector using the auto-derived StringComparator's features.
judge = WeightedAverageMatcher(feature_specs=bench.feature_specs)

# Default: sweep the grid. Warns that best_threshold is argmax-fitted to gold.
result = evaluate(judge, data.candidates, data.gold)
print(result.pair.precision, result.pair.recall, result.pair.f1,
      result.best_threshold, result.graded_threshold)

# Honest fixed cut: grade once at a chosen threshold — no warning, no argmax.
fixed = evaluate(judge, data.candidates, data.gold, threshold=0.5)
print(fixed.pair.f1, fixed.best_threshold, fixed.graded_threshold)  # best_threshold is None
```

Swap the judge for anything else — an `EmbeddingScoreMatcher`, an `LLMMatcher`, a
fitted `RandomForestMatcher` — and the call is identical. `evaluate()` is already
spend-capped by default (`budget_usd=`, resolving to `DEFAULT_BUDGET_USD` =
$1.00), so a **paid or compiled** judge can't run away; reach for the fuller
`evaluate_judge_on_candidates` only when you need the **raw judgements** back, a
**caller-owned runner**, or **custom cost accounting** — its `runner=` /
`price_per_token_or_pair=` / `cost_track_fn=` knobs live there, and it returns
`(JudgePairEval, judgements)`. To reflect a seen → unseen split, pass `slice_fn=`
— every slice is graded at the one global cut (`graded_threshold`), never a
per-slice argmax.

**Scoring against a *bundled* benchmark instead of your own pairs?** Skip the
`FixedSplitPairBenchmark` construction: `candidates_for` (also on `langres.eval`)
blocks any registered benchmark's split into the same `(candidates, gold_pairs)`
pair `evaluate` wants — `candidates, gold = candidates_for(get_benchmark("dblp_acm"),
split="test")`, then `evaluate(judge, candidates, gold)`. That is the seam that
keeps this walkthrough out of `Resolver`'s private candidate generator: you never
block a split by hand.

---

## 4. Replicate a published LLM benchmark, offline

To trust our metric code, reproduce a *published* number without spending a cent.
`langres.data.peeters` replicates *Entity Matching using Large Language Models*
(Peeters, Steiner & Bizer, arXiv 2310.11244 v4, EDBT 2025;
[`wbsg-uni-mannheim/MatchGPT`](https://github.com/wbsg-uni-mannheim/MatchGPT))
by **replaying the authors' archived model answers** — no API key, no LLM call,
`$0`:

```python
from langres.data.peeters import (
    get_peeters_replication, render_sample_prompts,
    judgements_from_answers, gold_match_pairs,
)
from langres.core.metrics import classify_pairs

spec = get_peeters_replication("abt-buy")     # or "amazon-google"
prompts = render_sample_prompts(spec)          # our records + their serializer + prompt
answers = [...]                                # their archived raw "Yes"/"No" answers
judgements = judgements_from_answers(prompts, answers)
m = classify_pairs(judgements, gold_match_pairs(prompts), threshold=0.5)
print(m.precision, m.recall, m.f1)             # binary pairwise P/R/F1
```

- **It's a *slice*, not a new benchmark.** Their eval set is a deterministic
  `sample(random_state=42)` subset of the DeepMatcher `test.csv` we already
  vendor. `regenerate_sample_rows(spec)` reproduces it from our own CSVs (a
  numpy-only reproduction of `pandas.sample`), and the tracked
  `datasets/<ds>/peeters_sampled_test.csv` is verified **exactly equal** to the
  authors' published `sampled_gs` (abt-buy 1206, amazon-google 1234; 0 label
  mismatches). Because the protocol is a fixed **binary pair-classification** task
  (no blocking, no clustering, no threshold sweep), it stays out of the
  `data/registry` clustering manifest and gets its own small
  `list_peeters_replications()` / `get_peeters_replication()` seam.
- **No MatchGPT data is vendored.** MatchGPT ships no LICENSE (`license: null`);
  langres is Apache-2.0. The pair lists are regenerated from *our* data; the
  ~186 MB answer archive is fetched transiently by the harness to a gitignored
  cache dir.

Run the full replay — regenerate the sample, render every prompt, diff it against
the archived prompt, parse the answers, and score — with
[`examples/research/peeters_llm_em_replication.py`](https://github.com/fxd24/langres/blob/main/examples/research/peeters_llm_em_replication.py):

```bash
uv run python examples/research/peeters_llm_em_replication.py   # abt-buy / gpt-4-0613
```

It reproduces arXiv v4 **Table 2** `abt-buy` / `gpt-4-0613` /
`domain-complex-force` → **F1 95.15** at a **100.00% byte-exact** prompt
round-trip. (amazon-google round-trips 99.51%; the 6 diffs are float-repr
artifacts in *their* gold standard's `price`, e.g. `6.5600000000000005` vs our
`6.56` — a data-provenance difference, not a serializer bug.)

### 4a. Run it *live* (paid), budget-capped

The same harness can run a **real** `LLMMatcher` over the identical 1206-pair slice
— the paper's `domain-complex-force` template, the Peeters per-dataset
`record_serializer`, `response_parser=parse_binary_yes_no`, `temperature=0.0` —
so the number is ours, not a replay. It is off by default and triple-guarded (an
explicit `--yes-spend-money` flag, a priced-model assertion, and a hard
`SpendMonitor` cap). **Preview the cost at $0 first** (renders every prompt,
counts tokens, makes **zero** API calls):

```bash
uv run python examples/research/peeters_llm_em_replication.py --mode dry-run
# -> 100,256 input tokens/model; est $0.017 (gpt-4o-mini) + $0.27 (gpt-4o) = ~$0.29

# The paid run (needs OPENROUTER_API_KEY; run with the sandbox disabled):
uv run python examples/research/peeters_llm_em_replication.py --mode live --yes-spend-money
```

It races two dated snapshots and prints a comparison table (F1, P/R, the
aggregated `LLMUsage` vector, the **real** OpenRouter-billed cost + `cost_is_real`,
and `$/1k pairs`), with the paper's published F1 as a column:

| model (OpenRouter id) | paper "name" | published Abt-Buy F1 | ~est cost |
|---|---|---|---|
| `openai/gpt-4o-mini-2024-07-18` | GPT-mini | **90.95** (P 89.25 / R 92.72) | ~$0.017 |
| `openai/gpt-4o-2024-08-06` | GPT-4o | **90.47** (P 83.27 / R 99.03) | ~$0.27 |

`gpt-4-0613` (the F1 **95.15** cell §4 replays) would cost ~$3.15 live and is
**deliberately declined** — not worth the spend, and it retires 2026-10-23;
`gpt-3.5-turbo-0613`/`-0301` were shut down 2024-09-13. The default budget cap is
**$1.00** for both models combined (measured total ≈ $0.29, a ~3.4× margin). Every
raced model MUST be priced in `langres.clients.openrouter.PRICES_PER_1M` — an
unpriced model silently contributes $0 to the cap, so the script refuses to start
without a price entry.

The one deviation from the paper's setup is that we route the same dated snapshot
through **OpenRouter** rather than calling OpenAI directly, so the live judge pins
`provider={"order": ["OpenAI"], "allow_fallbacks": False}` (`LLMMatcher(provider=…)`
→ `extra_body["provider"]`) — OpenRouter must serve the request from OpenAI's own
backend and can't silently swap in a different provider/quantization.

### 4b. Cheaper trials + per-pair agreement against the authors' answers

`--limit N` runs a **stratified** subset of `N` pairs (preserving the ~17.1%
positive ratio, deterministic under `--seed`, default 0) — the file is a positive
block followed by a negative block, so a naive first-`N` would be all matches. A
150-pair gpt-4o-mini trial costs **~$0.002**.

`--compare-archived` (`--mode live`) judges each pair live **and** compares our
parsed verdict to the authors' archived per-pair answer for the *same* model
(reusing the replay harness's cached download). It reports the **per-pair
agreement rate**, a **2×2 confusion** of ours-vs-theirs (both-yes / both-no /
we-yes-they-no / we-no-they-yes), up to **10 concrete disagreeing pairs** (record
text, gold label, their raw answer, our raw answer), and **our** F1/P/R on the
judged subset next to **their** F1/P/R recomputed on that *same* subset (plus the
published full-set number). Both verdicts are parsed through the one canonical
`parse_binary_yes_no`, and it **fails loudly** if our rendered prompt does not
match the archived one — a mismatch means the alignment is off and every
downstream comparison would be meaningless.

```bash
# $0 preview of the 150-pair subset cost:
uv run python examples/research/peeters_llm_em_replication.py --mode dry-run \
    --model openrouter/openai/gpt-4o-mini-2024-07-18 --limit 150
# PAID (~$0.002), with per-pair archive agreement (run with the sandbox disabled):
uv run python examples/research/peeters_llm_em_replication.py --mode live \
    --model openrouter/openai/gpt-4o-mini-2024-07-18 --limit 150 \
    --compare-archived --yes-spend-money
```

### 4c. First-token credence probe (`--logprobs`)

`--logprobs` (`--mode live`) runs the *same* live judge with
`LLMMatcher(confidence="logprob")`: it requests first-token logprobs and records a
P(Yes) credence per pair — `p_yes` (renormalised over the yes/no two-way subspace),
`leaked_mass` (never normalised away), `p_yes_is_bound`, and `correct = verdict ==
gold` — in **v2** result rows, so "does the model's own first-token credence predict
its errors?" is answerable from the rows alone. It is an evidence-gathering probe:
**nothing is added to `PairwiseJudgement`**. Because the binary protocol answers with
a single output token, `top_logprobs` adds **zero** output tokens, so the probe
re-runs at ~the replication cost (~$0.016 gpt-4o-mini, ~$0.27 gpt-4o). Probe rows
land in a distinct `…__logprobs.jsonl` (a contamination firewall — it cannot
overwrite the committed replication rows) and `--results-dir` defaults to the
**committed** `examples/research/results/peeters` so the paid probe's rows are durable.

```bash
# PAID credence probe over both models (writes …__logprobs.jsonl to the committed dir):
uv run python examples/research/peeters_llm_em_replication.py --mode live --logprobs \
    --yes-spend-money
```

---

## 5. Link records as they arrive

*Growing Clusters Lower the Bar* (Han, Xu & Tian, arXiv 2611.22485) feeds 80 blocks
of confusable French supplier records (2,572 in total) to a matcher one at a time.
`langres.data.profile_accretion` turns the blocks into a stream: `run_stream` shows
a linker one record text at a time and resets it for each block, and `score_stream`
counts false merges and missed links beside BCubed and pairwise scores.

```bash
uv sync
uv run python examples/research/profile_accretion_replication.py     # downloads ~28 MB once
```

Licence of the data, as [the repository](https://github.com/xuemian168/profile-accretion)
states it: the records are from FOPPA (CC BY 4.0) and the TED CSV dataset (EU reuse policy),
the authors' own tables are CC BY 4.0.

The script replays the paper's online linker from the authors' archived scores,
rebuilds their prompts, recomputes the false-match, recall and online-linking tables,
and scores the $0 baselines. A successful run exits 0. Any mismatch, unexpected skip
or changed count exits 1. Results: [`report.md`](https://github.com/fxd24/langres/blob/main/examples/research/results/profile_accretion/report.md).

`examples/research/assign_policy_check.py` runs `assign` itself on the 45 development
blocks, from an empty store, with the free string scorer:

| Setting | False merges | Missed links | Sent to review |
|---|---:|---:|---:|
| Without a policy | 0 | 1,197 | 0 |
| `AssignPolicy()`, equal field weights, threshold 0.7 | 136 | 636 | 0 |
| `AssignPolicy()`, name only, threshold 0.88 | 135 | 462 | 0 |
| The same with `review_from=0.68`, no one answers | 89 | 670 | 434 |
| The same with `review_from=0.68`, every answer right | 135 | 271 | 239 |

The settings were chosen on these same blocks, so expect worse numbers on new data. The
held-out blocks have not been scored with this feature.

- **No model is run.** This tests our linking and metric code, not the paper's models.
- **352 of the 46,296 decisions are `ambiguous`.** The archive rounds candidate scores
  to four decimals; where the best two are then equal, the replay follows the
  archived choice.
- **No record text is shipped**, because some records contain people's names. The files
  are downloaded from a pinned commit into the gitignored `tmp/` and hash-checked.
- **Choose settings on development blocks only.** `block_split` fixes which blocks are
  held out; it was committed before the first baseline was run.
- One domain, short records, small blocks: a test of linking logic, not of general
  matching quality.

---

## See also

- [`docs/EXPERIMENTS.md`](EXPERIMENTS.md) — the two measurement surfaces
  (`run_methods` vs. `evaluate_judge_on_candidates`), the DSPy loop, calibration,
  and the `SpendMonitor` budget seam.
- [`docs/TUTORIAL_YOUR_OWN_CSV.md`](TUTORIAL_YOUR_OWN_CSV.md) — the *clustering*
  counterpart: a messy CSV → entity clusters via `dedupe`, at $0.
- [`examples/research/portfolio_race.py`](https://github.com/fxd24/langres/blob/main/examples/research/portfolio_race.py)
  — the registry-driven race this doc describes.
- [`examples/research/peeters_llm_em_replication.py`](https://github.com/fxd24/langres/blob/main/examples/research/peeters_llm_em_replication.py)
  — the offline Peeters et al. LLM-EM replay (§4).

---

## 6. Match places

GeoER (Balsebre et al., 2022) holds 132,894 labelled pairs of places: OpenStreetMap
against Foursquare or Yelp, in Edinburgh, Pittsburgh, Singapore and Toronto. Each place
has a name and coordinates, and often an address and a postal code.

```bash
uv sync --extra trained
uv run python examples/research/geoer_baselines.py     # downloads ~40 MB once, no model calls
```

The script audits the data and scores six free methods, from name similarity alone to
gradient-boosted trees. Results, next to published ones:
[`report.md`](https://github.com/fxd24/langres/blob/main/examples/research/results/geoer/report.md).
Once downloaded, read the pairs with `langres.data.geoer.load_geoer(data_dir, "osm_yelp", "edi")`,
where `data_dir` is the `data/train_valid_test` folder below `tmp/geoer/`.
`langres.core.geo.haversine_metres` gives the distance in metres for numbers or arrays.

- **Licence: not stated**, so no data is shipped. The files are downloaded
  from a pinned commit into the gitignored `tmp/` and hash-checked. Do not pass them on.
- **There are only pair labels.** Joining the matches into clusters contradicts some
  labelled non-matches, so `get_benchmark("geoer")` raises instead of inventing entities.
- **Records leak between the splits.** The published split is by pair, so most test pairs
  contain a record that also occurs in train or valid. We keep the split to stay
  comparable, but a model that remembers records could profit from it.
- **The published values may be for other test pairs.** That paper does not say that it
  used the split files as published.

## 7. 24 small datasets on many topics

The "784" collection of the Magellan Data Repository (University of Wisconsin-Madison, 2015)
holds 24 datasets of 373 to 600 labelled pairs each: restaurants, movies, books, e-books,
music, anime, beer, bikes, citations, cosmetics, electronics and baby products.

```bash
uv run python examples/research/magellan_784_audit.py     # downloads ~12 MB once, no model calls
```

The script checks the files, audits the labels and scores free rules. Results:
[`report.md`](https://github.com/fxd24/langres/blob/main/examples/research/results/magellan_784/report.md).
Once downloaded, read a dataset with
`langres.data.magellan_784.load_magellan_784(Path("tmp/magellan_784"), "restaurants2")`.

- **Licence: not stated**, so no data is shipped. This holds for the source and for the study. The files stay in the gitignored
  `tmp/` and are hash-checked. Do not pass them on.
- **Two datasets have a published split:** `restaurants2` and `movies1`, called `zomato_yelp`
  and `rotten_imdb` in the
  [study that split them](https://github.com/Jantory/cross-dataset-em-study). Use
  `dataset.split` to compare with it. For the others `dataset.split` is `None`: if you split
  them, say how, and keep in mind that records occur in several pairs.
- **"The same" means something else in each dataset.** In `books3` and `books5` two editions of
  a book are different; in `books2` and `books4` they are sometimes a match. In `citations`,
  records of the same paper with different types, such as conference paper and article, are
  mostly labelled as non-matches.
- **Do not use `electronics` to measure quality.** Claude read all 58 matches: about 47 are
  similar but different products, for example two laptop bags of different brands.
- **Some are too easy.** Title similarity alone reaches an F1 above 97% on `anime`, `ebooks2`,
  `movies1`, `movies2` and `movies3`.
- **The datasets overlap.** The movie sets share films, `ebooks1` and `ebooks2` share books, and
  `restaurants1` and `restaurants2` share restaurants. Remove shared records before you train on one and test on another.

## 8. Several meanings of "the same"

[FlexER](https://arxiv.org/abs/2209.07569) (Genossar et al., SIGMOD 2023) labels the same pair
of products several times. Two shoes can be the same brand but not the same product; which of
the two counts depends on the task.

| Dataset | Pairs | Meanings, in the order of `labels` |
| --- | --- | --- |
| `amazon_mi` | 15,404 | `equivalence`, `same_brand`, `similar_category_set`, `same_main_category`, `same_main_category_and_similar_category_set` |
| `walmart_amazon` | 10,242 | `equivalence`, `same_brand`, `same_main_category`, `same_general_category` |
| `wdc` | 30,673 | `equivalence`, `same_category`, `same_general_category` |

```bash
uv run python examples/research/flexer_audit.py     # downloads ~33 MB once, no model calls
```

Results: [`report.md`](https://github.com/fxd24/langres/blob/main/examples/research/results/flexer/report.md).
Once downloaded, read a dataset with
`langres.data.flexer.load_flexer(Path("tmp/flexer/data"), "wdc")`. Each pair has `labels`, for
example `{"equivalence": False, "same_category": True, "same_general_category": True}`.

- **Licence: Apache-2.0 for the repository.** That covers what its authors own, such as the
  labels, but not necessarily the product texts from Amazon, Walmart and other web shops, which
  the repository does not mention. The WDC offers come from the Common Crawl, whose
  [terms of use](https://commoncrawl.org/terms-of-use) apply. So no data is shipped. Do not pass
  the files on.
- **The files only number the meanings, they do not name them.** Our names follow the
  order in the paper. For `walmart_amazon` and `wdc` the share of positive labels equals the
  paper's. For `amazon_mi` it differs by up to 3 points, and by about 15 for the last meaning,
  whose labels are stricter than the paper's definition.
- **In `amazon_mi`, `equivalence` includes variants.** Different sizes, colours and flavours are
  often labelled equivalent, and in other pairs they are not.
- **Do not trust the test split of `wdc`.** 1,382 of its 6,137 test pairs also occur in train or
  valid. 388 pairs in the dataset compare a text with itself and are labelled as different.
- **`walmart_amazon` is not new data.** All its matches are in the `walmart_amazon` benchmark that
  langres ships; only the brand and category labels are new.

## 9. German and English offers

[Billiger.de Products](https://arxiv.org/abs/2609.37713) (Steiner et al., 2026) has product
offers from the German price comparison site billiger.de and an English translation of each.
`langres.data.billiger` reads the setting the authors recommend: 80% corner cases, tested on
the Half-Seen test set (4,427 pairs, 339 matches), where half of the products are not in train.

```bash
uv run python examples/research/billiger_audit.py     # downloads ~55 MB once, no model calls
```

Results: [`report.md`](https://github.com/fxd24/langres/blob/main/examples/research/results/billiger/report.md).
Once downloaded, read it with
`langres.data.billiger.load_billiger(Path("tmp/billiger/data"), language="de", size="large")`.

- **Licence: not stated.** The authors release the data with the permission of solute GmbH, the
  operator of billiger.de. That is not a licence for others, so no data is shipped. Do not pass
  the files on.
- **Train and test labels follow different rules.** In train and valid, the same product id means
  match. In test the authors corrected labels by hand: 117 of the 444 pairs with the same
  product id are non-matches there. So train probably has wrong matches too; we found no count.
- **The corrections may favour GPT models.** The authors reviewed the test pairs where a GPT
  matcher disagreed with the label. Keep that in mind when you compare with their GPT-5.2 values.
- **`pair.products` almost gives away the label.** Never show it to a matcher.
- **The rest of the benchmark is not read:** the 20% and 50% corner-case sets, the Seen and
  Unseen test sets, and the test set with one German and one English offer per pair.
