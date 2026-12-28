# When are two records "the same"? A catalogue of rules

Date: 2026-12-24. Collected by Claude for langres.

We collected <!-- rules -->170<!-- / --> rules from <!-- fields -->16<!-- / --> fields.
<!-- evidence official definition -->145<!-- / --> come from official definitions,
<!-- evidence labelling guideline -->2<!-- / --> from papers that describe how a dataset was labelled,
<!-- evidence seen in labels -->14<!-- / --> from benchmark labels, and
<!-- evidence our proposal -->9<!-- / --> are our own proposals.

- The rules: [`rules.jsonl`](https://github.com/fxd24/langres/blob/main/examples/research/equivalence_rules/rules.jsonl). Names in
  `code` below are rule ids. Each rule there names its source.
- The checker: [`rules.py`](https://github.com/fxd24/langres/blob/main/examples/research/equivalence_rules/rules.py). It writes every
  count and table in this document that comes from the rules or the labels.

**The example pairs in the file were made up by Claude. Their answers explain the rules. Do not
use them as training labels.**

## Main findings

1. **"The same" has no single meaning, even inside one field.** The most common reason is the
   level: the same work, the same edition or the same copy. RxNorm, MusicBrainz, UniProt and the
   library model LRM all define several levels side by side. UniProt says openly that its databases
   mean different things by "redundant".
2. **Two of our benchmarks follow opposite rules.** We looked at labelled pairs with almost the same
   title, where one record names a conference and the other a journal. DBLP-ACM labels
   <!-- check DBLP-ACM: conference against journal -->0 of 31<!-- / --> as a match, DBLP-Scholar
   <!-- check DBLP-Scholar: conference against journal -->38 of 44<!-- / -->. Our written rule for
   publications says that the two versions differ. So it fits one benchmark and contradicts the
   other. This may be why the rule cost
   Glide 2B and Saif 2B 6.7 and 5.2 F1 points on DBLP-Scholar. We have not tested that.
3. **The nine draft kinds were not enough.** We added five: written differently, enough together, in
   doubt, rule for a group, and needs a judgement.
4. **Official sources choose opposite answers when in doubt.** The library network OCLC says: use
   the existing record. MusicBrainz says: keep them apart. The CVE rules for security flaws do
   both, depending on what is unclear. A user has to state this choice. A model cannot guess it.
5. **Test the level first.** It is the most common kind that we have not tested yet. The same pair
   gets opposite answers at two levels, so a model that only looks at similarity must get one of them wrong.

## The kinds of rules

We changed the draft in three ways:

- **Five new kinds**, listed under finding 3.
- **"Level" is a short name for a list of details that count.** "Same edition" means that text and
  language count and the print run does not. It stays a kind because users write it as one word.
- **A rule often has more than one kind.** This is true for <!-- several kinds -->77<!-- / --> rules
  here. "Up to three pages of difference are fine, but only in a longer book" is a tolerance and a
  condition.

How often each kind turned up. A rule with two kinds counts twice. "Fields" says in how many of the
<!-- fields -->16<!-- / --> fields the kind appears. The last three columns are explained under
[What can be tested](#what-can-be-tested-with-changed-pairs).

<!-- table kinds -->
| Kind | Rules | Fields | Testable | With facts | Not testable |
| --- | ---: | ---: | ---: | ---: | ---: |
| Must agree | 47 | 13 | 46 | 0 | 1 |
| May differ | 40 | 13 | 37 | 2 | 1 |
| Level | 38 | 12 | 33 | 5 | 0 |
| Only under a condition | 19 | 10 | 17 | 0 | 2 |
| Part and whole | 16 | 9 | 14 | 2 | 0 |
| Written differently | 16 | 8 | 14 | 2 | 0 |
| Tolerance | 15 | 6 | 13 | 0 | 2 |
| Change over time | 14 | 6 | 11 | 3 | 0 |
| Priority | 11 | 8 | 8 | 3 | 0 |
| Missing value | 9 | 7 | 7 | 0 | 2 |
| Rule for a group | 9 | 5 | 7 | 0 | 2 |
| In doubt | 7 | 6 | 0 | 0 | 7 |
| Needs a judgement | 5 | 5 | 0 | 0 | 5 |
| Enough together | 4 | 4 | 4 | 0 | 0 |
<!-- / -->

**These counts describe our selection of sources, not the world.** We chose the sources, wrote the
rules and assigned the kinds.

### Which details count

**Must agree.** If this detail differs, the records are different.
- Products: another declared amount in the package is another product (`prod-net-content`).
- Medicines: a tablet in another colour needs a new product number in the US (`med-colour-ndc`).
- Music: two performances of a song are two recordings (`mus-performance`).

**May differ.** A difference in this detail means nothing.
- Books: another cover or price is still the same publication (`pub-isbn-cover-price`).
- Biology: a cell line from another supplier is the same cell line (`bio-cell-vendor`).
- Places: a road with a new speed limit is the same road (`pla-road-class`).

**Only under a condition.** The rule holds in some cases only.
- Products: a price counts if it is printed on the package, not if it is on a sticker
  (`prod-price-printed`).
- Companies: a branch abroad can count as its own entity, a branch at home does not
  (`org-foreign-branch`, `org-domestic-branch`).
- Music: artwork counts for discs. Different shops and file formats do not count for downloads
  (`mus-artwork`, `mus-digital-store`).

### How to compare two values

**Written differently (new).** The values look different and mean the same.
- Software: version 2.4 and version 2.4.0 are one release (`soft-version-zeros`).
- Genetics: one deletion can be written at several positions (`bio-variant-position`).
- Places: "Suite 4" and "#4" are one unit (`pla-suite`).

This is not the same as "may differ". The unit number does count, but it has to be read correctly
first.

**Tolerance.** A small difference is fine, a large one is not.
- Products: up to 20% in size or weight (`prod-dimension-20`).
- Libraries: up to three pages in a book of more than ten pages (`pub-oclc-pages`).
- Maps: two building outlines are one building if they overlap by more than half
  (`pla-building-overlap`).

**Missing value.** What to do if one record does not state the detail.
- Chemistry: an unknown and an undefined mirror form are treated as the same
  (`chem-stereo-unknown`).
- Music: another barcode makes another release, a missing barcode does not (`mus-barcode`).
- Software: a search that leaves the edition open covers every edition (`soft-cpe-unspecified`).

### What the thing is

**Level.** What kind of thing do we compare?
- Books: a translation is the same work, but another text of it (`pub-translation-expression`).
- Medicines: only the ingredient, or ingredient, strength and form, or the brand as well
  (`med-ingredient-level`, `med-clinical-drug`, `med-brand-level`).
- Securities: one share, or its listing on one exchange (`sec-isin-exchange`, `sec-listing`).

**Part and whole.** One thing contains the other.
- Places: a restaurant inside a hotel is not the hotel (`pla-inside`).
- Products: a case of 12 jars is not a case of 8, but the jar inside is the same
  (`prod-case-quantity`).
- Biology: a fragment is grouped with the full sequence (`bio-fragment`). Here the part does belong
  to the whole.

**Change over time.** The thing changed, or something else took its place.
- Organisations: a new name alone keeps the record. A successor gets a new one (`org-renamed`,
  `org-successor`).
- Places: a museum that moves next door keeps its identifier (`pla-moved-museum`).
- Biology: a cell line with a gene removed is a new cell line (`bio-cell-modified`).

### How to decide

**Priority.** One detail outweighs another.
- Products: offers with the same identifier are one product, whatever the title says
  (`prod-identifier-cluster`).
- Patents: a divided application stays with its parent, whatever priorities it names
  (`pat-division`).
- Companies: after a takeover, a name can pass to another entity. The code decides, not the name
  (`org-reverse-takeover`).

**Enough together (new).** No single detail decides, but a certain set does.
- Libraries: for a sparse record, ISBN, title and publisher, with at most one year of difference
  (`pub-oclc-sparse`).
- Nature observations: GBIF lists the sets that are enough, for example the same species, the same
  date and at most 200 metres between the places (`bio-observation-near`).

**In doubt (new).** The answer to give when the evidence is not enough.
- Libraries: use the existing record (`pub-oclc-doubt`).
- Music: use separate groups (`mus-doubt-group`).
- Wikidata: merge only if you are absolutely certain (`kb-certain`).

**Rule for a group (new).** The rule is about more than two records.
- Security flaws: if A equals B and B equals C, then A equals C (`vul-alias-chain`).
- Knowledge bases: a "close match" must not be passed on like this (`kb-close-match`).
- Companies: all offices in one foreign country count as one branch (`org-foreign-offices`).

**Needs a judgement (new).** The rule depends on a purpose or an importance that is not in the
records.
- Products: a new recipe counts only if the shopper is expected to notice (`prod-formula`).
- Datasets: the keeper decides which change is large (`pub-data-major`).
- Music: split a digital release only if the label meant to publish two (`mus-label-intent`).

## What is shared and what belongs to one task

**The kinds are shared.** None of them turned up in one field only. Must agree, may differ and level
appear in most fields.

**The details belong to the task.** Barcodes, salts, priority claims and mirror forms matter in one
or two fields. So a model could learn the kinds from many fields, but the detail has to come from
the user's rule. This is an idea to test, not a result.

<!-- table fields -->
| Field | Rules | Official | Guideline | Labels | Ours | Most common kinds |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| products | 24 | 15 | 2 | 4 | 3 | must agree, level, only under a condition |
| software | 16 | 12 | 0 | 4 | 0 | must agree, written differently, may differ |
| publications | 26 | 22 | 0 | 4 | 0 | may differ, level, tolerance |
| people | 10 | 5 | 0 | 2 | 3 | may differ, level, priority |
| companies | 10 | 9 | 0 | 0 | 1 | part and whole, change over time, only under a condition |
| places | 14 | 13 | 0 | 0 | 1 | change over time, must agree, tolerance |
| medicines | 13 | 13 | 0 | 0 | 0 | level, must agree, may differ |
| chemistry | 7 | 7 | 0 | 0 | 0 | level, may differ, written differently |
| biology | 11 | 11 | 0 | 0 | 0 | may differ, level, tolerance |
| music | 15 | 15 | 0 | 0 | 0 | must agree, may differ, only under a condition |
| securities | 3 | 3 | 0 | 0 | 0 | level, may differ, change over time |
| patents | 3 | 3 | 0 | 0 | 0 | rule for a group, must agree, level |
| security flaws | 6 | 6 | 0 | 0 | 0 | in doubt, must agree, needs a judgement |
| knowledge bases | 5 | 5 | 0 | 0 | 0 | part and whole, rule for a group, in doubt |
| web and contact data | 5 | 5 | 0 | 0 | 0 | written differently, only under a condition, must agree |
| vehicles | 2 | 1 | 0 | 0 | 1 | priority, level, may differ |
<!-- / -->

## Where sources contradict each other

Many of these are not mistakes. The sources serve different purposes. But a user who only writes
"the same book" or "the same medicine" does not say which one is meant.

| Question | One answer | The other answer |
|---|---|---|
| Hardback and paperback? | [ISBN](https://www.nb.no/content/uploads/2018/04/ISBN-International-Users-Manual-7th-edition_absolutely_final.pdf): two publications | [OCLC](https://www.oclc.org/bibformats/en/about/input.html): one record, if nothing else differs |
| Preprint and article? | [Crossref](https://www.crossref.org/documentation/principles-practices/best-practices/versioning/): two DOIs | [OpenAlex](https://help.openalex.org/data/locations.md): one work. [arXiv](https://info.arxiv.org/help/versions.html): versions of one article |
| Conference and journal version? | DBLP-ACM labels: different | DBLP-Scholar labels: mostly the same |
| Another colour of a tablet? | [US product numbers](https://www.ecfr.gov/current/title-21/section-207.35): new number | [FDA Orange Book](https://www.fda.gov/drugs/development-approval-process-drugs/orange-book-preface): can still be equivalent |
| Another colour of a garment? | [GS1](https://ref.gs1.org/standards/gtin-management/): another product | [Google Merchant](https://support.google.com/merchants/answer/6324507?hl=en): one group of variants |
| Translated text? | [LRM](https://repository.ifla.org/rest/api/core/bitstreams/7d23aa55-1f85-490f-b500-6170285585a6/content): same work | [MusicBrainz](https://musicbrainz.org/doc/Work), for songs: another work |
| Same protein sequence in two species? | [TrEMBL](https://rest.uniprot.org/help/redundancy): two records | UniParc, from the same organisation: one record |
| New name? | [ROR](https://ror.readme.io/docs/ror-data-structure): same organisation | [Overture](https://docs.overturemaps.org/gers/stability/): a renamed business may become a new place |
| Can matches be chained? | [OSV](https://ossf.github.io/osv-schema/): yes | [SKOS](https://www.w3.org/TR/skos-reference/) close match and [schema.org](https://schema.org/ProductGroup) variants: no |

The file marks <!-- conflicts -->36<!-- / --> pairs of rules that pull apart. The
[full list](#all-pairs-of-rules-that-pull-apart) is at the end.

**Against common sense**

- A new price printed on a bag of chips makes a new product for GS1 (`prod-price-printed`).
- The mail standard treats `Ida@` and `ida@` as different addresses (`web-mail-case`). Gmail ignores
  dots in its own addresses, but dots count at a company or school domain (`web-gmail-dots`).
- 2-hydroxypyridine and 2-pyridone have two names, but one standard chemical identifier
  (`chem-tautomer`).

### What the labels say

We counted labelled pairs where both records state a detail and the values differ. How many of them
are labelled as a match? We used training and validation pairs only, never a test split.

| Benchmark | Detail that differs | Labelled as a match |
|---|---|---:|
| DBLP-ACM | conference against journal | <!-- check DBLP-ACM: conference against journal -->0 of 31<!-- / --> |
| DBLP-Scholar | conference against journal | <!-- check DBLP-Scholar: conference against journal -->38 of 44<!-- / --> |
| DBLP-ACM | year | <!-- check DBLP-ACM: another year -->0 of 190<!-- / --> |
| DBLP-Scholar | year | <!-- check DBLP-Scholar: another year -->57 of 395<!-- / --> |
| Abt-Buy | colour | <!-- check Abt-Buy: another colour -->6 of 510<!-- / --> |
| Walmart-Amazon | colour | <!-- check Walmart-Amazon: another colour -->1 of 697<!-- / --> |
| Walmart-Amazon | storage capacity | <!-- check Walmart-Amazon: another capacity -->4 of 695<!-- / --> |
| Amazon-Google | version number | <!-- check Amazon-Google: another version number -->3 of 170<!-- / --> |

- **Product labels are fairly strict** about colour, capacity and version. The few exceptions can be
  label errors, errors of our word search, or one amount in two units.
- **Person labels are loose.** In the true matches of FEBRL, the first name is less than half alike in
  <!-- check FEBRL people: first name -->49 of 326<!-- / --> pairs and the surname in
  <!-- check FEBRL people: surname -->40 of 330<!-- / -->. FEBRL is artificial: a program added the errors. So
  it shows typing errors, not how people really change their names.
- **Read the numbers with care.** A simple word search finds the details. Nobody read the pairs. The
  conference and journal rows rest on few pairs.

## What can be tested with changed pairs

Take a record, change one detail, and the rule itself gives the right answer. No person and no other
model has to label the pair. This is our own judgement for each rule:

- **Testable: <!-- test yes -->143<!-- / --> rules.** The change can be made in the text of the record.
- **Testable with facts from outside: <!-- test facts -->11<!-- / --> rules.** We need a list that says,
  for example, which pen name belongs to whom.
- **Not testable this way: <!-- test no -->16<!-- / --> rules.** "In doubt" and "needs a judgement" have
  no answer that follows from the change. For these we need people, or we only check if the model
  answers "cannot tell" when the rule asks for it.

One limit applies to all changed pairs: they show whether a model follows a rule, not whether it
copes with real, messy records.

## Proposed order of tests

| Step | Kind | Why at this point |
|---:|---|---|
| 1 | Level | Common, not tested yet, and one pair gets opposite answers at two levels |
| 2 | Only under a condition | Needs two facts at once: does the condition hold, and does the detail differ? |
| 3 | Missing value | Easy to build: delete a detail. Then ask for "ignore it" and for "do not match" |
| 4 | Tolerance and written differently | Easy to build, but code can often do this better than a model |
| 5 | Priority and enough together | Needs several details that disagree |
| 6 | Part and whole, change over time | The records must say what happened, or we need outside facts |
| 7 | Rule for a group | Belongs to the clustering step, not to a model that sees one pair |

**How to run step 1.** Use the same pair with two rules, for example "same work" and "same edition".
Write each rule in two ways: only the name of the level, and the full list of details that count.
- If only the list works, langres should turn level names into lists.
- If neither works, training is needed.
- Include invented level names with a definition. Then the model cannot rely on what it remembers
  about books or medicines.

**Compare every step with the simple way**: ask one question per detail and apply the rule in code.
That way already helps, so a trained model has to beat it.

## Ready-made definitions for users

These look useful as a first set. This is a proposal.

| Field | Choices |
|---|---|
| Products | item as sold; product with all colours and sizes |
| Publications | work with all versions; one published version |
| Medicines | ingredient; ingredient, strength and form; branded product; package |
| Music | work; recording; album with all editions; single release |
| Companies | legal entity; legal entity with its foreign branches apart |
| Places | the business; the address or unit; the building |

## Open questions

1. Should langres ask for the level before matching starts? The sources suggest that it is the first
   question.
2. Should "in doubt" be a setting with three values: same, different, ask a person?
3. Do we change our publication rule for DBLP-Scholar, or report results for both rules? Choosing the
   rule after looking at the labels helps the score. We would have to say so.
4. Rules for a group cannot be followed by a model that sees one pair. Do they belong in the
   clusterer?
5. Do users really write such rules? We collected rules from standards. We asked no user.

## Limits

- One author, Claude, chose the sources, wrote the rules and assigned the kinds. Nobody has checked
  them independently.
- We opened every web source that the file cites, <!-- sources -->61<!-- / --> pages in total. A script
  looked for a short phrase from each cited page in our saved copy and found all of them. We then read
  60 of these rules again beside the text, 26 of them drawn at random. We corrected three rules
  and added a caution to two others.
- A plain sentence is shorter than its source. Check the source before you rely on a detail.
- Some sources are not the newest or not the official one. The UK medicines policy is from 2016. The
  page about ISIN is not from an official body. We read the US rules and standards as they were online
  in December 2026.
- We could not open, and therefore do not cite: Discogs, ORCID, the NHS patient matching rules,
  FamilySearch, EIDR for films, PubChem and the FIGI allocation rules.
- WDC Products, GeoER and DBLP-Scholar describe how they were labelled, but we found no written rule
  for hard cases in their papers.

## All pairs of rules that pull apart

Some of these contradict each other directly. Others answer the question at another level or for
another purpose.

<!-- table conflicts -->
| One rule | Another rule |
| --- | --- |
| Each style, colour and size of a garment is a product of its own. (`prod-size-colour-style`) | Items that differ only in details such as colour, size or memory are variants of one product. (`prod-variant-group`) |
| A price printed on the package makes another product, a price on a sticker does not. (`prod-price-printed`) | Another cover design or price does not make another publication. (`pub-isbn-cover-price`) |
| Adding or removing a certification mark such as organic or kosher makes another product. (`prod-certificate`) | If only one offer states a detail such as the colour, do not count it as a difference. (`prod-one-side-silent`) |
| Another colour is another product. (`prod-colour-labels`) | Items that differ only in details such as colour, size or memory are variants of one product. (`prod-variant-group`) |
| Two versions that differ only in the build information after the plus sign rank the same. (`soft-build-metadata`) | If you ask for a version with a local label, the label has to be the same. (`soft-local-version`) |
| Hardback, paperback, PDF and EPUB of one book are different publications. (`pub-isbn-format`) | Hardback and paperback share one catalogue record if everything else agrees. (`pub-oclc-binding`) |
| Hardback, paperback, PDF and EPUB of one book are different publications. (`pub-isbn-format`) | The printed and the online edition of a journal are one journal under the linking number. (`pub-issn-l`) |
| Submitted, accepted, conference and journal versions of a paper are versions of one article. (`pub-arxiv-versions`) | A preprint and the published article are different publications. (`pub-preprint-crossref`) |
| Submitted, accepted, conference and journal versions of a paper are versions of one article. (`pub-arxiv-versions`) | Each version of a preprint is a publication of its own. (`pub-preprint-version`) |
| Submitted, accepted, conference and journal versions of a paper are versions of one article. (`pub-arxiv-versions`) | The conference and the journal version of a paper are different publications. (`pub-dblp-acm`) |
| The preprint, the journal article and the copy in a repository are one work. (`pub-openalex-work`) | A preprint and the published article are different publications. (`pub-preprint-crossref`) |
| The conference and the journal version of a paper are different publications. (`pub-dblp-acm`) | The conference and the journal version of a paper are the same publication. (`pub-dblp-scholar`) |
| A year that is one off is sometimes still the same publication. (`pub-year-off`) | Another year is another publication. (`pub-year-strict`) |
| A person is one human being, whatever names they use. (`per-one-human`) | Names that one person uses for different kinds of books can be separate identities. (`per-pen-name`) |
| The same name with day and month swapped can be two people, so do not join the records on that alone. (`per-date-swapped`) | A typo or swapped digits in one detail are fine if most other details agree. (`per-typos`) |
| An organisation that only changes its name stays the same organisation. (`org-renamed`) | A business that changes its name without any other continuity may count as a new place. (`pla-rebrand-overture`) |
| Two building outlines are the same building if they overlap by more than half. (`pla-building-overlap`) | A museum that moves to the building next door is the same place, and the building stays the same building. (`pla-moved-museum`) |
| A business that changes its name without any other continuity may count as a new place. (`pla-rebrand-overture`) | A place that changes some of its properties on the same spot stays the same entry. (`pla-renamed-osm`) |
| A tablet in another colour or shape needs a new product number. (`med-colour-ndc`) | Medicines can replace each other although shape, colour, flavour or package differ. (`med-equivalent-colour`) |
| Another salt of the same active substance is an alternative, not an equivalent. (`med-salt`) | Different salts share one base ingredient. (`med-salt-ingredient`) |
| With the same atoms and bonds, salts, isotopes and mirror forms can be linked if the user wants that. (`chem-skeleton`) | Mirror forms of a molecule are different compounds. (`chem-stereo`) |
| Salts and hydrates of a compound belong to the family of the parent compound. (`chem-family`) | Another salt of the same active substance is an alternative, not an equivalent. (`med-salt`) |
| Identical full-length sequences are one record only if they come from the same species. (`bio-identical`) | Identical sequences are one record, whatever the species. (`bio-uniparc`) |
| All proteins made from one gene in one species are one record, even if their sequences differ. (`bio-gene-product`) | Identical full-length sequences are one record only if they come from the same species. (`bio-identical`) |
| A fragment of a sequence belongs to the full sequence. (`bio-fragment`) | Identical sequences are one record, whatever the species. (`bio-uniparc`) |
| A song with translated lyrics is another work. (`mus-translated-work`) | A translation is another expression of the same work. (`pub-translation-expression`) |
| On physical media, any difference in the artwork makes another release. (`mus-artwork`) | Another cover design or price does not make another publication. (`pub-isbn-cover-price`) |
| The same digital album in two online shops or in two file formats is one release. (`mus-digital-store`) | Hardback, paperback, PDF and EPUB of one book are different publications. (`pub-isbn-format`) |
| In doubt, keep the releases in separate groups. (`mus-doubt-group`) | In doubt, use the existing record. (`pub-oclc-doubt`) |
| A share that is traded on several exchanges is one security. (`sec-isin-exchange`) | The same security on another exchange can be a listing of its own. (`sec-listing`) |
| Patent documents are related if a chain of shared priority claims connects them. (`pat-extended`) | Patent documents with exactly the same priority claims cover one invention. (`pat-simple`) |
| One flaw in code that several products share is one flaw. (`vul-shared-code`) | A notice about a library flaw in a Linux package is related to the library entry, not the same. (`vul-upstream`) |
| If it is unclear whether two products share the faulty code, treat the flaws as different. (`vul-doubt-code`) | If it is unclear whether two problems can be fixed separately, treat them as one. (`vul-doubt-fix`) |
| Only merge two entries if you are absolutely sure that they are about the same thing. (`kb-certain`) | In doubt, use the existing record. (`pub-oclc-doubt`) |
| A close match must not be passed on: A close to B and B close to C does not make A close to C. (`kb-close-match`) | If A is the same flaw as B, and B the same as C, then A is the same as C. (`vul-alias-chain`) |
| If B is a variant of A and C a variant of B, that does not make C a variant of A. (`kb-variant-chain`) | If A is the same flaw as B, and B the same as C, then A is the same as C. (`vul-alias-chain`) |
<!-- / -->
