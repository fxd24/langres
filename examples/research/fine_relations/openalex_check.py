"""Do OpenAlex's groupings agree with the preprint links that publishers declare in Crossref?

python openalex_check.py [N]     (free public interfaces, no key, about one minute, N up to 100)

Takes a random sample of preprints that name their published article in Crossref, and looks up both
DOIs in OpenAlex. Prints counts and no records. The sample is new in every run.
"""

from __future__ import annotations

import collections
import difflib
import json
import re
import sys
import time
import urllib.parse
import urllib.request
from typing import Any

CROSSREF = "https://api.crossref.org/works?"
OPENALEX = "https://api.openalex.org/works?per-page=100&select=id,doi,locations&filter=doi:"


def get(url: str) -> Any:
    for wait in (4, 8, 0):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "research-script/1.0"})
            with urllib.request.urlopen(request, timeout=50) as answer:
                return json.load(answer)
        except OSError:
            if not wait:
                raise
            time.sleep(wait)
    raise AssertionError


def parts(items: list[str], size: int) -> list[list[str]]:
    return [items[i : i + size] for i in range(0, len(items), size)]


def main() -> None:
    size = int(sys.argv[1]) if sys.argv[1:] else 100
    pairs = []
    sample = get(f"{CROSSREF}sample={size}&filter=relation.type:is-preprint-of")
    for work in sample["message"]["items"]:
        links = [x["id"] for x in work["relation"]["is-preprint-of"] if x["id-type"] == "doi"]
        if links:
            article = links[0].lower().removeprefix("https://doi.org/")
            pairs.append((work["DOI"].lower(), article))
    dois = [doi for pair in pairs for doi in pair]
    titles: dict[str, str] = {}
    for part in parts(dois, 20):
        time.sleep(1.5)  # Crossref refuses faster callers
        names = ",".join("doi:" + urllib.parse.quote(d, safe="") for d in part)
        for work in get(f"{CROSSREF}rows=40&filter={names}")["message"]["items"]:
            title = (work.get("title") or [""])[0].lower()
            titles[work["DOI"].lower()] = re.sub(r"\W+", " ", title).strip()
    works = {}
    for part in parts(dois, 40):
        for work in get(OPENALEX + urllib.parse.quote("|".join(part), safe="|/."))["results"]:
            works[work["doi"].lower().removeprefix("https://doi.org/")] = work
    counts: collections.Counter[str] = collections.Counter()
    for preprint, article in pairs:
        if preprint in titles and article in titles:
            alike = difflib.SequenceMatcher(None, titles[preprint], titles[article]).ratio()
            counts[
                "title: " + ("same" if alike == 1 else "above 0.8" if alike > 0.8 else "other")
            ] += 1
        one, two = works.get(preprint), works.get(article)
        if one and two:
            counts["merged" if one["id"] == two["id"] else "two separate works"] += 1
        elif one or two:
            # After a merge one DOI is the DOI of the work; the other one is among its locations.
            other, work = (article, one) if one else (preprint, two)
            found = other in json.dumps(work["locations"]).lower()  # type: ignore[index]
            counts["merged" if found else "only one of the two found"] += 1
        else:
            counts["none of the two found"] += 1
    print(len(pairs), "declared pairs", dict(sorted(counts.items())))


if __name__ == "__main__":
    main()
