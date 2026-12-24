"""Check the catalogue of equivalence rules and write its counts into the document.

``rules.jsonl`` holds one rule per line. The document is
``docs/research/20261224_equivalence_rules.md``. Every count and table in it stands between
``<!-- name -->`` and ``<!-- / -->`` and comes from here, so none is typed by hand.

The examples were made up by Claude to explain the rules. **Do not use their answers as
training labels.**

Usage: ``python examples/research/equivalence_rules/rules.py`` checks the rules and that the
document is up to date; with ``write`` it updates the document.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

HERE = Path(__file__).parent
ROOT = HERE.parents[2]
DOCUMENT = ROOT / "docs" / "research" / "20261224_equivalence_rules.md"

#: kind -> name in the document
KINDS = {
    "must_agree": "Must agree",
    "may_differ": "May differ",
    "condition": "Only under a condition",
    "same_value": "Written differently",
    "tolerance": "Tolerance",
    "missing": "Missing value",
    "level": "Level",
    "part_whole": "Part and whole",
    "change_over_time": "Change over time",
    "priority": "Priority",
    "enough_together": "Enough together",
    "in_doubt": "In doubt",
    "group": "Rule for a group",
    "judgement": "Needs a judgement",
}
Kind = Literal[
    "must_agree",
    "may_differ",
    "condition",
    "same_value",
    "tolerance",
    "missing",
    "level",
    "part_whole",
    "change_over_time",
    "priority",
    "enough_together",
    "in_doubt",
    "group",
    "judgement",
]


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Example(Strict):
    a: str = Field(min_length=1)
    b: str = Field(min_length=1)
    answer: Literal["same", "different", "cannot tell"]
    use: Literal["illustration only, written by Claude, not a training label"]


class Rule(Strict):
    id: str = Field(pattern=r"^[a-z0-9]+(-[a-z0-9]+)+$")
    field: str
    task: str
    rule: str = Field(pattern=r"\.$", description="one sentence, as a user would write it")
    kinds: list[Kind] = Field(min_length=1)
    detail: str
    effect: Literal["makes different", "may differ", "makes same", "depends"]
    conditions: str
    example: Example
    source: str | None = Field(description="URL, repository file, or None for our own idea")
    where: str = Field(description="the place in the source")
    source_phrase: str | None = Field(description="a few words of the source, to find it again")
    evidence: Literal[
        "official definition", "labelling guideline", "seen in labels", "our proposal"
    ]
    constructed_test: Literal["yes", "with facts", "no"] = Field(
        description="can a pair with a known answer be made by changing a record?"
    )
    conflicts_with: list[str]


def load() -> list[Rule]:
    lines = (HERE / "rules.jsonl").read_text(encoding="utf-8").splitlines()
    rules = [Rule.model_validate_json(line) for line in lines]
    by_id = {r.id: r for r in rules}
    problems = [f"{i}: used twice" for i, n in Counter(r.id for r in rules).items() if n > 1]
    for r in rules:
        if len(set(r.kinds)) != len(r.kinds):
            problems.append(f"{r.id}: a kind is listed twice")
        if r.effect == "makes different" and r.example.answer == "same":
            problems.append(f"{r.id}: the example contradicts the rule")
        if r.effect in ("may differ", "makes same") and r.example.answer == "different":
            problems.append(f"{r.id}: the example contradicts the rule")
        external = r.source is not None and r.source.startswith("https://")
        if r.evidence in ("official definition", "labelling guideline"):
            if not external or not r.source_phrase:
                problems.append(f"{r.id}: needs a web source and a phrase from it")
        elif external:
            problems.append(f"{r.id}: has a web source, but is not marked so")
        if r.evidence == "seen in labels" and r.source is None:
            problems.append(f"{r.id}: needs a repository file")
        if r.source and not external and not (ROOT / r.source).exists():
            problems.append(f"{r.id}: {r.source} does not exist")
        for other in r.conflicts_with:
            if other not in by_id or r.id not in by_id[other].conflicts_with:
                problems.append(f"{r.id}: conflict with {other} is not stated on both sides")
    if problems:
        raise SystemExit("\n".join(problems))
    return rules


def table(head: Iterable[str], rows: Iterable[Iterable[object]]) -> str:
    head = list(head)
    lines = [head, ["---", *["---:"] * (len(head) - 1)], *rows]
    return "\n" + "\n".join("| " + " | ".join(map(str, line)) + " |" for line in lines) + "\n"


def blocks(rules: list[Rule]) -> dict[str, str]:
    """Everything in the document that is counted, by name."""
    checks = json.loads((HERE / "label_checks.json").read_text())
    fields = list(dict.fromkeys(r.field for r in rules))
    kinds = Counter(k for r in rules for k in r.kinds)
    spread = {k: {r.field for r in rules if k in r.kinds} for k in KINDS}
    evidence = Counter(r.evidence for r in rules)
    tests = Counter(r.constructed_test for r in rules)
    conflicts = {tuple(sorted((r.id, o))) for r in rules for o in r.conflicts_with}
    out: dict[str, object] = {
        "rules": len(rules),
        "fields": len(fields),
        "kinds": len(KINDS),
        "sources": len({r.source for r in rules if r.source and r.source.startswith("https://")}),
        "conflicts": len(conflicts),
        "several kinds": sum(len(r.kinds) > 1 for r in rules),
        "test yes": tests["yes"],
        "test facts": tests["with facts"],
        "test no": tests["no"],
    }
    out |= {f"evidence {name}": n for name, n in evidence.items()}
    out |= {f"kind {k}": kinds[k] for k in KINDS}
    for name, row in checks.items():
        if "differ_and_labelled_match" in row:
            out[f"check {name}"] = f"{row['differ_and_labelled_match']} of {row['differ']}"
        else:
            out[f"check {name}"] = f"{row['differ']} of {row['both_state_it']}"
    out["table kinds"] = table(
        ["Kind", "Rules", "Fields", "Testable", "With facts", "Not testable"],
        [
            [
                KINDS[k],
                n,
                len(spread[k]),
                *(
                    sum(k in r.kinds and r.constructed_test == t for r in rules)
                    for t in ("yes", "with facts", "no")
                ),
            ]
            for k, n in kinds.most_common()
        ],
    )
    out["table fields"] = table(
        ["Field", "Rules", "Official", "Guideline", "Labels", "Ours", "Most common kinds"],
        [
            [
                f,
                sum(r.field == f for r in rules),
                *(
                    sum(r.field == f and r.evidence == e for r in rules)
                    for e in (
                        "official definition",
                        "labelling guideline",
                        "seen in labels",
                        "our proposal",
                    )
                ),
                ", ".join(
                    KINDS[k].lower()
                    for k, _ in Counter(
                        k for r in rules if r.field == f for k in r.kinds
                    ).most_common(3)
                ),
            ]
            for f in fields
        ],
    )
    by_id = {r.id: r for r in rules}
    order = list(by_id)
    out["table conflicts"] = table(
        ["One rule", "Another rule"],
        [
            [f"{by_id[a].rule} (`{a}`)", f"{by_id[b].rule} (`{b}`)"]
            for a, b in sorted(conflicts, key=lambda c: (order.index(c[0]), order.index(c[1])))
        ],
    ).replace("---:", "---")
    return {k: str(v) for k, v in out.items()}


def fill(text: str, values: dict[str, str]) -> str:
    def put(m: re.Match[str]) -> str:
        if m[1] not in values:
            raise SystemExit(f"the document asks for an unknown block: {m[1]}")
        return f"<!-- {m[1]} -->{values[m[1]]}<!-- / -->"

    return re.sub(r"<!-- ([^/>]+?) -->.*?<!-- / -->", put, text, flags=re.DOTALL)


def main() -> None:
    values = blocks(load())
    text = DOCUMENT.read_text(encoding="utf-8")
    new = fill(text, values)
    if sys.argv[1:] == ["write"]:
        DOCUMENT.write_text(new, encoding="utf-8")
    elif new != text:
        raise SystemExit(f"{DOCUMENT.name} is out of date: run this script with 'write'")
    print(
        f"{values['rules']} rules, {values['fields']} fields, {values['conflicts']} conflicts: ok"
    )


if __name__ == "__main__":
    main()
