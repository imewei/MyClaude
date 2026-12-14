"""Topic matching and read-budget ranking for daily-research-journal (stdlib only)."""

from __future__ import annotations

import random
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

DASHES = dict.fromkeys(map(ord, "‐‑‒–—−"), "-")
SPELLING = {
    "ageing": "aging",
    "generalised": "generalized",
    "modelling": "modeling",
    "behaviour": "behavior",
}
# A weak match needs context before it qualifies an article: short acronyms collide with
# other fields (GLE, MCT, UQ) and the inference topics appear in every discipline.
GENERIC_GROUPS = {"inference"}
CLASSES = ("strong", "uncertain", "search", "explore")


def nfkc(text: str) -> str:
    """Compatibility-normalise and unify dashes, keeping case (for acronyms)."""
    return unicodedata.normalize("NFKC", text).translate(DASHES)


def fold(text: str) -> str:
    """Matching copy of a text: lower case, hyphens as spaces, one spelling."""
    words = re.sub(r"[-/]", " ", nfkc(text)).casefold().split()
    return " ".join(SPELLING.get(w, w) for w in words)


def is_acronym(alias: str) -> bool:
    a = nfkc(alias)
    return (
        " " not in a
        and len(a) <= 6
        and (sum(c.isupper() for c in a) >= 2 or bool(re.fullmatch(r"[A-Z]\d", a)))
    )


@dataclass(frozen=True)
class Topic:
    id: str
    group: str
    canonical: str
    phrases: tuple[
        tuple[re.Pattern[str], bool, bool], ...
    ]  # (pattern, on the case-kept text, weak)


def _phrases(canonical: str, aliases: str) -> list[str]:
    out: list[str] = []
    for part in canonical.split(" / "):
        for inner in re.findall(r"\(([^)]*)\)", part):
            out += inner.split(",")
        out.append(re.sub(r"\([^)]*\)", " ", part))
    out += aliases.split(";")
    return [p.strip() for p in out if p.strip()]


def load_topics(path: Path) -> list[Topic]:
    topics = []
    for line in path.read_text(encoding="utf-8").splitlines()[1:]:
        if not line.strip():
            continue
        tid, group, canonical, aliases = line.split("\t")
        pats = []
        for phrase in dict.fromkeys(_phrases(canonical, aliases)):
            if is_acronym(phrase):
                a = nfkc(phrase)
                pats.append(
                    (
                        re.compile(rf"(?<![A-Za-z0-9]){re.escape(a)}(?![A-Za-z0-9])"),
                        True,
                        len(a) <= 3,
                    )
                )
            else:
                parts = fold(phrase).split()
                if (
                    len(parts[-1]) > 3
                    and parts[-1].endswith("s")
                    and not parts[-1].endswith("ss")
                ):
                    parts[-1] = parts[-1][
                        :-1
                    ]  # "polymer networks" also finds "polymer network"
                words = r"\s+".join(re.escape(w) for w in parts)
                pats.append(
                    (
                        re.compile(rf"(?<![a-z0-9]){words}(?:s|es)?(?![a-z0-9])"),
                        False,
                        group in GENERIC_GROUPS,
                    )
                )
        topics.append(Topic(tid, group, canonical, tuple(pats)))
    return topics


def match(topics: list[Topic], text: str) -> dict[str, str]:
    """Topic id -> "strong" or "weak" for every topic found in the text."""
    kept, folded = nfkc(text), fold(text)
    found: dict[str, str] = {}
    for t in topics:
        for pat, on_kept, weak in t.phrases:
            if pat.search(kept if on_kept else folded):
                if not weak:
                    found[t.id] = "strong"
                    break
                found[t.id] = "weak"
    return found


def score(
    topics: list[Topic], title: dict[str, str], body: dict[str, str], tier: str
) -> float:
    """Relevance score: title matches count most, plus the concept-with-material/method pairing."""
    s = sum(3.0 if v == "strong" else 1.0 for v in title.values())
    s += sum(1.5 if v == "strong" else 0.5 for k, v in body.items() if k not in title)
    groups = {t.group for t in topics if t.id in title or t.id in body}
    if ("core" in groups and groups & {"material", "methods"}) or {
        "methods",
        "dynamics",
    } <= groups:
        s += 2.0
    return s + (1.0 if tier == "A" else 0.0)


def classify(
    title: dict[str, str], body: dict[str, str], tier: str, from_search: bool
) -> str | None:
    """Candidate class, or None when the article does not qualify on what is known so far."""
    both = {**body, **title}
    if "strong" in both.values():
        return "strong"
    if from_search:
        return "search"
    if both and tier == "A":
        return "uncertain"
    return None


def allocate(
    pool: dict[str, list[str]], budget: int, shares: dict[str, float], seed: int
) -> list[str]:
    """Pick which candidates to read. pool: class -> keys, best first ("explore" is sampled).

    Unused share flows to the next class in order, so the budget is spent when work exists.
    """
    order = {c: list(pool.get(c, [])) for c in CLASSES}
    random.Random(seed).shuffle(order["explore"])
    picked: list[str] = []
    spare = 0
    for c in CLASSES:
        n = int(budget * shares.get(c, 0.0)) + spare
        take = order[c][:n]
        spare = n - len(take)
        picked += take
        order[c] = order[c][len(take) :]
    for c in CLASSES[
        :3
    ]:  # rounding leftovers go to matched candidates, never to more sampling
        room = budget - len(picked)
        picked += order[c][:room] if room > 0 else []
    return picked[:budget]
