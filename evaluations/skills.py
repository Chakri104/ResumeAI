# SPDX-License-Identifier: AGPL-3.0-or-later
# Copyright (C) 2026 the ResumeAI author
"""Map free-text skill names from Claude to the dataset's canonical labels.

Claude may say "Automated testing (pytest)", "Postgres" or "Git and version control".
Exact string comparison would count these as wrong, so each predicted name is matched
against the alias list of every canonical label (whole words, after the same
normalisation the evidence checks use).

Rules (deterministic, documented in the README):
1. Prefer labels of the current case; fall back to all dataset labels.
2. One name may map to several labels ("Git and automated testing" -> Git, Automated testing).
3. A shorter alias inside a longer matched alias is ignored ("aws" inside "aws certification").
4. A name that maps to nothing is "unlabelled": reported for human review, not scored.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping

from evidence import normalize_text


def _alias_spans(alias: str, text: str) -> list[tuple[int, int]]:
    pattern = r"(?<![a-z0-9])" + re.escape(alias) + r"(?![a-z0-9])"
    return [m.span() for m in re.finditer(pattern, text)]


def canonical_labels(
    name: str, aliases: Mapping[str, Iterable[str]], prefer: Iterable[str] = ()
) -> frozenset[str]:
    """Canonical labels that `name` refers to (empty when none)."""
    text = normalize_text(name)
    preferred = [label for label in prefer if label in aliases]
    for candidates in (preferred, list(aliases)):
        hits: list[tuple[int, int, str]] = []
        for label in candidates:
            for alias in {label.casefold(), *aliases[label]}:
                hits += [(start, end, label) for start, end in _alias_spans(normalize_text(alias), text)]
        # Drop hits strictly inside a longer hit for a different label.
        kept = {
            label for start, end, label in hits
            if not any(s <= start and end <= e and (e - s) > (end - start) and other != label
                       for s, e, other in hits)
        }
        if kept:
            return frozenset(kept)
    return frozenset()


def canonical_set(
    names: Iterable[str], aliases: Mapping[str, Iterable[str]], prefer: Iterable[str] = ()
) -> tuple[frozenset[str], tuple[str, ...]]:
    """(canonical labels, unlabelled names) for a list of predicted skill names."""
    prefer = tuple(prefer)
    labels: set[str] = set()
    unlabelled: list[str] = []
    for name in names:
        found = canonical_labels(name, aliases, prefer)
        if found:
            labels |= found
        else:
            unlabelled.append(name)
    return frozenset(labels), tuple(unlabelled)
