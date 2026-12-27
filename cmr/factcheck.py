"""Numeric and citation fidelity of a report.

numeric_fidelity is the share of numbers in impression/findings that match an Agent 2 measurement
(within `tol`) or appear verbatim in a passage cited in the same sentence; citation_fidelity is
the share of citations whose chunk_id is in the index. Not counted as numbers: the subject_id,
valid [P#] markers, locators ("p. 3627", "Table 3", "Class I"), list ordinals and years.
Uncited guideline cut-points are unsupported (the prompt prints none). recommended_actions are
not scanned: they quote drug doses and trial thresholds from the guidelines.
"""

from __future__ import annotations

import logging
import re

from .types import Chunk, Fidelity, Measurements, Report

log = logging.getLogger("cmr.factcheck")

# A leading minus is a sign only when not glued to a word or digit: "-3.0%" is -3.0, but "41-49"
# is 41 and 49. A digit glued to a letter is part of a name or unit, not a value: "mL/m2",
# "T1 mapping", "SGLT2", "HbA1c".
_NUMBER = re.compile(r"(?:(?<![\w.])-)?(?<![A-Za-z])\d+(?:\.\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3})")
_LOCATOR = re.compile(
    r"\b(?:pp?\.|pages?|sections?|tables?|figures?|chapters?|class|level)\s*[\w.]*\d[\w.\-]*",
    re.I,
)
_ORDINAL = re.compile(r"(?m)^\s*\d+[.)]\s+")  # "1. Consider ..." list markers
_YEAR = re.compile(r"^(19|20)\d{2}$")

# Citation markers: [P2], [P1, P3], [P1][P3]. A marker belongs to the sentence before it.
LABEL = re.compile(r"^P\d+$")
_BRACKET = re.compile(r"\s*\[([^\[\]]{1,60})\]")
_SENT = re.compile(r"(?<=[.;!?])\s+|\n+")  # '28.6' survives: a decimal point has no space after it
_ABBREV = re.compile(r"\b(?:pp?|e\.g|i\.e|vs|cf|fig|approx|et al|ref|no)\.(?=\s)", re.I)  # not a sentence end


def bracket_labels(inner: str) -> list[str]:
    """Tokens of one bracketed span: "P1, P3" gives ["P1", "P3"], "ESC 2021" gives ["ESC", "2021"]."""
    return [t for t in re.split(r"[\s,;]+", inner.strip()) if t]


def sentences(text: str) -> list[tuple[str, list[str]]]:
    """(sentence without markers, the bracket tokens that end it), in order.

    Models put a marker on either side of the full stop ("...reduced [P1]." and "...reduced.
    [P1]"), so a marker that starts a sentence belongs to the one before.
    """
    out: list[tuple[str, list[str]]] = []
    text = _ORDINAL.sub("", text or "")  # list numbering is layout, and "1." would end a sentence
    text = _ABBREV.sub(lambda mt: mt.group(0)[:-1] + "\x00", text)  # "p. 14" is one sentence
    for part in (p.replace("\x00", ".") for p in _SENT.split(text)):
        lead = re.match(r"(?:\s*\[[^\[\]]{1,60}\])+", part)
        if lead and out:
            out[-1][1].extend(t for mt in _BRACKET.finditer(lead.group(0)) for t in bracket_labels(mt.group(1)))
            part = part[lead.end():]
        toks = [t for mt in _BRACKET.finditer(part) for t in bracket_labels(mt.group(1))]
        clean = " ".join(_BRACKET.sub("", part).split())
        if clean:
            out.append((clean, toks))
        elif toks and out:
            out[-1][1].extend(toks)
    return out


def strip_markers(text: str) -> str:
    """The prose without its citation brackets, line breaks kept."""
    return "\n".join(" ".join(s for s, _ in sentences(line)) for line in (text or "").split("\n")).strip()


def _verbatim(tok: str, text: str, version: int = 1) -> bool:
    """Whether the numeral appears in the passage, bounded so 40 does not match 1940; "40.0"
    matches "40". Checker versions 1 and 2 miss a number that ends a sentence ("68-158.");
    version 3 finds it."""
    forms = {tok, f"{float(tok):g}"}
    end = r"(?!\.?\d)" if version >= 3 else r"(?![\d.])"
    return any(re.search(rf"(?<![\d.]){re.escape(f)}{end}", text) for f in forms)


def _scrub(text: str, m: Measurements) -> str:
    """Remove everything that is digits-but-not-a-claim."""
    text = _THOUSANDS.sub("", text).replace("\u2212", "-")  # unicode minus to ASCII
    # Whole tokens only: M&Ms-2 ids are bare numbers, and deleting the substring "115" would turn
    # "mass 115.8 g" into ".8". A sentence-final full stop may follow the id.
    text = re.sub(rf"(?<![\w.]){re.escape(m.subject_id)}(?!\w|\.\d)", " ", text, flags=re.I)
    text = _ORDINAL.sub(" ", text)
    return _LOCATOR.sub(" ", text)


def unsupported_numbers(
    pairs: list[tuple[str, list[str]]],
    m: Measurements,
    passages: dict[str, Chunk],
    tol: float = 0.5,
    version: int = 1,
) -> tuple[int, list[float]]:
    """(numbers counted, numbers with no provenance) over (sentence, citation keys) pairs.

    `passages` maps a citation key ([P#] label for a draft, chunk_id for a stored report) to its
    chunk. A key that is not in it is not a citation: its text is checked like the sentence's.

    The single definition of invariant 2, shared by guardrails.violations (which refuses a
    report) and check() (which scores one).
    """
    facts = list(m.numeric_facts().values())
    counted = 0
    unsupported: list[float] = []
    for sentence, keys in pairs:
        cited = " ".join(passages[k].text for k in keys if k in passages)
        text = _scrub(" ".join([sentence, *(k for k in keys if k not in passages)]), m)
        for tok in _NUMBER.findall(text):
            if _YEAR.match(tok):  # a reference year is not a measurement
                continue
            val = float(tok)
            counted += 1
            if any(abs(val - f) <= tol for f in facts):
                continue
            if cited and _verbatim(tok, cited, version):  # quoted from a passage cited right there
                continue
            unsupported.append(val)
    return counted, unsupported


def report_pairs(report: Report) -> list[tuple[str, list[str]]]:
    """(sentence, cited chunk_ids) of a stored report. Its markers are gone, so a sentence's
    citations are those whose `supports` is that sentence (see report.resolve)."""
    by_sentence: dict[str, list[str]] = {}
    for c in report.citations:
        by_sentence.setdefault(c.supports, []).append(c.chunk_id)
    return [(s, by_sentence.get(s, [])) for x in (report.findings, report.impression) for s, _ in sentences(x)]


def check(
    report: Report,
    m: Measurements,
    index: dict[str, Chunk],
    tol: float = 0.5,
    version: int = 1,
) -> Fidelity:
    """Fidelity of one report against the measurements that produced it and the chunk index."""
    resolved = [c for c in report.citations if c.chunk_id in index]
    dangling = [c.chunk_id for c in report.citations if c.chunk_id not in index]
    counted, unsupported = unsupported_numbers(report_pairs(report), m, index, tol, version)

    # No numbers: vacuously 1.0, and n_numbers=0 says so.
    numeric = 1.0 if counted == 0 else 1.0 - len(unsupported) / counted
    # No citations: nothing is grounded, so 0.0 (this shows the gap in the H1 retriever: none ablation).
    citation = len(resolved) / len(report.citations) if report.citations else 0.0

    if unsupported or dangling:
        log.warning(
            "%s: %d unsupported number(s) %s, %d dangling citation(s) %s",
            report.subject_id,
            len(unsupported),
            unsupported,
            len(dangling),
            dangling,
        )

    return Fidelity(
        numeric_fidelity=numeric,
        citation_fidelity=citation,
        n_numbers=counted,
        n_citations=len(report.citations),
        unsupported_numbers=unsupported,
        dangling_citations=dangling,
    )
