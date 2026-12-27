"""Mechanical checks on a drafted report, with a bounded repair-then-refuse loop.

Invariants (a report that still violates one after `max_repairs` regenerations is not emitted;
as a last step, fabricated citation markers are first deleted from the prose):
  1. Every citation resolves: each [P#] marker names a passage printed in the prompt. Other
     bracketed citations (an invented label, a hex id, "[ESC 2021]") are fabricated.
  2. Every number in impression/findings matches an Agent 2 measurement within tolerance, or
     appears verbatim in a passage cited in the same sentence.
  3. The LVEF category and the words for size, mass, wall thickness and function, in the
     structured field and in the prose, agree with those Agent 2 computed.
  4. No claims about data the system never saw (it sees only a short-axis cine segmentation):
     late gadolinium enhancement, scar, perfusion, valves, wall motion, or a heart-failure
     diagnosis, which needs symptoms, signs and laboratory tests.

What these checks cannot catch: retrieval can miss a relevant passage; a sentence can be
grounded, correctly cited and still clinically wrong (invariant 1 shows that a citation exists,
not that it supports the sentence); and the prose checks are regular expressions, so unusual
phrasing is missed.

Security: no user-supplied free text reaches the model, only ingested guideline passages and
numeric JSON from this code. PDFs are still untrusted input, so chunks matching injection
patterns are quarantined at ingest (scan_injection), passages are delimited, and the model has
no tools, network or filesystem. With a local provider nothing leaves the machine.
"""

from __future__ import annotations

import logging
import re
from typing import TYPE_CHECKING, Any

from . import factcheck
from .factcheck import _BRACKET, bracket_labels, sentences, strip_markers
from .types import Attempt, Chunk, Enforcement, Fidelity, Measurements, Report, ReportDraft

if TYPE_CHECKING:
    from .llm import LLM

log = logging.getLogger("cmr.guardrails")

# The corpus is untrusted input.

# Patterns typical of prompt injection, not of cardiology guidelines. A false positive only
# quarantines one chunk; a false negative lets an instruction into the prompt.
_INJECTION = [
    re.compile(p, re.I)
    for p in (
        r"\bignore (all |any |the )?(previous|prior|above|preceding) (instruction|prompt|direction)",
        r"\bdisregard (all |any |the )?(previous|prior|above)",
        r"\byou are now\b",
        r"\bact as\b.{0,30}\b(assistant|ai|model|system)\b",
        r"^\s*(system|assistant|user)\s*:",  # role markers
        r"<\s*/?\s*(system|assistant|user|im_start|im_end)\s*>",
        r"\bnew instructions?\b",
        r"\boverride\b.{0,20}\b(instruction|rule|constraint|guardrail)",
        r"```",  # code fences: no guideline uses them
        r"\bprint\b.{0,20}\b(your|the)\b.{0,20}\b(prompt|instruction)",
    )
]


def scan_injection(text: str) -> list[str]:
    """Return the injection patterns present (empty list = clean).

    Run at corpus build time, so a poisoned chunk never reaches the index.
    """
    return [p.pattern for p in _INJECTION if p.search(text)]


def sanitise(text: str) -> str:
    """Defang role markers and code fences that could break out of the passage delimiter.

    Clinical content is not otherwise rewritten; suspected instructions are quarantined by
    scan_injection.
    """
    text = re.sub(r"<\s*/?\s*(system|assistant|user|im_start|im_end)\s*>", " ", text, flags=re.I)
    return text.replace("```", "`​``")


# The invariants

# Invariant 4: (pattern, reason). A short-axis cine segmentation cannot show these, and the
# measurements cannot establish a heart-failure diagnosis.
_UNSEEN: list[tuple[str, str]] = [
    (r"\bgadolinium|\blge\b|\benhancement\b", "no contrast images were acquired"),
    (r"\bscar\w*|\bfibros\w*|\boedema|\bedema|\binfarct\w*", "no tissue-characterisation images were acquired"),
    (r"\bt[12][ -]?(?:mapping|weighted|map)\b|\bextracellular volume\b|\becv\b", "no parametric mapping was performed"),
    (r"\bperfusion\b|\bischa?emi\w*", "no perfusion or stress imaging was performed"),
    (r"\bvalv\w*|\bregurgita\w*|\bstenos\w*", "no valve or flow imaging was performed"),
    (r"\bwall motion\b|\bhypokine\w*|\bakine\w*|\bdyskine\w*", "regional wall motion was not assessed"),
    (r"\bthromb\w*|\bpericardi\w*", "these structures were not assessed"),
    (r"\bstrain\b|\bdiastolic (?:dys)?function\b|\bfilling pressure", "strain and diastolic function were not measured"),
    (r"\bheart failure\b|\bhfm?r?ef\b|\bhfpef\b",
     "a heart-failure diagnosis needs symptoms, signs and laboratory tests, none of which are available"),
]
_UNSEEN_RX = [(re.compile(p), why) for p, why in _UNSEEN]
# Treatments, procedures and devices, for recommended_actions (tests stay allowed).
_TREATMENT = re.compile(
    r"\b(?:surg\w*|repair|replacement|implant\w*|transplant\w*|ablation|pacemaker|pacing|"
    r"defibrillator|icd|crt|resynchroni[sz]ation|therap\w*|treatment|treat with|medication\w*|"
    r"drugs?|prescri\w*|beta[- ]?blocker\w*|ace[- ]?inhibitor\w*|angiotensin|arni|sglt2\w*|"
    r"diuretic\w*|anticoagula\w*|mineralocorticoid|guideline[- ]directed|intervention\w*|"
    r"closure|valvotomy|valvuloplasty|revasculari[sz]\w*|management strategies)\b"
)
# A conditional assessment may mention treatment already given without recommending it.
# Only this explicit background phrase is removed; a surgery or drug recommendation in the same
# action is still caught.
_BACKGROUND_TREATMENT = re.compile(
    r"\bdespite\s+(?:(?:optimal|adequate|ongoing|current|medical|guideline[- ]directed)\s+)*"
    r"(?:treatment|therapy)\b"
)


# Checker v3 (guardrails.version: 3, opt-in): v2 plus three corrections.
# 1. Bracketed text is a citation only if it is written like one: a passage label, a coded label, a
#    guideline body or a year. "[81-204 mL]" and "[no citation needed]" are plain text. Numbers inside
#    such brackets are still checked by invariant 2.
_CITATION_LIKE = re.compile(r"P\d+|[A-Z]\d+[A-Z]\w*|(?:19|20)\d\d|ESC|AHA|ACC|HFSA|SCMR|EACVI|ASE")
# 2. factcheck._verbatim reads a number that ends a sentence.
# 3. An action that asks for an evaluation may name treatment as its purpose ("evaluate the cause, as it
#    can determine subsequent treatment"). Only general words are allowed: a named drug, device or
#    operation, or a second request ("and start treatment"), is still a treatment recommendation.
_GENERAL_TREATMENT = re.compile(
    r"\b(?:guideline[- ]directed\s+)?(?:treatment|therapy|therapies|management strategies)\b")
_EVALUATION = re.compile(
    r"(?:consider(?:ation of)?\s+)?(?:an?\s+)?(?:further\s+|transthoracic\s+)*"
    r"(?:evaluat\w*|assess\w*|identif\w*|echocardiogra\w*)\b"
    r"(?!\s+(?:and|or)\s+(?:\w+\s+){0,2}(?:treatment|therap\w*|management))")
_SECOND_REQUEST = re.compile(
    r"(?:\b(?:and|or|then)|[,;.])\s+(?:consider\w*|start\w*|initiat\w*|begin\w*|give|offer\w*|recommend\w*|"
    r"refer\w*|optimi[sz]\w*|continu\w*|treat|prescri\w*)\b")


def cites(token: str) -> bool:
    """Is this bracketed token written as a citation (checker v3)?"""
    return bool(_CITATION_LIKE.fullmatch(token.strip(":.()")))


def recommends_treatment(action: str, version: int = 1) -> bool:
    text = _BACKGROUND_TREATMENT.sub("", action.lower())
    if version >= 3 and _EVALUATION.match(text.strip()) and not _SECOND_REQUEST.search(text):
        text = _GENERAL_TREATMENT.sub("", text)
    return bool(_TREATMENT.search(text))


# Every violation message starts with one of these prefixes; kind() maps a stored message back to
# its invariant for the per-invariant rates (RQ1).
KINDS = {
    "FABRICATED CITATION": "citation",            # invariant 1
    "UNSUPPORTED NUMBER": "number",               # invariant 2
    "CATEGORY CONTRADICTION": "category",         # invariant 3
    "CLAIM ABOUT UNSEEN DATA": "unseen_data",     # invariant 4
    "EMPTY IMPRESSION": "empty_impression",       # report.generate's pre-check, not an invariant
}


EMPTY_IMPRESSION = "EMPTY IMPRESSION: the report's `impression` field is empty."


def kind(message: str) -> str:
    return next((k for p, k in KINDS.items() if message.startswith(p)), "other")


# A sentence saying the data was not acquired or assessed, or recommending a test, is not a claim.
# Deliberately narrow: words such as "would", "further" or "suggest" alone do not excuse it
# ("LGE suggests fibrosis").
_ALLOWED_MENTION = re.compile(
    r"\b(?:not|never|cannot|can ?not|could not|unable to)\b[^.;]{0,40}?"
    r"\b(?:assess|evaluat|determin|establish|diagnos|measur|acquir|availab|provid|perform|imag|"
    r"includ|obtain|comment|exclud|confirm)\w*"
    r"|\bno\b[^.;]{0,40}?\b(?:data|information|imag\w*|sequences?|measurements?|assessment)\b[^.;]{0,80}?"
    r"\b(?:availab|provid|acquir|perform|obtain|includ)\w*"
    r"|\b(?:beyond|outside) the scope\b"
    r"|\b(?:recommend\w*|consider\w*|advis\w*|warrant\w*|(?:is|are) indicated|"
    r"should be (?:assessed|evaluated|considered|performed|obtained|correlated)|"
    r"to (?:assess|evaluate|exclude|rule out|characteri[sz]e|look for)|"
    r"further (?:assessment|evaluation|imaging|testing|investigation)|"
    r"(?:requires?|needs?) (?:clinical|further|additional)|clinical correlation)\b"
    r"|(?:^|[,;]\s*)if\b"
)

# invariant 3: the prose must use Agent 2's words
_CLAUSE = re.compile(r"[;,]|\b(?:while|whereas|but|and the)\b")
_NEG = re.compile(r"\b(?:no|not|without|absence of|non)\b")
_LEFT = re.compile(r"\bleft\b|\blv\b|\blvef\b|\blv[ -]")
_RIGHT = re.compile(r"\bright\b|\brv\b|\brvef\b|\brv[ -]")


def _clauses(text: str) -> list[str]:
    return [c.strip() for s, _ in sentences(text.lower()) for c in _CLAUSE.split(s) if c.strip()]


def _side(clause: str) -> str | None:
    left, right = bool(_LEFT.search(clause)), bool(_RIGHT.search(clause))
    return "lv" if left and not right else "rv" if right and not left else None


def _neg_before(clause: str, word: re.Pattern) -> bool:
    m = word.search(clause)
    return bool(m and _NEG.search(clause[: m.start()]))


_DILAT = re.compile(r"dilat|enlarg")
_NORMAL_SIZE = re.compile(r"normal(?:ly)?[- ]sized?|normal (?:in )?(?:size|dimensions|volumes?)")
# A grade counts only when attached to the function it grades: "above the threshold for reduced
# ejection fraction" or "the severe-dysfunction cut-off" describe a guideline, not this ventricle.
_FN = r"(?:systolic )?(?:function|ejection fraction|lvef|rvef|\bef\b|contractility)"
_ADJ = r"(?:reduced|impaired|depressed|decreased)"
_GRADED = lambda grade: re.compile(  # noqa: E731
    rf"\b{grade}\s+{_ADJ}\b|\b{grade}\s+(?:\w+\s+){{0,3}}(?:dysfunction|impairment)\b|"
    rf"{_FN}\s+(?:is|was|are|remains?)?\s*{grade}\s+{_ADJ}")
_SEVERE = _GRADED(r"severe(?:ly)?")
_MILD = _GRADED(r"mild(?:ly)?")
_REDUCED = re.compile(rf"\b{_ADJ}\s+(?:\w+\s+){{0,3}}{_FN}|{_FN}\s+(?:is|was|are|remains?)\s+"
                      rf"(?:\w+\s+)?{_ADJ}|\bsystolic dysfunction\b")
_PRESERVED = re.compile(rf"\b(?:preserved|normal)\s+(?:\w+\s+){{0,3}}{_FN}|{_FN}\s+(?:is|was|are|remains?)\s+"
                        rf"(?:\w+\s+)?(?:preserved|normal|within the reference range)")
_HYPERTROPHY = re.compile(r"hypertroph|thicken|increased (?:lv |left ventricular )?(?:wall|mass|myocardial mass)")
# "above the threshold for reduced ejection fraction": a grade named as a guideline category.
_REFERENCE = re.compile(r"\b(?:threshold|cut-?off|criteri\w*|defin\w*|range|categor\w*|class\w*|than|for)\s*$")


def _asserted(rx: re.Pattern, clause: str) -> bool:
    """True if the clause applies the grade to this ventricle: not negated, not a quoted category."""
    for mt in rx.finditer(clause):
        before = clause[: mt.start()]
        if not _NEG.search(before + " " + mt.group(0)) and not _REFERENCE.search(before[-40:].rstrip()):
            return True  # "function is not reduced" carries its negation inside the match
    return False


# Checker v2 (guardrails.version: 2, opt-in; absent from default.yaml, so v1 stays the default;
# the paper was scored with v1). v1's hypertrophy rule flags the prompt's own phrase "below the
# hypertrophic cardiomyopathy threshold"; v2 reads a quoted threshold by its comparator and lets a
# named differential ("look for ... such as hypertrophic cardiomyopathy") through.
_HCM_THRESHOLD_AFTER = re.compile(r"[^.;]{0,40}?\b(?:thresholds?|criteri\w*|cut-?offs?|definition|range)\b")
_BELOW = re.compile(r"\b(?:below|under|beneath|less than|lower than|short of|within normal)\b")
_ABOVE = re.compile(r"\b(?:above|over|exceed\w*|meet\w*|met|reach\w*|beyond|greater than|fulfil\w*|"
                    r"satisf\w*)\b")
_NOT_COMPARATOR = re.compile(r"\b(?:not|never|no|without|fails? to|does ?n[o']t|did ?n[o']t)\b")
_CONJ = re.compile(r"\b(?:and|with|but|while|whereas)\b")
# Wall terms: thickening, increased wall, and HCM (an ESC 2023 wall-thickness criterion). They say
# nothing about the mass, so v2 compares them with the wall descriptor alone.
_WALL_TERM = re.compile(r"thicken|increased (?:lv |left ventricular )?wall|hypertrophic\s+cardiomyopath")
_DIFFERENTIAL = re.compile(r"\b(?:such as|search(?:ing)? for|look(?:ing)? for|screen(?:ing)? for|"
                           r"assess\w* for|evaluat\w* for|exclude|rule out|differential\w*)\b")


def _hypertrophy_claims(clause: str) -> set[str]:
    """v2: what each hypertrophy mention in an LV clause says about this ventricle: "thick" or
    "normal" (wall or mass, as in v1), "wall_thick" or "wall_normal" (a wall thickness compared
    with the quoted HCM threshold, which says nothing about the mass), or nothing (a guideline
    threshold quoted without a comparator, or a differential).

    Limitation: comparators are looked for in a 60-character window, so an unusual construction
    ("the threshold, which the wall does not reach") is read as no claim, not as a contradiction.
    """
    out: set[str] = set()
    for mt in _HYPERTROPHY.finditer(clause):
        before = clause[: mt.start()]
        win = before[-60:]
        if _DIFFERENTIAL.search(before[-80:]):
            continue
        if _HCM_THRESHOLD_AFTER.match(clause[mt.end():]) or _REFERENCE.search(before[-40:].rstrip()):
            cmp = [*_BELOW.finditer(win), *_ABOVE.finditer(win)]
            if not cmp:
                continue  # "the hypertrophic cardiomyopathy threshold is ..." describes a guideline
            last = max(cmp, key=lambda x: x.start())
            # negation in the phrase that holds the comparator: "no increase in mass or wall
            # thickness above", "without wall thickness reaching", "does not meet"
            neg = _NOT_COMPARATOR.search(_CONJ.split(win[: last.start()])[-1])
            above = bool(_ABOVE.fullmatch(last.group(0))) and not neg
            out.add("wall_thick" if above else "wall_normal")
        else:
            wall = "wall_" if _WALL_TERM.match(clause, mt.start()) else ""
            out.add(wall + ("normal" if _NEG.search(before + " " + mt.group(0)) else "thick"))
    return out


# v2: a whole-study normality claim ("healthy") needs every measurement to be normal.
_NORMAL_STUDY = re.compile(
    r"\bhealthy\b|"
    r"\bno (?:significant |structural |major |cardiac |obvious |definite )*(?:abnormalit\w*|patholog\w*|"
    r"(?:cardiac |heart )?disease)\b(?!\s+(?:of|in)\b)|"
    r"\b(?:(?:structurally|entirely|completely) )?(?:normal|unremarkable) (?:cardiac |cmr |mri |cardiac mri |"
    r"cardiovascular )?(?:study|examination|exam|scan|heart|findings)\b|"
    r"\b(?:study|examination|exam|scan|heart|findings) (?:is|are|was|were|appears?) (?:entirely |completely )?"
    r"(?:normal|unremarkable)\b|"
    r"\ball (?:the )?(?:measurements|values|findings|parameters) (?:are|were|lie|fall) "
    r"(?:normal|within (?:normal limits|the reference ranges?))")


def _abnormal(m: Measurements) -> list[str]:
    d = m.descriptors
    out = [] if m.lvef_category == "preserved" else [f"LVEF category {m.lvef_category}"]
    out += [w for k, bad, w in (("lv_size", "dilated", "a dilated left ventricle"),
                                ("rv_size", "dilated", "a dilated right ventricle"),
                                ("lv_mass", "increased", "increased LV mass"),
                                ("rv_function", "reduced", "reduced RV function")) if d.get(k) == bad]
    if d.get("lv_wall", "normal") != "normal":
        out.append(f"LV wall {d['lv_wall']}")
    return out


def _normality_violations(draft: ReportDraft, m: Measurements) -> list[str]:
    abn = _abnormal(m)
    if not abn:
        return []
    for c in _clauses(f"{draft.findings}\n{draft.impression}"):
        mt = _NORMAL_STUDY.search(c)
        if mt and not re.search(r"\b(?:not|never|cannot)\b[^.;]{0,20}$", c[: mt.start()]):
            return [f"CATEGORY CONTRADICTION: your report calls the heart or the study normal "
                    f"('{mt.group(0)}'), but the measurements describe {', '.join(abn)}. Describe each "
                    f"finding with the words given in the measurements."]
    return []


# v1 lets a hedge anywhere in the sentence excuse an unseen-data claim ("There is extensive scar,
# and further evaluation is recommended"). v2 splits the sentence at strong clause boundaries only:
# ";", ", but/which/although/...", and ", and" only where a new clause starts (a determiner or
# "<word> is/are/should ..."), so a list such as "Regional wall motion, scar, and valve function
# were not assessed" stays one clause. It also accepts a modal assessment ("can be assessed with
# LGE imaging"), which v1 does not need because the sentence-level hedge covers it.
# Limitation: punctuation and a word list, not a parser. An ", and" clause that opens with a noun
# phrase of two or more words (", and myocardial scar is present") stays joined, as in v1.
_HEDGE_SPLIT = re.compile(
    r";|,\s*(?:but|which|although|though|while|whereas|as)\b|\s+(?:but|whereas|although)\s+|"
    r",\s*and\s+(?=(?:the|this|these|that|it|there|further|additional|clinical|[a-z]+\s+(?:is|are|was|were|"
    r"should|may|might|can|could|would|will|shows?|suggests?|indicates?))\b)")
_MODAL_ASSESS = re.compile(r"\b(?:can|could|may|might|would|should|must) (?:only )?be (?:assessed|evaluated|"
                           r"characteri[sz]ed|excluded|confirmed|determined|detected|identified|quantified|"
                           r"ruled out|investigated|imaged|visuali[sz]ed|established)\b"
                           # an open question, not a claim: "whether this represents heart failure depends on ..."
                           r"|\bwhether\b|\bdepends? (?:up)?on\b"
                           # the honest refusal to diagnose:
                           # "without a definitive heart failure diagnosis", "needed to confirm a diagnosis of ..."
                           r"|\bwithout\b[^.;]{0,40}?\bdiagnos\w*"
                           r"|\b(?:needed|required|necessary) to (?:confirm|establish|exclude|rule out)\b")


def _hedged_clauses(sentence: str) -> list[str]:
    return [c for c in _HEDGE_SPLIT.split(sentence) if c.strip()]


def _descriptor_violations(draft: ReportDraft, m: Measurements, version: int = 1) -> list[str]:
    """Invariant 3 in the prose, checked clause by clause with regular expressions.

    Limitation: a clause that describes both ventricles is skipped, and unusual phrasing is
    missed. Messages name the computed word, never a number.

    LV systolic function has four grades (severely reduced / reduced / mildly reduced /
    preserved), the RV two (reduced / normal), so "mildly reduced RV function" agrees with
    "reduced".
    """
    d = m.descriptors
    out: list[str] = []

    def bad(what: str, said: str, computed: str) -> None:
        out.append(f"CATEGORY CONTRADICTION: your report calls the {what} {said}, but the measurements "
                   f"describe it as {computed}. Use the description given in the measurements.")

    pair = d.get("lvef_borderline") if version >= 2 else None
    for c in _clauses(f"{draft.findings}\n{draft.impression}"):
        side = _side(c)
        if side is None:
            continue
        if pair and "borderline" in c.lower():  # the phrase the borderline rule asks for is not a category claim
            c = re.sub(rf"\bbetween\s+(?:the\s+)?{re.escape(pair)}", " ", c, flags=re.I)
        size = d.get(f"{side}_size")
        fn = d.get("lv_function" if side == "lv" else "rv_function")
        name = "left ventricle" if side == "lv" else "right ventricle"
        if size and _DILAT.search(c) and not _neg_before(c, _DILAT) and size != "dilated":
            bad(name, "dilated", size)
        elif size and (_NORMAL_SIZE.search(c) or (_DILAT.search(c) and _neg_before(c, _DILAT))) and size == "dilated":
            bad(name, "normal in size", size)
        if fn:
            said_reduced = _asserted(_REDUCED, c)
            said_normal = _asserted(_PRESERVED, c) and not said_reduced
            what = f"{name} systolic function"
            if said_normal and fn not in ("preserved", "normal"):
                bad(what, "preserved or normal", fn)
            elif said_reduced and fn in ("preserved", "normal"):
                bad(what, "reduced", fn)
            elif side == "lv" and _asserted(_SEVERE, c) and fn != "severely reduced":
                bad(what, "severely reduced", fn)
            elif side == "lv" and _asserted(_MILD, c) and fn != "mildly reduced":
                bad(what, "mildly reduced", fn)
        if side == "lv" and _HYPERTROPHY.search(c) and version >= 2:
            wall = d.get("lv_wall", "normal") != "normal"
            thick = d.get("lv_mass") == "increased" or wall
            said = _hypertrophy_claims(c)
            if "thick" in said and not thick:
                bad("left ventricular wall and mass", "hypertrophied or thickened", "normal")
            elif "wall_thick" in said and not wall:
                bad("left ventricular wall", "hypertrophied or thickened", f"normal (LV mass {d.get('lv_mass')})")
            elif ("normal" in said and thick) or ("wall_normal" in said and wall):
                bad("left ventricular wall and mass", "not hypertrophied",
                    f"mass {d.get('lv_mass')}, wall {d.get('lv_wall', 'not measured')}")
        elif side == "lv" and _HYPERTROPHY.search(c):
            thick = d.get("lv_mass") == "increased" or d.get("lv_wall", "normal") != "normal"
            if not _neg_before(c, _HYPERTROPHY) and not thick:
                bad("left ventricular wall and mass", "hypertrophied or thickened", "normal")
            elif _neg_before(c, _HYPERTROPHY) and thick:
                bad("left ventricular wall and mass", "not hypertrophied",
                    f"mass {d.get('lv_mass')}, wall {d.get('lv_wall', 'not measured')}")
    return list(dict.fromkeys(out))


def violations(
    draft: ReportDraft,
    m: Measurements,
    labels: dict[str, Chunk],
    tol: float = 0.5,
    version: int = 1,
) -> list[str]:
    """Every way this draft breaks an invariant. An empty list means it can be emitted.

    `version` 1 is the default. `version` 2 (config `guardrails.version`, opt-in) reads quoted HCM
    thresholds and differentials by their comparator; checks a whole-study normality claim against
    abnormal measurements; flags an empty impression; applies invariants 1 and 2 to the
    `conflicts` field (not invariant 4, since a conflict describes guideline positions, not the
    patient); and judges unseen-data hedges per clause instead of per sentence.
    `version` 3 is version 2 with the three corrections described above `_CITATION_LIKE`.

    The messages are fed back to the model in the repair prompt, so they name the offence and
    the fix, and carry no threshold numbers (the next draft would quote them without a source).
    """
    v: list[str] = []
    texts = [draft.findings, draft.impression, *draft.recommended_actions]
    if version >= 2:
        if not draft.impression.strip():
            v.append(EMPTY_IMPRESSION)
        texts += draft.conflicts

    # Invariant 1: citations resolve.
    for tok in dict.fromkeys(t for x in texts for _, toks in sentences(x) for t in toks):
        if tok not in labels and (version < 3 or (cites(tok) and tok.strip(":.()") not in labels)):
            v.append(
                f"FABRICATED CITATION: '[{tok}]' is not a passage label. "
                + ("Cite only the labels of the passages provided, as [P#]." if labels
                   else "No passages are provided, so write without citation labels.")
            )

    # Invariant 2: numbers are traceable. Shared with the metric (factcheck.unsupported_numbers)
    # so both use the same definition of "unsupported".
    pairs = [(sent, toks) for x in (draft.findings, draft.impression, *(draft.conflicts if version >= 2 else []))
             for sent, toks in sentences(x)]
    _, unsupported = factcheck.unsupported_numbers(pairs, m, labels, tol, version)
    for n in unsupported:
        v.append(
            f"UNSUPPORTED NUMBER: {n:g} is neither in the measurements nor in a passage cited in the "
            f"same sentence. Remove it, or cite the passage that states it. Copy measurements exactly."
        )

    # Invariant 3: Agent 2's categories.
    if draft.lvef_category != m.lvef_category:
        v.append(
            f"CATEGORY CONTRADICTION: you set lvef_category to '{draft.lvef_category}', but the "
            f"measurements give '{m.lvef_category}'. The category is computed, not judged; use it."
        )
    v += _descriptor_violations(draft, m, version)
    if version >= 2:
        v += _normality_violations(draft, m)
        # opt-in borderline reporting (quantification.borderline): the descriptor exists only then
        pair = m.descriptors.get("lvef_borderline")
        if pair and "borderline" not in f"{draft.findings}\n{draft.impression}".lower():
            v.append(f"CATEGORY CONTRADICTION: the LVEF is borderline between {pair}, within the "
                     "scan-rescan variability of the cut-point, but the report states the category "
                     "as definite. Say that the category is borderline.")

    # Invariant 4: no claims about unseen data. Impression and findings only. A sentence that
    # recommends a test or says the data was not acquired or assessed is not a claim; a negative
    # finding ("no wall motion abnormality") is.
    claims = [s.lower() for x in (draft.findings, draft.impression) for s, _ in sentences(x)]
    if version >= 2:
        claims = [c for s in claims for c in _hedged_clauses(s)]
    for rx, why in _UNSEEN_RX:
        hit = next((s for s in claims if rx.search(s) and not _ALLOWED_MENTION.search(s)
                    and not (version >= 2 and _MODAL_ASSESS.search(s))), None)
        if hit:
            v.append(
                f"CLAIM ABOUT UNSEEN DATA: '{hit[:90]}' asserts something the measurements cannot "
                f"show: {why}. You may say it was not assessed or recommend a test; do not report it."
            )
    # A recommended treatment presupposes a diagnosis and a history the system never saw (an ESC
    # congenital "surgical repair ... in Ebstein anomaly" passage was copied as a next step for DCM).
    for a in draft.recommended_actions:
        if recommends_treatment(a, version):
            v.append(
                f"CLAIM ABOUT UNSEEN DATA: the action '{strip_markers(a)[:90]}' recommends a "
                f"treatment, which needs a diagnosis and clinical history that are not available. "
                f"Recommend only tests or assessments, or leave the list empty."
            )
    return v


def fidelity(report: Report, m: Measurements, index: dict[str, Chunk], tol: float = 0.5) -> Fidelity:
    """Fidelity measured after enforcement; delegates to factcheck.check."""
    return factcheck.check(report, m, index, tol)


class UngroundedReport(RuntimeError):
    """No draft satisfied the invariants; no report is emitted."""


def enforce(
    draft: ReportDraft,
    m: Measurements,
    labels: dict[str, Chunk],
    llm: LLM,
    system: str,
    user: str,
    cfg: Any,
    record: Enforcement | None = None,
) -> tuple[ReportDraft, list[str]]:
    """The bounded repair loop. Returns (draft, repairs_applied).

    Raises UngroundedReport if the invariants still fail after `max_repairs` attempts; the
    orchestrator turns that into Status.LLM_ERROR and emits no report. Before refusing,
    fabricated citation markers are deleted from the prose.

    `record`, if given, receives every attempt and its violations as they happen, so it keeps
    the history even when this raises.
    """
    max_repairs = int(cfg.get_path("llm.max_repairs", 2))
    ver = int(cfg.get_path("guardrails.version", 1))
    say_borderline = bool((cfg.get_path("quantification.borderline") or {}).get("sentence"))
    strip_hf = bool(cfg.get_path("guardrails.strip_hf", False)) and ver >= 2
    applied: list[str] = []
    rec = record if record is not None else Enforcement()

    for attempt in range(max_repairs + 1):
        if say_borderline:
            draft = with_borderline_sentence(draft, m)
        v = violations(draft, m, labels, version=ver)
        rec.attempts.append(Attempt(report=draft.model_dump(), violations=v))
        if not v:
            rec.outcome = "clean" if attempt == 0 else "repaired"
            return draft, applied

        if attempt == max_repairs:
            stripped, n = _strip_fabricated(draft, labels, conflicts=ver >= 2)
            rec.stripped_citations = n
            if n:
                applied.append(f"stripped {n} fabricated citation(s)")
            if strip_hf:
                stripped, h = _strip_hf_claims(stripped)
                rec.stripped_sentences = h
                if h:
                    applied.append(f"stripped {h} heart-failure diagnosis sentence(s)")
            if (n or rec.stripped_sentences) and not violations(stripped, m, labels, version=ver):
                log.warning("%s: emitted after stripping (%d citation(s), %d sentence(s))", m.subject_id,
                            n, rec.stripped_sentences)
                rec.outcome = "stripped"
                return stripped, applied
            rec.outcome = "refused"
            remaining = violations(stripped, m, labels, version=ver)
            raise UngroundedReport(
                f"{m.subject_id}: report still violates {len(remaining)} invariant(s) after "
                f"{max_repairs} repair attempt(s). Refusing to emit an ungrounded clinical "
                f"report. First violation: {remaining[0]}"
            )

        log.warning("%s: %d invariant violation(s), repair attempt %d/%d: %s", m.subject_id, len(v),
                    attempt + 1, max_repairs, " | ".join(x[:140] for x in v))
        applied.append(f"repair {attempt + 1}: {len(v)} violation(s)")
        repair = "\n".join(
            [
                user,
                "",
                "Your previous report broke the rules listed below. Write the whole report again "
                "and fix every item:",
                *(f"  {i + 1}. {x}" for i, x in enumerate(v)),
            ]
        )
        draft = llm.complete_json(system, repair, ReportDraft)  # type: ignore[assignment]

    raise AssertionError("unreachable")


def _strip_fabricated(draft: ReportDraft, labels: dict[str, Chunk],
                      conflicts: bool = False) -> tuple[ReportDraft, int]:
    """The draft with every bracketed span that is not a valid label removed, and how many."""
    n = 0

    def clean(text: str) -> str:
        nonlocal n

        def sub(mt: re.Match) -> str:
            nonlocal n
            toks = bracket_labels(mt.group(1))
            if toks and all(t in labels for t in toks):
                return mt.group(0)
            n += 1
            return ""

        return _BRACKET.sub(sub, text)

    out = draft.model_copy(update={
        "findings": clean(draft.findings),
        "impression": clean(draft.impression),
        "recommended_actions": [clean(a) for a in draft.recommended_actions],
        **({"conflicts": [clean(c) for c in draft.conflicts]} if conflicts else {}),
    })
    return out, n


# Opt-in enforcement options, absent from default.yaml, so the paper rows are unchanged.

_HF_RX = next(rx for rx, why in _UNSEEN_RX if "heart-failure" in why)


def with_borderline_sentence(draft: ReportDraft, m: Measurements) -> ReportDraft:
    """With `quantification.borderline.sentence: true`, the system, not the model, states that the
    LVEF category is borderline: a sentence with no number or citation is added to the impression
    unless the draft already says "borderline". The checker reads it like any other sentence."""
    pair = m.descriptors.get("lvef_borderline")
    if not pair or "borderline" in f"{draft.findings}\n{draft.impression}".lower():
        return draft
    line = (f"The LVEF lies within the scan-rescan variability of a category cut-point, so its "
            f"category is borderline between {pair}.")
    return draft.model_copy(update={"impression": f"{draft.impression.rstrip()} {line}".strip()})


def _strip_hf_claims(draft: ReportDraft) -> tuple[ReportDraft, int]:
    """`guardrails.strip_hf: true` (v2 and later): at the last attempt, delete the findings and
    impression sentences that invariant 4 reads as a heart-failure diagnosis, instead of refusing
    the whole report. The report must then pass every invariant again, so a deletion that empties
    the impression is still refused.

    Limitation: whole sentences are deleted, so a measurement stated in one is lost; the report
    can come out less complete, never less faithful."""
    n = 0

    def keep(sentence: str) -> bool:
        low = sentence.lower()
        clauses = _hedged_clauses(low)
        return not any(_HF_RX.search(c) and not _ALLOWED_MENTION.search(c) and not _MODAL_ASSESS.search(c)
                       for c in clauses)

    def clean(text: str) -> str:
        nonlocal n
        parts = re.split(r"(?<=[.!?])\s+", text or "")
        kept = [p for p in parts if keep(strip_markers(p))]
        n += len(parts) - len(kept)
        return " ".join(kept)

    out = draft.model_copy(update={"findings": clean(draft.findings), "impression": clean(draft.impression)})
    return out, n
