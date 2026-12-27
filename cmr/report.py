"""Agent 3b: draft the report from Agent 2's measurements and guideline passages.

The model sees no image and measures nothing. It ends sentences with [P#]; this module turns each
marker into a Citation (chunk_id, source, section, page, grade, and `supports`, the sentence),
which Agent 4 uses to link heatmap regions to guideline lines.

Prompt choices: tagged data first, instructions last (Anthropic long-context guidance, "queries at
the end ... up to 30%"; OpenAI GPT-4.1 prompting guide); P1..Pk labels (ALCE, Gao et al.,
EMNLP 2023; also MedCite), with ALCE's "one to three" and "the fewest that fully support it"; reasons rather than negated commands
(García-Ferrero et al., EMNLP 2023); no example sentence or threshold number, which models copy;
findings before impression, since schema order is generation order (cf. MedRAG).
"""

from __future__ import annotations

import functools
import logging
import time
from typing import Any

from . import guardrails
from .factcheck import sentences, strip_markers
from .llm import LLM
from .types import Attempt, Chunk, Citation, Enforcement, Measurements, Report, ReportDraft

log = logging.getLogger("cmr.report")

def _system(passages: bool) -> str:
    """The instructions. With `passages` False (H1 no-retrieval ablation) only the passage-specific
    sentences change."""
    src = ("numbered passages from clinical guidelines" if passages
           else "no guideline passages (none are provided in this configuration)")
    # Tests only: a treatment needs a diagnosis and history this system never sees (invariant 4
    # checks it).
    tests = ("Treatment needs a diagnosis and clinical history, which are not available, so list "
             "tests or assessments only")
    actions = (f"further tests or assessments that a passage recommends for these findings, each "
               f"ending with its passage label. {tests}; an empty list if no passage applies." if passages
               else f"further tests or assessments for these findings. {tests}; an empty list if none.")
    conflicts = ("if two passages disagree, one entry that names both positions with their labels "
                 "and the one you followed; otherwise an empty list." if passages else "an empty list.")
    numbers = ("must be printed in the measurements, or in a passage you cite in the same sentence, "
               "and must be copied exactly. The report is checked number by number against these "
               "sources." if passages else
               "must be printed in the measurements and must be copied exactly. The report is "
               "checked number by number against them.")
    cite = ("End each sentence that interprets a measurement with the label of the passage that "
            "supports it, as [P#] with # the passage number. Cite one to three passages, the fewest "
            "that fully support the sentence. Some passages may be irrelevant; leave those uncited. "
            "A sentence that only restates a measurement needs no label." if passages else
            "Write without citation labels: there are no passages to cite.")
    return f"""You draft the conclusion of a cardiac MRI report for a cardiologist.

Your input is measurements that software computed from short-axis cine images, each already \
compared with published adult reference ranges, and {src}. You do not see the images. No \
clinical history, contrast, flow or tissue-characterisation images are available.

Write JSON with these fields, in this order:
- findings: two to five sentences on left ventricular size, wall thickness and systolic function, \
then right ventricular size and function.
- impression: one or two sentences that summarise the main findings for the referring clinician.
- lvef_category: the LVEF category given in the measurements.
- recommended_actions: {actions}
- conflicts: {conflicts}

Rules, and the reason for each:
1. Every number you write {numbers}
2. {cite}
3. Use the descriptions given in the measurements (for example dilated, normal, increased, \
reduced) for size, mass, wall thickness and function. They come from the reference ranges, and \
the report is checked against them.
4. Describe left ventricular systolic function by its LVEF category. A heart-failure diagnosis \
also needs symptoms, signs and laboratory tests that are not available here, so describe the \
ventricles and leave that diagnosis to the treating clinician.
5. Report only what these measurements show. For anything they cannot show, such as scar, \
valve disease, regional wall motion or perfusion, say that it was not assessed, or recommend \
the test that would assess it."""


SYSTEM = _system(passages=True)
SYSTEM_NO_PASSAGES = _system(passages=False)


def _f(x: float | None, nd: int = 1) -> str:
    return f"{x:.{nd}f}"


def _fmt_measurements(m: Measurements, neutral: bool = False) -> str:
    """One line per quantity, numbers at 1 decimal as in the template, with Agent 2's words.
    No threshold numbers: the reference limits are in the cited passages.

    `neutral` (checker v2 and later): a normal wall is "within normal limits", so the prompt does
    not hand the model "below the hypertrophic cardiomyopathy threshold". A "<15 mm" cut-point
    would be an untraceable number under invariant 2."""
    d = m.descriptors
    ix = m.bsa_m2 is not None

    def vol(name: str, v: float, vi: float | None, unit: str, desc: str | None = None) -> str:
        s = f"{name}: {_f(v)} {unit}"
        if ix and vi is not None:
            s += f"; indexed {_f(vi)} {unit}/m2"
        return s + (f" ({desc})" if desc else "")

    def word(key: str, abnormal: str) -> str | None:
        v = d.get(key)
        return None if v is None else (f"{abnormal}, above the reference range" if v == abnormal
                                       else "within the reference range")

    lines = [
        vol("LV end-diastolic volume", m.edv_ml, m.edv_ml_m2, "mL", word("lv_size", "dilated")),
        vol("LV end-systolic volume", m.esv_ml, m.esv_ml_m2, "mL"),
        vol("LV stroke volume", m.sv_ml, m.sv_ml_m2, "mL"),
        f"LVEF: {_f(m.lvef_pct)} % (LVEF category: {m.lvef_category}; LV systolic function: "
        f"{d.get('lv_function', m.lvef_category)}; near a category boundary: "
        f"{'yes' if m.near_boundary else 'no'}"
        # opt-in (quantification.borderline); otherwise the line is unchanged
        + (f"; borderline between {d['lvef_borderline']}: within the scan-rescan variability of "
           "the cut-point, so state the category as borderline" if d.get("lvef_borderline") else "")
        + ")",
        vol("LV mass", m.lv_mass_g, m.lv_mass_g_m2, "g", word("lv_mass", "increased")),
    ]
    if m.max_wall_mm is not None:
        hcm = d.get("lv_wall", "normal") != "normal"
        lines.append(f"Maximal LV wall thickness: {_f(m.max_wall_mm)} mm ("
                     + ("within normal limits" if neutral and not hcm else
                        f"{'at or above' if hcm else 'below'} the hypertrophic cardiomyopathy threshold") + ")")
    lines += [
        vol("RV end-diastolic volume", m.rv_edv_ml, m.rv_edv_ml_m2, "mL", word("rv_size", "dilated")),
        vol("RV end-systolic volume", m.rv_esv_ml, m.rv_esv_ml_m2, "mL"),
        f"RVEF: {_f(m.rv_ef_pct)} % ("
        + ("reduced, below the reference range" if d.get("rv_function") == "reduced"
           else "within the reference range") + ")",
    ]
    if ix:
        lines.append(f"Body surface area: {_f(m.bsa_m2, 2)} m2")
    lines += [f"Reference ranges: {m.reference}",
              f"Measured from: {'expert' if m.source == 'groundtruth' else 'automated'} segmentation"]
    return "\n".join(lines)


def _attrs(c: Chunk) -> str:
    grade = (f' grade="Class {c.class_of_recommendation}, Level {c.level_of_evidence}"'
             if c.class_of_recommendation or c.level_of_evidence else "")
    return f'source="{c.source}" section="{c.section}" page="{c.page}"{grade}'


def _fmt_passages(labels: dict[str, Chunk]) -> str:
    out = ["<passages>"]
    for lab, c in labels.items():
        out += [f'<passage label="{lab}" {_attrs(c)}>', c.text.strip(), "</passage>"]
    return "\n".join([*out, "</passages>"])


def user_prompt(m: Measurements, labels: dict[str, Chunk], neutral: bool = False) -> str:
    parts = [_fmt_passages(labels)] if labels else []
    parts += [f'<measurements study="{m.subject_id}">', _fmt_measurements(m, neutral), "</measurements>",
              "",
              (f"Write the report for study {m.subject_id} as JSON. Cite passages by label and copy "
               "numbers exactly.") if labels else
              f"Write the report for study {m.subject_id} as JSON, copying numbers exactly."]
    return "\n".join(parts)


def generate(
    m: Measurements,
    passages: list[Chunk],
    cfg: Any,
    _llm: LLM | None = None,
    record: Enforcement | None = None,
) -> Report:
    """One subject to one schema-valid Report with citations.

    Empty `passages` (retriever: none, the H1 ablation) is supported: the prompt says so and the
    model writes without citations.

    `_llm` reuses one client across subjects. `record` is filled in place with every raw draft and
    its violations (RQ1/RQ2); it survives an UngroundedReport or LLMError.
    """
    rec = record if record is not None else Enforcement()
    t0 = time.perf_counter()
    try:
        return _generate(m, passages, cfg, _llm or LLM(cfg), rec)
    finally:
        rec.latency_s = round(time.perf_counter() - t0, 3)


def _generate(m: Measurements, passages: list[Chunk], cfg: Any, llm: LLM, rec: Enforcement) -> Report:
    labels = {f"P{i}": c for i, c in enumerate(passages, 1)}
    system = SYSTEM if labels else SYSTEM_NO_PASSAGES
    ver = int(cfg.get_path("guardrails.version", 1))  # v2, v3 are opt-in
    user = user_prompt(m, labels, neutral=ver >= 2)

    draft: ReportDraft = llm.complete_json(system, user, ReportDraft)  # type: ignore[assignment]

    # Pydantic accepts impression="": one retry that names the omission, then a refusal. No example
    # sentence here, because models copy it into the report.
    if not draft.impression.strip():
        log.warning("%s: empty impression -> retrying once", m.subject_id)
        rec.empty_retry = True
        _record(rec, draft, m, labels, empty=True, version=ver)
        draft = llm.complete_json(system, user + "\n\nYour previous answer left `impression` empty. "
                                  "Write the full report again, with the impression filled in.",
                                  ReportDraft)  # type: ignore[assignment]
        if not draft.impression.strip():
            _record(rec, draft, m, labels, empty=True, version=ver)
            rec.outcome = "refused"
            # a refusal to emit, filed as Status.LLM_ERROR
            raise guardrails.UngroundedReport(f"{m.subject_id}: the model returned an empty impression twice.")

    # The four invariants and repair loop (cmr/guardrails.py). A draft that still fails raises:
    # an ungrounded clinical report is worse than none.
    if cfg.get_path("llm.enforce_invariants", True):
        draft, repairs = guardrails.enforce(draft, m, labels, llm, system, user, cfg, record=rec)
        if repairs:
            log.warning("%s: guardrails applied %s", m.subject_id, "; ".join(repairs))
    else:  # still measured, so an unenforced ablation reports the RQ1 numbers
        _record(rec, draft, m, labels, version=ver)
        rec.outcome = "unenforced"

    report = resolve(draft, m.subject_id, labels)
    log.info("%s: report ok (%d citations, %d conflicts, %d tok)", m.subject_id, len(report.citations),
             len(report.conflicts), llm.last_usage.get("completion_tokens", 0))
    return report


def _record(rec: Enforcement, draft: ReportDraft, m: Measurements, labels: dict[str, Chunk],
            empty: bool = False, version: int = 1) -> None:
    """Log a draft that never reaches guardrails.enforce (empty, or enforcement off), so RQ1
    sees the model's first output."""
    v = [guardrails.EMPTY_IMPRESSION] if empty else []
    rest = guardrails.violations(draft, m, labels, version=version)
    # v2 and later report the empty impression themselves; drop the duplicate
    rest = [x for x in rest if x not in v] if version >= 2 else rest
    rec.attempts.append(Attempt(report=draft.model_dump(), violations=v + rest))


def resolve(draft: ReportDraft, subject_id: str, labels: dict[str, Chunk]) -> Report:
    """Turn every [P#] marker into a Citation and strip the markers from the prose, so
    `Citation.supports` is a verbatim sentence of the stored text.

    A label that names no passage is kept as its own chunk_id, so factcheck counts it as
    dangling; enforcement leaves none.
    """
    cites: list[Citation] = []
    seen: set[tuple[str, str]] = set()
    for text in (draft.findings, draft.impression, *draft.recommended_actions):
        for sentence, toks in sentences(text):
            for tok in toks:
                c = labels.get(tok)
                key = (c.chunk_id if c else tok, sentence)
                if key in seen:
                    continue
                seen.add(key)
                cites.append(Citation(chunk_id=key[0], supports=sentence, **(dict(
                    source=c.source, section=c.section, page=c.page,
                    class_of_recommendation=c.class_of_recommendation,
                    level_of_evidence=c.level_of_evidence) if c else {})))
    return Report(
        subject_id=subject_id,
        findings=strip_markers(draft.findings),
        impression=strip_markers(draft.impression),
        lvef_category=draft.lvef_category,
        citations=cites,
        recommended_actions=[strip_markers(a) for a in draft.recommended_actions],
        conflicts=list(draft.conflicts),
    )


def attach_conflicts(report: Report, passages: list[Chunk], cfg: Any, m: Measurements | None = None) -> Report:
    """With `conflicts.detect: true`, append the deterministic detector's findings
    (retrieve.detect_conflicts_v2) to `report.conflicts`, after the model's own. Each names both
    sides with source, page, class and verbatim statement, its scope (with the study's value from
    `m` against both criteria where the quantity is measured) and the resolution (never a winner
    across societies). Off by default, and the key is absent from configs/default.yaml; setting it
    changes config_id."""
    if not cfg.get_path("conflicts.detect", False):
        return report
    from .retrieve import detect_conflicts_v2, format_conflict

    found = [format_conflict(d, m) for d in detect_conflicts_v2(passages)] if passages else []
    for a, b in _pinned(cfg):  # `conflicts.pinned`: tested for every study, retrieved or not
        for d in detect_conflicts_v2([a, b]):
            line = format_conflict(d, m)
            if m is not None and d["scope"] == "measured" and _splits(d, m) and line not in found:
                found.append(line)
    return report.model_copy(update={"conflicts": [*report.conflicts, *found]}) if found else report


def _pinned(cfg: Any) -> list[tuple[Chunk, Chunk]]:
    """`conflicts.pinned: [[chunk_id, chunk_id], ...]`: known divergences on measured quantities,
    checked for every study because retrieval rarely brings both sides together (3 of 17 end to
    end). Example: ESC 2026 HFrEF = LVEF <50% (HFmrEF removed) vs ACC/AHA 2022 and the Malaysian
    CPG 2023, LVEF <=40%. A missing chunk id raises."""
    pairs = cfg.get_path("conflicts.pinned") or []
    if not pairs:
        return []
    from .config import artifacts

    idx = _chunk_index(str(artifacts(cfg, "corpus")))
    return [(idx[a], idx[b]) for a, b in pairs]


def _splits(d: dict, m: Measurements) -> bool:
    """True if the study's value meets one side's criterion and not the other's, so the divergence
    changes what this study is called (LVEF 45%: yes; 30% or 60%: no)."""
    from .retrieve import _MEASURED, _meets

    vals = {"LVEF": m.lvef_pct, "wall": m.max_wall_mm}
    for metric in d["metrics"]:
        if metric not in _MEASURED or vals.get(metric) is None:
            continue
        verdicts = {all(_meets(vals[metric], c) == "meets" for c in s["cuts"] if c.startswith(metric + " "))
                    for s in d["sides"]}
        if len(verdicts) == 2:
            return True
    return False


@functools.lru_cache(maxsize=4)
def _chunk_index(corpus_dir: str) -> dict[str, Chunk]:
    from pathlib import Path

    with open(Path(corpus_dir) / "chunks.jsonl") as f:
        return {c.chunk_id: c for c in (Chunk.model_validate_json(x) for x in f if x.strip())}



def generate_all(
    cfg: Any,
    measurements: list[Measurements],
    passages_by_subject: dict[str, list[Chunk]],
) -> list[Report]:
    """The whole cohort. A subject that fails after all retries is logged and skipped."""
    llm = LLM(cfg)
    reports: list[Report] = []
    for i, m in enumerate(measurements, 1):
        try:
            reports.append(generate(m, passages_by_subject.get(m.subject_id, []), cfg, _llm=llm))
        except Exception:  # noqa: BLE001 — the run continues; the loss is recorded
            log.exception("%s: report generation failed, skipping", m.subject_id)
        if i % 25 == 0:
            log.info("progress: %d/%d subjects, %d reports", i, len(measurements), len(reports))
    if len(reports) < len(measurements):
        log.error("%d/%d subjects produced no report", len(measurements) - len(reports), len(measurements))
    return reports
