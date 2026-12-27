"""LangGraph state machine over Agents 1-4 (segmentation, quantification, report, explanation).

    segment -> quantify -> gate -> retrieve -> report -> factcheck -> xai
    gate fails: recover (TTA) -> segment, or refuse once max_iterations is spent
    value near a guideline cut-point: recompute (TTA) -> segment
    recompute fails the gate: keep_first -> retrieve (keep_first_on_remeasure_fail)

A refused study ends with status FAILED_SEGMENTATION and no report.
"""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from langgraph.graph import END, StateGraph

from . import quantify
from .checks import LabelOrderError
from .config import Config, artifacts
from .types import Enforcement, GateResult, RunState, Status, Subject

log = logging.getLogger("cmr.graph")


@dataclass
class Deps:
    """Heavy objects built once and shared across subjects, plus per-subject scratch."""

    cfg: Config
    segmenter: Any = None  # cmr.seg.Segmenter
    retriever: Any = None  # cmr.retrieve.Retriever
    llm: Any = None  # cmr.llm.LLM
    # RQ4: (mask_ed, mask_es) -> corrupted copies, applied after segmentation and before
    # quantification. Set only by `cmr corrupt` (cmr/corrupt.py).
    corrupt: Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, np.ndarray]] | None = None

    # Per-subject scratch. Masks are numpy arrays, kept out of the serialised state.
    subject: Subject | None = None
    mask_ed: np.ndarray | None = None
    mask_es: np.ndarray | None = None
    ent_ed: np.ndarray | None = None
    ent_es: np.ndarray | None = None
    tta: bool = False
    timings: dict[str, float] = field(default_factory=dict)
    # For keep_first_on_remeasure_fail: the first pass that `recompute` re-measured, as
    # (measurements, gate, mask_ed, mask_es, ent_ed, ent_es).
    first: tuple | None = None

    # Optional live sink, called from run_subject's thread with each event as it is recorded.
    on_event: Callable[[dict], None] | None = None


def _emit(d: Deps, s: RunState, node: str, **kw) -> None:
    s.log(node, **kw)
    if d.on_event is not None:
        d.on_event(s.events[-1])


def _timed(name: str, d: Deps):
    class _T:
        def __enter__(self_):
            self_.t = time.perf_counter()
            return self_

        def __exit__(self_, *a):
            d.timings[name] = d.timings.get(name, 0.0) + time.perf_counter() - self_.t

    return _T()


# Nodes
def _node_segment(d: Deps):
    def run(s: RunState) -> dict:
        cfg, subj = d.cfg, d.subject
        backend = cfg.segmentation.backend

        with _timed("segment", d):
            if backend == "groundtruth":
                # Expert masks stand in for the segmenter.
                d.mask_ed, d.mask_es = subj.gt_ed, subj.gt_es
                d.ent_ed = d.ent_es = None
            else:
                seg = d.segmenter
                seg.tta = d.tta  # turned on by the retry loops
                # Spacing is required: CineMA was fine-tuned on a 1 mm in-plane grid.
                try:
                    d.mask_ed, d.ent_ed = seg.segment(subj.img_ed, subj.spacing_mm)
                    # crop_from: ed -> the ES window is the ED one (CineMA crops both phases there)
                    c = getattr(seg, "last_centre", None) if cfg.get_path("segmentation.crop_from") == "ed" else None
                    d.mask_es, d.ent_es = seg.segment(subj.img_es, subj.spacing_mm, centre=c)
                except LabelOrderError as e:
                    # A prediction whose myocardium does not surround its LV cannot be measured:
                    # refuse, as for a gate failure, and record why.
                    d.mask_ed = d.mask_es = None
                    _emit(d, s, "segment", backend=backend, tta=d.tta, label_order_error=str(e)[:200])
                    return {"gate": GateResult(passed=False, violations=["label_order"]),
                            "status": Status.FAILED_SEGMENTATION, "events": s.events}
            if d.corrupt is not None:
                d.mask_ed, d.mask_es = d.corrupt(d.mask_ed, d.mask_es)

        _emit(d, s, "segment", backend=backend, tta=d.tta, corrupted=d.corrupt is not None)
        return {"events": s.events}

    return run


def _node_quantify(d: Deps):
    def run(s: RunState) -> dict:
        with _timed("quantify", d):
            m = quantify.measure(
                d.mask_ed,
                d.mask_es,
                d.subject.spacing_mm,
                s.subject_id,
                d.cfg,
                source="groundtruth"
                if d.cfg.segmentation.backend == "groundtruth"
                else "predicted",
                sex=d.subject.sex,
                bsa_m2=d.subject.bsa_m2,
            )
        _emit(
            d,
            s,
            "quantify",
            lvef=round(m.lvef_pct, 2),
            lvef_category=m.lvef_category,
            descriptors=m.descriptors,
            near_boundary=m.near_boundary,
        )
        return {"measurements": m, "events": s.events}

    return run


def _node_gate(d: Deps):
    def run(s: RunState) -> dict:
        if not d.cfg.orchestration.gate:
            # no_gate ablation: pass everything through, including bad masks
            g = GateResult(passed=True, violations=[])
            _emit(d, s, "gate", enabled=False)
            return {"gate": g, "status": Status.OK, "events": s.events}
        with _timed("gate", d):
            g = quantify.gate(s.measurements, d.mask_ed, d.mask_es, d.cfg)
        _emit(d, s, "gate", passed=g.passed, violations=g.violations)
        # A pass clears the GATE_FAILED that `recover` set on an earlier iteration.
        return {"gate": g, "status": Status.OK if g.passed else s.status, "events": s.events}

    return run


def _node_recover(d: Deps):
    """Retry a gate failure with TTA while the iteration budget lasts."""

    def run(s: RunState) -> dict:
        d.tta = True
        _emit(d, s, "recover", reason="gate_failed", violations=s.gate.violations)
        log.info("[%s] gate failed %s -> retry with TTA", s.subject_id, s.gate.violations)
        return {"iteration": s.iteration + 1, "status": Status.GATE_FAILED, "events": s.events}

    return run


def _node_recompute(d: Deps):
    """Re-measure with TTA when a value is near a guideline decision boundary.

    Guideline knowledge only requests a better measurement; it never edits voxels.
    """

    def run(s: RunState) -> dict:
        d.tta = True
        m = s.measurements
        if d.cfg.get_path("orchestration.keep_first_on_remeasure_fail", False):
            d.first = (m, s.gate, d.mask_ed, d.mask_es, d.ent_ed, d.ent_es)
        _emit(
            d,
            s,
            "recompute",
            reason="near_decision_boundary",
            lvef=round(m.lvef_pct, 2),
            lvef_category=m.lvef_category,
        )
        log.info(
            "[%s] LVEF %.1f%% is near a guideline cut-point -> re-measuring with TTA",
            s.subject_id,
            m.lvef_pct,
        )
        return {"iteration": s.iteration + 1, "events": s.events}

    return run


def _node_keep_first(d: Deps):
    """Report the first pass when the TTA re-measurement of a near-boundary study fails the gate.

    Opt-in via `orchestration.keep_first_on_remeasure_fail`. Both passes are traced.
    """

    def run(s: RunState) -> dict:
        m0, g0, d.mask_ed, d.mask_es, d.ent_ed, d.ent_es = d.first
        _emit(d, s, "keep_first", reason="remeasure_failed_gate", lvef_first=round(m0.lvef_pct, 2),
              lvef_remeasured=round(s.measurements.lvef_pct, 2), remeasure_violations=s.gate.violations,
              lvef_category=m0.lvef_category)
        log.info("[%s] re-measurement failed the gate %s -> keeping the first pass (LVEF %.1f%%)",
                 s.subject_id, s.gate.violations, m0.lvef_pct)
        return {"measurements": m0, "gate": g0, "status": Status.OK, "events": s.events}

    return run


def _node_refuse(d: Deps):
    """Unusable mask and no retries left: end without a report."""

    def run(s: RunState) -> dict:
        _emit(d, s, "refuse", violations=s.gate.violations if s.gate else [])
        log.warning(
            "[%s] REFUSING to diagnose: segmentation failed the plausibility gate (%s)",
            s.subject_id,
            s.gate.violations if s.gate else "unknown",
        )
        return {"status": Status.FAILED_SEGMENTATION, "report": None, "events": s.events}

    return run


def _node_retrieve(d: Deps):
    def run(s: RunState) -> dict:
        if d.cfg.retrieval.mode == "none" or d.retriever is None:
            _emit(d, s, "retrieve", mode="none", n=0)  # no-RAG ablation
            return {"passages": [], "events": s.events}
        from .retrieve import build_queries

        with _timed("retrieve", d):
            # One query per finding Agent 2 described: a single query built from the HF category
            # gave only 19 distinct passage sets for 819 subjects.
            passages = d.retriever.retrieve_many(build_queries(s.measurements))
        _emit(
            d,
            s,
            "retrieve",
            mode=d.cfg.retrieval.mode,
            n=len(passages),
            chunks=[p.chunk_id for p in passages],
        )
        return {"passages": passages, "events": s.events}

    return run


def _node_report(d: Deps):
    def run(s: RunState) -> dict:
        from .guardrails import UngroundedReport
        from .llm import LLMError

        enf = None
        with _timed("report", d):
            if d.cfg.llm.provider == "none":
                from baselines.template_report import template_report

                rep = template_report(s.measurements, d.cfg)  # zero-LLM baseline
            else:
                from . import report as report_mod

                # d.llm is built once per run (cli.py): an LLM per subject re-handshakes the client
                # and on a local backend can force a model reload (about 20 s of about 134 s per subject).
                enf = Enforcement()  # filled in place, so it survives the raise below
                try:
                    rep = report_mod.generate(
                        s.measurements, s.passages, d.cfg, _llm=d.llm, record=enf
                    )
                except (UngroundedReport, LLMError) as e:
                    enf.outcome = enf.outcome or "llm_error"
                    # UngroundedReport: the model could not satisfy the invariants (every citation
                    # resolves, every number is traceable, the diagnosis is non-empty). LLMError: it
                    # never produced a schema-valid report. There is no best-effort fallback, as an
                    # ungrounded clinical report is worse than none. cli.py counts these separately.
                    _emit(d, s, "report", refused=True, error=type(e).__name__,
                          reason=str(e)[:200], outcome=enf.outcome,
                          n_attempts=len(enf.attempts), attempts=enf.model_dump()["attempts"])
                    log.error("[%s] REFUSING to emit a report (%s): %s",
                              s.subject_id, type(e).__name__, e)
                    return {"status": Status.LLM_ERROR, "report": None, "enforcement": enf,
                            "events": s.events}
            from .report import attach_conflicts

            # no-op unless conflicts.detect
            rep = attach_conflicts(rep, s.passages, d.cfg, s.measurements)
        _emit(
            d,
            s,
            "report",
            n_citations=len(rep.citations),
            lvef_category=rep.lvef_category,
            n_conflicts=len(rep.conflicts),
            outcome=enf.outcome if enf else None,
            n_attempts=len(enf.attempts) if enf else 0,
            # Every draft and its violations, written per subject because enforcement.jsonl is
            # only written when the run ends.
            attempts=enf.model_dump()["attempts"] if enf else [],
        )
        return {"report": rep, "enforcement": enf, "events": s.events}

    return run


def _node_factcheck(d: Deps):
    def run(s: RunState) -> dict:
        if s.report is None:  # the report node refused; there is nothing to score
            return {"events": s.events}
        from .factcheck import check

        index = d.retriever.index if d.retriever is not None else {}
        with _timed("factcheck", d):
            f = check(s.report, s.measurements, index)
        _emit(
            d,
            s,
            "factcheck",
            numeric=round(f.numeric_fidelity, 3),
            citation=round(f.citation_fidelity, 3),
        )
        return {"fidelity": f, "events": s.events}

    return run


def _node_xai(d: Deps):
    def run(s: RunState) -> dict:
        if s.report is None:
            return {"events": s.events}
        if not d.cfg.xai.get("save_overlays", True) or d.cfg.segmentation.backend == "groundtruth":
            return {"events": s.events}
        try:
            from .xai import explain

            with _timed("xai", d):
                ex = explain(
                    d.subject,
                    d.mask_ed,
                    d.ent_ed,
                    s.report,
                    d.cfg,
                    model=getattr(d.segmenter, "models", None) or None,
                )
            _emit(d, s, "xai", n=len(ex))
            return {"explanations": ex, "events": s.events}
        except Exception as e:  # XAI is a renderer; it must never sink a whole run
            log.warning("[%s] xai failed: %s", s.subject_id, e)
            _emit(d, s, "xai", error=str(e))
            return {"events": s.events}

    return run


# Routing
def _route_after_gate(d: Deps):
    max_iter = d.cfg.orchestration.max_iterations

    keep = d.cfg.get_path("orchestration.keep_first_on_remeasure_fail", False)

    def route(s: RunState) -> str:
        if not s.gate.passed:
            if keep and d.first is not None:
                return "keep_first"
            # With TTA already on, a retry repeats the same deterministic pass (identical in
            # 174/174 traces of one run), so with keep_first on no budget is spent on it.
            if s.iteration < max_iter and not (keep and d.tta):
                return "recover"
            return "refuse" if d.cfg.orchestration.refuse_on_gate_failure else "retrieve"

        # Gate passed: is the value near a clinical decision boundary?
        if (
            d.cfg.orchestration.feedback
            and s.measurements.near_boundary
            and s.iteration < max_iter
            and not d.tta  # TTA already applied, a second pass would change nothing
        ):
            return "recompute"
        return "retrieve"

    return route


def build(d: Deps):
    g = StateGraph(RunState)
    for name, fn in [
        ("segment", _node_segment(d)),
        ("quantify", _node_quantify(d)),
        ("gate", _node_gate(d)),
        ("recover", _node_recover(d)),
        ("recompute", _node_recompute(d)),
        ("refuse", _node_refuse(d)),
        ("keep_first", _node_keep_first(d)),
        ("retrieve", _node_retrieve(d)),
        ("report", _node_report(d)),
        ("factcheck", _node_factcheck(d)),
        ("xai", _node_xai(d)),
    ]:
        g.add_node(name, fn)

    g.set_entry_point("segment")
    g.add_conditional_edges(
        "segment",
        lambda s: "refuse" if s.status is Status.FAILED_SEGMENTATION else "quantify",
        {"refuse": "refuse", "quantify": "quantify"},
    )
    g.add_edge("quantify", "gate")
    g.add_conditional_edges(
        "gate",
        _route_after_gate(d),
        {
            "recover": "recover",
            "recompute": "recompute",
            "refuse": "refuse",
            "retrieve": "retrieve",
            "keep_first": "keep_first",
        },
    )
    g.add_edge("recover", "segment")  # bounded loops
    g.add_edge("recompute", "segment")
    g.add_edge("keep_first", "retrieve")
    g.add_edge("refuse", END)  # no report is emitted on this path
    g.add_edge("retrieve", "report")
    g.add_edge("report", "factcheck")
    g.add_edge("factcheck", "xai")
    g.add_edge("xai", END)
    return g.compile()


def run_subject(subject: Subject, d: Deps, config_id: str = "") -> RunState:
    d.subject = subject
    d.tta = d.cfg.segmentation.tta
    d.timings = {}
    d.first = None
    app = build(d)
    init = RunState(subject_id=subject.subject_id, dataset=subject.dataset, config_id=config_id)
    # recursion_limit guards against a routing bug; the loops are already bounded by
    # max_iterations.
    out = app.invoke(init, {"recursion_limit": 50})
    state = RunState(**out) if isinstance(out, dict) else out
    state.events.append({"node": "_timings", **{k: round(v, 3) for k, v in d.timings.items()}})
    return state


def write_trace(cfg: Config, config_id: str, s: RunState) -> Path:
    """Write the per-subject audit trail: which node ran, in what order, with what verdict."""
    out = artifacts(cfg, "runs", config_id, "traces") / f"{s.subject_id}.jsonl"
    with open(out, "w") as f:
        for e in s.events:
            f.write(json.dumps(e, default=str) + "\n")
    return out


def write_report(cfg: Config, config_id: str, s: RunState) -> Path | None:
    if s.report is None:
        return None
    out = artifacts(cfg, "runs", config_id, "reports") / f"{s.subject_id}.json"
    payload = {
        "report": s.report.model_dump(),
        "measurements": s.measurements.model_dump() if s.measurements else None,
        "fidelity": s.fidelity.model_dump() if s.fidelity else None,
        "status": s.status.value,
        "iterations": s.iteration,
        "explanations": [e.model_dump() for e in s.explanations],
        # Tells a viewer which dataset loader to render this subject's images from.
        "dataset": s.dataset,
    }
    out.write_text(json.dumps(payload, indent=2, default=str))
    return out
