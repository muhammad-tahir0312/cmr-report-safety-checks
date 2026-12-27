"""Citation support (RQ3): does each cited passage support its sentence?

Judged after a run by one fixed open-weight model that is not a generator (no self-preference).
MedCite (Wang et al., arXiv 2506.06605, 2025) compared judges with medical experts:
Llama-3.1-8B-Instruct agreed best on citation precision (Cohen's kappa 0.54),
Mistral-7B-Instruct on recall (0.62), ahead of GPT-4o and a medical NLI model.
Metrics follow ALCE's sentence/citation distinction and MedCite's three levels:
  citation recall     per cited sentence, do its passages together support it
                      (full = 1, partial = 0.5, none = 0)
  citation precision  per citation, does that passage alone support it at least partially (as in
                      MedCite; ALCE conditions on full joint support and tests necessity, so the
                      scores are not equivalent and can differ in either direction)
Only cited sentences are judged, so citation omissions are not measured. The paper also reports
the fully supported sentence rate.

    cmr attribute --config gt_rag            # after `cmr run --config gt_rag`, ollama up
    cmr attribute --config gt_rag --limit 20
"""

from __future__ import annotations

import json
import logging
from typing import Literal

from pydantic import BaseModel

from .config import Config, artifacts
from .types import Chunk

log = logging.getLogger("cmr.attribution")

SYSTEM = """You check whether passages from clinical guidelines support one sentence of a cardiac \
MRI report.

Take the patient's own measurements in the sentence as given: they come from the scan, not from \
the passages. Judge the rest, that is the category, definition, threshold, interpretation or \
recommendation the sentence states, using only the passage text, without outside knowledge.

Answer "full" if the passages state or directly imply all of it, "partial" if they support some \
of it, and "none" if they support none of it."""


class Verdict(BaseModel):
    support: Literal["full", "partial", "none"]


_SCORE = {"full": 1.0, "partial": 0.5, "none": 0.0}


def _ask(llm, sentence: str, passages: list[Chunk]) -> str:
    body = "\n".join(f"<passage>\n{p.text.strip()}\n</passage>" for p in passages)
    v = llm.complete_json(SYSTEM, f"{body}\n\n<sentence>{sentence}</sentence>\n\nDo the passages support "
                                  f"the sentence? Answer as JSON.", Verdict)
    return v.support


def judge_report(report: dict, index: dict[str, Chunk], llm) -> list[dict]:
    """One row per citation: its own verdict (precision) and the joint verdict on all of the
    sentence's passages (recall, repeated on each row)."""
    by_sentence: dict[str, list[str]] = {}
    for c in report.get("citations", []):
        if c["chunk_id"] in index and c.get("supports"):
            by_sentence.setdefault(c["supports"], []).append(c["chunk_id"])
    rows = []
    for sentence, ids in by_sentence.items():
        joint = _ask(llm, sentence, [index[i] for i in ids]) if len(ids) > 1 else None
        for cid in ids:
            alone = _ask(llm, sentence, [index[cid]])
            rows.append({"subject_id": report["subject_id"], "sentence": sentence, "chunk_id": cid,
                         "alone": alone, "joint": joint or alone})
    return rows


def summary(rows: list[dict]) -> dict:
    """Partial-credit cited-sentence support and individual-passage support."""
    sentences = {(r["subject_id"], r["sentence"]): r["joint"] for r in rows}
    return {
        "n_citations": len(rows),
        "n_sentences": len(sentences),
        "citation_recall": sum(_SCORE[v] for v in sentences.values()) / len(sentences) if sentences else None,
        "citation_precision": sum(r["alone"] != "none" for r in rows) / len(rows) if rows else None,
    }


def run(cfg: Config, config_id: str, limit: int | None = None) -> dict:
    from .corpus import chunk_index
    from .llm import LLM

    judge_cfg = Config(dict(cfg) | {"llm": dict(cfg.llm) | {
        "provider": "ollama", "model": cfg.get_path("evaluation.judge_model", "llama3.1:8b"),
        "reasoning_effort": None}})
    llm = LLM(judge_cfg)
    rd = artifacts(cfg, "runs", config_id)
    reports = [json.loads(x) for x in (rd / "reports.jsonl").read_text().splitlines() if x.strip()]
    index = chunk_index(cfg)
    rows: list[dict] = []
    for i, r in enumerate(reports[:limit] if limit else reports, 1):
        try:
            rows += judge_report(r, index, llm)
        except Exception as e:  # noqa: BLE001 — one judge failure must not cost the run
            log.error("[%s] judge failed: %s", r.get("subject_id"), e)
        if i % 50 == 0:
            log.info("attribution: %d/%d reports", i, len(reports))
    (rd / "attribution.jsonl").write_text("\n".join(json.dumps(x) for x in rows))
    out = summary(rows) | {"judge": llm.model_id, "reports": len(reports[:limit] if limit else reports)}
    log.info("attribution %s: %s", config_id, out)
    return out
