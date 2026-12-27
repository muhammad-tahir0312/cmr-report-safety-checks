"""Full re-check: the saved first drafts scored again with checker version 3 (no model is run).

    python analysis/tools/rescore.py --config-file configs/hpc.yaml

Each first draft is checked against the measurements and the numbered passages its prompt printed.
Version 1 is recomputed as well and must reproduce every stored verdict, which proves the replay.
Only the checker changes: later drafts answered version 1's repair prompts and cannot be re-scored.
Writes generated/corrected_rule/rescore.json (percentage of first drafts flagged, per run).
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
import results as R
from rule import measurements, passages

from cmr import config
from cmr import guardrails as G
from cmr.types import Chunk, Measurements, ReportDraft

ART = R.REPO / "artifacts"
OUT = R.PAPER / "generated" / "corrected_rule"


def check(draft: ReportDraft, m: Measurements, labels: dict, version: int) -> list[str]:
    v = G.violations(draft, m, labels, version=version)
    if draft.impression.strip():
        return v
    return [G.EMPTY_IMPRESSION] + [x for x in v if x != G.EMPTY_IMPRESSION]


def flagged_pct(cfg, index: dict) -> float:
    run = ART / "runs" / cfg.config_id
    ms = {r["subject_id"]: measurements(r)
          for r in pd.read_parquet(run / "measurements.parquet").to_dict("records")}
    rag = cfg.get_path("retrieval.retriever") != "none"
    flags = []
    for e in R._jsonl(run / "enforcement.jsonl"):
        if not e["attempts"]:
            continue
        sid = e["subject_id"]
        labels = {f"P{i}": index[c] for i, c in enumerate(passages(run, sid), 1)} if rag else {}
        draft = ReportDraft(**e["attempts"][0]["report"])
        assert check(draft, ms[sid], labels, 1) == e["attempts"][0]["violations"], (cfg.config_id, sid)
        flags.append(bool({G.kind(x) for x in check(draft, ms[sid], labels, 3)} & set(R.INVARIANTS)))
    return round(100 * sum(flags) / len(flags), 1)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config-file")
    base = config.load(ap.parse_args().config_file)
    chunks = (Chunk.model_validate(x) for x in R._jsonl(ART / "corpus" / "chunks.jsonl"))
    index = {c.chunk_id: c for c in chunks}
    names = dict.fromkeys(n for pair in R.PAIRS for n in pair)
    out = {n: flagged_pct(config.load_experiment(n, base), index) for n in names}
    (OUT / "rescore.json").write_text(json.dumps(out, indent=2) + "\n")
    print(out)


if __name__ == "__main__":
    main()
