"""Command-line entry point.

    cmr manifest                          build and verify the subject manifest
    cmr quantify --gt                     ground-truth EDV/ESV/LVEF/mass
    cmr segment  --dataset ACDC --ckpt acdc_sax
    cmr corpus                            build the guideline chunk index
    cmr run      --config full            the whole pipeline (--limit 20 for a subset)
    cmr corrupt / attribute / eval / doctor

Every run writes artifacts/runs/{config_id}/run.json with the git sha, package versions,
LLM model id, access date and corpus hash.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

from tqdm import tqdm

from . import config as cfgmod
from . import data, graph
from .types import Status

log = logging.getLogger("cmr.cli")


# Tracked paths that are not code: documents never synced to the cluster, and outputs
# regenerated there.
_NOT_CODE = ("project-materials/", "paper/generated/")


def _git_sha() -> str:
    """Short commit hash, with "-dirty" when tracked code differs from it.

    Paths in _NOT_CODE are ignored.
    """
    def git(*a: str) -> str:
        return subprocess.check_output(["git", *a], stderr=subprocess.DEVNULL, text=True).strip()

    try:
        # Filtered here because git 1.8.3 (on the cluster) rejects the ":(exclude)" pathspec.
        dirty = [ln for ln in git("status", "--porcelain", "--untracked-files=no").splitlines()
                 if not ln.split(maxsplit=1)[-1].lstrip('"').startswith(_NOT_CODE)]
        return git("rev-parse", "--short=7", "HEAD") + ("-dirty" if dirty else "")
    except Exception:
        return "not-a-git-repo"


def resolved_llm_model(cfg) -> str | None:
    """The model id the run will call, resolved as in cmr/llm.py:

    $CMR_LLM_MODEL, then llm.providers.<provider>.model, then llm.model.
    """
    provider = cfg.llm.provider
    if provider == "none":
        return None  # the template baseline calls no model
    return (os.environ.get("CMR_LLM_MODEL")
            or cfg.get_path(f"llm.providers.{provider}.model")
            or cfg.llm.model)


def write_provenance(cfg, config_id: str, **scope) -> Path:
    """Write run.json: model version, access date, package versions and run settings."""
    pkgs = {}
    for p in ("torch", "numpy", "nibabel", "transformers", "faiss-cpu", "openai",
              "langgraph", "monai", "pydantic"):
        try:
            pkgs[p] = version(p)
        except Exception:
            pass
    corpus = cfgmod.artifacts(cfg, "corpus") / "chunks.jsonl"  # honours corpus.root
    rec = {
        "config_id": config_id,
        "experiment": cfg.get("experiment", "default"),
        "started_at": datetime.now(timezone.utc).astimezone().isoformat(),  # noqa: UP017 (py3.10 on DICC)
        "git_sha": _git_sha(),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "device": cfgmod.device(cfg),
        "packages": pkgs,
        "llm_provider": cfg.llm.provider,
        "llm_model_id": resolved_llm_model(cfg),
        "llm_model_digest": _ollama_digest(cfg),
        "llm_access_date": datetime.now().date().isoformat(),
        "llm_reasoning_effort": cfg.llm.get_path("reasoning_effort", None),  # MI-CLEAR-LLM / REFINE
        "retrieval": dict(cfg.retrieval),
        "segmentation": dict(cfg.segmentation),
        "orchestration": dict(cfg.orchestration),
        "seeds": cfg.compute.seeds,
        "corpus_sha256": _sha256(corpus) if corpus.exists() else None,
        # e.g. OLLAMA_CONTEXT_LENGTH (context size) and LLAMA_ARG_THREADS (summation order):
        # both can change what a run computes
        "env": {k: v for k, v in os.environ.items()
                if k.startswith(("CMR_", "OLLAMA_", "LLAMA_ARG_"))},
        # Which subjects were run; analysis/tools/results.py refuses to report a run with a limit.
        **scope,
    }
    out = cfgmod.artifacts(cfg, "runs", config_id) / "run.json"
    out.write_text(json.dumps(rec, indent=2))
    log.info("provenance -> %s", out)
    return out


def _ollama_digest(cfg) -> str | None:
    """Weights digest behind an ollama tag, since a tag can be re-pushed upstream.

    None for other providers or when the server is not reachable.
    """
    if cfg.llm.provider != "ollama":
        return None
    try:
        import requests

        base = os.environ.get("CMR_OLLAMA_BASE_URL") or cfg.get_path("llm.providers.ollama.base_url")
        tags = requests.get(f"{base.removesuffix('/v1')}/api/tags", timeout=5).json()["models"]
        return next((t["digest"] for t in tags if t["name"] == resolved_llm_model(cfg)), None)
    except Exception:
        return None


def _sha256(p: Path) -> str:
    import hashlib

    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 20), b""):
            h.update(blk)
    return h.hexdigest()


def cmd_doctor(a) -> None:
    cfg = cfgmod.load(a.config_file)
    print(f"device            : {cfgmod.device(cfg)}")
    print(f"data_root         : {cfg.paths.data_root}")
    for name, p in [("ACDC", cfg.paths.acdc), ("M&Ms", cfg.paths.mnms), ("M&Ms-2", cfg.paths.mnms2)]:
        print(f"  {name:<8}        : {'OK' if Path(p).is_dir() else 'MISSING'}  {p}")
    art = Path(cfg.paths.artifacts)
    # The index is per embedder (retrieve.build_index).
    for f in ["manifest.parquet", "gt_measurements.parquet", "corpus/chunks.jsonl",
              f"corpus/index_{cfg.retrieval.embedder}.faiss"]:
        print(f"  {f:<24}: {'OK' if (art / f).exists() else '-'}")
    print(f"llm               : {cfg.llm.provider} / {cfg.llm.model}")
    try:
        from .llm import LLM

        LLM(cfg).ping()
        print("  llm reachable   : OK")
    except Exception as e:
        print(f"  llm reachable   : FAIL ({e})")


def cmd_manifest(a) -> None:
    cfg = cfgmod.load(a.config_file)
    df = data.build_manifest(cfg, verify=True)
    print(df.groupby(["dataset", "split"]).size().to_string())
    print(f"\n{len(df)} subjects, all passed the canonical label-order assertion.")


def cmd_quantify(a) -> None:
    from . import quantify

    cfg = cfgmod.load(a.config_file)
    df = quantify.run_groundtruth(cfg)
    print(df.groupby("lvef_category").size().to_string())


def cmd_segment(a) -> None:
    from . import seg

    cfg = cfgmod.load(a.config_file)
    if a.ckpt:
        cfg["segmentation"] = dict(cfg.segmentation) | {"checkpoint": a.ckpt}
    seg.run_dataset(cfg, a.dataset, cfg.segmentation.checkpoint)


def cmd_corpus(a) -> None:
    from . import corpus, retrieve

    cfg = cfgmod.load(a.config_file)
    chunks = corpus.build_corpus(cfg)
    print(f"{len(chunks)} chunks")
    retrieve.build_index(cfg)


def _run_id(cfg, a) -> str:
    """Run directory name. A --limit or partial-dataset run gets its own, since config_id does
    not include them.
    """
    cid = cfg.config_id
    if a.limit:
        cid += f"_limit{a.limit}"
    if sorted(a.datasets) != ["ACDC", "MnMs", "MnMs2"]:
        cid += "_" + "-".join(sorted(a.datasets))
    return cid


def cmd_run(a) -> None:
    cfg = cfgmod.load_experiment(a.config, cfgmod.load(a.config_file))
    cid = _run_id(cfg, a)
    write_provenance(cfg, cid, datasets=a.datasets, limit=a.limit)
    log.info("run %s -> artifacts/runs/%s", a.config, cid)

    d = graph.Deps(cfg=cfg)
    if cfg.segmentation.backend != "groundtruth":
        from .seg import Segmenter

        d.segmenter = Segmenter(cfg)
    if cfg.retrieval.mode != "none":
        from .retrieve import Retriever

        d.retriever = Retriever(cfg)
    if cfg.llm.provider != "none":
        from .llm import LLM

        d.llm = LLM(cfg)  # once per run, not once per subject

    subs = list(data.load_all(cfg, tuple(a.datasets)))
    if a.limit:
        subs = subs[: a.limit]

    ok = refused = llm_refused = failed = 0
    meas, segm, reports, fids, enfs, fails = [], [], [], [], [], []
    for s in tqdm(subs, desc=a.config):
        try:
            st = graph.run_subject(s, d, cid)
            graph.write_trace(cfg, cid, st)
            graph.write_report(cfg, cid, st)

            if st.measurements or st.refused:  # a label-order refusal has no measurements
                meas.append(
                    (st.measurements.model_dump() if st.measurements else {"subject_id": s.subject_id})
                    | {
                        "dataset": s.dataset,
                        "split": s.split,
                        "gate_passed": bool(st.gate.passed) if st.gate else True,
                        "gate_violations": ";".join(st.gate.violations) if st.gate else "",
                        "status": st.status.value,
                        "iterations": st.iteration,
                    }
                )
            # Dice/HD95 of the predicted mask. Skipped with the groundtruth backend, where the
            # mask is the ground truth.
            if cfg.segmentation.backend != "groundtruth" and s.has_gt and d.mask_ed is not None:
                from . import eval as _ev

                segm.append(
                    {"subject_id": s.subject_id}
                    | _ev.segmentation_metrics(d.mask_ed, s.gt_ed, s.spacing_mm)
                )
            if st.report:
                reports.append(st.report.model_dump())
            if st.fidelity:
                fids.append(st.fidelity.model_dump())
            # Every LLM-written report, emitted or refused: RQ1 needs the refused ones too.
            if st.enforcement:
                enfs.append({"subject_id": s.subject_id, "dataset": s.dataset}
                            | st.enforcement.model_dump())

            # Count separately: a guardrail refusal (LLM_ERROR) emitted no report.
            refused += st.refused
            llm_refused += st.status is Status.LLM_ERROR
            ok += st.report is not None
        except Exception as e:
            failed += 1
            # Kept as well as logged: the paper tables must account for every subject, e.g. one
            # whose predicted mask fails the label-order check.
            fails.append({"subject_id": s.subject_id, "dataset": s.dataset,
                          "error": type(e).__name__, "message": str(e)[:500]})
            log.error("[%s] %s: %s", s.subject_id, type(e).__name__, e)
            if a.strict:
                raise

    # Files read by eval.py; enforcement.jsonl and failures.jsonl are for the paper analysis.
    rd = cfgmod.artifacts(cfg, "runs", cid)
    if meas:
        __import__("pandas").DataFrame(meas).to_parquet(rd / "measurements.parquet", index=False)
    if segm:
        __import__("pandas").DataFrame(segm).to_parquet(rd / "seg_metrics.parquet", index=False)
    for name, rows in (("reports.jsonl", reports), ("fidelity.jsonl", fids),
                       ("enforcement.jsonl", enfs), ("failures.jsonl", fails)):
        if rows:
            (rd / name).write_text("\n".join(json.dumps(r, default=str) for r in rows))

    print(f"\n{a.config}: {ok} reported, {refused} REFUSED (gate), "
          f"{llm_refused} REFUSED (report guardrails / LLM), {failed} errored")
    print(f"artifacts/runs/{cid}/")


def cmd_corrupt(a) -> None:
    from . import corrupt

    cfg = cfgmod.load_experiment(a.config, cfgmod.load(a.config_file))
    cid = _run_id(cfg, a)
    write_provenance(cfg, cid, datasets=a.datasets, limit=a.limit)
    df = corrupt.run(cfg, cid, tuple(a.datasets), a.limit)
    print(df.groupby(["corruption", "severity"]).refused.agg(["mean", "size"]).to_string())
    print(f"artifacts/runs/{cid}/corruption.parquet")


def cmd_attribute(a) -> None:
    from . import attribution

    cfg = cfgmod.load_experiment(a.config, cfgmod.load(a.config_file))
    print(json.dumps(attribution.run(cfg, cfg.config_id, a.limit), indent=2))


def cmd_eval(a) -> None:
    from . import eval as ev

    cfg = cfgmod.load_experiment(a.config, cfgmod.load(a.config_file))
    m = ev.evaluate_run(cfg, cfg.config_id)
    print(json.dumps(m, indent=2, default=str))


def main() -> None:
    p = argparse.ArgumentParser("cmr", description="Multi-agent cardiac MRI analysis")
    p.add_argument("--config-file", default=None, help="override configs/default.yaml")
    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("doctor").set_defaults(fn=cmd_doctor)
    sub.add_parser("manifest").set_defaults(fn=cmd_manifest)

    q = sub.add_parser("quantify")
    q.add_argument("--gt", action="store_true", default=True)
    q.set_defaults(fn=cmd_quantify)

    s = sub.add_parser("segment")
    s.add_argument("--dataset", required=True, choices=["ACDC", "MnMs", "MnMs2"])
    s.add_argument("--ckpt", default=None)
    s.set_defaults(fn=cmd_segment)

    sub.add_parser("corpus").set_defaults(fn=cmd_corpus)

    r = sub.add_parser("run")
    r.add_argument("--config", default="full", help="a row of configs/experiments.yaml")
    r.add_argument("--datasets", nargs="+", default=["ACDC", "MnMs", "MnMs2"])
    r.add_argument("--limit", type=int, default=None)
    r.add_argument("--strict", action="store_true", help="crash on the first subject error")
    r.set_defaults(fn=cmd_run)

    c = sub.add_parser("corrupt", help="RQ4: the gate on corrupted expert masks")
    c.add_argument("--config", default="corruption")
    c.add_argument("--datasets", nargs="+", default=["ACDC", "MnMs", "MnMs2"])
    c.add_argument("--limit", type=int, default=None)
    c.set_defaults(fn=cmd_corrupt)

    at = sub.add_parser("attribute", help="RQ3: does each cited passage support its sentence?")
    at.add_argument("--config", default="gt_rag")
    at.add_argument("--limit", type=int, default=None)
    at.set_defaults(fn=cmd_attribute)

    e = sub.add_parser("eval")
    e.add_argument("--config", default="full")
    e.set_defaults(fn=cmd_eval)

    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
