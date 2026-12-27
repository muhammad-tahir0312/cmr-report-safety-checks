"""Bounds on the enforcement outcomes under the corrected rules, with no model call.

    python analysis/tools/bounds.py --config-file configs/hpc.yaml

A saved trajectory holds under the corrected rules only up to the first attempt whose violation list
changes: if the list empties, that attempt is accepted (known outcome); if it changes but stays
non-empty and a repair prompt followed, the outcome is unknown without rerunning the model; if
nothing changes, the outcome stays as run.
Refusal bounds = known refusals .. known refusals + unknown.
Writes generated/corrected_rule/bounds.{json,tex}, with rescore.py's comparator cross-check.
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter

import results as R
from rule import HYP, attempt_violations, passages

from cmr import config, factcheck
from cmr.guardrails import kind

ART = R.REPO / "artifacts"
OUT = R.PAPER / "generated" / "corrected_rule"


FAULTS = {  # a removed message belongs to one of the four corrected faults
    "hypertrophy": lambda v: HYP in v,
    "citation": lambda v: kind(v) == "citation",
    "number": lambda v: kind(v) == "number",
    "treatment": lambda v: "recommends a treatment" in v,
}
# An unseen-data flag on a sentence that only says something was not assessed.
DISCLAIMER = re.compile(
    r"^no .{0,90}\b(?:was|were) (?:available|performed|acquired|assessed)|"
    r"cannot (?:show|assess|be assessed|determine)|\bnot (?:assessed|available|evaluated|performed|acquired)")


def disclaims(message: str) -> bool:
    quoted = re.search(r"UNSEEN DATA: '(.*?)' asserts", message)
    return bool(quoted and DISCLAIMER.search(quoted[1]))


def outcome(e: dict) -> str:
    if e["outcome"] not in ("clean", "repaired", "stripped", "refused"):
        return e["outcome"]
    attempts = e["attempts"]
    for i, a in enumerate(attempts):
        new = attempt_violations(a, "corrected")
        if new == a["violations"]:
            continue
        if not new:
            # A regenerated empty draft precedes the first checked one; it is not a repair.
            return "clean" if i == int(e["empty_retry"]) else "repaired"
        if i < len(attempts) - 1:
            return "unknown"
        # Last attempt: removing bracketed text can clear citation and number flags but no others.
        return "unknown" if e["outcome"] == "refused" and {kind(v) for v in new} <= {"citation", "number"} else e["outcome"]
    return e["outcome"]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--config-file")
    base = config.load(ap.parse_args().config_file)
    num: dict[str, object] = {}
    rescore = json.loads((OUT / "rescore.json").read_text())
    changed_total = unknown_total = 0
    for name in dict.fromkeys(n for pair in R.PAIRS for n in pair):
        cid = config.load_experiment(name, base).config_id
        rows = R.enforcement(ART / "runs" / cid)
        known = Counter(outcome(e) for e in rows)
        k = f"bounds.{name}"
        num[f"{k}.n"] = len(rows)
        for o in ("clean", "repaired", "stripped", "refused", "llm_error", "unknown"):
            num[f"{k}.{o}"] = known[o]
        num[f"{k}.clean_pct"] = f"{100 * known['clean'] / len(rows):.1f}"
        num[f"{k}.clean_as_run"] = sum(e["outcome"] == "clean" for e in rows)
        num[f"{k}.refused_max"] = known["refused"] + known["unknown"]
        num[f"{k}.refused_as_run"] = sum(e["outcome"] == "refused" for e in rows)
        num[f"{k}.outcome_changed"] = sum(outcome(e) not in (e["outcome"], "unknown") for e in rows)
        num[f"{k}.flag_removed_first"] = sum(
            attempt_violations(e["attempts"][0], "corrected") != e["attempts"][0]["violations"]
            for e in rows if e["attempts"])
        num[f"checker_v2.{name}.pct"] = f"{rescore[name]:.1f}"
        assert sum(known.values()) == len(rows)
        changed_total += num[f"{k}.outcome_changed"]
        unknown_total += known["unknown"]
        print(f"{name:20s} as run {dict(Counter(e['outcome'] for e in rows))} -> {dict(known)}")
    num["bounds.changed.total"], num["bounds.unknown.total"] = f"{changed_total:,}", unknown_total
    # Rule check at study level: "reclassified" drafts lose every flag under the corrected rules;
    # corrected and comparator rules must flag the same first drafts. Then, for the first drafts: the
    # drafts that lost a flag to each correction, and what the remaining flags are about.
    count: Counter = Counter()
    other: dict[str, dict[str, bool]] = {}  # first drafts still flagged when heart-failure flags are left out
    invariants = set(R.INVARIANTS)
    text = {c["chunk_id"]: c["text"] for c in R._jsonl(ART / "corpus" / "chunks.jsonl")}
    for name in dict.fromkeys(n for pair in R.PAIRS for n in pair):
        run_dir = ART / "runs" / config.load_experiment(name, base).config_id
        arm, other[name] = "without" if "no_rag" in name else "with", {}
        for e in R.enforcement(run_dir):
            if not e["attempts"]:
                continue
            old, new, strict = (attempt_violations(e["attempts"][0], r) for r in ("published", "corrected", "comparator"))
            run, a, b = (bool({kind(v) for v in x} & invariants) for x in (old, new, strict))
            count["bounds.rules_differ"] += a != b
            count["bounds.reclassified"] += run and not a
            num[f"bounds.{name}.cleared_first"] = num.get(f"bounds.{name}.cleared_first", 0) + (run and not a)
            for fault, belongs in FAULTS.items():
                count[f"bounds.fault.{fault}.{arm}"] += sum(map(belongs, old)) > sum(map(belongs, new))
            left = [v for v in new if kind(v) in invariants]
            count["bounds.disclaimer_only"] += bool(left) and all(map(disclaims, left))
            heart_failure = ["heart-failure diagnosis" in v for v in left]
            count[f"flags.{name}.heart_failure"] += any(heart_failure)
            other[name][e["subject_id"]] = not all(heart_failure)
            numbers = [v for v in left if kind(v) == "number"]
            if numbers:  # were all of them printed in another supplied passage?
                supplied = " ".join(text[c] for c in passages(run_dir, e["subject_id"]))
                count[f"flags.{name}.number_elsewhere"] += all(
                    factcheck._verbatim(re.search(r"NUMBER: (\S+) is", v)[1], supplied, version=3) for v in numbers)
            count[f"flags.{name}.any"] += bool(left)
    num |= {k: f"{count[k]:,}" for k in ("bounds.rules_differ", "bounds.reclassified", "bounds.disclaimer_only")}
    num |= {f"bounds.fault.{f}.{arm}": count[f"bounds.fault.{f}.{arm}"] for f in FAULTS for arm in ("with", "without")}
    num |= {k: v for k, v in count.items() if k.startswith("flags.")}
    paired = R.Numbers()
    for name, flagged in other.items():
        paired.prop(f"{name}.raw.other", list(flagged.values()))
    for a, b in R.PAIRS:
        R.mcnemar(paired, a, b, other[a], other[b], ".other")
    num |= paired
    (OUT / "bounds.json").write_text(json.dumps(num, indent=2) + "\n")
    (OUT / "bounds.tex").write_text("% GENERATED by analysis/tools/bounds.py\n" + "\n".join(
        rf"\expandafter\def\csname cmr@res@{k}\endcsname{{{v}}}" for k, v in sorted(num.items())) + "\n")
    print({k: v for k, v in num.items() if k.count(".") == 1 or "total" in k})


if __name__ == "__main__":
    main()
