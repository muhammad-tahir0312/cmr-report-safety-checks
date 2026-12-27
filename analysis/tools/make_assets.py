"""Main tables 1-4, supplementary tables and the three figures, from the recalculated numbers only.

    python analysis/tools/make_assets.py

Every cell is a \\res{key} macro, so an unknown key stops the LaTeX build. The supplementary tables
reuse assets.tables(), fed with the corrected numbers.
"""

from __future__ import annotations

import json
import re

import matplotlib.pyplot as plt
import numpy as np
from assets import BLUE, MODELS, NAMES, ORANGE, PAPER, exp, save, tables
from matplotlib.patches import FancyBboxPatch

GEN = PAPER / "generated"
NEW = GEN / "corrected_rule"
DATASETS = ("ACDC", "MnMs", "MnMs2")
DS = {"ACDC": "ACDC", "MnMs": r"M\&Ms", "MnMs2": r"M\&Ms-2"}
load = lambda p: json.loads(p.read_text())  # noqa: E731
num = load(NEW / "numbers.json")["numbers"] | load(NEW / "bounds.json") | load(NEW / "transfer.json")
# Earlier versions of the rules: "old." as run, "first." with the hypertrophy correction only.
EARLIER = {"old": load(GEN / "published_rule/numbers.json")["numbers"], "first": load(GEN / "hypertrophy_rule/numbers.json")["numbers"]}
ROWS = [(NAMES[m], exp(m), exp(m, False)) for m in MODELS] + [("Qwen2.5 14B, automated masks", "full", "no_rag")]


def res(key: str) -> str:
    stage, _, rest = key.partition(".")
    if (rest not in EARLIER[stage]) if stage in EARLIER else (key not in num):
        raise KeyError(key)
    return rf"\res{{{key}}}"


def ci(key: str, stat: str = ".pct") -> str:
    return f"{res(key + stat)} [{res(key + '.lo')}, {res(key + '.hi')}]"


def diff(key: str) -> str:
    k = f"{key}.difference"
    interval = f" [{res(k + '.lo')}, {res(k + '.hi')}]" if k.removeprefix("old.").removeprefix("first.") + ".lo" in num else ""
    return res(k + ".pp") + interval


def table(caption, label, head, rows, columns=None, size=r"\scriptsize", note="") -> str:
    return "\n".join([
        r"\begin{table}[!htbp]", rf"\caption{{{caption}}}\label{{{label}}}", rf"\centering{size}\setlength{{\tabcolsep}}{{3.5pt}}",
        rf"\begin{{tabular}}{{{columns or 'l' * len(head)}}}", r"\toprule", " & ".join(head) + r" \\", r"\midrule",
        *(" & ".join(r) + r" \\" for r in rows), r"\bottomrule", r"\end{tabular}",
        *([rf"\par\smallskip\parbox{{0.97\linewidth}}{{\footnotesize {note}}}"] if note else []), r"\end{table}"])


def fit(text: str) -> str:
    """Shrink a table that is wider than the page; leave the others at their size."""
    return text.replace(r"\begin{tabular}", r"\resizebox{\ifdim\width>\linewidth\linewidth\else\width\fi}{!}{\begin{tabular}").replace(
        r"\end{tabular}", r"\end{tabular}}")


def main_tables() -> dict[str, str]:
    t = {}
    t["cohort"] = table(
        "Study cohort. LVEF is the mean (standard deviation) from expert masks. Gate refusals are expert-mask studies stopped by the plausibility gate, with exact 95\\% confidence intervals.",
        "tab:cohort", ["Dataset", "Studies", "Scanner vendors", "LVEF (\\%)", "Body size known", "Gate refusals, \\% [95\\% CI]"],
        [[DS[d], res(f"cohort.n.{d}"),
          "Not recorded" if d == "ACDC" else ", ".join(
              f"{v} {res(f'cohort.vendor.{d}.{v}')}" for v in ("Siemens", "Philips", "GE", "Canon") if f"cohort.vendor.{d}.{v}" in num),
          f"{res(f'cohort.lvef.mean.{d}')} ({res(f'cohort.lvef.sd.{d}')})", res(f"cohort.indexed.n.{d}"), ci(f"gate.gt.refused.{d}")]
         for d in DATASETS], note="LVEF, left ventricular ejection fraction; CI, confidence interval. Body size known: body surface area recorded.")
    t["flags"] = table(
        "Primary outcome: first drafts with at least one safety flag, corrected rules. Rates are percentages of schema-valid first drafts. Differences are paired by study.",
        "tab:flags", ["Model", "Pairs", r"\shortstack[l]{With retrieval,\\\% [95\% CI]}", r"\shortstack[l]{Without retrieval,\\\% [95\% CI]}", r"\shortstack[l]{Difference,\\points [95\% CI]}", "$p$"],
        [[n, res(f"{a}_vs_{b}.raw.any.pairs"), ci(f"{a}.raw.any"), ci(f"{b}.raw.any"), diff(f"{a}_vs_{b}.raw.any"),
          rf"\ensuremath{{{res(f'{a}_vs_{b}.raw.any.p')}}}"] for n, a, b in ROWS], columns="lrllll",
        note="Expert masks unless stated. $p$ from exact McNemar tests, exploratory and unadjusted. CI, confidence interval.")
    rows = []
    for n, a, b in ROWS:
        for x, lab in ((a, "Yes"), (b, "No")):
            k = f"bounds.{x}"
            lo, hi = num[f"{k}.refused"], num[f"{k}.refused_max"]
            rows.append([n if x == a else "", lab, f"{res(k + '.clean_as_run')}", res(k + ".refused_as_run"),
                         f"{res(k + '.clean')} ({res(k + '.clean_pct')}\\%)",
                         res(k + ".refused") + ("" if lo == hi else f" to {res(k + '.refused_max')}"),
                         ci(f"{x}.support.full") if x == a else "n/a",
                         f"{res(f'{x}.support.reports')}/{res(f'{x}.reported')}" if x == a else "n/a"])
    t["outcomes"] = table(
        "Report outcomes and citation support. Accepted means that the first draft raised no flag. The corrected columns follow from the saved drafts; a range is given where the outcome depends on model calls that were not repeated.",
        "tab:outcomes", ["Model", "Retrieval", r"\shortstack[l]{Accepted,\\as run}", r"\shortstack[l]{Refused,\\as run}", r"\shortstack[l]{Accepted,\\corrected}",
                         r"\shortstack[l]{Refused,\\corrected}", r"\shortstack[l]{Fully supported\\sentences, \% [95\% CI]}", r"\shortstack[l]{Reports with\\citations}"],
        rows, columns="llrrllll", size=r"\scriptsize",
        note="Denominators: " + res("bounds.gt_rag.n") + " studies per expert-mask row and " + res("bounds.full.n") + " per automated-mask row. Citation support and reports with citations are as run. n/a, not applicable.")
    seg = lambda c: [ci(f"transfer.{c}.{x}ef", ".mae") for x in ("lv", "rv")]  # noqa: E731
    agree = lambda c: [ci(f"segmentation.{c}.{x}") for x in ("category_agreement", "gate_pass")]  # noqa: E731
    cols = [("ACDC-test", "ACDC"), ("MnMs", "MnMs"), ("MnMs2", "MnMs2")]
    body = [["Automated masks, first pass", "", "", ""],
            [r"\quad Studies assessed", *[res(f"segmentation.{c}.total") for c, _ in cols]],
            [r"\quad LVEF error, points", *[seg(c)[0] for c, _ in cols]],
            [r"\quad RVEF error, points", *[seg(c)[1] for c, _ in cols]],
            [r"\quad LVEF category agreement, \%", *[agree(c)[0] for c, _ in cols]],
            [r"\quad Gate pass, \%", *[agree(c)[1] for c, _ in cols]],
            ["Change in flag rate with retrieval, points", "", "", ""]]
    for n, a, b in ROWS:
        body.append([rf"\quad {n}", *[diff(f"{a}_vs_{b}.raw.any.{d}") for _, d in cols]])
    t["transfer"] = table(
        "Transfer across datasets, with 95\\% confidence intervals. The segmentation model was trained on ACDC training studies. The first block uses held-out ACDC test studies only; the second uses every ACDC study that passed the gate.",
        "tab:transfer", ["", "ACDC", r"M\&Ms", r"M\&Ms-2"], body,
        note="First pass: before failed or borderline studies were measured again, so gate passes are fewer than in Figure~\\ref{fig:flow}. Error is the mean absolute difference from expert masks. LVEF and RVEF, left and right ventricular ejection fraction. Positive changes mean more flagged drafts with retrieval.")
    return t


def supplement() -> str:
    first = table(
        "Effect of the rule corrections on first-draft flag rates (\\%, with / without retrieval) and on their difference (points, 95\\% confidence interval). Original: rules as run. First correction: hypertrophy only. Full re-check: a later version of the whole rule set, with all four corrections, applied to the same drafts.",
        "tab:rulechange", ["Model", "Original", "Difference", r"\shortstack[l]{First\\correction}", "Difference", r"\shortstack[l]{All four\\corrections}", "Difference",
                           r"\shortstack[l]{Full\\re-check}"],
        [[n, *[cell for s in ("old.", "first.", "")
              for cell in (f"{res(f'{s}{a}.raw.any.pct')} / {res(f'{s}{b}.raw.any.pct')}", diff(f"{s}{a}_vs_{b}.raw.any"))],
          f"{res(f'checker_v2.{a}.pct')} / {res(f'checker_v2.{b}.pct')}"] for n, a, b in ROWS], size=r"\scriptsize")
    bound = table(
        "Report outcomes under the corrected rules, derived from the saved drafts without new model calls. Unknown: a repair prompt would have changed, so the later drafts would have to be generated again.",
        "tab:bounds", ["Model", "Retrieval", "Studies", "Accepted", "Repaired", "Stripped", "Refused", "Unknown"],
        [[n if x == a else "", lab, *[res(f"bounds.{x}.{k}") for k in ("n", "clean", "repaired", "stripped", "refused", "unknown")]]
         for n, a, b in ROWS for x, lab in ((a, "Yes"), (b, "No"))])
    no_hf = table(
        "First drafts with at least one safety flag when heart failure flags are left out, corrected rules. A draft with any other flag still counts.",
        "tab:nohf", ["Model", r"\shortstack[l]{Heart failure flag,\\with / without}", r"With retrieval, \% [95\% CI]", r"Without retrieval, \% [95\% CI]", "Difference, points [95\\% CI]", "$p$"],
        [[n, f"{res(f'flags.{a}.heart_failure')} / {res(f'flags.{b}.heart_failure')}", ci(f"{a}.raw.other"), ci(f"{b}.raw.other"),
          diff(f"{a}_vs_{b}.raw.any.other"), rf"\ensuremath{{{res(f'{a}_vs_{b}.raw.any.other.p')}}}"] for n, a, b in ROWS],
        note="The second column counts drafts. Exploratory check, added after the results were known; $p$ from exact McNemar tests, unadjusted. CI, confidence interval.")
    names = (("edv_ml", "Left ventricular end-diastolic volume, mL"), ("esv_ml", "Left ventricular end-systolic volume, mL"),
             ("sv_ml", "Left ventricular stroke volume, mL"), ("lvef_pct", "Left ventricular ejection fraction, \\%"),
             ("lv_mass_g", "Left ventricular mass, g"), ("max_wall_mm", "Maximal wall thickness, mm"),
             ("rv_edv_ml", "Right ventricular end-diastolic volume, mL"), ("rv_esv_ml", "Right ventricular end-systolic volume, mL"),
             ("rv_ef_pct", "Right ventricular ejection fraction, \\%"), ("bsa_m2", "Body surface area, m$^2$"),
             ("edv_ml_m2", r"\quad Left end-diastolic volume, mL/m$^2$"), ("esv_ml_m2", r"\quad Left end-systolic volume, mL/m$^2$"),
             ("sv_ml_m2", r"\quad Left stroke volume, mL/m$^2$"), ("lv_mass_g_m2", r"\quad Left ventricular mass, g/m$^2$"),
             ("rv_edv_ml_m2", r"\quad Right end-diastolic volume, mL/m$^2$"), ("rv_esv_ml_m2", r"\quad Right end-systolic volume, mL/m$^2$"))
    cell = lambda d, m: "Not recorded" if f"measure.{d}.{m}.mean" not in num else (  # noqa: E731
        f"{res(f'measure.{d}.{m}.mean')} ({res(f'measure.{d}.{m}.sd')}); {res(f'measure.{d}.{m}.min')} to {res(f'measure.{d}.{m}.max')}")
    measures = table(
        "Measurements from the expert masks, before the plausibility gate: mean (standard deviation); minimum to maximum.",
        "tab:measures", ["Measurement", *[f"{DS[d]} ({res(f'cohort.n.{d}')})" for d in DATASETS]],
        [[label, *[cell(d, m) for d in DATASETS]] for m, label in names],
        note="Body surface area and the values divided by it (indented) were available for "
             + ", ".join(f"{res(f'measure.{d}.bsa_m2.n')} {DS[d]}" for d in DATASETS) + " studies. "
             r"The most extreme right ventricular values (a negative ejection fraction, or an end-systolic volume above 400 mL) come from "
             + res("measure.extreme.n") + " studies. The gate stopped them, so they never reached a language model.")
    sens = load(NEW / "sensitivity.json")["cohorts"]
    names = {"all": "All records", "exclude_reuse_groups": r"Without reused M\&Ms-2 groups", "exclude_mnms2": r"Without M\&Ms-2", "exclude_mnms": r"Without M\&Ms"}
    rows = [[n, *[rf"\res{{sensitivity.{c}.{a}_vs_{b}.raw.any.difference.pp}} [\res{{sensitivity.{c}.{a}_vs_{b}.raw.any.difference.lo}}, \res{{sensitivity.{c}.{a}_vs_{b}.raw.any.difference.hi}}]"
                  if f"{a}_vs_{b}.raw.any.difference.lo" in sens[c]["numbers"] else "n/a" for c in names]] for n, a, b in ROWS]
    overlap = table(
        "Change in first-draft flag rate with retrieval (points, 95\\% confidence interval, corrected rules) when records that may repeat between datasets are left out.",
        "tab:overlap", ["Model", *[f"{v} ({len_})" for v, len_ in ((names[c], rf"\res{{sensitivity.{c}.n}}") for c in names)]], rows, size=r"\scriptsize")
    blocks = re.findall(r"\\begin\{table\*?\}.*?\\end\{table\*?\}", tables(num), re.S)
    keep = [b.replace(r"\begin{table*}[t]", r"\begin{table}[!htbp]").replace(r"\begin{table}[t]", r"\begin{table}[!htbp]").replace(r"\end{table*}", r"\end{table}")
            .replace(r"\footnotesize", r"\scriptsize").replace("RAG", "Retrieval").replace("MnMs2 ", r"M\&Ms-2 ").replace("MnMs ", r"M\&Ms ")
            .replace("checks: MnMs2.", r"checks: M\&Ms-2.").replace("checks: MnMs.", r"checks: M\&Ms.").replace("agreement: MnMs2.", r"agreement: M\&Ms-2.").replace("agreement: MnMs.", r"agreement: M\&Ms.")
            .replace("Predicted-mask", "Automated-mask").replace("& Predicted &", "& Automated &")
            for b in blocks if r"\label{tab:cohort}" not in b]
    out = []
    for b in keep:
        # Which rule each reused table follows, stated in its own caption.
        label = re.search(r"\\label\{([^}]+)\}", b).group(1)
        rule = ("Corrected rules. " if label.startswith(("tab:raw", "tab:paired")) else
                "As run, with the original rules. " if label.startswith(("tab:enforcement", "tab:support", "tab:secondary")) else "")
        out.append(b.replace(r"\caption{", r"\caption{" + rule, 1))
    return "\n\n".join([measures, first, bound, no_hf, overlap, *out]) + "\n"


def flow_figure() -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.4))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)
    ax.set(xlim=(0, 1), ylim=(0, 1))
    ax.axis("off")

    def box(x, y, w, h, text, edge=BLUE, face="#eef5fa", size=8):
        ax.add_patch(FancyBboxPatch((x - w / 2, y - h / 2), w, h, boxstyle="round,pad=0.006", facecolor=face, edgecolor=edge))
        ax.text(x, y, text, ha="center", va="center", fontsize=size)

    def arrow(a, b, color=BLUE):
        ax.annotate("", b, a, arrowprops={"arrowstyle": "->", "color": color})

    ax.text(0.01, 0.97, "A. Workflow", weight="bold", fontsize=9, va="top")
    steps = ["Heart outline\n(expert or\nautomated)", "Volumes, EF,\nmass, wall\nthickness", "Plausibility\ngate", "Guideline\npassages\nor none", "Draft\nreport", "Four safety\nchecks, up to\n2 repairs", "Report\nreleased"]
    xs = np.linspace(0.075, 0.925, len(steps))
    for x, s in zip(xs, steps, strict=True):
        box(x, 0.80, 0.112, 0.17, s)
    for a, b in zip(xs[:-1], xs[1:], strict=True):
        arrow((a + 0.063, 0.80), (b - 0.063, 0.80))
    for x in (xs[2], xs[5]):
        arrow((x, 0.70), (x, 0.635), ORANGE)
        ax.text(x, 0.60, "Withheld", ha="center", fontsize=8, color=ORANGE)
    ax.text(0.01, 0.53, "B. Studies", weight="bold", fontsize=9, va="top")
    n = lambda k: num[k]  # noqa: E731
    box(0.12, 0.25, 0.20, 0.24, f"{n('cohort.n')} studies\nACDC {n('cohort.n.ACDC')}\nM&Ms {n('cohort.n.MnMs')}\nM&Ms-2 {n('cohort.n.MnMs2')}")
    for y, name, refused, valid, detail in (
            (0.38, "Expert masks", n("gate.gt.refused.n"), n("gt_rag.raw.any.of"), "6 models, each with\nand without retrieval"),
            (0.12, "Automated masks", n("full.refused.gate"), n("full.raw.any.of"), "Qwen2.5 14B, with\nand without retrieval")):
        arrow((0.226, 0.25), (0.296, y))
        box(0.40, y, 0.19, 0.15, f"{name}\ngate checks {n('cohort.n')}")
        arrow((0.501, y), (0.571, y))
        box(0.665, y, 0.17, 0.15, f"{valid} studies\nreach the model")
        arrow((0.756, y), (0.796, y))
        box(0.895, y, 0.185, 0.15, detail)
        ax.text(0.536, y - 0.035, f"{refused}\nwithheld", ha="center", va="top", fontsize=8, color=ORANGE)
    save(fig, "Figure_1")


def flags_figure() -> None:
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(7.2, 3.9), sharey=True, gridspec_kw={"width_ratios": [1, 1.15]})
    y = np.arange(len(ROWS))[::-1]
    for idx, color, off, label, mark in ((1, BLUE, 0.13, "With retrieval", "o"), (2, ORANGE, -0.13, "Without retrieval", "s")):
        v = np.array([[float(num[f"{r[idx]}.raw.any.{s}"]) for s in ("pct", "lo", "hi")] for r in ROWS]).T
        ax.errorbar(v[0], y + off, xerr=[v[0] - v[1], v[2] - v[0]], fmt=mark, color=color, capsize=2, ms=4.5, label=label)
    ax.set(yticks=y, yticklabels=[r[0].replace(", automated masks", ",\nautomated masks") for r in ROWS], xlabel="First drafts with a safety flag (%)", xlim=(-2, 45), title="A. Flag rate")
    ax.legend(loc="lower right", fontsize=8, frameon=False)
    styles = (("", "All", "black", "D", 0.24), (".ACDC", "ACDC", "#009E73", "o", 0.08), (".MnMs", "M&Ms", "#CC79A7", "s", -0.08), (".MnMs2", "M&Ms-2", "#E69F00", "^", -0.24))
    for suffix, label, color, mark, off in styles:
        for i, (_, a, b) in enumerate(ROWS):
            k = f"{a}_vs_{b}.raw.any{suffix}.difference"
            d, lo, hi = (float(num.get(f"{k}.{s}", num[f"{k}.pp"])) for s in ("pp", "lo", "hi"))  # no flag in either arm: no interval
            bx.errorbar(d, y[i] + off, xerr=[[d - lo], [hi - d]], fmt=mark, color=color, capsize=2, ms=4, label=label if i == 0 else None)
    bx.axvline(0, color="grey", lw=0.8)
    bx.set(xlabel="Change with retrieval (percentage points)", title="B. Paired difference by dataset")
    bx.legend(loc="lower right", fontsize=8, frameon=False)
    for q in (ax, bx):
        q.grid(axis="x", alpha=0.2)
        q.title.set_fontsize(9)
    fig.tight_layout()
    save(fig, "Figure_2")


def corruption_figure() -> None:
    kinds = {"slice_drop": ("Missing slices", "slices", (1, 2, 3)), "island": ("Stray region", "radius (mm)", (5, 10, 15)),
             "fragment": ("Cut muscle wall", "cuts", (2, 3, 4)), "erode": ("Cavity too small", "pixels", (1, 2)), "dilate": ("Cavity too large", "pixels", (1, 2))}
    fig, axes = plt.subplots(1, 5, figsize=(7.2, 2.7), sharey=True)
    for ax, (k, (title, unit, levels)) in zip(axes, kinds.items(), strict=True):
        for metric, color, mark, label in (("refused", BLUE, "o", "Stopped by the gate"), ("catchanged_unflagged", ORANGE, "s", "EF category changed, not stopped")):
            v = np.array([[float(num[f"corruption.{k}.{s}.{metric}.{q}"]) for q in ("pct", "lo", "hi")] for s in levels]).T
            ax.errorbar(levels, v[0], yerr=[v[0] - v[1], v[2] - v[0]], fmt=mark + "-", color=color, capsize=2, ms=4, label=label)
        ax.set(xlabel=unit, xticks=levels, ylim=(-3, 103), xlim=(levels[0] - 0.12 * (levels[-1] - levels[0]) - 0.1, levels[-1] + 0.12 * (levels[-1] - levels[0]) + 0.1))
        ax.set_title(title, fontsize=9)
        ax.grid(axis="y", alpha=0.2)
    axes[0].set_ylabel("Studies (%)")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    save(fig, "Figure_3")


def main() -> None:
    header = "% GENERATED by analysis/tools/make_assets.py; every number is a result macro.\n"
    for name, text in main_tables().items():
        (GEN / f"table_{name}.tex").write_text(header + fit(text) + "\n")
    (GEN / "tables_supplement.tex").write_text(header + fit(supplement()))
    (GEN / "old.tex").write_text("% GENERATED: values under the earlier versions of the rules\n" + "\n".join(
        rf"\expandafter\def\csname cmr@res@{stage}.{k}\endcsname{{{v}}}"
        for stage, values in EARLIER.items() for k, v in sorted(values.items()) if ".raw.any" in k) + "\n")
    flow_figure()
    flags_figure()
    corruption_figure()
    print("4 main tables, supplement and 3 figures written")


if __name__ == "__main__":
    main()
