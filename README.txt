Automatic safety checks for language model reports of cardiac magnetic resonance measurements

Code and aggregate results for the paper:
"Automatic safety checks for language model reports of cardiac magnetic resonance measurements:
a feasibility study in three public datasets"
Muhammad Tahir, Uzair Iqbal, Nor Liyana Mohd Shuib
Faculty of Computer Science and Information Technology, Universiti Malaya

Contents
  cmr/                 workflow: segmentation, measurement, plausibility gate, retrieval,
                       report writing, safety checks, citation support
  baselines/           report template without a language model
  configs/             settings; experiments.yaml lists every run in the paper
  scripts/             guideline download, segmentation scores, cluster jobs (scripts/hpc)
  analysis/tools/      calculates every number, table and figure from the saved runs
  analysis/generated/  the resulting numbers (JSON)
  tests/               automatic tests

Install (Python 3.11 or later)
  python -m venv .venv && source .venv/bin/activate
  pip install -e ".[dev]"
  Segmentation also needs the CineMA package from its authors (model mathpluscode/CineMA).
  Everything else runs without it.
  pytest -m "not slow"      (the slow tests need the scans, the guideline index or a running model)

Labels used in the code
  RQ1  how often a first draft fails a safety check       RQ3  citation support
  RQ2  what repair and refusal do afterwards              RQ4  the gate on damaged masks
  H1   with and without retrieved guideline text (full, no_rag)
  H2   repeating a measurement near a cut-point (full, no_feedback)
  H3   with and without the plausibility gate (full, no_gate)
  Agent 1 segments, agent 2 measures, agent 3 retrieves and writes, agent 4 explains.

Data
  The scans are not included. Request ACDC, M&Ms and M&Ms-2 from their providers and follow their
  terms, then set the paths in configs/default.yaml. Guideline PDFs are not included either;
  scripts/fetch_guidelines.py downloads the ones that allow it.

Run
  Language models run through Ollama; start it and pull the model named in the configuration first.

  cmr manifest
  cmr quantify --gt
  cmr corpus
  cmr run --config gt_rag --limit 5
  cmr attribute --config gt_rag

Recalculate the numbers in the paper from the saved runs in artifacts/
  The saved runs hold per-scan records and are not included. The commands below work after the runs
  above have been repeated; the resulting numbers are in analysis/generated/.

  python scripts/h2_h3_posthoc.py
  for rule in published hypertrophy corrected comparator; do
    python analysis/tools/results.py --config-file configs/hpc.yaml --artifacts artifacts --rule $rule
  done
  for rule in published corrected; do
    python analysis/tools/sensitivity.py --config-file configs/hpc.yaml --rule $rule
  done
  python analysis/tools/rescore.py --config-file configs/hpc.yaml
  python analysis/tools/bounds.py --config-file configs/hpc.yaml
  python analysis/tools/transfer.py --config-file configs/hpc.yaml
  python analysis/tools/make_assets.py

  The runs used checker version 1 (cmr/guardrails.py). Four faults were found in it afterwards. The
  analysis corrects them on the saved drafts (analysis/tools/rule.py). For new work, turn on the
  corrected checker by adding this line to configs/default.yaml:  guardrails: {version: 3}

  transfer.py also reads the M&Ms information file, saved as artifacts/metadata/mnms.csv.

Use of AI tools
  Claude (Anthropic) was used to assist coding, as declared in the paper.

Licence
  MIT, see LICENSE. Some tests quote short passages from published clinical guidelines; those
  passages belong to their publishers and are not covered by the licence.

This is a research prototype. It is not a medical device and must not be used for patient care.
