"""Fast tier: no data, no network, no GPU.

Covers a heart-failure rule that misclassifies at the boundaries, and a label convention that
silently swaps LV and RV across datasets.
"""

from __future__ import annotations

import numpy as np
import pytest

from cmr import config
from cmr.checks import LabelOrderError, assert_canonical, canonicalise, lv_label
from cmr.types import LV, MYO, RV, Citation, Fidelity, Report, RunState, Status


def ring_mask(lv_label_value: int = LV, rv_label_value: int = RV) -> np.ndarray:
    """A synthetic heart: LV cavity inside a myocardial ring, RV cavity off to the side, the
    anatomy the concentricity assertion relies on."""
    m = np.zeros((64, 64, 3), dtype=np.uint8)
    yy, xx = np.mgrid[0:64, 0:64]
    r = np.sqrt((xx - 20) ** 2 + (yy - 32) ** 2)
    for z in range(3):
        m[:, :, z][r < 6] = lv_label_value  # cavity
        m[:, :, z][(r >= 6) & (r < 10)] = MYO  # ring around the cavity
        rr = np.sqrt((xx - 45) ** 2 + (yy - 32) ** 2)
        m[:, :, z][rr < 8] = rv_label_value  # the other ventricle, far away
    return m


# the label-order guard
def test_canonical_mask_passes():
    assert_canonical(ring_mask(), "synthetic")


def test_inverted_mask_is_caught():
    """Swapping LV and RV gives plausible but wrong ejection fractions, with no error."""
    inverted = ring_mask(lv_label_value=RV, rv_label_value=LV)
    with pytest.raises(LabelOrderError):
        assert_canonical(inverted, "inverted")


def test_lv_label_detection():
    assert lv_label(ring_mask()) == LV
    assert lv_label(ring_mask(lv_label_value=RV, rv_label_value=LV)) == RV


def test_acdc_remap_fixes_an_inverted_mask():
    acdc_native = ring_mask(lv_label_value=RV, rv_label_value=LV)  # ACDC: 1=RV, 3=LV
    assert_canonical(canonicalise(acdc_native, "acdc"), "remapped")


def test_mnms_remap_is_identity():
    m = ring_mask()
    assert np.array_equal(canonicalise(m, "mnms"), m)


# the LVEF-category boundary bug
@pytest.mark.parametrize(
    "lvef,expected",
    [
        (25.0, "reduced"),
        (39.9, "reduced"),
        (40.0, "reduced"),  # closed downward
        (40.1, "mildly reduced"),
        (45.0, "mildly reduced"),
        (49.9, "mildly reduced"),
        (50.0, "preserved"),  # closed upward
        (65.0, "preserved"),
    ],
)
def test_lvef_category_boundaries(lvef, expected):
    """ESC 2021 and AHA/ACC/HFSA 2022 agree: reduced <= 40, mildly reduced 41-49, preserved >= 50."""
    from cmr.quantify import lvef_category

    assert lvef_category(lvef, config.load()) == expected


# contracts
def test_report_rejects_a_malformed_payload():
    """A malformed payload cannot cross a node boundary."""
    from pydantic import ValidationError

    with pytest.raises(ValidationError):
        Report(subject_id="x", impression="y", lvef_category="HFpEF")  # an HF type is not a category


def test_run_state_refusal_flag():
    s = RunState(subject_id="x", status=Status.FAILED_SEGMENTATION)
    assert s.refused
    assert RunState(subject_id="x").refused is False


def test_config_id_is_deterministic():
    a = config.config_id("full", {"retriever": "hybrid", "gate": True})
    b = config.config_id("full", {"gate": True, "retriever": "hybrid"})  # key order differs
    c = config.config_id("full", {"retriever": "dense", "gate": True})
    assert a == b, "same spec must land in the same directory"
    assert a != c, "a changed spec must NOT overwrite an old result"


def test_experiment_grid_loads():
    for name in ("full", "no_rag", "no_gate", "no_feedback", "template"):
        cfg = config.load_experiment(name)
        assert cfg.config_id.startswith(name)


def test_lvef_thresholds_come_from_config_not_code():
    cfg = config.load()
    assert cfg.quantification.lvef_categories["reduced_max"] == 40.0
    assert cfg.quantification.lvef_categories["preserved_min"] == 50.0


# the metric's own proof
def test_factcheck_catches_a_corrupted_report():
    """A tampered report must score below 1.0 on both fidelities."""
    from cmr.factcheck import check
    from cmr.types import Chunk, Measurements

    m = Measurements(
        subject_id="p1", edv_ml=210.0, esv_ml=150.0, sv_ml=60.0, lvef_pct=28.6,
        lv_mass_g=180.0, rv_edv_ml=140.0, rv_esv_ml=90.0, rv_ef_pct=35.7,
        lvef_category="reduced",
    )
    chunk = Chunk(chunk_id="abc123", text="Reduced LVEF is defined as LVEF <= 40%.",
                  source="2021 ESC HF", source_id="esc_hf_2021", section="4.1", page=3612)
    index = {"abc123": chunk}

    honest = Report(
        subject_id="p1",
        impression="Severely reduced systolic function.",
        findings="LVEF is 28.6%. EDV is 210.0 mL.",
        lvef_category="reduced",
        citations=[Citation(chunk_id="abc123", source="2021 ESC HF", section="4.1", page=3612,
                            supports="Severely reduced systolic function.")],
    )
    corrupt = Report(
        subject_id="p1",
        impression="Severely reduced systolic function.",
        findings="LVEF is 71.2%. EDV is 999.0 mL.",  # numbers Agent 2 never produced
        lvef_category="reduced",
        citations=[Citation(chunk_id="INVENTED", source="Fake", section="1", page=1)],
    )
    good, bad = check(honest, m, index), check(corrupt, m, index)
    assert good.numeric_fidelity == 1.0 and good.citation_fidelity == 1.0
    assert bad.numeric_fidelity < 1.0, "hallucinated measurements went undetected"
    assert bad.citation_fidelity < 1.0, "a fabricated citation went undetected"


def test_fidelity_model():
    f = Fidelity(numeric_fidelity=1.0, citation_fidelity=0.5)
    assert 0.0 <= f.citation_fidelity <= 1.0


def test_remote_llm_is_refused_unless_allowed(monkeypatch):
    """With llm.allow_remote_llm false, a remote provider is refused before any request."""
    from cmr.llm import LLM, LLMUnavailable

    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    monkeypatch.delenv("CMR_LLM_MODEL", raising=False)
    cfg = config.load()
    cfg["llm"] = dict(cfg["llm"]) | {"provider": "gemini", "allow_remote_llm": False}
    with pytest.raises(LLMUnavailable, match="allow_remote_llm"):
        LLM(cfg)
    cfg["llm"]["provider"] = "ollama"  # localhost: allowed regardless
    assert LLM(cfg).provider == "ollama"


def test_job_port_override_reaches_ollama_only(monkeypatch):
    """HPC jobs set CMR_OLLAMA_BASE_URL to their own ollama. Applied to a remote provider it would
    point that provider at localhost and bypass the allow_remote_llm check."""
    from cmr.llm import LLM, LLMUnavailable

    monkeypatch.setenv("CMR_OLLAMA_BASE_URL", "http://127.0.0.1:25000/v1")
    monkeypatch.setenv("GEMINI_API_KEY", "dummy")
    cfg = config.load()
    cfg["llm"] = dict(cfg["llm"]) | {"provider": "gemini", "allow_remote_llm": False}
    with pytest.raises(LLMUnavailable, match="allow_remote_llm"):
        LLM(cfg)
    cfg["llm"]["provider"] = "ollama"
    assert str(LLM(cfg).client.base_url).startswith("http://127.0.0.1:25000/v1")


def test_explicit_reasoning_effort_reaches_the_request_only_where_the_row_sets_it(monkeypatch):
    """Explicit reasoning effort reaches the wire; default rows send no override."""
    from types import SimpleNamespace

    from cmr.llm import LLM

    monkeypatch.delenv("CMR_LLM_MODEL", raising=False)
    sent = []
    reply = SimpleNamespace(usage=None, choices=[SimpleNamespace(message=SimpleNamespace(content="{}"))])
    for row, want in [("gt_rag_qwen3_14b", "none"), ("gt_rag_gemma4_12b", "none"),
                      ("gt_rag_gptoss120b", "low"), ("gt_no_rag_gptoss120b", "low"),
                      ("gt_rag", None)]:
        llm = LLM(config.load_experiment(row))
        monkeypatch.setattr(llm.client.chat.completions, "create", lambda **kw: sent.append(kw) or reply)
        llm._call("s", "u", {}, "json_schema")
        assert sent[-1].get("reasoning_effort") == want, row
        assert sent[-1]["max_tokens"] == 1500, row


def test_config_id_covers_the_base_config_not_just_the_grid_row():
    """config_id must hash the base config too, or a changed default.yaml would overwrite an old
    run."""
    base = config.load()
    a = config.load_experiment("full", base).config_id
    base["quantification"] = dict(base["quantification"]) | {"boundary_margin_pct": 3.0}
    b = config.load_experiment("full", base).config_id
    assert a != b
    # ...but where it runs is not part of what it computes
    base = config.load()
    base["compute"] = dict(base["compute"]) | {"device": "cuda", "num_workers": 32}
    base["paths"] = dict(base["paths"]) | {"artifacts": "/scratch/x"}
    assert config.load_experiment("full", base).config_id == a


def test_env_provider_override_survives_the_grid_row(monkeypatch):
    """Every grid row pins provider; CMR_LLM_PROVIDER must still override it."""
    monkeypatch.setenv("CMR_LLM_PROVIDER", "local")
    assert config.load_experiment("full").llm.provider == "local"


def test_paths_expand_environment_variables(monkeypatch, tmp_path):
    monkeypatch.setenv("CMR_TEST_ROOT", str(tmp_path))
    monkeypatch.delenv("CMR_DATA_ROOT", raising=False)
    src = (config._REPO / "configs" / "default.yaml").read_text()
    f = tmp_path / "c.yaml"
    f.write_text(src.replace('data_root: "~/Downloads/cardio_dataset"',
                             'data_root: "$CMR_TEST_ROOT/data"'))
    assert config.load(f).paths.data_root == str((tmp_path / "data").resolve())


def test_git_sha_ignores_project_materials_and_flags_code(tmp_path, monkeypatch):
    """run.json provenance: project-materials/ is never synced to HPC, so its changes must not make a
    run "-dirty"; a changed code file must. Plain git commands only (git 1.8.3 on the cluster)."""
    import subprocess

    from cmr.cli import _git_sha

    def g(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)

    g("init", "-q")
    g("config", "user.email", "t@t")
    g("config", "user.name", "t")
    (tmp_path / "project-materials").mkdir()
    (tmp_path / "project-materials" / "a.md").write_text("x")
    (tmp_path / "code.py").write_text("x")
    (tmp_path / "paper" / "generated").mkdir(parents=True)
    (tmp_path / "paper" / "generated" / "numbers.tex").write_text("x")
    g("add", "-A")
    g("commit", "-qm", "c")
    monkeypatch.chdir(tmp_path)
    (tmp_path / "project-materials" / "a.md").unlink()
    (tmp_path / "paper" / "generated" / "numbers.tex").write_text("y")
    assert not _git_sha().endswith("-dirty")
    (tmp_path / "code.py").write_text("y")
    assert _git_sha().endswith("-dirty")


def test_settings_a_row_does_not_use_leave_its_config_id_alone():
    """An expert-mask row must keep its id when the crop changes; a predicted-mask row must not."""
    base = config.load()
    tweaked = config.load()
    tweaked["segmentation"] = dict(tweaked["segmentation"]) | {"crop_centre": "lcc"}
    assert config.load_experiment("gt_rag", base).config_id == config.load_experiment("gt_rag", tweaked).config_id
    assert config.load_experiment("full", base).config_id != config.load_experiment("full", tweaked).config_id
    tweaked["retrieval"] = dict(tweaked["retrieval"]) | {"reranker": None}
    assert config.load_experiment("gt_no_rag", base).config_id == config.load_experiment("gt_no_rag", tweaked).config_id
    assert config.load_experiment("gt_rag", base).config_id != config.load_experiment("gt_rag", tweaked).config_id
