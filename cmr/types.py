"""Data contracts passed between the pipeline stages.

Units: volume mL, mass g, ejection fraction %, spacing and distance mm.
Labels: 0 = background, 1 = LV cavity, 2 = myocardium, 3 = RV cavity.
ACDC natively uses 1=RV and 3=LV and is remapped at load (see cmr/checks.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

try:
    from enum import StrEnum
except ImportError:  # Python 3.10 has no StrEnum
    from enum import Enum

    class StrEnum(str, Enum):  # noqa: UP042
        def __str__(self) -> str:
            return self.value

import numpy as np
from pydantic import BaseModel, Field

LV, MYO, RV = 1, 2, 3
LABEL_NAMES = {LV: "LV", MYO: "Myo", RV: "RV"}

Dataset = Literal["ACDC", "MnMs", "MnMs2"]
Phase = Literal["ED", "ES"]
# ESC 2021 / AHA 2022 LVEF categories. They describe the ventricle, not the patient:
# HFrEF/HFmrEF/HFpEF also need symptoms and signs (ESC 2021 Table 3), which are not
# available here.
LvefCategory = Literal["reduced", "mildly reduced", "preserved"]


class Status(StrEnum):
    """Terminal states of the pipeline. FAILED_SEGMENTATION is the refusal to diagnose."""

    OK = "ok"
    GATE_FAILED = "gate_failed"
    FAILED_SEGMENTATION = "failed_segmentation"  # Agent 3 does not diagnose
    LLM_ERROR = "llm_error"


@dataclass(frozen=True)
class Subject:
    """One patient in canonical form; the input to the pipeline."""

    subject_id: str
    dataset: Dataset
    split: str  # train | val | test
    pathology: str
    ed_idx: int  # 0-indexed frame in the 4-D volume
    es_idx: int
    spacing_mm: tuple[float, float, float]
    img_ed: np.ndarray  # (X, Y, Z) float32
    img_es: np.ndarray
    gt_ed: np.ndarray | None  # canonical labels: 1=LV 2=Myo 3=RV
    gt_es: np.ndarray | None
    vendor: str | None = None  # M&Ms / M&Ms-2
    centre: str | None = None  # M&Ms only (1..5)
    field_strength: float | None = None
    sex: Literal["M", "F"] | None = None  # M&Ms only
    height_cm: float | None = None  # ACDC all; M&Ms 135/345; M&Ms-2 none
    weight_kg: float | None = None

    @property
    def has_gt(self) -> bool:
        return self.gt_ed is not None and self.gt_es is not None

    @property
    def voxel_ml(self) -> float:
        return float(np.prod(self.spacing_mm)) / 1000.0

    @property
    def bsa_m2(self) -> float | None:
        """Mosteller body surface area, or None without both height and weight.

        Mosteller is used, not DuBois; the two differ by about 2% in adults.
        """
        if not (self.height_cm and self.weight_kg) or np.isnan(self.height_cm) or np.isnan(self.weight_kg):
            return None
        return float(np.sqrt(self.height_cm * self.weight_kg / 3600.0))


class Measurements(BaseModel):
    """Agent 2's output, calculated from the masks."""

    subject_id: str
    edv_ml: float
    esv_ml: float
    sv_ml: float
    lvef_pct: float
    lv_mass_g: float
    rv_edv_ml: float
    rv_esv_ml: float
    rv_ef_pct: float
    lvef_category: LvefCategory
    max_wall_mm: float | None = None  # maximal in-plane LV wall thickness at ED (quantify._max_wall_mm)
    bsa_m2: float | None = None  # only when height and weight are known
    edv_ml_m2: float | None = None  # indexed to BSA
    esv_ml_m2: float | None = None
    sv_ml_m2: float | None = None
    lv_mass_g_m2: float | None = None
    rv_edv_ml_m2: float | None = None
    rv_esv_ml_m2: float | None = None
    # Agent 2's wording of the numbers against the reference ranges, e.g. lv_size ->
    # "dilated". The prompt shows them and the guardrail holds the report text to them.
    descriptors: dict[str, str] = Field(default_factory=dict)
    reference: str = ""  # which reference ranges the descriptors were judged against
    near_boundary: bool = False  # within margin of a guideline cut-point; triggers re-measurement
    source: Literal["groundtruth", "predicted"] = "predicted"

    def numeric_facts(self) -> dict[str, float]:
        """The only numbers the report is allowed to contain. factcheck.py enforces this."""
        facts = {
            "edv_ml": self.edv_ml,
            "esv_ml": self.esv_ml,
            "sv_ml": self.sv_ml,
            "lvef_pct": self.lvef_pct,
            "lv_mass_g": self.lv_mass_g,
            "rv_edv_ml": self.rv_edv_ml,
            "rv_esv_ml": self.rv_esv_ml,
            "rv_ef_pct": self.rv_ef_pct,
        }
        optional = ("max_wall_mm", "bsa_m2", "edv_ml_m2", "esv_ml_m2", "sv_ml_m2", "lv_mass_g_m2",
                    "rv_edv_ml_m2", "rv_esv_ml_m2")
        return facts | {k: getattr(self, k) for k in optional if getattr(self, k) is not None}


class GateResult(BaseModel):
    """Result of the rule-based plausibility gate; a failure stops the report."""

    passed: bool
    violations: list[str] = Field(default_factory=list)


class Chunk(BaseModel):
    """One guideline passage.

    class_of_recommendation and level_of_evidence are always on the ESC scale (I/IIa/IIb/III, A/B/C)
    so that passages from different societies can be compared. The mapping loses detail ("3: No
    Benefit" and "3: Harm" both become III, B-R and B-NR both become B), so the original tokens are
    kept in cor_raw and loe_raw.
    """

    chunk_id: str  # sha256 of text, stable across rebuilds, so citations are verifiable
    text: str
    source: str  # "2021 ESC HF Guideline"
    source_id: str  # "esc_hf_2021"
    section: str
    page: int
    class_of_recommendation: str | None = None  # I | IIa | IIb | III  (ESC scale, always)
    level_of_evidence: str | None = None  # A | B | C                  (ESC scale, always)
    cor_scheme: Literal["ESC", "ACC_AHA", "MY_CPG"] | None = None  # which scale it was graded on
    cor_raw: str | None = None  # verbatim class token, e.g. "3: Harm"
    loe_raw: str | None = None  # verbatim level token, e.g. "B-NR"
    tokens: int = 0


class Citation(BaseModel):
    """A cited passage, built by report.py from the inline [P#] markers.

    chunk_id is the real id behind the label, or the label itself when it names no passage.
    """

    chunk_id: str  # must resolve against the index; factcheck.py verifies every one
    source: str = ""
    section: str = ""
    page: int = 0
    class_of_recommendation: str | None = None
    level_of_evidence: str | None = None
    supports: str = ""  # the report sentence this passage grounds -> the XAI link


class ReportDraft(BaseModel):
    """What the model writes, field by field in this order (schema order is generation order
    under constrained decoding, so the narrative comes before the conclusion; with the
    conclusion first, qwen2.5:14b left it empty in 606/819 gt_rag drafts).

    Citations are not a field: the model marks sentences inline with [P#] and report.py builds
    the citation list from the markers (the ALCE convention, Gao et al. 2023)."""

    findings: str
    impression: str
    lvef_category: LvefCategory
    recommended_actions: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)


class Report(BaseModel):
    """Agent 3's output: the draft with its citations resolved and its markers stripped."""

    subject_id: str
    findings: str = ""
    impression: str = ""
    lvef_category: LvefCategory | None = None
    citations: list[Citation] = Field(default_factory=list)
    recommended_actions: list[str] = Field(default_factory=list)
    conflicts: list[str] = Field(default_factory=list)  # both sides, attributed


class Fidelity(BaseModel):
    """Share of numbers and citations in a report that can be traced to their source."""

    numeric_fidelity: float  # fraction of numbers in the report traceable to Agent 2
    citation_fidelity: float  # fraction of citations resolving to a real chunk
    n_numbers: int = 0
    n_citations: int = 0
    unsupported_numbers: list[float] = Field(default_factory=list)
    dangling_citations: list[str] = Field(default_factory=list)


class Attempt(BaseModel):
    """One model output, exactly as the guardrail saw it, and the invariants it broke."""

    report: dict
    violations: list[str] = Field(default_factory=list)


class Enforcement(BaseModel):
    """What the safety checks did to one report.

    attempts[0] is the first draft, before any repair; later attempts are the repair history.
    Fidelity is scored after enforcement, so repaired violations are only visible here.
    """

    attempts: list[Attempt] = Field(default_factory=list)
    stripped_citations: int = 0
    stripped_sentences: int = 0  # heart-failure diagnosis sentences deleted by guardrails.strip_hf (optional)
    empty_retry: bool = False  # the first draft had an empty impression and was asked again
    # clean: attempt 0 passed; repaired: a later attempt passed; stripped: passed only
    # after fabricated citations were deleted; refused: no report emitted; llm_error: the
    # model never returned a schema-valid report; unenforced: llm.enforce_invariants is off
    outcome: Literal["clean", "repaired", "stripped", "refused", "llm_error", "unenforced"] | None = None
    latency_s: float = 0.0


class Explanation(BaseModel):
    """Links one report sentence to its guideline passage and its image region."""

    sentence: str  # a claim in the report
    chunk_id: str | None  # the guideline passage that grounds it
    heatmap_path: str | None  # the Seg-Grad-CAM region that supports it
    entropy_path: str | None  # ensemble uncertainty over the same region
    structure: Literal["LV", "Myo", "RV"] | None = None
    mean_uncertainty: float | None = None


class RunState(BaseModel):
    """State of one subject's run, written to the JSONL trace."""

    subject_id: str
    dataset: str = ""
    config_id: str = ""
    status: Status = Status.OK
    iteration: int = 0  # bounded by orchestration.max_iterations
    measurements: Measurements | None = None
    gate: GateResult | None = None
    passages: list[Chunk] = Field(default_factory=list)
    report: Report | None = None
    enforcement: Enforcement | None = None  # None when no LLM ran (template, refusal)
    fidelity: Fidelity | None = None
    explanations: list[Explanation] = Field(default_factory=list)
    events: list[dict] = Field(default_factory=list)  # audit trail

    def log(self, node: str, **kw) -> None:
        self.events.append({"node": node, "iteration": self.iteration, **kw})

    @property
    def refused(self) -> bool:
        return self.status is Status.FAILED_SEGMENTATION
