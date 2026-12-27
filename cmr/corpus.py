"""Guideline PDFs and JATS XML -> Chunks carrying Class of Recommendation and Level of Evidence.

ACC/AHA grades are normalised to the ESC scale (I/IIa/IIb/III, A/B/C); the printed tokens are
kept in Chunk.cor_raw / loe_raw. Ungraded documents (style "none") lower the overall CoR/LoE
percentage, so read it per document. Token counts are whitespace words, so that chunk_ids do
not change with the embedder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import unicodedata
from collections import Counter
from dataclasses import dataclass
from pathlib import Path

from pypdf import PdfReader

from cmr import config, guardrails
from cmr.types import Chunk

log = logging.getLogger("cmr.corpus")


# `url = None` means the file cannot be fetched by script; see scripts/fetch_guidelines.py.


@dataclass(frozen=True)
class Source:
    source_id: str
    source: str
    filename: str
    url: str | None
    style: str  # esc | esc23 | acc_aha | my_cpg | none; v3: acc_aha_full | my_cpg_mupdf | none_mupdf | jats_floats
    year: int
    note: str = ""
    # The first corpus version that may contain this document (corpus.version
    # in the configuration). default.yaml has no corpus.version, i.e. 1, so a document added later
    # never enters the frozen corpus even when its file is in guidelines/.
    since: int = 1
    # PDF pages (1-based, inclusive ranges) a page-aware reader (style my_cpg_mupdf) does not read.
    # Every exclusion is justified in `note`.
    skip_pages: tuple[tuple[int, int], ...] = ()


SOURCES: tuple[Source, ...] = (
    Source(
        source_id="cmr_esc_2023",
        source="CMR in the ESC Guidelines (JCMR 2023)",
        filename="cmr_in_esc_guidelines_2023.pdf",
        url="https://jcmr-online.biomedcentral.com/counter/pdf/10.1186/s12968-023-00950-z.pdf",
        style="esc",
        year=2023,
        # PMC10364363, von Knobelsdorff-Brenkenhoff & Schulz-Menger. CC-BY.
    ),
    Source(
        source_id="esc_hf_2021",
        source="2021 ESC Heart Failure Guideline",
        filename="esc_hf_2021.pdf",
        url="https://orbi.uliege.be/bitstream/2268/290864/1/ehab368.pdf",
        style="esc",
        year=2021,
        # Eur Heart J 42(36):3599. Publisher copy is behind Cloudflare; this is the
        # green-OA deposit in the University of Liege repository (listed by Unpaywall).
    ),
    Source(
        source_id="esc_hf_2023",
        source="2023 ESC Focused Update on Heart Failure",
        filename="esc_hf_2023_focused_update.pdf",
        url="https://ruc.udc.es/bitstreams/40a99f53-cc2a-48a2-9411-480bffe2e49a/download",
        style="esc23",
        year=2023,
        since=3,
        note=(
            "Eur Heart J 44(37):3627, doi 10.1093/eurheartj/ehad195. Bronze OA at the publisher "
            "(Cloudflare 403). This is the publisher PDF deposited in the Universidade da Coruna "
            "repository RUC (hdl 2183/33880; Unpaywall lists it as an OA location; it carries the "
            "'Downloaded from ... by UDC' stamp, which _WATERMARK strips). Checked 6 Nov 2026. "
            "Corpus v3 only (since=3): the frozen corpus never had it."
        ),
    ),
    Source(
        source_id="aha_hf_2022",
        source="2022 AHA/ACC/HFSA Heart Failure Guideline (AHA slide set)",
        filename="aha_hf_2022_slides.pdf",
        url="https://professional.heart.org/en/science-news/-/media/832EA0F4E73948848612F228F7FA2D35.ashx",
        style="acc_aha",
        year=2022,
        note=(
            "The full Circulation text is NOT scriptable (Cloudflare) and the JACC/JCF "
            "co-publications are closed access. This is the AHA's own official slide set: "
            "it reproduces every recommendation table with COR/LOE verbatim, but not the "
            "narrative prose. Named as a slide set so no citation ever overstates it."
        ),
    ),
    Source(
        source_id="aha_chest_pain_2021",
        source="2021 AHA/ACC Chest Pain Guideline (AHA slide set)",
        filename="aha_chest_pain_2021_slides.pdf",
        url="https://professional.heart.org/-/media/DEC633637F414AD5BD6937B3059ECAB9.ashx",
        style="acc_aha",
        year=2021,
        note="Same caveat as aha_hf_2022. Circulation full text is closed (Unpaywall: is_oa=false).",
    ),
    Source(
        source_id="aha_hcm_2024",
        source="2024 AHA/ACC/AMSSM/HRS/PACES/SCMR Hypertrophic Cardiomyopathy Guideline (AHA slide set)",
        filename="aha_hcm_2024_slides.pdf",
        url=(
            "https://professional.heart.org/-/media/PHD-Files-2/Science-News/2/2024/"
            "2024-Guideline-for-HCM-Slide-Set.pdf?sc_lang=en"
        ),
        style="acc_aha",
        year=2024,
        note=(
            "Circulation full text (10.1161/CIR.0000000000001250) is CLOSED — Unpaywall "
            "is_oa=false, not in Europe PMC, JACC co-publication closed too. This is the "
            "AHA's own official slide set: every recommendation table with COR/LOE verbatim, "
            "but no narrative prose. Named as a slide set so no citation overstates it. "
            "HCM is a dataset pathology label, so this is worth having even truncated."
        ),
    ),
    # ESC guidelines for the dataset's pathology labels
    Source(
        source_id="esc_cardiomyopathies_2023",
        source="2023 ESC Guidelines on Cardiomyopathies",
        filename="esc_cardiomyopathies_2023.pdf",
        url=(
            "https://pure.amsterdamumc.nl/ws/files/156880448/"
            "2023-esc-guidelines-for-the-management-of-cardiomyopathies.pdf"
        ),
        style="esc",
        year=2023,
        note=(
            "Eur Heart J 44(37):3503, doi 10.1093/eurheartj/ehad194. The publisher copy is "
            "'bronze' OA behind Cloudflare; this is the CC-BY author-accepted deposit in the "
            "Amsterdam UMC Pure repository, which Unpaywall lists as an OA location. "
            "DCM / HCM / ARVC — i.e. literally the ACDC pathology labels."
        ),
    ),
    Source(
        source_id="esc_va_scd_2022",
        source="2022 ESC Guidelines on Ventricular Arrhythmias and Sudden Cardiac Death",
        filename="esc_va_scd_2022.pdf",
        url=(
            "https://pure.amsterdamumc.nl/ws/files/156878041/"
            "2022-esc-guidelines-for-the-management-of-patients-with-ventricular-arrhythmias"
            "-and-the-prevention-of-sudden-cardiac-dea.pdf"
        ),
        style="esc",
        year=2022,
        note=(
            "Eur Heart J 43(40):3997, doi 10.1093/eurheartj/ehac262. Unpaywall oa_status=green; "
            "CC-BY deposit, Amsterdam UMC Pure. Carries the ICD primary-prevention LVEF "
            "cut-points and the heaviest CMR/LGE content of any ESC guideline."
        ),
    ),
    Source(
        source_id="esc_vhd_2021",
        source="2021 ESC/EACTS Guidelines on Valvular Heart Disease",
        filename="esc_vhd_2021.pdf",
        url=(
            "https://pure.amsterdamumc.nl/ws/files/139990392/"
            "2021-esceacts-guidelines-for-the-management-of-valvular-heart-disease.pdf"
        ),
        style="esc",
        year=2021,
        note="Eur Heart J 43(7):561, doi 10.1093/eurheartj/ehab395. CC-BY deposit, Amsterdam UMC Pure.",
    ),
    # Each entry below covers a pathology class in ACDC / M&Ms / M&Ms-2 that no guideline above
    # did. Atrial fibrillation, sports cardiology and pericardial disease match no label and are
    # left out, since irrelevant guidelines add retrieval noise.
    Source(
        source_id="esc_achd_2020",
        source="2020 ESC Guidelines on Adult Congenital Heart Disease",
        filename="esc_achd_2020.pdf",
        url=(
            "https://pure.amsterdamumc.nl/ws/files/139989532/"
            "2020-esc-guidelines-for-the-management-of-adult-congenital-heart-disease.pdf"
        ),
        style="esc",
        year=2020,
        note=(
            "Eur Heart J 42(6):563, doi 10.1093/eurheartj/ehaa554. CC-BY deposit, Amsterdam UMC "
            "Pure. THE BIGGEST GAP THIS CLOSES: M&Ms-2 labels FALL (tetralogy of Fallot), CIA "
            "(interatrial communication) and TRI (tricuspid regurgitation), and NOTHING in the "
            "corpus previously spoke to any of them — the RV-focused congenital classes were "
            "being reasoned about with no guideline at all. Also the main source of RV volume "
            "and pulmonary-regurgitation criteria, which is where CMR is the reference standard."
        ),
    ),
    Source(
        source_id="esc_ph_2022",
        source="2022 ESC/ERS Guidelines on Pulmonary Hypertension",
        filename="esc_ph_2022.pdf",
        url=(
            "https://pure.amsterdamumc.nl/ws/files/139991498/"
            "2022-escers-guidelines-for-the-diagnosis-and-treatment-of-pulmonary-hypertension.pdf"
        ),
        style="esc",
        year=2022,
        note=(
            "Eur Heart J 43(38):3618, doi 10.1093/eurheartj/ehac237. CC-BY deposit, Amsterdam UMC "
            "Pure. Carries the RV-dysfunction and RV-dilatation criteria — i.e. ACDC's 'RV' class "
            "(abnormal right ventricle) and M&Ms-2's 'RV' (dilated right ventricle), which the "
            "HF and cardiomyopathy guidelines only address in passing."
        ),
    ),
    Source(
        source_id="esc_acs_2023",
        source="2023 ESC Guidelines on Acute Coronary Syndromes",
        filename="esc_acs_2023.pdf",
        url="https://orbi.uliege.be/bitstream/2268/329460/1/ehad191.pdf",
        style="esc",
        year=2023,
        note=(
            "Eur Heart J 44(38):3720, doi 10.1093/eurheartj/ehad191. Green-OA deposit, University "
            "of Liege ORBi (the publisher copy is bronze OA behind Cloudflare). Acute MI — the "
            "origin of ACDC's MINF class (prior myocardial infarction)."
        ),
    ),
    Source(
        source_id="esc_ccs_2024",
        source="2024 ESC Guidelines on Chronic Coronary Syndromes",
        filename="esc_ccs_2024.pdf",
        url="https://pure.amsterdamumc.nl/ws/files/136127232/ehae177.pdf",
        style="esc",
        year=2024,
        note=(
            "Eur Heart J 45(36):3415, doi 10.1093/eurheartj/ehae177. CC-BY deposit, Amsterdam UMC "
            "Pure. M&Ms's IHD class, and the guideline that actually grades CMR for ischaemia and "
            "myocardial viability — the single most CMR-relevant recommendation set outside the "
            "cardiomyopathy guideline."
        ),
    ),
    Source(
        source_id="esc_pacing_2021",
        source="2021 ESC Guidelines on Cardiac Pacing and Cardiac Resynchronization Therapy",
        filename="esc_pacing_2021.pdf",
        url=(
            "https://pure.amsterdamumc.nl/ws/files/139990292/"
            "2021-esc-guidelines-on-cardiac-pacing-and-cardiac-resynchronization-therapy.pdf"
        ),
        style="esc",
        year=2021,
        note=(
            "Eur Heart J 42(35):3427, doi 10.1093/eurheartj/ehab364. CC-BY deposit, Amsterdam UMC "
            "Pure. Carries the CRT LVEF cut-points (<=35%), which are LVEF DECISION BOUNDARIES the "
            "system can land near — i.e. exactly what H2's boundary-aware recomputation fires on, "
            "and a cut-point the corpus did not previously state outside the ICD context."
        ),
    ),
    Source(
        source_id="esc_htn_2024",
        source="2024 ESC Guidelines on Elevated Blood Pressure and Hypertension",
        filename="esc_htn_2024.pdf",
        url=None,  # manual download, see note
        style="esc23",
        year=2024,
        since=3,
        note=(
            "Eur Heart J 45(38):3912, doi 10.1093/eurheartj/ehae178. WANTED for M&Ms's HHD class "
            "(hypertensive heart disease, n=15) — and because distinguishing hypertensive LV "
            "hypertrophy from HCM is a classic CMR question the corpus cannot currently answer. "
            "NOT SCRIPTABLE: bronze OA at the publisher (Cloudflare 403); the Bern (BORIS) and "
            "Glasgow (Enlighten) deposits serve an HTML login page, not the PDF, and the figshare "
            "record carries metadata with no file attached. All four checked 2026-07-13. Download "
            "by hand from https://academic.oup.com/eurheartj/article/45/38/3912/7741010 and save "
            "as <guidelines>/esc_htn_2024.pdf — corpus.py picks it up automatically."
        ),
    ),
    # SCMR/EACVI consensus papers. They contain no CoR/LoE, so style="none".
    Source(
        source_id="scmr_ref_2025",
        source="SCMR Reference Values (Kawel-Boehm 2025 update)",
        filename="scmr_reference_values_2025.xml",
        url="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC12159681/fullTextXML",
        style="none",  # reference ranges; no CoR/LoE
        year=2025,
        note=(
            "JCMR 27:101853, doi 10.1016/j.jocmr.2025.101853, CC BY. Supersedes the 2020 update, "
            "whose limits differ slightly; quantify.py's reference ranges are this paper's Tables 3, "
            "9 and 45, so the corpus carries the same numbers the descriptors were judged by. Fetched "
            "as JATS XML from the Europe PMC REST API: the PDF routes (Springer, Europe PMC) now sit "
            "behind a Cloudflare challenge, which is not circumvented."
        ),
    ),
    Source(
        source_id="scmr_reporting_2022",
        source="SCMR Guidelines for Reporting CMR Examinations (Hundley 2022)",
        filename="scmr_reporting_2022.xml",
        url="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC9052489/fullTextXML",
        style="none",
        year=2022,
        note=(
            "JCMR 24:29, doi 10.1186/s12968-021-00827-z, CC BY. What a CMR report states and how: "
            "volumes indexed to BSA and reported against normal values, wall thickness as thin, "
            "normal or hypertrophied. JATS XML, as scmr_ref_2025."
        ),
    ),
    Source(
        source_id="scmr_indications_2020",
        source="SCMR Position Paper on Clinical Indications for CMR (Leiner 2020)",
        filename="scmr_indications_2020.pdf",
        url="https://jcmr-online.biomedcentral.com/track/pdf/10.1186/s12968-020-00682-4",
        style="none",
        year=2020,
        note=(
            "JCMR 22:76, doi 10.1186/s12968-020-00682-4. Gold OA, CC-BY. This is the document "
            "that answers 'is CMR indicated in <pathology>' — it grades indications on SCMR's "
            "own appropriateness scale, NOT on CoR/LoE, so it is correctly style='none'."
        ),
    ),
    Source(
        source_id="scmr_postproc_2020",
        source="SCMR Standardized Post-Processing (Schulz-Menger 2020 update)",
        filename="scmr_postprocessing_2020.pdf",
        url="https://jcmr-online.biomedcentral.com/track/pdf/10.1186/s12968-020-00610-6",
        style="none",
        year=2020,
        note=(
            "JCMR 22:19, doi 10.1186/s12968-020-00610-6. Gold OA, CC-BY. Defines how LV/RV "
            "volumes and mass are contoured — i.e. the provenance of Agent 2's arithmetic."
        ),
    ),
    Source(
        source_id="scmr_protocols_2020",
        source="SCMR Standardized CMR Imaging Protocols (Kramer 2020 update)",
        filename="scmr_protocols_2020.pdf",
        url="https://jcmr-online.biomedcentral.com/track/pdf/10.1186/s12968-020-00607-1",
        style="none",
        year=2020,
        note="JCMR 22:17, doi 10.1186/s12968-020-00607-1. Gold OA, CC-BY.",
    ),
    # Corpus v3 (since=3): none of these enters the frozen corpus. The society of each is read
    # off its source_id prefix (retrieve._SOCIETY).
    Source(
        source_id="etf_acm_2024",
        source="Proposed Diagnostic Criteria for Arrhythmogenic Cardiomyopathy: European Task Force "
               "Consensus Report (Corrado 2024)",
        filename="etf_acm_2024.pdf",
        url="https://discovery.ucl.ac.uk/10183271/1/1-s2.0-S0167527323015097-main.pdf",
        style="none",  # diagnostic criteria; no CoR/LoE
        year=2024,
        since=3,
        note=(
            "Int J Cardiol 395:131447 (2024; online Oct 2023), doi 10.1016/j.ijcard.2023.131447, "
            "CC BY (publisher PDF, UCL Discovery deposit). Successor of the 2020 Padua criteria (same "
            "group; Padua is CC BY-NC-ND and not added, to avoid two near-identical criteria sets). "
            "Carries the CMR RV/LV volume and EF criteria for ARVC/ALVC, i.e. the ARV/ARR labels."
        ),
    ),
    Source(
        source_id="scmr_chd_reporting_2024",
        source="SCMR Guidelines for Reporting CMR Examinations in Patients with Congenital Heart "
               "Disease (2024)",
        filename="scmr_chd_reporting_2024.xml",
        url="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC11543539/fullTextXML",
        style="none",
        year=2024,
        since=3,
        note=(
            "JCMR 26(2):101062, doi 10.1016/j.jocmr.2024.101062, CC BY, JATS from Europe PMC. "
            "What a CHD CMR report states (RV volumes, tetralogy of Fallot, shunts): M&Ms-2's "
            "FALL / CIA / TRI classes."
        ),
    ),
    Source(
        source_id="mfp_my_hf_cpg_2023",
        source="Translating the 2023 Malaysian Heart Failure CPG (5th Edition) into Primary Care "
               "(Malays Fam Physician 2026; secondary summary, not the CPG)",
        filename="mfp_my_hf_cpg_2023.xml",
        url="https://www.ebi.ac.uk/europepmc/webservices/rest/PMC13198731/fullTextXML",
        style="none",  # its tables quote CPG grades, but rowspans misalign them in JATS: not tagged
        year=2026,
        since=3,
        note=(
            "Malays Fam Physician 2026, doi 10.51866/cpg.1108, PMC13198731, CC BY 4.0. A case-based "
            "summary that reproduces the CPG's LVEF classification table (Table 2, cited to the CPG). "
            "Added because the CPG itself is not scriptable (see mycpg_hf_2023); named as a secondary "
            "summary so no citation overstates it."
        ),
    ),
    # Corpus v3, manual download (url=None): free in a browser, but the host blocks scripts
    # (Cloudflare/Akamai 403 or a CAPTCHA). Save the file under the given name.
    Source(
        source_id="mycpg_hf_2023",
        source="Malaysian CPG: Management of Heart Failure 2023 (5th Edition; MOH/NHAM/AMM)",
        filename="mycpg_hf_2023.pdf",
        url=None,
        style="my_cpg_mupdf",
        year=2023,
        since=3,
        skip_pages=((1, 11), (13, 20), (36, 37), (39, 43), (164, 168), (171, 173), (176, 177), (179, 180)),
        note=(
            "ISBN 978-967-11794-8-2. MOH PDF https://www.moh.gov.my/images/04-penerbitan/penerbitan-"
            "klinikal/panduan-amalan-klinikal/e-CPG_on_Heart_Failure_2023_5th_Ed.pdf (HTTP 403 to a "
            "script); Academy of Medicine https://www.acadmed.org.my/view_file.cfm?fileid=684 (CAPTCHA); "
            "NHAM (Cloudflare). GRADING: 'Grades of Recommendation' I/IIa/IIb/III and 'Levels of "
            "Evidence' A/B/C, as quoted in its tables by mfp_my_hf_cpg_2023 — the same tokens as ESC, "
            "but printed in grade TABLES with merged cells and in the page MARGIN, so style my_cpg_mupdf "
            "(PyMuPDF positions; 6 Nov 2026) reads it and labels the grade MY_CPG. PAGES NOT READ (PDF page "
            "numbers): 1-11 front matter (statement of intent, messages, panel and reviewer lists, development "
            "process); 13-15 table of contents; 16-17 'What's new' two-column comparison table (its text "
            "layer interleaves the old and new columns; every change is restated in the body); 18-20 glossary; "
            "36-37 and 39-41 flow charts (box labels without reading order; restated in the body); 42-43 drug "
            "dose table; 164-167 salt content of Malaysian foods, discharge care plan and summary forms; 168 "
            "valve-intervention indications (not a cine-CMR measurement; corpus v2 dropped ESC VHD likewise); "
            "171-172 and 176-177 multi-column grids (cardiomyopathy and ACHD-HF aetiology) whose columns "
            "interleave; 173 chemotherapy drug list, with template placeholder text ('Lorem ipsum'); 179 ACHD "
            "flow chart; 180 performance-measure formulas. The reference list (from p.181) ends the read."
        ),
    ),
    Source(
        source_id="esc_hf_2026",
        source="2026 ESC Guidelines for the Management of Heart Failure",
        filename="esc_hf_2026.pdf",
        url=None,
        style="esc26",  # levels of evidence A/B1/B2/C (its Table 2)
        year=2026,
        since=3,
        note=(
            "Eur Heart J 47(38):5346, doi 10.1093/eurheartj/ehag100 (online 28 Aug 2026). Unpaywall "
            "closed, not in Europe PMC, publisher 403. Supersedes ESC 2021 HF; secondary sources report "
            "that it drops HFmrEF (LVEF <50% = HFrEF): not verified against the text. Download in a "
            "browser from https://doi.org/10.1093/eurheartj/ehag100 (academic.oup.com)."
        ),
    ),
    Source(
        source_id="aha_hf_2022_full",
        source="2022 AHA/ACC/HFSA Heart Failure Guideline (Circulation full text)",
        filename="aha_hf_2022_full.pdf",
        url=None,
        style="acc_aha_full",  # 176 graded rows vs 126 with the slide-deck reader
        year=2022,
        since=3,
        note="doi 10.1161/CIR.0000000000001063, bronze OA, ahajournals.org 403 to a script.",
    ),
    Source(
        source_id="aha_hcm_2024_full",
        source="2024 AHA/ACC/AMSSM/HRS/PACES/SCMR Hypertrophic Cardiomyopathy Guideline (full text)",
        filename="aha_hcm_2024_full.pdf",
        url=None,
        style="acc_aha_full",
        year=2024,
        since=3,
        note="Circulation doi 10.1161/CIR.0000000000001250 (closed); JACC 10.1016/j.jacc.2024.02.014 (bronze).",
    ),
    Source(
        source_id="aha_achd_2018",
        source="2018 AHA/ACC Guideline for the Management of Adults With Congenital Heart Disease",
        filename="aha_achd_2018.pdf",
        url=None,
        style="acc_aha_full",
        year=2018,
        since=3,
        note="Circulation 2019;139:e698, doi 10.1161/CIR.0000000000000603, bronze OA, 403 to a script.",
    ),
    Source(
        source_id="aha_va_scd_2017",
        source="2017 AHA/ACC/HRS Guideline for Ventricular Arrhythmias and Prevention of Sudden Cardiac Death",
        filename="aha_va_scd_2017.pdf",
        url=None,
        style="acc_aha_full",
        year=2017,
        since=3,
        note="Circulation 2018;138:e272, doi 10.1161/CIR.0000000000000549 (closed); JACC 10.1016/j.jacc.2017.10.054 (bronze).",
    ),
    Source(
        source_id="tf_arvc_2010",
        source="Diagnosis of ARVC/D: Proposed Modification of the Task Force Criteria (Marcus 2010)",
        filename="tf_arvc_2010.xml",
        url="https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=pmc&id=2860804&rettype=xml",
        style="jats_floats",  # ungraded; its criteria tables sit in <back>, outside <body>
        year=2010,
        since=3,
        note=(
            "Circulation 2010;121:1533 co-publication, doi 10.1161/CIRCULATIONAHA.108.840827: NIH author "
            "manuscript PMC2860804 (NIHMS166857), licence 'available for text mining', fetched as JATS via "
            "NCBI E-utilities. EHJ copy PMC2848326 does not allow download. Carries the CMR RV EDV/BSA and "
            "RVEF major/minor criteria."
        ),
    ),
    Source(
        source_id="udhf_2021",
        source="Universal Definition and Classification of Heart Failure (Bozkurt 2021)",
        filename="udhf_2021.pdf",
        url=None,
        style="none_mupdf",  # pypdf drops its word spaces / keeps the back matter
        year=2021,
        since=3,
        note="J Card Fail 27(4):387, doi 10.1016/j.cardfail.2021.01.022; Eur J Heart Fail doi 10.1002/ejhf.2115. Bronze, 403.",
    ),
    Source(
        source_id="udhf_2026",
        source="AHA/ACC/ESC/WHF Expert Consensus: Second Universal Definition of Heart Failure (2026)",
        filename="udhf_2026.pdf",
        url=None,
        style="none_mupdf",  # pypdf drops its word spaces / keeps the back matter
        year=2026,
        since=3,
        note="Circulation, doi 10.1161/CIR.0000000000001455 (online 29 Jun 2026). Unpaywall closed; 403.",
    ),
)

SOURCE_BY_ID: dict[str, Source] = {s.source_id: s for s in SOURCES}


# CoR / LoE extraction

# "IA" and "1 A" also occur in ordinary prose, so a token is only tagged if the passage is
# plausibly a recommendation (verb, section or table header). Terse ESC rows ("BNP/NT-proBNP
# IB") have no verb, hence the last two.
_REC_CUE = re.compile(
    r"is\s+recommended|are\s+recommended|should\s+be\s+considered|may\s+be\s+considered"
    r"|is\s+indicated|are\s+indicated|is\s+not\s+recommended|are\s+not\s+recommended"
    r"|is\s+reasonable|can\s+be\s+useful|should\s+be\s+performed|is\s+of\s+benefit"
    r"|is\s+contraindicated|should\s+be\s+avoided|may\s+be\s+used",
    re.I,
)
_REC_SECTION = re.compile(r"recommendation", re.I)
_REC_TABLE_HDR = re.compile(r"Recommendations?\s+Class|Class\s*a?\s*Level|\bCOR\b\s+\bLOE\b", re.I)

# ESC: "...death.110-113 IA"  /  "...symptoms.  IIaB"
_ESC = re.compile(r"(?<![A-Za-z])(III|IIa|IIb|IIA|IIB|I)\s?([ABC])(?![A-Za-z])")

# ACC/AHA: "1 B-NR", "2a C-EO", "3: No Benefit B-R", "3: Harm C-LD".
# COR is 1/2a/2b/3 and LOE is A/B-R/B-NR/C-LD/C-EO, a different vocabulary from ESC's.
_AHA_CELL_RE = r"(1|2a|2b|3)(\s*:\s*(?:No\s+Benefit|Harm))?\s+(A|B-R|B-NR|C-LD|C-EO)"
_AHA = re.compile(rf"(?<![\w-]){_AHA_CELL_RE}(?![\w-])")

# The cell appears in two layouts, often in the same deck:
#   standalone  alone on its line, the recommendation below: "1 B-NR" / "1. In patients with HF..."
#   inline      opening the recommendation line: "1 B-NR 1. In patients with suspected HCM..."
_AHA_STANDALONE = re.compile(rf"^\s*{_AHA_CELL_RE}\s*$")
_AHA_INLINE = re.compile(rf"^\s*{_AHA_CELL_RE}\s+(?=\S)")

_COR_MAP = {"1": "I", "2a": "IIa", "2b": "IIb", "3": "III", "iia": "IIa", "iib": "IIb"}
_LOE_MAP = {"A": "A", "B-R": "B", "B-NR": "B", "C-LD": "C", "C-EO": "C"}


@dataclass(frozen=True)
class Grade:
    """A parsed recommendation grade: normalised for ranking, verbatim for quoting."""

    cor: str  # ESC scale, always:  I | IIa | IIb | III
    loe: str  # ESC scale, always:  A | B | C
    cor_raw: str  # as printed:  "3: Harm", "2a", "IIa"
    loe_raw: str  # as printed:  "B-NR", "C-EO", "B"
    scheme: str  # ESC | ACC_AHA


def _esc_grade(m: re.Match[str], scheme: str = "ESC") -> Grade:
    cor = _COR_MAP.get(m.group(1).lower(), m.group(1))
    return Grade(cor, m.group(2), cor, m.group(2), scheme)


# Styles that print ESC's tokens. esc23: the 2023+ ESC layout, whose tables close with a
# "© ESC 2023" line and a comma-style footer that _TABLE_FOOTER does not match (a separate style
# so the corpus-v2 documents parse unchanged). my_cpg: Malaysian CPGs, same tokens, own scheme.
_ESC_LIKE = {"esc": "ESC", "esc23": "ESC", "esc26": "ESC", "my_cpg": "MY_CPG", "my_cpg_mupdf": "MY_CPG"}
_ESC_TABLE_END = re.compile(r"^\s*©\s*ESC\s+\d{4}\s*$")


def _aha_grade(m: re.Match[str]) -> Grade:
    """Normalise an ACC/AHA cell onto the ESC scale, keeping the printed tokens.

    Lossy: "3: No Benefit" and "3: Harm" become III, B-R and B-NR become B, C-LD and C-EO become C.
    """
    qualifier = (m.group(2) or "").strip()  # ": Harm" | ": No Benefit" | ""
    cor_raw = m.group(1) + (f"{qualifier}" if qualifier else "")
    loe_raw = m.group(3)
    return Grade(_COR_MAP[m.group(1)], _LOE_MAP[loe_raw], cor_raw, loe_raw, "ACC_AHA")


def extract_grade(text: str, style: str, section: str = "") -> Grade | None:
    """The Grade of a passage, or None.

    build_corpus does not use this: it tags rows in _read_pdf, because a finished chunk spanning
    several rows cannot tell which row a grade belongs to. This is for ad-hoc text and tests.
    """
    if style == "none":
        return None
    is_rec = _REC_CUE.search(text) or _REC_TABLE_HDR.search(text) or _REC_SECTION.search(section)
    if not is_rec:
        return None

    if style in _ESC_LIKE:
        m = _ESC.search(text)
        return _esc_grade(m, _ESC_LIKE[style]) if m else None
    if style == "acc_aha":
        m = _AHA.search(text)
        return _aha_grade(m) if m else None
    if style == "acc_aha_full":
        m = _FULL_ANY.search(text)
        return _full_grade(m, []) if m else None
    return None


def extract_cor_loe(text: str, style: str, section: str = "") -> tuple[str | None, str | None]:
    """(class_of_recommendation, level_of_evidence), normalised onto the ESC scale."""
    g = extract_grade(text, style, section)
    return (g.cor, g.loe) if g else (None, None)


# PDF -> (section, page, sentence)

_LIGATURE = re.compile(r"/C\d+")  # Type-1 glyph codes that pypdf leaves behind
_NUMBERED_HEADING = re.compile(r"^\s*(\d{1,2}(?:\.\d{1,2}){0,3})\.?\s+([A-Z].{2,80})$")
_REC_HEADING = re.compile(r"^\s*(Recommendations?\s+for\s+.{3,90})$", re.I)
_TABLE_HEADING = re.compile(r"^\s*(Table\s+\d+[.:]\s*.{3,90})$", re.I)
_REFS_HEADING = re.compile(r"^\s*(?:\d{1,2}\.?\s*)?References\s*$", re.I)
_SENT_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9(])")
_ABBREV = re.compile(r"\b(e\.g|i\.e|vs|cf|Fig|Ref|Dr|Prof|approx|et\s+al)\.", re.I)

# Reference lists are dense in the medical nouns queries match on but support nothing.
_REF_MARKER = re.compile(r"et\s+al\.|\b(19|20)\d{2};\s*\d+|\bdoi:|https?://doi\.org")


# The ORBi (Liege) deposits stamp every page with a download line; it is not guideline text.
_WATERMARK = re.compile(r"Downloaded from https?://\S+ by .{1,120}? on \d{1,2} \w+ \d{4}")
# Table rows ("2 LVEF ≤40% LVEF 41-49%"), table-of-contents lines and lines that open with a
# reference number look like numbered headings and would cut a table into one-row sections.
_NOT_A_TITLE = re.compile(r"[±≤≥%<>=\[\]|–—]|\.\.|\d{3,}\s*$")
_TOC = re.compile(r"\.{6,}|(?:\. ){6,}")  # dot leaders: a table-of-contents line, not prose
_ENDS_MIDWAY = re.compile(r"\b(?:of|for|with|the|a|an|and|or|to|in|from|by|on|at|as|vs)$", re.I)


def _clean(text: str) -> str:
    # NFKC folds typesetting ligatures; otherwise "fibrillation" spelled with U+FB01 never
    # matches a BM25 query.
    text = unicodedata.normalize("NFKC", text)
    text = _LIGATURE.sub(" ", text)
    text = text.replace("­", "")  # soft hyphen
    # ESC PDFs render ≤ and ≥ as "<_" and ">_", which hides cut-points from readers and regexes.
    text = text.replace("<_", "≤").replace(">_", "≥")
    text = re.sub(r"-\n(?=[a-z])", "", text)  # de-hyphenate across line breaks
    return _WATERMARK.sub(" ", text)


def _is_heading(line: str, last_top: int = 0) -> str | None:
    """The heading on this line, or None.

    Deliberately conservative: a false positive mislabels `section` and splits a table. It must
    not match a numbered ACC/AHA recommendation ("1. In patients..."). A numbered heading's top
    level must follow on from `last_top` by at most two.
    """
    for pat in (_REC_HEADING, _TABLE_HEADING):
        m = pat.match(line)
        if m:
            return m.group(1).strip()

    m = _NUMBERED_HEADING.match(line)
    if not m:
        return None
    title = m.group(2).strip()
    # Headings are short, title-like, and are not sentences or table cells.
    if title.endswith(".") or "," in title or len(title.split()) > 12:
        return None
    if not re.search(r"[a-z]", title):  # e.g. the ACC/AHA cell "1 B-NR"
        return None
    if _NOT_A_TITLE.search(title) or _ENDS_MIDWAY.search(title):
        return None
    top = int(m.group(1).split(".")[0])
    # "3.4" may continue section 3, but a bare "3" must open a new one: inside section 3.3 it is
    # a table row (ESC 2021 Table 3), not a heading.
    lowest = last_top if "." in m.group(1) else last_top + 1
    if not lowest <= top <= last_top + 2:
        return None
    return f"{m.group(1)} {title}"


def _sentences(block: str) -> list[str]:
    """Split into sentences without breaking at abbreviations such as 'e.g.'."""
    guarded = _ABBREV.sub(lambda m: m.group(0).replace(".", "\x00"), block)
    out = []
    for s in _SENT_SPLIT.split(guarded):
        s = " ".join(s.replace("\x00", ".").split())
        if s:
            out.append(s)
    return out


def _is_references(text: str) -> bool:
    """Bibliography prose, by marker density. Backstop for the 'References' heading."""
    words = max(len(text.split()), 1)
    return len(_REF_MARKER.findall(text)) / words > 0.02


@dataclass
class Unit:
    """One sentence of prose, or one whole recommendation row (`grade` set)."""

    section: str
    page: int
    text: str
    grade: Grade | None = None


# A recommendation row, detected on the line as the PDF lays it out.
#   ESC     the class+level close the row:  "...and death.110-113  IA"
#   ACC/AHA the COR|LOE cell either sits alone above the row, or opens the row itself.
_ESC_ROW_END = re.compile(r"(?:^|\s)(III|IIa|IIb|IIA|IIB|I)\s?([ABC])\s*$")
# esc26 (corpus v3): the 2026 ESC HF guideline grades therapy on A / B1 / B2 / C (its Table 2;
# B1 = randomised, B2 = non-randomised evidence) and diagnostics on A / B / C. Read as esc23 would
# have, a row ending "IIa B1" never closed and ran into the next row, taking that row's class.
_ESC26_ROW_END = re.compile(r"(?:^|\s)(III|IIa|IIb|IIA|IIB|I)\s?(A|B[12]?|C)\s*$")
# Table footers ("ACE-I = angiotensin-converting enzyme inhibitor; ARB = ...") close a table.
_TABLE_FOOTER = re.compile(r"(\w+\s*=\s*\w+.*){2,}")
# Slide/page furniture that lands inside a recommendation row and is not part of it.
_ROW_NOISE = re.compile(r"^\s*\d{1,3}\s*$")

# A recommendation row is a sentence or two. A longer one means the table end was missed, so it
# is left ungraded.
_ROW_MAX_WORDS = 150
_MIN_WORDS = 8  # ungraded chunks shorter than this carry no citable statement


def _read_pdf(path: Path, style: str) -> list[Unit]:
    """Units in document order.

    Recommendation rows are graded here, line by line, while the class/level is still next to the
    text it qualifies.
    """
    if style in _READERS:  # the corpus-v3 readers; every older style continues below, unchanged
        return _READERS[style](path)
    reader = PdfReader(str(path))
    n_pages = len(reader.pages)
    section = "Front matter"
    units: list[Unit] = []
    prose: list[str] = []
    row: list[str] = []
    pending: Grade | None = None  # ACC/AHA: the cell that opens (or precedes) the row text
    in_table = False
    page_no = 1
    last_top = 0  # the top-level number of the last numbered heading (_is_heading)

    def flush_prose() -> None:
        for s in _sentences(" ".join(prose)):
            if not _is_references(s) and not _TOC.search(s):
                units.append(Unit(section, page_no, s))
        prose.clear()

    def flush_row(grade: Grade | None) -> None:
        text = " ".join(" ".join(row).split())
        row.clear()
        if grade and 4 <= len(text.split()) <= _ROW_MAX_WORDS:
            units.append(Unit(section, page_no, text, grade))
        elif text:  # an un-tagged straggler, or an over-long one, is prose
            prose.append(text)

    for page_no, page in enumerate(reader.pages, start=1):
        raw = _clean(page.extract_text() or "")
        if not raw.strip():
            continue

        for line in raw.split("\n"):
            # The bibliography runs to the end of the document. Stop; do not chunk it.
            if _REFS_HEADING.match(line) and page_no > n_pages // 2:
                flush_row(pending)
                flush_prose()
                return units

            # An ACC/AHA cell is tested first, whether or not a table header was seen: slide decks
            # do not reliably have one. This also stops _is_heading taking the cell for a heading.
            if style == "acc_aha":
                cell = _AHA_STANDALONE.match(line) or _AHA_INLINE.match(line)
                if cell:
                    flush_row(pending)  # close the previous row
                    pending = _aha_grade(cell)
                    in_table = True
                    rest = line[cell.end() :].strip()  # inline layout: the row starts here
                    if rest:
                        row.append(rest)
                    continue

            head = _is_heading(line, last_top)
            if head:
                flush_row(pending)
                pending = None
                flush_prose()
                section = head
                if head[0].isdigit():
                    last_top = int(head.split(".")[0].split()[0])
                in_table = bool(_REC_HEADING.match(line))
            if _REC_TABLE_HDR.search(line):
                if style in ("esc23", "esc26"):  # the header opens a fresh table, so what
                    flush_row(pending)  # precedes it is not row text
                    pending = None
                    in_table = True
                    continue
                in_table = True
            elif _TABLE_FOOTER.search(line) or (style in ("esc23", "esc26") and _ESC_TABLE_END.match(line)):
                flush_row(pending)
                pending = None
                in_table = False

            if not in_table:
                prose.append(line)
                continue

            if style == "acc_aha":
                if pending and not _ROW_NOISE.match(line):
                    row.append(line)  # continuation of the open recommendation
                elif not pending:
                    prose.append(line)
                continue

            if style in _ESC_LIKE:
                end = (_ESC26_ROW_END if style == "esc26" else _ESC_ROW_END).search(line)
                if end:
                    row.append(line[: end.start()])
                    g = _esc_grade(end, _ESC_LIKE[style])
                    if style == "esc26":  # keep "B1"/"B2" as printed; rank on B
                        g = Grade(g.cor, end.group(2)[0], g.cor_raw, end.group(2), "ESC")
                    flush_row(g)
                    continue
                row.append(line)
                continue

            prose.append(line)

        # A row never spans a page break in these documents; a table may.
        flush_row(pending)
        pending = None
        flush_prose()

    return units


# ACC/AHA full texts (corpus v3, style acc_aha_full), separate from the slide-deck reader. The
# 2017/2018 texts print COR in roman numerals ("IIa C-LD"), 2022+ in arabic ("1 B-NR"); a cell may
# be split over two lines. A row ends at the next cell, the supportive text / synopsis / value
# statement lines, a footnote or the table footer. Cells count only inside a "COR LOE" table.
_COR_TOK = r"(1|2a|2b|3|I|IIa|IIb|III)"
_LOE_TOK = r"(A|B-R|B-NR|C-LD|C-EO)"
_CELL_SUFFIX = r"((?:\s*[*†‡§]+)|\s+SR\b|\s+\((?:children|adults?|pediatrics?)\))?"
_FULL_CELL = re.compile(rf"^\s*{_COR_TOK}(?:(\s*:\s*(?i:No\s+Bene\s?fit|Harm))\s*|\s+){_LOE_TOK}{_CELL_SUFFIX}")
_FULL_ANY = re.compile(rf"(?<![\w-]){_COR_TOK}(\s*:\s*(?i:No\s+Bene\s?fit|Harm))?\s+{_LOE_TOK}()(?![\w-])")
_FULL_ROW_START = re.compile(r"^\s*\d{1,2}\.\s")  # an inline cell must open a numbered recommendation
_COR_ONLY = re.compile(rf"^\s*{_COR_TOK}(\s*:\s*(?i:No(?:\s+Bene\s?fit)?|Harm))?\s*$")
_LOE_ONLY = re.compile(rf"^\s*{_LOE_TOK}{_CELL_SUFFIX}\s*$")
_LOE_TRAILING = re.compile(rf"\s*{_LOE_TOK}\s*\((adults?|children|pediatrics?)\)\s*$")  # "...7-14C-LD (adults)"
_FULL_HDR = re.compile(r"^\s*COR\s+LOE\b", re.I)
_FULL_CLOSE = re.compile(r"^\s*(?:Recommendation-?\s*Speci\s*fic|Synopsis\b|Value\s+Statement|Referenced\s+studies"
                         r"|References\s+that\s+support|See\s+Systematic\s+Review|(?:TABLE|FIGURE)\s+\d+\b|[*†‡§]|\w[\w/-]*\s+indicates\b)", re.I)
_SUBHEAD = re.compile(r"^\s*(?:Diagnostic|Therapeutic|Evaluation|Treatment|\(continued\))\s*$", re.I)
_ROMAN = {"1": "I", "2a": "IIa", "2b": "IIb", "3": "III", "I": "I", "IIa": "IIa", "IIb": "IIb", "III": "III"}


def _furniture(pages: list[str], share: float = 0.25) -> set[str]:
    """Running headers/footers: lines (digits masked) printed on at least `share` of the pages."""
    seen: Counter[str] = Counter()
    for raw in pages:
        seen.update({re.sub(r"\d+", "#", ln.strip()) for ln in raw.split("\n") if ln.strip()})
    # a page number ("e#"), or a line of 2+ words with a letter: never a bare "1." recommendation number
    return {k for k, n in seen.items() if n >= max(3, share * len(pages))
            and (re.fullmatch(r"e?#", k) or (len(k.split()) > 1 and re.search(r"[A-Za-z]", k)))}


def _full_grade(m: re.Match[str], extra: list[str]) -> Grade:
    """A full-text cell -> Grade.

    Several LOEs for one recommendation normalise to the weakest.
    """
    cor, qual, loe, suffix = m.group(1), (m.group(2) or "").strip(), m.group(3), (m.group(4) or "").strip()
    cor_raw = " ".join(re.sub(r"(?i)no\s+bene\s?fit", "No Benefit", f"{cor}{qual}").split())  # ligature split
    loes = [loe] + extra
    first = f"{loe} {suffix}" if suffix and suffix[0] not in "*†‡§" else loe + suffix
    loe_raw = "; ".join([first] + extra)
    return Grade(_ROMAN[cor], max(_LOE_MAP[x] for x in loes), cor_raw, loe_raw, "ACC_AHA")


def _read_acc_aha_full(path: Path) -> list[Unit]:
    """An ACC/AHA guideline full text (style acc_aha_full) -> Units in document order."""
    return _acc_aha_full_units([_clean(p.extract_text() or "") for p in PdfReader(str(path)).pages])


# The JACC typesetting (HCM 2024, VA/SCD 2017) prints ≥ and ≤ in a symbol font that the text layer
# reads as "$" / "#" (and "‡"). Mapped back only after a space or "(" and before a 1-3 digit number
# that is not money ("<$50,000", "$5 000", "/$36.00" and a line-initial "‡6-minute" are kept).
_JACC_GLYPH = re.compile(r"(?<=[ (])([$#‡])(?=\d{1,3}(?![\d,.]|\s\d{3}))")
_JACC_MAP = {"$": "≥", "#": "≤", "‡": "≥"}


def _acc_aha_full_units(pages: list[str]) -> list[Unit]:
    """The page texts of an ACC/AHA full text -> Units (graded rows and prose)."""
    pages = [_JACC_GLYPH.sub(lambda m: _JACC_MAP[m.group(1)], pg) for pg in pages]
    furn = _furniture(pages)
    n_pages = len(pages)
    section, last_top = "Front matter", 0
    units: list[Unit] = []
    prose: list[str] = []
    row: list[str] = []
    cell: re.Match[str] | None = None  # the open row's COR/LOE cell
    extra: list[str] = []  # further LOE cells of the open row
    in_table = False
    held = ""  # a COR printed alone on its line, waiting for its LOE on the next one
    page_no = 1

    def flush_prose() -> None:
        for s in _sentences(" ".join(prose)):
            if not _is_references(s) and not _TOC.search(s):
                units.append(Unit(section, page_no, s))
        prose.clear()

    def close_row() -> None:
        nonlocal cell
        text = " ".join(" ".join(row).split())
        row.clear()
        if cell and 4 <= len(text.split()) <= _ROW_MAX_WORDS:
            units.append(Unit(section, page_no, text, _full_grade(cell, extra)))
        elif text:
            prose.append(text)
        cell = None
        extra.clear()

    for page_no, raw in enumerate(pages, start=1):
        lines = raw.split("\n")
        for i, line in enumerate(lines):
            if not line.strip() or line.startswith("Downloaded from"):
                continue
            if _REFS_HEADING.match(line) and page_no > n_pages // 2:
                close_row()
                flush_prose()
                return units
            if held:  # "I" + "B-NR 1. Patients ..." / "3: No" + "Benefit C-EO"
                joined, held = f"{held} {line.strip()}", ""
                if _FULL_CELL.match(joined):
                    line = joined
            if _FULL_HDR.match(line):
                close_row()
                in_table = True
                continue
            m = _FULL_CELL.match(line)
            rest = line[m.end():].strip() if m else ""
            nxt = next((x for x in lines[i + 1:] if x.strip()), "")
            # Outside a table only a cell that visibly opens a numbered recommendation counts: in the
            # two-column JACC layout the text layer resumes a table after its supportive text, headerless.
            if m and not in_table and (_FULL_ROW_START.match(rest) or (not rest and _FULL_ROW_START.match(nxt))):
                in_table = True
            if in_table:
                if m and (not rest or _FULL_ROW_START.match(rest)):
                    close_row()
                    cell = m
                    if rest:
                        row.append(rest)
                    continue
                if _COR_ONLY.match(line):
                    held = line.strip()
                    continue
                if cell and _LOE_ONLY.match(line):
                    extra.append(_LOE_ONLY.match(line).group(1))
                    continue
                if _FULL_CLOSE.match(line):
                    close_row()
                    in_table = not re.match(r"^\s*(?:Recommendation-?\s*Speci|Synopsis)", line, re.I)
                    prose.append(line)
                    continue
                if _SUBHEAD.match(line):  # "Diagnostic" / "Therapeutic" / "(Continued)" inside a table
                    close_row()
                    continue
                # a short title line right above the next cell ("Management of Hypertension") heads
                # the rows below it; it is not the end of the row above
                if (cell and row and len(line.split()) <= 8 and re.match(r"^\s*[A-Z][^\d]*[A-Za-z)]\s*$", line)
                        and (_FULL_CELL.match(nxt) or _COR_ONLY.match(nxt))):
                    close_row()
                    prose.append(line)
                    continue
                if cell and not row:  # the first line after a standalone cell is the row ("1. In ...")
                    row.append(line)
                    continue
            if re.sub(r"\d+", "#", line.strip()) in furn:  # running header/footer, page number
                continue
            head = _is_heading(line, last_top)
            if head:
                close_row()
                flush_prose()
                section, in_table = head, False
                if head[0].isdigit():
                    last_top = int(head.split(".")[0].split()[0])
            if cell and not _ROW_NOISE.match(line):
                t = _LOE_TRAILING.search(line)
                if t:
                    extra.append(t.group(1))
                    line = line[: t.start()]
                row.append(line)
            elif not cell:
                prose.append(line)
        close_row()  # a row does not continue across a page break; the table may
        held = ""
        flush_prose()
    return units


# Malaysian CPG (corpus v3, style my_cpg_mupdf). The 2023 HF CPG grades in two layouts that a text
# stream loses: (a) three tables whose Intervention cell spans several rows; (b) grades "I,B" in
# the page margin beside the paragraph or bullet they grade. Both need positions, so this reader
# uses PyMuPDF (optional dependency). A grade that cannot be placed on exactly one block is
# dropped and the text stays ungraded.
_MY_GRADE = re.compile(r"^(I|IIa|IIb|III)\s*,\s*([ABC])$")
_MY_BULLET = re.compile(r"^(?:[-•▪◦‣–-]|\(?\d{1,2}[.)]|[a-z][.)])$")
_MY_HEAD = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2}){0,3}\.?\s+[A-Z(“\"]|Key\s+(?:Message|Recommendation)s?\b|#\s?\d+\s*:"
                      r"|Table\s+\d+|Flow\s+Chart\b|Appendix\b|APPENDIX\b)")
_MY_LEADIN = re.compile(r"(?::|,|\band|\bor|\bwith|\bfollowing)$", re.I)
_MY_TABLE_TOK = {"I", "IIa", "IIb", "III"}


@dataclass
class _Block:
    """A paragraph or bullet of the CPG body: its lines' bottoms (y) on one page, its indent level."""

    page: int
    level: float
    section: str
    text: str = ""
    parent: int | None = None


def _place_grades(lines: list[tuple[int, float]], grades: list[tuple[str, float]], parent: dict,
                  tol: float = 8.0, margin: float = 2.0) -> tuple[dict[int, str], list[str]]:
    """Margin grades -> blocks, on one page. Returns ({block: grade}, unplaced notes).

    `lines`: (block id, line bottom y); `grades`: (grade, bottom y). A grade goes to the block of
    the nearest line within `tol` points. A line of another block within `margin` of as near makes
    it ambiguous, unless one block is the other's ancestor, which then takes it. A block with two
    different grades keeps neither. The boxes sit within about 5 pt of their line; margin=2 pt is
    the smallest that rejects the two placements judged ambiguous by eye (pp. 114, 123).
    """

    def ancestor(a: int, b: int) -> bool:  # is a an ancestor of b?
        while b is not None:
            b = parent.get(b)
            if b == a:
                return True
        return False

    out: dict[int, str] = {}
    bad: list[str] = []
    clash: set[int] = set()
    for g, gy in grades:
        near = sorted((abs(y - gy), b) for b, y in lines if abs(y - gy) <= tol)
        if not near:
            bad.append(f"{g}@{gy:.0f}: no line")
            continue
        d0, best = near[0]
        rival = next((b for d, b in near[1:] if b != best and d - d0 < margin), None)
        if rival is not None:
            if ancestor(rival, best):
                best = rival
            elif not ancestor(best, rival):
                bad.append(f"{g}@{gy:.0f}: between two blocks")
                continue
        if out.get(best, g) != g:
            clash.add(best)
        out[best] = g
    for b in clash:
        bad.append(f"{out.pop(b)}: block {b} has two grades")
    return out, bad


def _my_grade(token: str) -> Grade | None:
    m = _MY_GRADE.match(" ".join(token.split()))
    return Grade(m.group(1), m.group(2), m.group(1), m.group(2), "MY_CPG") if m else None


def _my_tables(page, pymupdf) -> tuple[list[Unit], list]:
    """The CPG's grade tables on one page -> graded Units (one per row) and the tables' boxes."""
    units: list[Unit] = []
    boxes = []
    for t in page.find_tables().tables:
        rows = t.rows
        head = [" ".join(page.get_text("text", clip=pymupdf.Rect(c)).split()) if c else "" for c in rows[0].cells]
        if not (head and head[0].startswith("Intervention") and any(h.startswith("Grades") for h in head)):
            continue
        boxes.append(pymupdf.Rect(t.bbox))
        col = {k: next(i for i, h in enumerate(head) if h.startswith(k)) for k in ("Grades", "Levels", "Comments")}
        above = [b for b in page.get_text("blocks") if b[3] <= t.bbox[1] + 1 and b[3] > t.bbox[1] - 40]
        caption = " ".join(" ".join(b[4].split()) for b in above) or "Grade table"
        band, name, last = "", "", ""
        for r in rows[1:]:
            cells = [" ".join(page.get_text("text", clip=pymupdf.Rect(c)).split()) if c else None for c in r.cells]
            if cells[0] and all(cells[i] is None for i in col.values()):  # a band row spanning the table
                band, name, last = cells[0].rstrip(":"), "", ""
                continue
            if cells[0]:
                name, last = cells[0], ""
            cor, loe, note = (cells[col[k]] or "" for k in ("Grades", "Levels", "Comments"))
            if not (name and (cells[0] or cor)):  # no name, or a stray cell under a carried one
                continue
            # "≥ 120-149ms" continues the row above ("... QRS duration on resting 12-lead ECG: ≥ 150ms")
            if note and note[0] in "≥≤<>0123456789" and ":" in last:
                note = last[: last.rindex(":") + 1] + " " + note
            last = note or last
            # the caption names the population: SGLT2-i is I/A in Table 4 (HFrEF), IIa/A in Table 6 (HFpEF)
            text = " ".join(f"{caption}. {band + ': ' if band else ''}{name}. {note}".split())
            ok = cor in _MY_TABLE_TOK and loe in {"A", "B", "C"} and name
            units.append(Unit(caption, page.number + 1, text, Grade(cor, loe, cor, loe, "MY_CPG") if ok else None))
    return units, boxes


def _read_my_cpg(path: Path) -> list[Unit]:
    """The Malaysian HF CPG -> Units: table rows and margin-graded blocks graded, the rest prose.

    The Source's skip_pages are not read; the reference list ends the read.
    """
    import pymupdf  # optional: pip install 'cmr[mupdf]'

    skip = {p for s in SOURCES if s.filename == path.name for a, b in s.skip_pages for p in range(a, b + 1)}
    doc = pymupdf.open(str(path))
    blocks: list[_Block] = []
    graded: dict[int, Grade] = {}
    units_at: dict[int, list[Unit]] = {}  # table units, emitted before the block that follows them
    section = "Front matter"
    stack: list[int] = []
    tx = 0.0  # text x of the open block (continuation lines align with it)
    last_y, last_page = 0.0, 0
    unplaced: list[str] = []
    for page in doc:
        pno = page.number + 1
        if pno in skip:
            continue
        tables, boxes = _my_tables(page, pymupdf)
        units_at.setdefault(len(blocks), []).extend(tables)
        lines, grades = [], []
        for b in page.get_text("rawdict")["blocks"]:
            for ln in b.get("lines", []):
                chars = [c for s in ln["spans"] for c in s["chars"]]
                text = "".join(c["c"] for c in chars).strip()
                mid = pymupdf.Point((ln["bbox"][0] + ln["bbox"][2]) / 2, (ln["bbox"][1] + ln["bbox"][3]) / 2)
                if not text or any(bx.contains(mid) for bx in boxes):  # a grade table's text: read above
                    continue
                x0, y1 = ln["bbox"][0], ln["bbox"][3]
                if _MY_GRADE.match(" ".join(text.split())) and (x0 < 47 or x0 > 300):
                    grades.append((" ".join(text.split()), round(y1, 1)))
                    continue
                if re.fullmatch(r"\d{1,3}", text) and y1 > 560:  # page number
                    continue
                if x0 < 47 and len(text) <= 8:  # any other margin token ("l,C" on p.73): not body text,
                    log.info("mycpg: p%d margin token %r is not a grade; ignored", pno, text)  # and no grade
                    continue
                vis = [c for c in chars if not c["c"].isspace()]
                bold = sum("Bold" in s["font"] for s in ln["spans"] for c in s["chars"]) > len(chars) / 2
                lines.append((y1, vis[0]["bbox"][0], vis, text, bold))
        if any(_REFS_HEADING.match(t) for _, _, _, t, _ in lines) and pno > len(doc) // 2:
            break
        grades = sorted(set(grades), key=lambda g: g[1])
        page_lines: list[tuple[int, float]] = []
        for y1, x, vis, text, bold in sorted(lines, key=lambda r: (round(r[0]), r[1])):
            text = " ".join(text.split())
            first = text.split()[0]
            if bold and _MY_HEAD.match(text) and len(text.split()) <= 15 and not text.endswith("."):
                section, stack = text, []
                last_y = 0.0
                continue
            bullet = bool(_MY_BULLET.match(first))
            new = (not blocks or bullet or pno != last_page and blocks[-1].text.endswith((".", ":"))
                   or pno == last_page and y1 - last_y > 14 or abs(x - tx) > 3 or blocks[-1].section != section)
            if new:
                level = x + (0.5 if bullet else 0.0)
                while stack and blocks[stack[-1]].level >= level - 0.25:
                    stack.pop()
                blocks.append(_Block(pno, level, section, parent=stack[-1] if stack else None))
                stack.append(len(blocks) - 1)
                after = next((c for c in vis[1:] if c["bbox"][0] > vis[0]["bbox"][2] + 0.5), None) if bullet else None
                tx = after["bbox"][0] if after else x
                if bullet:
                    text = text[len(first):].strip()
            blk = blocks[-1]
            blk.text = f"{blk.text} {text}".strip()
            page_lines.append((len(blocks) - 1, y1))
            last_y, last_page = y1, pno
        parent = {i: blocks[i].parent for i in {b for b, _ in page_lines}}
        for i in set(parent):  # the whole ancestor chain, for _place_grades
            j = blocks[i].parent
            while j is not None and j not in parent:
                parent[j] = blocks[j].parent
                j = blocks[j].parent
        placed, bad = _place_grades(page_lines, grades, parent)
        unplaced += [f"p{pno} {b}" for b in bad]
        graded.update({i: _my_grade(g) for i, g in placed.items()})
    if unplaced:
        log.info("mycpg: %d margin grade(s) left unplaced: %s", len(unplaced), "; ".join(unplaced))
    return _my_units(blocks, graded, units_at)


def _my_units(blocks: list[_Block], graded: dict[int, Grade], units_at: dict[int, list[Unit]]) -> list[Unit]:
    """Blocks -> Units.

    A graded block carries its lead-in ancestors as context (a parent ending in ':', ',', 'and',
    'or', or a short label such as a drug name, plus the short criteria bullets listed before it
    under a ':' lead-in). A graded lead-in or label also takes its ungraded sub-bullets. Over
    _ROW_MAX_WORDS: the block alone; still over, or under 4 words: ungraded prose.
    """
    def bare(t: str) -> str:
        return re.sub(r"[\d,\-–\s]+$", "", t)  # trailing reference numbers ("...ICD:456-460")

    def label(t: str) -> bool:
        return len(t.split()) <= 12 and not bare(t).endswith(".")

    kids: dict[int, list[int]] = {}
    for i, b in enumerate(blocks):
        if b.parent is not None:
            kids.setdefault(b.parent, []).append(i)
    units: list[Unit] = []
    used: set[int] = set()
    for i, b in enumerate(blocks):
        units.extend(units_at.get(i, []))
        if i in used:
            continue
        g = graded.get(i)
        if g is None:
            units.extend(Unit(b.section, b.page, s) for s in _sentences(b.text)
                         if not _is_references(s) and not _TOC.search(s))
            continue
        ctx: list[str] = []
        child, j = i, b.parent
        while j is not None and (_MY_LEADIN.search(bare(blocks[j].text)) or (child == i and label(blocks[j].text))):
            crit = []
            if bare(blocks[j].text).endswith(":") and j not in graded:  # (a graded one carries them)
                for k in kids.get(j, []):
                    if k == child:
                        break
                    if k not in graded and k not in kids and label(blocks[k].text):
                        crit.append(blocks[k].text)
            ctx[:0] = [blocks[j].text, *crit]
            child, j = j, blocks[j].parent
        body = [b.text]
        if bare(b.text).endswith(":") or (i in kids and label(b.text)):  # "Natriuretic Peptides:", "SGLT2-i"
            for k in range(i + 1, len(blocks)):
                anc = blocks[k].parent
                while anc is not None and anc != i:
                    anc = blocks[anc].parent
                if anc != i or k in graded:
                    break
                body.append(blocks[k].text)
        text = " ".join(ctx + body)
        if len(text.split()) > _ROW_MAX_WORDS:
            text, body = " ".join(ctx + [b.text]), [b.text]
        if 4 <= len(text.split()) <= _ROW_MAX_WORDS:
            units.append(Unit(b.section, b.page, text, g))
            used.update(range(i + 1, i + len(body)))
        else:
            units.extend(Unit(b.section, b.page, s) for s in _sentences(b.text))
    units.extend(units_at.get(len(blocks), []))
    return units


# Ungraded PDFs read with PyMuPDF (corpus v3, style none_mupdf): pypdf drops the word spaces of the
# 2021 Universal Definition of HF. Running headers/footers go; the read ends at the back matter.
_BACK_MATTER = re.compile(r"^\s*(?:\d{1,2}\s+)?(?:References|ARTICLE INFORMATION|Article Information|"
                          r"Writing Group Disclosures|DOCUMENT REVIEWERS|Appendix)\s*$")


def _read_prose_mupdf(path: Path) -> list[Unit]:
    """An ungraded PDF (style none_mupdf) -> prose Units, sectioned by _is_heading."""
    import pymupdf  # optional: pip install 'cmr[mupdf]'

    flags = pymupdf.TEXTFLAGS_TEXT | pymupdf.TEXT_DEHYPHENATE  # "Classifica-|tion" -> "Classification"
    pages = [_clean(p.get_text("text", flags=flags)) for p in pymupdf.open(str(path))]
    # a contents page: its numbered entries would read as headings and stall _is_heading's numbering
    pages = ["" if sum(bool(_TOC.search(ln)) for ln in pg.split("\n")) >= 5 else pg for pg in pages]
    furn = _furniture(pages)
    units: list[Unit] = []
    prose: list[str] = []
    section, last_top, page_no = "Front matter", 0, 1

    def flush() -> None:
        units.extend(Unit(section, page_no, s) for s in _sentences(" ".join(prose))
                     if not _is_references(s) and not _TOC.search(s))
        prose.clear()

    for page_no, raw in enumerate(pages, start=1):  # noqa: B007 (flush reads page_no)
        for line in raw.split("\n"):
            if not line.strip() or re.sub(r"\d+", "#", line.strip()) in furn:
                continue
            if page_no > len(pages) // 2 and _BACK_MATTER.match(line):
                flush()
                return units
            head = _is_heading(line, last_top)
            if head:
                flush()
                section = head
                if head[0].isdigit():
                    last_top = int(head.split(".")[0].split()[0])
            prose.append(line)
        flush()
    return units


_READERS = {"acc_aha_full": _read_acc_aha_full, "my_cpg_mupdf": _read_my_cpg, "none_mupdf": _read_prose_mupdf}


# JATS XML -> (section, sentence | table)


def _jats_text(el, skip: tuple[str, ...] = ("table-wrap", "fig")) -> str:
    """An element's text without the tables and figures nested in it."""
    parts = [el.text or ""]
    for c in el:
        if c.tag not in skip:
            parts.append(_jats_text(c, skip))
        parts.append(c.tail or "")
    return "".join(parts)


def _jats_table(tw) -> str:
    """One table as text: the caption, then one line per row with each value labelled by its
    column header ("Men LL-UL 81-204"), so a quoted limit can be traced to its row and column."""
    def txt(el) -> str:
        return " ".join(_clean(_jats_text(el, ())).split()) if el is not None else ""

    rows = tw.findall(".//tr")
    head = tw.findall(".//thead/tr") or rows[:1]
    ncol = max((sum(int(c.get("colspan", 1)) for c in r) for r in rows), default=0)
    cols = [""] * ncol
    for r in head:
        i = 0
        for c in r:
            span, t = int(c.get("colspan", 1)), txt(c)
            for j in range(i, min(i + span, ncol)):
                cols[j] = f"{cols[j]} {t}".strip() if t else cols[j]
            i += span
    lines = [f"{txt(tw.find('label'))}. {txt(tw.find('caption'))}".strip(". ")]
    for r in rows:
        if r in head:
            continue
        cells = [txt(c) for c in r]
        parts = [cells[0]] + [f"{cols[j]} {v}".strip() for j, v in enumerate(cells[1:], 1)
                              if v and j < ncol and cols[j].lower() != "references"]
        lines.append("; ".join(p for p in parts if p) + ".")
    return "\n".join(lines)


def _read_jats(path: Path, floats: bool = False) -> list[Unit]:
    """A JATS article -> Units: sentences under their section titles, one unit per table; page is 0.

    floats (style jats_floats): also read tables in <back> / <floats-group> (NIH author
    manuscripts), one unit per row under the table's caption.
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(path).getroot()
    body = root.find(".//body")
    units: list[Unit] = []

    def walk(el, section: str) -> None:
        for c in el:
            if c.tag == "sec":
                t = c.find("title")
                title = " ".join(_clean(_jats_text(t, ())).split()) if t is not None else ""
                walk(c, title or section)
            elif c.tag in ("p", "list"):
                for s in _sentences(_clean(_jats_text(c))):
                    if not _is_references(s):
                        units.append(Unit(section, 0, s))
                for tw in c.iter("table-wrap"):
                    units.append(Unit(section, 0, _jats_table(tw)))
            elif c.tag == "table-wrap":
                units.append(Unit(section, 0, _jats_table(c)))

    if body is not None:
        walk(body, "Front matter")
    if floats:
        for holder in (e for e in root.iter() if e.tag in ("back", "floats-group")):
            for tw in holder.iter("table-wrap"):
                rows = _jats_table(tw).split("\n")
                units.extend(Unit(rows[0], 0, r) for r in rows if r.strip())
    return units


# chunking


def _pack(units: list[Unit], size: int, overlap: int) -> list[Unit]:
    """Pack sentences to about `size` words, carrying about `overlap` words forward.

    A sentence is never split, a recommendation row is its own chunk (so its grade covers the
    whole chunk), and a section boundary is never crossed, even by the overlap.
    """
    chunks: list[Unit] = []
    cur: list[Unit] = []

    def flush() -> list[Unit]:
        if not cur:
            return []
        head = cur[0]
        chunks.append(Unit(head.section, head.page, " ".join(u.text for u in cur)))
        tail: list[Unit] = []
        used = 0
        for u in reversed(cur):
            w = len(u.text.split())
            if used + w > overlap:
                break
            tail.insert(0, u)
            used += w
        return tail

    n = 0
    for u in units:
        if u.grade:  # a recommendation row stands alone
            flush()
            cur, n = [], 0
            chunks.append(u)
            continue
        if cur and cur[-1].section != u.section:  # never blend two sections, even via overlap
            flush()
            cur, n = [], 0
        w = len(u.text.split())
        if cur and n + w > size:
            cur = flush()
            n = sum(len(x.text.split()) for x in cur)
        cur.append(u)
        n += w

    flush()
    return chunks


def build_corpus(cfg: config.Config) -> list[Chunk]:
    """PDFs -> chunks -> artifacts/corpus/chunks.jsonl.

    Deterministic: chunk_id = sha256(text)[:16], so the same file yields the same ids.
    """
    gdir = Path(cfg.paths.guidelines)
    size = int(cfg.retrieval.chunk_tokens)
    overlap = int(cfg.retrieval.chunk_overlap)

    chunks: list[Chunk] = []
    seen: set[str] = set()
    quarantined: list[tuple[str, int, list[str]]] = []

    # A corpus variant leaves documents out by config. The key is absent from default.yaml, so
    # the frozen corpus and every config_id are unchanged.
    exclude = set(cfg.get_path("corpus.exclude", None) or [])
    version = int(cfg.get_path("corpus.version", None) or 1)  # absent in default.yaml -> 1
    for src in SOURCES:
        if src.source_id in exclude:
            log.info("excluded %-20s (corpus.exclude)", src.source_id)
            continue
        if src.since > version:
            log.info("skipped  %-20s (corpus v%d+ only)", src.source_id, src.since)
            continue
        pdf = gdir / src.filename  # a PDF, or JATS XML for the Europe PMC full texts
        if not pdf.exists():
            log.warning("missing %-20s %s — run scripts/fetch_guidelines.py", src.source_id, pdf.name)
            continue

        units = (_read_jats(pdf, floats=src.style == "jats_floats") if pdf.suffix == ".xml"
                 else _read_pdf(pdf, src.style))
        n_before = len(chunks)
        tagged = 0

        for u in _pack(units, size, overlap):
            # A few ungraded words are a page header, a stray cell or a lone heading.
            if u.grade is None and len(u.text.split()) < _MIN_WORDS:
                continue
            # A PDF is untrusted input (hidden text is possible), so suspected prompt injection is
            # quarantined at ingest and never enters the index.
            hits = guardrails.scan_injection(u.text)
            if hits:
                quarantined.append((src.source_id, u.page, hits))
                log.error(
                    "QUARANTINED chunk from %s p.%d — prompt-injection pattern(s): %s",
                    src.source_id, u.page, hits,
                )
                continue

            text = guardrails.sanitise(u.text)  # defang role markers / fences, keep the clinical text
            cid = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            if cid in seen:  # running headers/footers repeat verbatim; keep the first
                continue
            seen.add(cid)
            g = u.grade
            tagged += g is not None
            chunks.append(
                Chunk(
                    chunk_id=cid,
                    text=text,
                    source=src.source,
                    source_id=src.source_id,
                    section=u.section,
                    page=u.page,
                    class_of_recommendation=g.cor if g else None,
                    level_of_evidence=g.loe if g else None,
                    cor_scheme=g.scheme if g else None,
                    cor_raw=g.cor_raw if g else None,
                    loe_raw=g.loe_raw if g else None,
                    tokens=len(text.split()),
                )
            )

        made = len(chunks) - n_before
        pct = 100.0 * tagged / made if made else 0.0
        log.info("%-20s %4d chunks  %4d with CoR/LoE (%.1f%%)", src.source_id, made, tagged, pct)

    out = config.artifacts(cfg, "corpus") / "chunks.jsonl"
    with open(out, "w") as f:
        for c in chunks:
            f.write(c.model_dump_json() + "\n")

    if quarantined:
        log.error("SECURITY: %d chunk(s) quarantined at ingest for prompt-injection "
                  "patterns and are NOT in the index", len(quarantined))
    else:
        log.info("security: 0 chunks quarantined (no injection patterns in the corpus)")

    total_tagged = sum(c.class_of_recommendation is not None for c in chunks)
    log.info(
        "corpus: %d chunks from %d documents, %d with CoR/LoE (%.1f%%) -> %s",
        len(chunks),
        len({c.source_id for c in chunks}),
        total_tagged,
        100.0 * total_tagged / len(chunks) if chunks else 0.0,
        out,
    )
    return chunks


def load_chunks(cfg: config.Config) -> list[Chunk]:
    path = config.artifacts(cfg, "corpus") / "chunks.jsonl"
    if not path.exists():
        return build_corpus(cfg)
    with open(path) as f:
        return [Chunk.model_validate_json(line) for line in f if line.strip()]


def chunk_index(cfg: config.Config) -> dict[str, Chunk]:
    """chunk_id -> Chunk. factcheck.py resolves every Citation against this."""
    return {c.chunk_id: c for c in load_chunks(cfg)}


def coverage(chunks: list[Chunk]) -> dict[str, dict]:
    """Per-document CoR/LoE coverage."""
    total: Counter[str] = Counter()
    cor: Counter[str] = Counter()
    loe: Counter[str] = Counter()
    for c in chunks:
        total[c.source_id] += 1
        cor[c.source_id] += c.class_of_recommendation is not None
        loe[c.source_id] += c.level_of_evidence is not None
    return {
        sid: {
            "chunks": total[sid],
            "cor": cor[sid],
            "loe": loe[sid],
            "cor_pct": round(100.0 * cor[sid] / total[sid], 1),
            "loe_pct": round(100.0 * loe[sid] / total[sid], 1),
        }
        for sid in total
    }


if __name__ == "__main__":
    cfg = config.load()
    cs = build_corpus(cfg)
    log.info("coverage:\n%s", json.dumps(coverage(cs), indent=2))
