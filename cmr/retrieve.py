"""Agent 3a: retrieval over the guideline corpus.

Modes hybrid (beats either alone in CardAIc-Agents) | dense | bm25 | none: MedCPT embeddings (BioBERT for ablation) and BM25, fused by
Reciprocal Rank Fusion, then re-ranked by MedCPT's cross-encoder (MedCite 2025;
`retrieval.reranker: null` turns it off). The dense index is stored per embedder.
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
from collections import Counter
from pathlib import Path

# isort: off
# torch must be imported before faiss. Each ships its own libomp; on macOS, importing faiss
# first makes the first torch forward pass segfault. Do not reorder these imports.
import torch
import faiss

# isort: on
import numpy as np
from rank_bm25 import BM25Okapi

from cmr import config
from cmr.corpus import SOURCE_BY_ID, load_chunks
from cmr.types import Chunk, Measurements

log = logging.getLogger("cmr.retrieve")

__all__ = ["Retriever", "build_index", "build_queries", "detect_conflicts", "detect_conflicts_v2", "format_conflict"]

_WORD = re.compile(r"[a-z0-9]+")
_COR_RANK = {"I": 0, "IIa": 1, "IIb": 2, "III": 3}  # lower == stronger


def _tokenise(t: str) -> list[str]:
    # len > 2 would drop the cut-points "40", "35" and "50".
    return [w for w in _WORD.findall(t.lower()) if len(w) >= 2]


# encoders


class _Encoder:
    """Query and document encoders.

    MedCPT is two-tower: encoding documents with the query encoder still runs but hurts recall.
    """

    def __init__(self, cfg: config.Config) -> None:
        from transformers import AutoModel, AutoTokenizer

        which = cfg.retrieval.embedder
        m = cfg.retrieval.models
        if which not in ("medcpt", "biobert"):
            raise ValueError(f"unknown embedder '{which}' (medcpt | biobert)")

        self.device = config.device(cfg)
        self.two_tower = which == "medcpt"
        q_name = m[which]
        d_name = m["medcpt_doc"] if self.two_tower else m[which]
        log.info("embedder=%s query=%s doc=%s device=%s", which, q_name, d_name, self.device)

        self.q_tok = AutoTokenizer.from_pretrained(q_name)
        self.q_model = AutoModel.from_pretrained(q_name).to(self.device).eval()
        if self.two_tower:
            self.d_tok = AutoTokenizer.from_pretrained(d_name)
            self.d_model = AutoModel.from_pretrained(d_name).to(self.device).eval()
        else:
            self.d_tok, self.d_model = self.q_tok, self.q_model

    @torch.no_grad()
    def _encode(self, texts: list[str], tok, model, max_len: int, bs: int = 16) -> np.ndarray:
        out = []
        for i in range(0, len(texts), bs):
            b = tok(
                texts[i : i + bs],
                padding=True,
                truncation=True,
                max_length=max_len,
                return_tensors="pt",
            ).to(self.device)
            h = model(**b).last_hidden_state
            # MedCPT is read from the [CLS] token. BioBERT has no retrieval head, so it is
            # mean-pooled over the attention mask.
            if self.two_tower:
                v = h[:, 0, :]
            else:
                mask = b["attention_mask"].unsqueeze(-1).float()
                v = (h * mask).sum(1) / mask.sum(1).clamp(min=1e-9)
            out.append(torch.nn.functional.normalize(v, dim=-1).float().cpu().numpy())
        return np.vstack(out).astype("float32")

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.q_tok, self.q_model, max_len=128)

    def encode_docs(self, texts: list[str]) -> np.ndarray:
        return self._encode(texts, self.d_tok, self.d_model, max_len=512)


class _Reranker:
    """MedCPT's cross-encoder: scores (query, passage) pairs jointly."""

    def __init__(self, name: str, device: str) -> None:
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(name)
        self.model = AutoModelForSequenceClassification.from_pretrained(name).to(device).eval()

    @torch.no_grad()
    def scores(self, query: str, texts: list[str]) -> list[float]:
        enc = self.tok([[query, t] for t in texts], truncation=True, padding=True, max_length=512,
                       return_tensors="pt").to(self.device)
        return self.model(**enc).logits.squeeze(-1).float().cpu().tolist()


def _paths(cfg: config.Config, embedder: str) -> tuple[Path, Path]:
    d = config.artifacts(cfg, "corpus")
    return d / f"embeddings_{embedder}.npy", d / f"index_{embedder}.faiss"


def _index_key(cfg: config.Config, chunks: list[Chunk]) -> dict:
    """What a dense index was built from: the chunk_ids in order, and the encoders.

    A matching chunk count is not enough to tell that vector i still belongs to chunk i.
    """
    which = cfg.retrieval.embedder
    m = cfg.retrieval.models
    return {
        "chunks_sha256": hashlib.sha256("\n".join(c.chunk_id for c in chunks).encode()).hexdigest(),
        "n_chunks": len(chunks),
        "embedder": which,
        "query_model": m[which],
        "doc_model": m["medcpt_doc"] if which == "medcpt" else m[which],
    }


def _key_path(idx_p: Path) -> Path:
    return idx_p.with_suffix(".json")


def build_index(cfg: config.Config) -> None:
    """Embed every chunk; write artifacts/corpus/{embeddings,index}_{embedder}.{npy,faiss}."""
    chunks = load_chunks(cfg)
    if not chunks:
        raise RuntimeError("no chunks — run scripts/fetch_guidelines.py, then `python -m cmr.corpus`")

    emb_p, idx_p = _paths(cfg, cfg.retrieval.embedder)
    enc = _Encoder(cfg)
    log.info("embedding %d chunks", len(chunks))
    vecs = enc.encode_docs([c.text for c in chunks])

    index = faiss.IndexFlatIP(vecs.shape[1])  # cosine, because the vectors are normalised
    index.add(vecs)

    np.save(emb_p, vecs)
    faiss.write_index(index, str(idx_p))
    _key_path(idx_p).write_text(json.dumps(_index_key(cfg, chunks), indent=2))
    log.info("indexed %d chunks (%d-dim) -> %s", len(chunks), vecs.shape[1], idx_p)




class Retriever:
    def __init__(self, cfg: config.Config) -> None:
        self.cfg = cfg
        self.mode = cfg.retrieval.mode
        self.k = int(cfg.retrieval.top_k)
        self.fetch_k = int(cfg.retrieval.fetch_k)
        self.rrf_k = int(cfg.get_path("retrieval.rrf_k", 60))
        self.per_query = int(cfg.get_path("retrieval.per_query", 2))
        # opt-in (absent from default.yaml): no society may fill more than half of a result list,
        # so a question two societies answer differently is answered by both
        self.diversify = cfg.get_path("retrieval.diversify", None)
        # opt-in: documents never returned as passages (they stay in the index, so a pinned conflict or
        # an old citation still resolves). Meant for documents whose LVEF classes differ
        # from the configured bands.
        self.skip = set(cfg.get_path("retrieval.exclude_sources", None) or [])
        self.chunks = load_chunks(cfg)
        self._index = {c.chunk_id: c for c in self.chunks}
        name = cfg.get_path("retrieval.reranker", None)
        self.reranker = _Reranker(name, config.device(cfg)) if name and self.mode != "none" else None

        # BM25 is free to build and is needed by both `bm25` and `hybrid`.
        if self.mode in ("bm25", "hybrid"):
            self.bm25 = BM25Okapi([_tokenise(c.text) for c in self.chunks])

        if self.mode in ("dense", "hybrid"):
            _, idx_p = _paths(cfg, cfg.retrieval.embedder)
            key_p = _key_path(idx_p)
            built_from = json.loads(key_p.read_text()) if key_p.exists() else None
            if not idx_p.exists() or built_from != _index_key(cfg, self.chunks):
                # An index with no key file counts as stale.
                log.info("dense index missing or stale (corpus or encoder changed) — rebuilding")
                build_index(cfg)
            index = faiss.read_index(str(idx_p))
            self.faiss = index
            self.enc = _Encoder(cfg)

    @property
    def index(self) -> dict[str, Chunk]:
        """chunk_id -> Chunk. factcheck.py resolves every citation against this."""
        return self._index

    def _dense(self, q: str, n: int) -> list[int]:
        v = self.enc.encode_queries([q])
        _, ids = self.faiss.search(v, min(n, len(self.chunks)))
        return [int(i) for i in ids[0] if i >= 0]

    def _sparse(self, q: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(_tokenise(q))
        return [int(i) for i in np.argsort(scores)[::-1][:n] if scores[i] > 0]

    def retrieve(self, query: str, k: int | None = None) -> list[Chunk]:
        k = k or self.k
        if self.mode == "none":
            return []
        if self.mode == "dense":
            ranked = self._dense(query, self.fetch_k)
        elif self.mode == "bm25":
            ranked = self._sparse(query, self.fetch_k)
        elif self.mode == "hybrid":
            ranked = _rrf(
                [self._dense(query, self.fetch_k), self._sparse(query, self.fetch_k)],
                k=self.rrf_k,
            )
        else:
            raise ValueError(f"unknown retrieval mode '{self.mode}' (hybrid|dense|bm25|none)")
        ranked = [i for i in ranked if self.chunks[i].source_id not in self.skip][: self.fetch_k]
        if self.reranker is not None and ranked:
            sc = self.reranker.scores(query, [self.chunks[i].text for i in ranked])
            ranked = [i for _, i in sorted(zip(sc, ranked, strict=True), key=lambda x: -x[0])]
        if self.diversify == "society":
            return _society_cap([self.chunks[i] for i in ranked], k)
        return [self.chunks[i] for i in ranked[:k]]

    def retrieve_many(self, queries: list[str], k: int | None = None) -> list[Chunk]:
        """`per_query` passages per query, interleaved round-robin and de-duplicated.

        Returns at most max(k, len(queries)) passages, so every query keeps its top one.
        """
        k = k or self.k
        k = max(k, len(queries))
        per = [self.retrieve(q, self.per_query) for q in queries]
        out: list[Chunk] = []
        for rank in range(self.per_query):
            for hits in per:
                if rank < len(hits) and hits[rank].chunk_id not in {c.chunk_id for c in out}:
                    out.append(hits[rank])
        return out[:k]


def _society_cap(ranked: list[Chunk], k: int) -> list[Chunk]:
    """The first k of `ranked` with at most ceil(k/2) from any one society, keeping rank order.

    If the other societies run out, the list is filled from the skipped passages in rank order.
    The society is taken from the source_id prefix (_society), so one that publishes under
    several prefixes counts as several.
    """
    cap, taken, out, skipped = -(-k // 2), Counter(), [], []
    for c in ranked:
        s = _society(c.source_id)
        (out if taken[s] < cap else skipped).append(c)
        taken[s] += 1
        if len(out) == k:
            return out
    return (out + skipped)[:k]


def _rrf(rankings: list[list[int]], k: int = 60) -> list[int]:
    """Reciprocal Rank Fusion: score(d) = sum_r 1 / (k + rank_r(d)).

    Uses ranks only, so cosine and BM25 scores need no normalisation.
    """
    score: dict[int, float] = {}
    for r in rankings:
        for rank, doc in enumerate(r):
            score[doc] = score.get(doc, 0.0) + 1.0 / (k + rank + 1)
    return sorted(score, key=lambda d: -score[d])


# query construction


def build_queries(m: Measurements) -> list[str]:
    """Agent 2's findings -> one retrieval query each, most specific first.

    Queries are phrased like the guideline text that should answer them, without patient numbers.
    Every study also asks for the LVEF categories, LV reference ranges and the definition of
    heart failure, which its report has to cite. Each query's top hit on the corpus is the
    passage named in its comment.
    """
    d = m.descriptors
    wall = d.get("lv_wall", "normal") != "normal"
    rv = d.get("rv_size") == "dilated" or d.get("rv_function") == "reduced"
    q: list[str] = []
    if d.get("lv_size") == "dilated":  # ESC 2023 cardiomyopathies 3.2.2 / 7.2.1.1
        q.append("left ventricular dilatation with systolic dysfunction: definition of dilated cardiomyopathy")
    if wall:  # ESC 2023 cardiomyopathies 7.1.1.1 (>= 15 mm)
        q.append("increased maximal left ventricular wall thickness: definition of hypertrophic cardiomyopathy in adults")
    # No separate query for increased LV mass or an abnormal RV: the top hits were unrelated
    # passages. The SCMR reference tables below (Table 3 LV mass, Table 9 RV) cover them.
    if d.get("lv_function") == "severely reduced":  # ESC advanced-HF criteria (AHA slide Table 16)
        q.append("severely reduced left ventricular ejection fraction: severe cardiac dysfunction")
    q += [
        # ESC 2021 HF 3.2 / AHA 2022 Table 4
        f"{m.lvef_category} left ventricular ejection fraction: classification of heart failure by LVEF",
        # SCMR 2025 Table 3
        "left ventricular end-diastolic volume indexed to body surface area: normal range in men and "
        "women, papillary muscles included in the left ventricular volume",
        # ESC 2021 HF 3.1
        "heart failure is a clinical syndrome of symptoms and signs: definition of heart failure",
    ]
    if rv:  # SCMR 2025 Table 9
        q.append("right ventricular end-diastolic volume and ejection fraction: normal range in men and "
                 "women, papillary muscles included in the right ventricular volume")
    if wall:  # SCMR 2025 Table 45
        q.append("normal left ventricular myocardial wall thickness in men and women on short-axis cine at diastole")
    return q


# conflict detection

# ESC and ACC/AHA agree on the heart-failure cut-points (40 / 50). If this returns nothing
# on the HF corpus, no conflict is reported.
_THRESHOLD = re.compile(
    r"(LVEF|ejection\s+fraction)[^.]{0,30}?([<>≤≥]=?|less\s+than|greater\s+than|of|at)?\s*(\d{2})\s*%",
    re.I,
)
_DIRECTION = {
    "<": "below", "<=": "below", "≤": "below", "less than": "below",
    ">": "above", ">=": "above", "≥": "above", "greater than": "above",
}
# Generic heading words; sharing only these does not mean the same clinical question.
_STOP = {
    "the", "of", "for", "in", "with", "and", "patients", "patient", "recommendation",
    "recommendations", "management", "treatment", "therapy", "diagnosis", "evaluation",
    "assessment", "syndrome", "disease", "chronic", "acute", "general", "clinical",
    "considerations", "improved", "table", "figure", "other", "specific", "use",
}
_MIN_SHARED = 2  # a single shared word is a coincidence, not a shared question
_MIN_JACCARD = 0.34


def _thresholds(c: Chunk) -> set[tuple[str, int]]:
    """The (direction, value) cut-points a passage actually asserts."""
    return {
        (_DIRECTION.get((op or "").strip().lower(), "at"), int(val))
        for _metric, op, val in _THRESHOLD.findall(c.text)
    }


def _topic(c: Chunk) -> frozenset[str]:
    """A passage's clinical topic, taken from its section heading."""
    return frozenset(w for w in _tokenise(c.section) if w not in _STOP and len(w) > 3)


def _same_question(a: Chunk, b: Chunk) -> frozenset[str]:
    """The shared topic of two passages, or empty if they do not answer the same question.

    Guidelines state different LVEF cut-points for different decisions (<=35% ICD, <=40%
    HFrEF, >=50% HFpEF); those are not conflicts.
    """
    ta, tb = _topic(a), _topic(b)
    shared = ta & tb
    if len(shared) < _MIN_SHARED:
        return frozenset()
    if len(shared) / len(ta | tb) < _MIN_JACCARD:
        return frozenset()
    return shared


def detect_conflicts(passages: list[Chunk]) -> list[str]:
    """Contradicting thresholds among retrieved passages.

    Resolved by recency, then by class of recommendation; otherwise both are reported.
    """
    conflicts: list[str] = []

    for i, a in enumerate(passages):
        for b in passages[i + 1 :]:
            if a.source_id == b.source_id:
                continue  # one document quoting several numbers is not a contradiction
            shared = _same_question(a, b)
            if not shared:
                continue

            for dir_a, val_a in _thresholds(a):
                for dir_b, val_b in _thresholds(b):
                    if dir_a != dir_b or val_a == val_b:
                        continue

                    ya = getattr(SOURCE_BY_ID.get(a.source_id), "year", 0)
                    yb = getattr(SOURCE_BY_ID.get(b.source_id), "year", 0)
                    if ya != yb:
                        winner = a if ya > yb else b
                        why = f"resolved by recency -> {winner.source} ({max(ya, yb)})"
                    else:
                        ra = _COR_RANK.get(a.class_of_recommendation or "", 9)
                        rb = _COR_RANK.get(b.class_of_recommendation or "", 9)
                        if ra != rb:
                            w = a if ra < rb else b
                            why = (
                                "same year; resolved by class of recommendation -> "
                                f"{w.source} (Class {w.class_of_recommendation})"
                            )
                        else:
                            why = "UNRESOLVED — both retained, neither discarded"

                    conflicts.append(
                        f"Conflicting cut-point on '{' '.join(sorted(shared))}': "
                        f"{_attrib(a, dir_a, val_a)}; {_attrib(b, dir_b, val_b)}. {why}."
                    )

    return conflicts


def _attrib(c: Chunk, direction: str, val: int) -> str:
    cor = c.class_of_recommendation or "-"
    loe = c.level_of_evidence or "-"
    return f"{c.source} (p{c.page}, Class {cor}/Level {loe}) gives {direction} {val}%"


# conflict detection v2
#
# v1 above is left unchanged because the frozen runs used it (artifacts/eval/conflicts_v1). On 26
# curated ESC vs ACC/AHA items v1 found none of the 13 real divergences: it reads only LVEF
# cut-points, matches topics by section heading, and compares only numbers, so a shared cut-point
# graded with different classes goes undetected. v2 found 9 of the 13 on the gold pairs, with 0 false flags on the 13 agreement controls; its rules were written
# while looking at this set (in-sample). It compares statements (a recommendation row or a
# sentence) and matches them on the decision graded and on mutually exclusive qualifiers.
# The lexicon is hand-written for cine-CMR findings (devices, CMR, HF by LVEF, HCM risk markers),
# so anything phrased outside it, or purely semantic ("not mandatory"), is missed.

# Corpus v3 adds non-ESC authors whose source_id would otherwise read as ESC.
_SOCIETY = {"aha": "ACC/AHA", "scmr": "SCMR", "mycpg": "Malaysian CPG",
            "mfp": "Malaysian CPG (secondary summary)", "etf": "European Task Force (ACM)",
            "tf": "ARVC Task Force 2010", "udhf": "Universal Definition of HF"}

# What a statement decides. Two statements can only disagree if they decide the same thing.
_ANCHOR = {
    "ICD": r"\bICDs?\b|defibrillator",
    "CRT": r"\bCRT\b|resynchroni[sz]ation",
    "CMR": r"\bCMR\b|magnetic resonance",
    "septal reduction": r"septal reduction|\bSRT\b|myectomy",
    "exercise echo": r"exercise (?:TTE|echocardiograph)|echocardiography during exercise",
    "MRA": r"\bMRAs?\b|mineralocorticoid",
    "advanced HF": r"advanced (?:HF|heart failure)|severe cardiac dysfunction",
    "5-year SCD risk": r"5-year (?:sudden death )?risk|HCM Risk-SCD",
}
# HF types by LVEF. A sentence naming several is about the most specific one (ESC: "history of
# LVEF <=40% ... later >=50% ... 'HF with improved LVEF' (rather than HFpEF)" is about HFimpEF).
_HF_TYPE = (
    ("HFimpEF", r"HFimpEF|improved (?:L?V)?EF|improved ejection|recovered HFrEF"),
    ("HFmrEF", r"HFmrEF|mildly reduced"),
    ("HFpEF", r"HFpEF|preserved (?:EF|ejection)"),
    ("HFrEF", r"HFrEF|reduced (?:EF|ejection)"),
)
# Mutually exclusive qualifiers: when both statements carry one from a group, they must share it.
_GROUPS = {
    "aetiology": {"ischaemic": r"(?<!non-)(?<!non)\bisch(?:a)?emic|\bCAD\b|post-MI|coronary artery disease",
                  "non-ischaemic": r"non-?isch(?:a)?emic|\bDCM\b|HNDCM|dilated cardiomyopathy"},
    "QRS morphology": {"LBBB": r"(?<!non-)\bLBBB\b|left bundle branch block", "non-LBBB": r"non-LBBB"},
    "NYHA": {"NYHA I": r"NYHA (?:functional )?class I\b(?![IV])",
             # ESC rows say "symptomatic patients"; NYHA I means no limitation, so it is not NYHA I.
             "NYHA II-III": r"NYHA (?:functional )?class(?:es)? II\b|(?<!a)symptomatic (?:patients|HF|heart failure)"},
    "disease": {"HCM": r"\bHCM\b|hypertrophic cardiomyopathy"},
    "timing": {"initial": r"initial evaluation|first evaluation|baseline",
               "follow-up": r"follow-up|serial|periodic|repeat"},
}
# HCM sudden-death risk markers: each is its own question, unless the two statements also share
# an identical cut-point (then they are grading that cut-point).
_MARKERS = {"apical aneurysm": r"apical aneurysm", "massive LVH": r"massive LVH",
            "LGE": r"\bLGE\b|late gadolinium", "NSVT": r"\bNSVT\b", "syncope": r"syncope",
            "family history": r"family history|first-degree"}
_METRIC = (  # keyword -> metric; a number takes the nearest keyword before it (<= 60 chars)
    ("LVEF", r"\bLVEF\b|\bEF\b|ejection fraction"), ("QRS", r"\bQRS\b"),
    ("wall", r"wall thickness|\bLVH\b|hypertrophy"), ("LGE", r"\bLGE\b|late gadolinium"),
    ("gradient", r"gradient|LVOTO"), ("risk", r"risk"),
)
_UNIT = r"(%|ms\b|mm\s?Hg|mm\b)"
# The ESC VA 2022 PDF text layer renders "<" as "," ("LVEF ,50%"), so a comma directly before a
# number is read as "<". A list such as "35, 40%" would therefore be misread as "<40%".
_OP = r"(≤|≥|<|>|,|less than|greater than|more than|at least)?"
_RANGE = re.compile(r"(\d{2,3})\s*%?\s*(?:–|-|to|\s)\s*(\d{2,3})\s*" + _UNIT)
_SINGLE = re.compile(_OP + r"\s*(\d{1,3})\s*" + _UNIT)
_KIND = {"≤": "below", "<": "below", ",": "below", "less than": "below",
         "≥": "above", ">": "above", "greater than": "above", "more than": "above", "at least": "above"}
_ESC_MARK = re.compile(r"(?<=[.\d)%]) (III|IIa|IIb|I)(?: ([ABC]))?(?= [A-Z©(]|\s*$)")
# Statement boundaries: numbered ACC/AHA recommendations ("2. A transvenous ICD ..."), and a new
# HF type in the AHA classification table ("HFimpEF (HF with improved EF) • Previous LVEF ...").
# ESC prose and rows are further split into sentences; an ACC/AHA chunk is not, because its
# recommendation lists its criteria as "a. ...; b. Massive LVH ≥30 mm; ..." after a full stop.
_ITEMS = re.compile(r"\s(?=\d{1,2}\.\s[A-Z])|(?=\bHF(?:r|mr|p|imp)EF \(HF with)")
# ...and at an enumeration "(i) HFrEF: ... (ii) HFpEF: ..." (ESC 2026 3.3.1 lists its two phenotypes
# after a colon, so without this "(i) HFrEF: LVEF <50%" was read as part of the HFmrEF sentence).
_SENTENCE = re.compile(r"(?<=\.)\s+(?=[A-Z*(])|\s+(?=\((?:i|ii|iii|iv)\)\s+[A-Z])")


def _society(source_id: str) -> str:
    return _SOCIETY.get(source_id.split("_")[0], "ESC")


def _tags(text: str, table: dict[str, str]) -> set[str]:
    return {k for k, p in table.items() if re.search(p, text, re.I if k not in ("ICD", "CRT", "CMR") else 0)}


def _cuts(text: str) -> set[tuple[str, str, str]]:
    """(metric, kind, value) cut-points a statement asserts; kind is below | above | range | at."""
    keys = sorted((m.start(), metric) for metric, p in _METRIC for m in re.finditer(p, text))
    out: set[tuple[str, str, str]] = set()
    taken: list[tuple[int, int]] = []

    def metric_at(pos: int) -> str | None:
        before = [(s, k) for s, k in keys if pos - 60 <= s < pos]
        return before[-1][1] if before else None

    for m in _RANGE.finditer(text):
        lo, hi = int(m.group(1)), int(m.group(2))
        if lo < hi and (k := metric_at(m.start())):
            out.add((k, "range", f"{lo}-{hi}"))
            taken.append(m.span())
    for m in _SINGLE.finditer(text):
        if any(a <= m.start(2) < b for a, b in taken) or not (k := metric_at(m.start())):
            continue
        if k == "risk" and m.group(3) != "%":
            continue
        out.add((k, _KIND.get((m.group(1) or "").lower(), "at"), m.group(2)))
    return out


def _statements(c: Chunk) -> list[dict]:
    """A chunk -> its graded statements. ESC rows carry their grade inline after the text
    ("... psychological health.81,521 IIa B In patients with ..."); an ACC/AHA slide chunk is one
    recommendation, graded by its COR/LOE cell (the chunk's own grade)."""
    blocks: list[tuple[str, str | None]] = []
    if c.cor_scheme != "ACC_AHA" and _ESC_MARK.search(c.text):
        pos = 0
        for m in _ESC_MARK.finditer(c.text):
            blocks.append((c.text[pos:m.start()], m.group(1)))
            pos = m.end()
        blocks.append((c.text[pos:], None))
    else:
        blocks.append((c.text, c.class_of_recommendation))
    out = []
    for block, cor in blocks:
        parts = _ITEMS.split(block)
        if c.cor_scheme != "ACC_AHA":
            parts = [x for p in parts for x in _SENTENCE.split(p)]
        for s in parts:
            s = s.strip()
            if len(s) < 20:
                continue
            hf = next((k for k, p in _HF_TYPE if re.search(p, s)), None)
            anchors = _tags(s, _ANCHOR) | ({hf} if hf else set())
            if not anchors:
                continue
            groups = {g: _tags(s, t) for g, t in _GROUPS.items()}
            out.append({"text": s, "cor": cor, "anchors": anchors, "groups": groups,
                        "markers": _tags(s, _MARKERS), "cuts": _cuts(s)})
    return out


_DEVICES = {"ICD", "CRT", "septal reduction", "MRA"}


def _compatible(a: dict, b: dict) -> bool:
    if not a["anchors"] & b["anchors"]:
        return False
    # Two statements that both name devices must name the same ones: "upgrade an ICD to CRT" is not
    # an ICD recommendation (ESC HF p13 vs AHA ICD rec 1).
    da, db = a["anchors"] & _DEVICES, b["anchors"] & _DEVICES
    if da and db and da != db:
        return False
    hf_a = {t for t, _ in _HF_TYPE} & a["anchors"]
    hf_b = {t for t, _ in _HF_TYPE} & b["anchors"]
    if hf_a and hf_b and hf_a != hf_b:
        return False
    return all(not (a["groups"][g] and b["groups"][g]) or a["groups"][g] & b["groups"][g] for g in _GROUPS)


# Scope of a conflict, for a cine-only report:
#   measured          turns on a quantity this system measures: compare the value with both criteria
#   needs_other_data  also turns on something a cine study lacks: say what is missing
#   management        different grades for an indication (device, imaging, therapy): report the
#                     measurement and leave the decision to the clinician (invariant 4)
_MEASURED = {"LVEF": "LVEF", "wall": "maximal LV wall thickness"}  # no mL cut-points are parsed
# Inputs whose presence makes a measured-quantity divergence needs_other_data (the list below) ...
_NEEDS = {
    "QRS duration/morphology (ECG)": r"\bQRS\b|LBBB|bundle branch",
    "LGE (contrast imaging)": r"\bLGE\b|late gadolinium",
    "NYHA class / symptoms": r"\bNYHA\b|(?<!a)symptomatic",
    "natriuretic peptides / filling pressures": r"natriuretic|\bBNP\b|filling pressure",
    "a prior LVEF": r"HFimpEF|[Pp]revious LVEF|history of overtly|improved (?:L?V)?EF|recovered",
    "LV apical aneurysm (contrast imaging)": r"apical aneurysm",
}
# ... and inputs only noted as missing (example: wall >=30 mm vs HCM Risk-SCD is `measured`).
_ALSO = {
    "the HCM Risk-SCD inputs (age, LA size, LVOT gradient, history)": r"5-year|Risk-SCD",
    "clinical history (syncope, family history, NSVT)": r"syncope|family history|first-degree|\bNSVT\b",
    "the LVOT gradient (Doppler)": r"gradient|LVOTO",
    "the aetiology (ischaemic or not)": r"isch(?:a)?emic|\bCAD\b|post-MI|\bDCM\b",
}
_MANAGEMENT = {"ICD", "CRT", "CMR", "septal reduction", "exercise echo", "MRA", "5-year SCD risk"}


def _scope(kind: str, metrics: list[str], anchors: set[str], text: str) -> tuple[str, list[str], list[str]]:
    """(scope, missing inputs that decide it, missing inputs merely noted)."""
    needs = [k for k, p in _NEEDS.items() if re.search(p, text)]
    also = [k for k, p in _ALSO.items() if re.search(p, text)]
    if kind == "class of recommendation" and anchors & _MANAGEMENT:
        return "management", needs, also
    if metrics and all(m in _MEASURED for m in metrics) and not needs:
        return "measured", needs, also
    return "needs_other_data", needs, also


def _resolve(a: Chunk, b: Chunk) -> str:
    """Recency supersedes only within a society; across societies both positions are kept."""
    sa = _society(a.source_id)
    if sa != _society(b.source_id):
        return "not resolved: different societies, both positions retained"
    ya = getattr(SOURCE_BY_ID.get(a.source_id), "year", 0)
    yb = getattr(SOURCE_BY_ID.get(b.source_id), "year", 0)
    if ya == yb:
        return f"same society ({sa}), same year: both positions retained"
    old, new = (a, b) if ya < yb else (b, a)
    return f"superseded within {sa}: {new.source} ({max(ya, yb)}) replaces {old.source} ({min(ya, yb)})"


def detect_conflicts_v2(passages: list[Chunk], within_society: bool = False) -> list[dict]:
    """Cut-point and class-of-recommendation disagreements between statements of different
    documents among `passages`; by default only across societies. Deterministic.

    Each conflict has both sides (source, page, chunk_id, class, cut-points, verbatim statement),
    a scope (measured | needs_other_data | management) and a resolution. No side is dropped.
    """
    out: list[dict] = []
    seen: set[tuple] = set()
    stmts = [(c, _statements(c)) for c in passages]
    for i, (a, sa) in enumerate(stmts):
        for b, sb in stmts[i + 1:]:
            if a.source_id == b.source_id:
                continue  # one document quoting several numbers is not a contradiction
            if not within_society and _society(a.source_id) == _society(b.source_id):
                # Off by default: all 16 distinct within-ESC flags in the curated
                # queries' top-6 were wrong (different populations or a mis-split narrative).
                continue
            for x in sa:
                for y in sb:
                    if not _compatible(x, y):
                        continue
                    shared_cut = x["cuts"] & y["cuts"]
                    if x["markers"] and y["markers"] and not x["markers"] & y["markers"] and not shared_cut:
                        continue
                    kinds = {(m, k) for m, k, _ in x["cuts"]} & {(m, k) for m, k, _ in y["cuts"]}
                    differ = [(m, k) for m, k in sorted(kinds)
                              if not {v for mm, kk, v in x["cuts"] if (mm, kk) == (m, k)}
                              & {v for mm, kk, v in y["cuts"] if (mm, kk) == (m, k)}]
                    if differ:
                        kind = "cut-point"
                        what = ", ".join(f"{m} {k}" for m, k in differ)
                        metrics = sorted({m for m, _ in differ})
                    elif (x["cor"] and y["cor"] and x["cor"] != y["cor"]
                          and (shared_cut or not (x["cuts"] or y["cuts"]))
                          # every quantity both constrain must share a cut-point: QRS >=150 vs 120-149
                          # are different strata, not one question graded twice
                          and all({c for c in x["cuts"] if c[0] == mm} & {c for c in y["cuts"] if c[0] == mm}
                                  for mm in {c[0] for c in x["cuts"]} & {c[0] for c in y["cuts"]})):
                        kind = "class of recommendation"
                        what = ", ".join(sorted(f"{m} {k} {v}" for m, k, v in shared_cut)) or "no cut-point"
                        metrics = sorted({m for m, _, _ in shared_cut})
                    else:
                        continue
                    topic = " / ".join(sorted(x["anchors"] & y["anchors"]))
                    key = (a.chunk_id, b.chunk_id, kind, topic, what, x["text"], y["text"])
                    if key in seen:
                        continue
                    seen.add(key)
                    scope, needs, also = _scope(kind, metrics, x["anchors"] & y["anchors"],
                                                x["text"] + " " + y["text"])
                    out.append({
                        "kind": kind, "topic": topic, "on": what, "metrics": metrics,
                        "scope": scope, "missing": needs, "also_missing": also,
                        "sides": [_side(a, x), _side(b, y)],
                        "resolution": _resolve(a, b),
                    })
    return out


def _side(c: Chunk, s: dict) -> dict:
    return {"society": _society(c.source_id), "source": c.source, "source_id": c.source_id,
            "chunk_id": c.chunk_id, "page": c.page, "class": s["cor"],
            "cuts": sorted(f"{m} {k} {v}" for m, k, v in s["cuts"]), "statement": s["text"]}


def _meets(value: float, cut: str) -> str:
    """'LVEF below 35' / 'range 41-49' / 'above 50' -> meets | does not meet.

    < and <= are both parsed as 'below', so a value exactly at the cut-point is reported as such.
    """
    _, kind, v = cut.split(" ")
    lo, hi = (float(x) for x in v.split("-")) if kind == "range" else (float(v), float(v))
    if kind != "range" and value == lo:
        return "is at the cut-point (strict vs inclusive not distinguished)"
    ok = {"below": value < lo, "above": value > lo, "range": lo <= value <= hi, "at": value == lo}[kind]
    return "meets" if ok else "does not meet"


def _against_both(d: dict, m: Measurements | None) -> str:
    if m is None:
        return ""
    vals = {"LVEF": m.lvef_pct, "wall": m.max_wall_mm}
    parts = []
    for metric in d["metrics"]:
        if metric not in _MEASURED:
            continue
        v = vals[metric]
        if v is None:
            parts.append(f"{_MEASURED[metric]} was not measured in this study")
            continue
        unit = "%" if metric == "LVEF" else " mm"
        sides = []
        for s in d["sides"]:
            cuts = [c for c in s["cuts"] if c.startswith(metric + " ")]
            sides.append(f"{s['society']} criterion " + ("; ".join(f"{c.split(' ', 1)[1]}{unit}: {_meets(v, c)}"
                                                                   for c in cuts) if cuts else "states no cut-point"))
        parts.append(f"study {_MEASURED[metric]} {v:.1f}{unit}: " + "; ".join(sides))
    return ". ".join(parts)


def format_conflict(d: dict, m: Measurements | None = None) -> str:
    """One report line: both sides, the scope (with the study's values if `m` is given), resolution."""
    def side(s: dict) -> str:
        cuts = f" [{'; '.join(s['cuts'])}]" if s["cuts"] else ""
        q = s["statement"]  # cut long quotes at a word and mark the cut, so nothing reads as verbatim that isn't
        q = q if len(q) <= 240 else q[:240].rsplit(" ", 1)[0] + " …"
        return f"{s['society']} {s['source']} p{s['page']} (Class {s['class'] or '-'}){cuts}: \"{q}\""
    a, b = d["sides"]
    values = _against_both(d, m)
    missing = ", ".join(d["missing"] + d["also_missing"])
    if d["scope"] == "measured":
        note = values or "the study's value decides which criterion it meets"
        if missing:
            note += f"; the full criteria also need {missing}, not available here"
    elif d["scope"] == "needs_other_data":
        note = f"it turns on {missing or 'data'} that this cine-only study does not have"
        note += f"; {values}" if values else ""
    else:
        note = (f"the societies grade this indication differently; {values + '; ' if values else ''}"
                "the decision is left to the treating clinician")
    return (f"Guideline conflict ({d['kind']}, {d['topic']}; {d['on']}): {side(a)} vs {side(b)}. "
            f"Scope {d['scope']}: {note}. {d['resolution'][0].upper() + d['resolution'][1:]}.")
