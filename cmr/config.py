"""Configuration loading from one YAML file (configs/default.yaml or --config-file).

Environment overrides, for clusters where the files cannot be edited:
    CMR_DEVICE, CMR_DATA_ROOT, CMR_LLM_PROVIDER, CMR_LLM_MODEL, CMR_LOG
"""

from __future__ import annotations

import hashlib
import json
import logging
import os
from pathlib import Path
from typing import Any

import yaml

_REPO = Path(__file__).resolve().parent.parent
DEFAULT_CONFIG = _REPO / "configs" / "default.yaml"
EXPERIMENTS = _REPO / "configs" / "experiments.yaml"

log = logging.getLogger("cmr")


class Config(dict):
    """Dict with attribute access and dotted lookup."""

    def __getattr__(self, k: str) -> Any:
        try:
            v = self[k]
        except KeyError as e:
            raise AttributeError(k) from e
        return Config(v) if isinstance(v, dict) else v

    def get_path(self, dotted: str, default: Any = None) -> Any:
        node: Any = self
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node


def _expand(v: str) -> Path:
    """Expand `~`, `$VAR` and `${VAR}`."""
    return Path(os.path.expandvars(v)).expanduser()


def _resolve_paths(cfg: dict) -> dict:
    """Expand `~`, `$VAR` and `{data_root}` templates in the paths block."""
    paths = cfg["paths"]
    root = os.environ.get("CMR_DATA_ROOT", paths["data_root"])
    paths["data_root"] = str(_expand(root).resolve())
    for k, v in paths.items():
        if k == "data_root" or not isinstance(v, str):
            continue
        paths[k] = str(_expand(v.format(data_root=paths["data_root"])))
    return cfg


def _apply_env(cfg: dict) -> dict:
    """Apply environment overrides, for job scripts that cannot edit YAML."""
    env_map = {
        "CMR_DEVICE": ("compute", "device"),
        "CMR_LLM_PROVIDER": ("llm", "provider"),
        "CMR_LLM_MODEL": ("llm", "model"),
        "CMR_LOG": ("logging", "level"),
    }
    for env, (section, key) in env_map.items():
        if env in os.environ:
            cfg[section][key] = os.environ[env]
    return cfg


def load(path: str | Path | None = None) -> Config:
    path = Path(path) if path else DEFAULT_CONFIG
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = _apply_env(_resolve_paths(cfg))
    cfg["config_file"] = str(path.resolve())  # so figures.py can rebuild any row's config_id
    logging.basicConfig(
        level=getattr(logging, cfg["logging"]["level"].upper(), logging.INFO),
        format="%(asctime)s %(levelname)-7s %(name)-12s %(message)s",
        datefmt="%H:%M:%S",
    )
    return Config(cfg)


def load_experiment(name: str, base: Config | None = None) -> Config:
    """Merge one row of the experiment grid over the default config."""
    # Copy each section, so neither the merge nor _apply_env below can mutate `base`.
    cfg = {k: dict(v) if isinstance(v, dict) else v for k, v in (base or load()).items()}
    with open(EXPERIMENTS) as f:
        grid = yaml.safe_load(f)
    if name not in grid:
        raise KeyError(f"unknown experiment '{name}'. Known: {sorted(grid)}")
    exp = grid[name]

    # Map the grid's short keys onto the config tree.
    mapping = {
        "retriever": ("retrieval", "mode"),
        "embedder": ("retrieval", "embedder"),
        "llm": ("llm", "model"),
        "provider": ("llm", "provider"),
        "reasoning": ("llm", "reasoning_effort"),
        "gate": ("orchestration", "gate"),
        "feedback": ("orchestration", "feedback"),
        "checkpoint": ("segmentation", "checkpoint"),
        "backend": ("segmentation", "backend"),
    }
    for k, v in exp.items():
        if k in mapping:
            section, key = mapping[k]
            cfg[section] = dict(cfg[section]) | {key: v}
        elif "." in k:  # e.g. "quantification.borderline": set one key, keep the rest of the section
            section, key = k.split(".", 1)
            cfg[section] = dict(cfg.get(section) or {}) | {key: v}
        else:
            cfg[k] = v
    # Apply env overrides again: every grid row sets `provider`, which would otherwise
    # override CMR_LLM_PROVIDER.
    cfg = _apply_env(cfg)
    cfg["experiment"] = name
    cfg["config_id"] = config_id(name, identity(cfg))
    return Config(cfg)


# Keys that affect where or how fast a run executes, not what it computes. Everything
# else in the effective config is part of a run's identity.
_NOT_IDENTITY = {
    ("paths",), ("logging",), ("config_file",), ("experiment",), ("config_id",),
    ("compute", "device"), ("compute", "num_workers"), ("segmentation", "batch_size"),
}


# A section a row does not use is not part of its identity: an expert-mask row never
# runs the segmenter, a no-retrieval row never retrieves, a template row calls no LLM.
# So changing those settings does not invalidate the run.
_UNUSED = [
    ("segmentation", "backend", "groundtruth"),
    ("retrieval", "mode", "none"),
    ("llm", "provider", "none"),
]


def identity(cfg: dict) -> dict:
    """The effective config minus `_NOT_IDENTITY` and unused sections; what config_id hashes."""
    out: dict = {}
    for k, v in cfg.items():
        if (k,) in _NOT_IDENTITY:
            continue
        if isinstance(v, dict):
            v = {kk: vv for kk, vv in v.items() if (k, kk) not in _NOT_IDENTITY}
            for section, key, off in _UNUSED:
                if k == section and v.get(key) == off:
                    v = {key: off}
        out[k] = v
    return out


def config_id(name: str, spec: dict) -> str:
    """Deterministic run directory name: same spec, same id; changed spec, new id.

    `spec` is the full effective config (see `identity`), not just the grid row.
    """
    h = hashlib.sha256(json.dumps(spec, sort_keys=True, default=str).encode()).hexdigest()[:6]
    return f"{name}_{h}"


def device(cfg: Config) -> str:
    """Resolve the compute device; 'auto' picks cuda, then mps, then cpu."""
    want = cfg.compute.device
    if want != "auto":
        return want
    import torch

    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def artifacts(cfg: Config, *parts: str) -> Path:
    # `corpus.root` (optional, relative to paths.artifacts) lets a run read another corpus
    # while its run directory stays in artifacts/runs.
    root = cfg.get_path("corpus.root")
    if root and parts and parts[0] == "corpus":
        parts = (root, *parts[1:])
    p = Path(cfg.paths.artifacts).joinpath(*parts)
    p.mkdir(parents=True, exist_ok=True)
    return p
