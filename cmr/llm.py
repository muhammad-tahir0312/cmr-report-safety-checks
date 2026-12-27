"""Provider-agnostic LLM client: Ollama, Gemini, Groq and OpenRouter via the OpenAI protocol,
or `local` in-process transformers. Returns a validated Pydantic instance or raises.

Structured output on Ollama 0.31.1 /v1: response_format json_schema works (nested $defs/$ref
too); extra_body "format" is silently ignored (the model returns fenced prose); json_object gives
valid JSON of arbitrary shape, so it is only the fallback (schema in the prompt).
"""

from __future__ import annotations

import json
import logging
import os
import re
import time
from typing import Any

from openai import OpenAI, OpenAIError
from pydantic import BaseModel, ValidationError

log = logging.getLogger("cmr.llm")

_FENCE = re.compile(r"^\s*```(?:json)?\s*|\s*```\s*$")
_MODES = ("json_schema", "json_object")
_CTRL = re.compile(r"[\x00-\x1f]")


def _repair_json(raw: str) -> str:
    """Make a small model's near-JSON parseable without changing its meaning.

    Small local models (e.g. Qwen-1.5B) often put a literal newline inside a string, which is
    illegal JSON. Raw control characters are only legal as whitespace between tokens, so replacing
    them with spaces cannot corrupt valid structure.
    """
    return _CTRL.sub(" ", _FENCE.sub("", raw.strip()))


class LLMUnavailable(RuntimeError):
    """No usable LLM: provider is 'none', or its API key is not set."""


class LLMError(RuntimeError):
    """The provider was reachable but never produced a schema-valid response."""


def _inline_defs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline $ref/$defs into one schema and mark every property required.

    Ollama accepts $defs but Gemini's OpenAI-compatible layer does not. The schemas are not
    recursive, so inlining terminates.

    Pydantic omits fields with defaults from `required`, and a grammar-constrained model may then
    skip them (qwen2.5:14b skipped every citation: 0/3 subjects). Requiring every key matches
    OpenAI strict mode; defaults still apply on the Pydantic side.
    """
    defs = dict(schema.pop("$defs", {}))

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            ref = node.get("$ref", "")
            if ref.startswith("#/$defs/"):
                return walk(dict(defs[ref.split("/")[-1]]))
            out = {k: walk(v) for k, v in node.items()}
            if isinstance(out.get("properties"), dict):
                out["required"] = list(out["properties"])
                out["additionalProperties"] = False
            return out
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class LLM:
    """Schema-constrained completion; the only LLM entry point."""

    def __init__(self, cfg: Any) -> None:
        self._cfg = cfg
        llm = cfg.llm
        self.provider: str = llm.provider
        if self.provider == "none":
            raise LLMUnavailable(
                "llm.provider is 'none' — there is no model to call. This is the template "
                "ablation: use baselines/template_report.py instead of cmr.report.generate()."
            )

        providers = dict(llm.get_path("providers", {}))
        if self.provider not in providers:
            raise LLMUnavailable(
                f"unknown llm.provider '{self.provider}'. Known: {sorted(providers)} or 'none'."
            )
        pcfg = dict(providers[self.provider])
        # The server address is not part of the experiment, so it is overridden here, not in cfg
        # (which would change config_id); HPC jobs start ollama on a per-job port. Ollama only:
        # pointing a remote provider at localhost would skip the allow_remote_llm check.
        if self.provider == "ollama" and os.environ.get("CMR_OLLAMA_BASE_URL"):
            pcfg["base_url"] = os.environ["CMR_OLLAMA_BASE_URL"]

        # Model precedence: $CMR_LLM_MODEL > providers.<p>.model > llm.model.
        # Per provider, because 'qwen2.5:14b' means nothing to Gemini.
        self.model: str = os.environ.get("CMR_LLM_MODEL") or pcfg.get("model") or llm.model
        self.temperature: float = float(llm.get_path("temperature", 0.0))
        self.max_tokens: int = int(llm.get_path("max_tokens", 1500))
        self.retries: int = int(llm.get_path("retries", 3))
        self.timeout_s: float = float(llm.get_path("timeout_s", 180))
        # reasoning_effort semantics are model-specific on ollama's /v1 route; verify per runtime.
        # qwen3:8b, ollama 0.31.1: unset gave 1,983 chars of hidden reasoning and 40.5 s; "none"
        # gave no reasoning, 4.0 s, same schema-valid JSON. Only grid rows set it (not
        # default.yaml); unset is not sent.
        self.reasoning_effort: str | None = llm.get_path("reasoning_effort", None)
        self.last_usage: dict[str, int] = {}

        # `local` runs the model in-process through transformers, with no server: it works when
        # ollama/llama.cpp fails to compile Metal shaders (wedged MTLCompilerService on macOS),
        # and on HPC, where there is no shared ollama service (configs/hpc.yaml).
        self.local = self.provider == "local"
        if self.local:
            self.client = None
            self._load_local(pcfg)
        else:
            self._check_remote_allowed(pcfg)
            self.client = OpenAI(
                base_url=pcfg["base_url"],
                api_key=self._api_key(pcfg),
                timeout=self.timeout_s,
                max_retries=0,  # retried in complete_json, where backoff is logged and bounded
            )
        log.info(
            "LLM ready: %s (temp=%.1f, timeout=%ss)",
            self.model_id,
            self.temperature,
            self.timeout_s,
        )

    def _load_local(self, pcfg: dict[str, Any]) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from . import config as cfgmod

        dev = pcfg.get("device") or cfgmod.device(self._cfg)
        log.info("loading %s in-process on %s (no server)", self.model, dev)
        self._tok = AutoTokenizer.from_pretrained(self.model)
        self._model = (
            AutoModelForCausalLM.from_pretrained(
                self.model,
                dtype=torch.float16 if dev in ("cuda", "mps") else torch.float32,
            )
            .to(dev)
            .eval()
        )
        self._dev = dev

    def _call_local(self, system: str, user: str, js: dict[str, Any]) -> str:
        import torch

        # No grammar-constrained decoding here: the schema goes in the prompt, Pydantic enforces it,
        # and complete_json() retries on failure.
        prompt = self._tok.apply_chat_template(
            [
                {"role": "system", "content": system},
                {
                    "role": "user",
                    "content": f"{user}\n\nReturn ONLY JSON conforming to this schema:\n"
                    f"{json.dumps(js)}",
                },
            ],
            tokenize=False,
            add_generation_prompt=True,
        )
        ids = self._tok(prompt, return_tensors="pt").to(self._dev)
        with torch.no_grad():
            out = self._model.generate(
                **ids,
                max_new_tokens=self.max_tokens,
                do_sample=self.temperature > 0,  # temperature 0 is greedy, so reproducible
                temperature=self.temperature or None,
                pad_token_id=self._tok.eos_token_id,
            )
        text = self._tok.decode(out[0][ids["input_ids"].shape[1] :], skip_special_tokens=True)
        self.last_usage = {
            "prompt_tokens": int(ids["input_ids"].shape[1]),
            "completion_tokens": int(out.shape[1] - ids["input_ids"].shape[1]),
        }
        # Models wrap JSON in prose or fences; take the outermost object.
        i, j = text.find("{"), text.rfind("}")
        if i < 0 or j <= i:
            raise ValueError(f"no JSON object in completion: {text[:120]!r}")
        return text[i : j + 1]

    def _check_remote_allowed(self, pcfg: dict[str, Any]) -> None:
        """Enforce llm.allow_remote_llm (missing means False).

        Remote means base_url's host is not this machine, whatever the provider name.
        """
        from urllib.parse import urlparse

        host = urlparse(str(pcfg.get("base_url", ""))).hostname or ""
        if host in ("localhost", "127.0.0.1", "::1"):
            return
        if not self._cfg.get_path("llm.allow_remote_llm", False):
            raise LLMUnavailable(
                f"provider '{self.provider}' sends measurements and guideline text to {host}, "
                f"and llm.allow_remote_llm is false. Set it to true only if you accept that."
            )

    def _api_key(self, pcfg: dict[str, Any]) -> str:
        if "api_key" in pcfg:  # ollama: a literal placeholder, ignored by the server
            return str(pcfg["api_key"])
        env = pcfg.get("api_key_env")
        key = os.environ.get(env, "") if env else ""
        if not key:
            raise LLMUnavailable(
                f"provider '{self.provider}' needs an API key but ${env} is not set.\n"
                f"    export {env}=...   (or set llm.provider: ollama for the free local model)"
            )
        return key

    @property
    def model_id(self) -> str:
        """Recorded in run.json, with the provider, since the same model name behind another endpoint
        is not the same experiment."""
        return f"{self.provider}/{self.model}"

    def ping(self) -> str:
        """Minimal round trip, used by `cmr doctor` to check the LLM is reachable."""
        if self.local:
            return "ok (in-process)"
        r = self.client.chat.completions.create(
            model=self.model,  # not model_id: the server does not know 'ollama/qwen2.5:14b'
            messages=[{"role": "user", "content": "reply with the single word: ok"}],
            max_tokens=5,
            temperature=0.0,
            timeout=30,
        )
        return (r.choices[0].message.content or "").strip()

    def complete_json(self, system: str, user: str, schema: type[BaseModel]) -> BaseModel:
        """Return a validated instance or raise: json_schema first, then json_object with the schema in
        the prompt."""
        js = _inline_defs(schema.model_json_schema())
        last: Exception | None = None

        for mode in ["json_object"] if self.local else _MODES:
            for attempt in range(1, self.retries + 1):
                try:
                    raw = self._call(system, user, js, mode)
                    return schema.model_validate_json(_repair_json(raw))
                except (OpenAIError, ValidationError, ValueError) as e:
                    last = e
                    log.warning(
                        "%s attempt %d/%d failed (%s): %s",
                        mode,
                        attempt,
                        self.retries,
                        type(e).__name__,
                        str(e)[:200],
                    )
                    if attempt < self.retries:
                        time.sleep(2.0 ** (attempt - 1))  # 1s, 2s, 4s ...
            log.warning("mode '%s' exhausted on %s; falling back", mode, self.model_id)

        raise LLMError(
            f"{self.model_id} produced no schema-valid {schema.__name__} after "
            f"{self.retries} strict + {self.retries} fallback attempts. Last error: {last}"
        ) from last

    def _call(self, system: str, user: str, js: dict[str, Any], mode: str) -> str:
        if self.local:
            return self._call_local(system, user, js)
        kw: dict[str, Any] = {}
        if mode == "json_schema":
            kw["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": js.get("title", "Output"), "schema": js, "strict": True},
            }
        else:
            kw["response_format"] = {"type": "json_object"}
            user = f"{user}\n\nReturn ONLY JSON conforming to this schema:\n{json.dumps(js)}"
        if self.reasoning_effort:
            kw["reasoning_effort"] = self.reasoning_effort

        r = self.client.chat.completions.create(
            model=self.model,
            messages=[{"role": "system", "content": system}, {"role": "user", "content": user}],
            temperature=self.temperature,
            max_tokens=self.max_tokens,
            **kw,
        )
        if r.usage:
            self.last_usage = {
                "prompt_tokens": r.usage.prompt_tokens,
                "completion_tokens": r.usage.completion_tokens,
            }
        content = r.choices[0].message.content
        if not content:
            raise ValueError("empty completion")
        return content
