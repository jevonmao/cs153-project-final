#!/usr/bin/env python3
"""Shared OpenAI / Azure AI Foundry / DigitalOcean client plumbing.

Dependency-light (no torch / transformers) so pure-API tools — the model
benchmark (`gto_dataset_eval_api_models.py`) and the teacher reasoning-trace
generator (`generate_reasoning_traces.py`) — can both reuse the same provider
setup, credential loading, model-family dispatch, and retry/abort policy.

All three providers speak the OpenAI wire format; only the base URL and the
credential env var differ.
"""
from __future__ import annotations

import logging
import re
import sys
import time
from pathlib import Path

log = logging.getLogger("llm_api_client")

_REPO_ROOT = Path(__file__).resolve().parent.parent
_ENV_FILE = _REPO_ROOT / ".env"

_ACTION_TAG_RE = re.compile(r"<action>\s*(.*?)\s*</action>", re.IGNORECASE | re.DOTALL)

_DO_DEFAULT_ENDPOINT = "https://inference.do-ai.run/v1"


class FatalAPIError(Exception):
    """A non-transient API error (quota, auth, missing deployment) — retrying
    will not help; abort the run cleanly so the cause can be fixed."""


# Substrings that mark a permanent configuration/billing error. Retrying these
# just wastes time and hides the real problem (see eval memory note).
_FATAL_MARKERS = (
    "insufficient_quota",     # OpenAI: out of credit
    "DeploymentNotFound",     # Azure: model not deployed on the resource
    "invalid_api_key",        # bad key
    "model_not_found",        # bad model / deployment name
    "forbidden_error",        # DigitalOcean: model gated by subscription tier
    "subscription tier",      # DigitalOcean: same, message-text form
    "unsupported_value",      # invalid param for this model (e.g. reasoning_effort=minimal on gpt-5.4-pro)
)


def _is_fatal(exc: Exception) -> bool:
    msg = str(exc)
    return any(m in msg for m in _FATAL_MARKERS)


def _env(name: str) -> str | None:
    """Read a variable from the environment, falling back to the repo-root .env.
    Environment variables take precedence over .env."""
    import os
    if os.environ.get(name):
        return os.environ[name]
    if _ENV_FILE.exists():
        for line in _ENV_FILE.read_text().splitlines():
            line = line.strip()
            if line.startswith(f"{name}="):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                return val or None
    return None


def make_client(provider: str):
    """Build an OpenAI / Azure AI Foundry / DigitalOcean client from .env / env
    credentials. All three speak the OpenAI wire format; only the base URL and
    the credential env var differ.

    Azure AI Foundry exposes an OpenAI-compatible endpoint at
    `https://<resource>.openai.azure.com/openai/v1/`. We point the standard
    OpenAI client at it via `base_url` (this is Microsoft's current
    recommendation — versionless, supports both Chat Completions and
    Responses, no deployment-routing quirks).

    DigitalOcean's Gradient AI serverless inference exposes an OpenAI-compatible
    endpoint at `https://inference.do-ai.run/v1/`; the credential is a
    DigitalOcean model access key.
    """
    from openai import OpenAI

    if provider == "digitalocean":
        api_key = _env("DIGITALOCEAN_API_KEY") or _env("DO_INFERENCE_API_KEY")
        if not api_key:
            sys.exit("DigitalOcean provider needs DIGITALOCEAN_API_KEY "
                     "(or DO_INFERENCE_API_KEY) in .env or env")
        base = (_env("DIGITALOCEAN_ENDPOINT") or _DO_DEFAULT_ENDPOINT).rstrip("/")
        if not base.endswith("/v1"):
            base = base + "/v1"
        base_url = base + "/"
        log.info("DigitalOcean Gradient AI inference: base_url=%s", base_url)
        return OpenAI(base_url=base_url, api_key=api_key)

    if provider == "azure":
        endpoint = _env("AZURE_OPENAI_ENDPOINT")
        api_key  = _env("AZURE_OPENAI_API_KEY")
        missing = [n for n, v in (("AZURE_OPENAI_ENDPOINT", endpoint),
                                  ("AZURE_OPENAI_API_KEY", api_key)) if not v]
        if missing:
            sys.exit("Azure provider needs these in .env or env: " + ", ".join(missing))
        # Normalise to .../openai/v1/ whether the user pasted the bare resource
        # URL or the full v1 endpoint.
        base = endpoint.rstrip("/")
        if not base.endswith("/openai/v1"):
            base = base + "/openai/v1"
        base_url = base + "/"
        log.info("Azure AI Foundry (v1 API): base_url=%s", base_url)
        return OpenAI(base_url=base_url, api_key=api_key)

    key = _env("OPENAI_API_KEY")
    if not key:
        sys.exit("OPENAI_API_KEY not set (checked environment and .env)")
    return OpenAI(api_key=key)


def prose_minus_action(text: str) -> str:
    """Strip the <action>…</action> tag, leaving just the surrounding prose."""
    return _ACTION_TAG_RE.sub("", text).strip()


# ---------------------------------------------------------------------------
# Model-family dispatch
# ---------------------------------------------------------------------------

def is_reasoning_model(model: str) -> bool:
    """o-series and GPT-5+ models are reasoning models — served via the
    Responses API, with a reasoning summary available per call."""
    m = model.lower()
    if m.startswith("o") and (len(m) < 2 or m[1].isdigit()):
        return True
    mt = re.match(r"gpt-(\d+)", m)
    return bool(mt) and int(mt.group(1)) >= 5


def _call_chat(client, model: str, messages: list[dict], max_tokens: int) -> tuple[str, str | None]:
    """Classic Chat Completions call. Returns (answer_text, None)."""
    resp = client.chat.completions.create(
        model=model,
        messages=messages,
        temperature=0,
        max_tokens=max_tokens,
    )
    return (resp.choices[0].message.content or ""), None


def _call_responses(
    client, model: str, messages: list[dict], effort: str, max_output_tokens: int,
) -> tuple[str, str | None]:
    """Reasoning-model call via the Responses API.

    Returns (answer_text, reasoning_summary). The reasoning summary is the
    model's own summary of its hidden chain of thought (`summary="detailed"`);
    the raw chain of thought is not exposed by the API.
    """
    resp = client.responses.create(
        model=model,
        input=messages,
        reasoning={"effort": effort, "summary": "detailed"},
        max_output_tokens=max_output_tokens,
    )
    reasoning_parts: list[str] = []
    for item in resp.output:
        if getattr(item, "type", None) == "reasoning":
            for s in getattr(item, "summary", []) or []:
                txt = getattr(s, "text", "")
                if txt:
                    reasoning_parts.append(txt)
    reasoning = "\n\n".join(reasoning_parts) if reasoning_parts else None
    return (resp.output_text or ""), reasoning


def resolve_use_responses(api: str, model: str) -> bool:
    """Decide whether to use the Responses API: explicit --api wins, else
    auto-detect from the model name."""
    if api == "responses":
        return True
    if api == "chat":
        return False
    return is_reasoning_model(model)


def call_one(
    client, model: str, messages: list[dict], *,
    use_responses: bool, max_tokens: int, reasoning_effort: str, max_output_tokens: int,
) -> tuple[str, str | None]:
    """Dispatch to the right API with bounded exponential-backoff retry.

    Non-transient errors (quota, auth, missing deployment) raise FatalAPIError
    immediately rather than burning retries on a problem retrying can't fix.
    """
    last_exc: Exception | None = None
    for attempt in range(5):
        try:
            if use_responses:
                return _call_responses(client, model, messages, reasoning_effort, max_output_tokens)
            return _call_chat(client, model, messages, max_tokens)
        except Exception as exc:  # noqa: BLE001 — retry on any transient error
            if _is_fatal(exc):
                raise FatalAPIError(str(exc)) from exc
            last_exc = exc
            wait = min(2 ** attempt, 30)
            log.warning("API error (attempt %d/5): %r — retrying in %ds", attempt + 1, exc, wait)
            time.sleep(wait)
    raise RuntimeError(f"API call failed after 5 attempts: {last_exc}")
