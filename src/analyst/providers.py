"""Which model provider to use, decided from the environment.

Two wire protocols cover nearly everything:
  * "anthropic"  - the Anthropic Messages API (Claude)
  * "openai"     - the OpenAI Chat Completions protocol, which OpenAI itself,
                   Google Gemini, Groq, OpenRouter, Together, Ollama, vLLM, LM Studio
                   and many others speak

Pick one explicitly with ANALYST_PROVIDER, or just set a key and let it be
detected: a provider-specific variable (ANTHROPIC_API_KEY, OPENAI_API_KEY,
GEMINI_API_KEY, GROQ_API_KEY, OPENROUTER_API_KEY), or a generic ANALYST_API_KEY
whose prefix gives the provider away (sk-ant- -> Anthropic, sk-or- -> OpenRouter,
gsk_ -> Groq, AIza or AQ. -> Gemini, sk- -> OpenAI).
"""
from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass


@dataclass(frozen=True)
class ProviderSpec:
    name: str
    protocol: str                     # "anthropic" | "openai"
    key_envs: tuple[str, ...]         # variables that may hold this provider's key
    base_url: str | None
    default_model: str
    judge_model: str                  # "" means: use the same model as the agent
    needs_key: bool = True
    fallback_models: tuple[str, ...] = ()   # tried in order if the *default* model 404s


SPECS: dict[str, ProviderSpec] = {s.name: s for s in [
    ProviderSpec("anthropic", "anthropic", ("ANTHROPIC_API_KEY",), None,
                 "claude-opus-5-5", "claude-haiku-5-5"),
    ProviderSpec("openai", "openai", ("OPENAI_API_KEY",), None,
                 "gpt-4.1", "gpt-4.1-mini"),
    ProviderSpec("gemini", "openai", ("GEMINI_API_KEY", "GOOGLE_API_KEY"),
                 "https://generativelanguage.googleapis.com/v1beta/openai/",
                 "gemini-3.5-flash-lite", "",
                 fallback_models=("gemini-3.1-flash-lite", "gemini-flash-lite-latest")),
    ProviderSpec("groq", "openai", ("GROQ_API_KEY",), "https://api.groq.com/openai/v1",
                 "llama-3.3-70b-versatile", "llama-3.3-70b-versatile"),
    ProviderSpec("openrouter", "openai", ("OPENROUTER_API_KEY",), "https://openrouter.ai/api/v1",
                 "openai/gpt-4.1", "openai/gpt-4.1-mini"),
    ProviderSpec("ollama", "openai", (), "http://localhost:11434/v1",
                 "llama3.1", "llama3.1", needs_key=False),
    # Any other OpenAI-compatible server: set ANALYST_BASE_URL (or OPENAI_BASE_URL),
    # ANALYST_API_KEY (or OPENAI_API_KEY) and ANALYST_MODEL.
    ProviderSpec("custom", "openai", ("OPENAI_API_KEY",), None, "", "", needs_key=False),
]}

DETECTION_ORDER = ("anthropic", "openai", "gemini", "groq", "openrouter")

# longest prefix first
_PREFIXES = (("sk-ant-", "anthropic"), ("sk-or-", "openrouter"),
             ("gsk_", "groq"), ("AIza", "gemini"), ("AQ.", "gemini"), ("sk-", "openai"))


class ProviderError(ValueError):
    pass


@dataclass(frozen=True)
class Resolved:
    spec: ProviderSpec
    api_key: str | None
    base_url: str | None
    model: str
    judge_model: str                  # "" means: same as `model`
    model_explicit: bool = False      # True when the user chose the model (no silent fallback)

    @property
    def name(self) -> str:
        return self.spec.name


def provider_from_key(key: str) -> str | None:
    for prefix, name in _PREFIXES:
        if key.startswith(prefix):
            return name
    return None


def resolve(provider: str | None = None, model: str | None = None,
            env: Mapping[str, str] | None = None) -> Resolved:
    """Work out provider, credentials, endpoint and models from `env`."""
    env = os.environ if env is None else env
    model_arg = model
    generic_key = env.get("ANALYST_API_KEY") or None

    name = (provider or env.get("ANALYST_PROVIDER") or "").strip().lower() or None
    if name is not None and name not in SPECS:
        raise ProviderError(f"Unknown provider '{name}'. Choose from: {', '.join(SPECS)}.")

    if name is None and generic_key:
        name = provider_from_key(generic_key)
        if name is None:
            raise ProviderError("ANALYST_API_KEY has an unrecognised prefix; "
                                "also set ANALYST_PROVIDER (" + ", ".join(SPECS) + ").")
    if name is None:
        for candidate in DETECTION_ORDER:
            if any(env.get(v) for v in SPECS[candidate].key_envs):
                name = candidate
                break
    if name is None:
        # no key anywhere: a custom endpoint if one is configured, else Anthropic,
        # whose SDK may still find an `ant auth login` credential on its own.
        name = "custom" if (env.get("ANALYST_BASE_URL") or env.get("OPENAI_BASE_URL")) else "anthropic"

    spec = SPECS[name]
    api_key = generic_key or next((env[v] for v in spec.key_envs if env.get(v)), None)
    base_url = env.get("ANALYST_BASE_URL") or (env.get("OPENAI_BASE_URL") if name == "custom" else None) \
        or spec.base_url
    model = model or env.get("ANALYST_MODEL") or spec.default_model
    if not model:
        raise ProviderError(f"Provider '{name}' needs a model: set ANALYST_MODEL.")
    if name == "custom" and not base_url:
        raise ProviderError("Provider 'custom' needs ANALYST_BASE_URL (or OPENAI_BASE_URL).")
    if spec.protocol == "openai" and spec.needs_key and not api_key:
        raise ProviderError(missing_credentials_message())
    if spec.protocol == "openai" and not api_key:
        api_key = "not-needed"  # local servers ignore it, but the SDK wants a value
    explicit = bool(model_arg or env.get("ANALYST_MODEL"))
    judge = env.get("ANALYST_JUDGE_MODEL") or spec.judge_model
    return Resolved(spec, api_key, base_url, model, judge, explicit)


def missing_credentials_message() -> str:
    return (
        "No API key found. Set one of these (in .env or your shell):\n"
        "  ANTHROPIC_API_KEY   Claude              (or `ant auth login`)\n"
        "  OPENAI_API_KEY      OpenAI\n"
        "  GEMINI_API_KEY      Google Gemini\n"
        "  GROQ_API_KEY        Groq\n"
        "  OPENROUTER_API_KEY  OpenRouter\n"
        "  ANALYST_API_KEY     any of the above, detected from the key's prefix\n"
        "Local models: ANALYST_PROVIDER=ollama. Any other OpenAI-compatible server: "
        "ANALYST_BASE_URL + ANALYST_MODEL."
    )
