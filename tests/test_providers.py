import pytest

from analyst.backends import simplify_schema
from analyst.providers import ProviderError, provider_from_key, resolve


@pytest.mark.parametrize("key,provider", [
    ("sk-ant-api03-abc", "anthropic"),
    ("sk-or-v1-abc", "openrouter"),
    ("gsk_abc", "groq"),
    ("AIzaSyAbc", "gemini"),
    ("AQ.Ab8abc", "gemini"),
    ("sk-proj-abc", "openai"),
    ("sk-abc", "openai"),
    ("something-else", None),
])
def test_provider_from_key_prefix(key, provider):
    assert provider_from_key(key) == provider


@pytest.mark.parametrize("env,provider", [
    ({"ANTHROPIC_API_KEY": "k"}, "anthropic"),
    ({"OPENAI_API_KEY": "k"}, "openai"),
    ({"GEMINI_API_KEY": "k"}, "gemini"),
    ({"GOOGLE_API_KEY": "k"}, "gemini"),
    ({"GROQ_API_KEY": "k"}, "groq"),
    ({"OPENROUTER_API_KEY": "k"}, "openrouter"),
    ({"ANALYST_API_KEY": "sk-ant-xyz"}, "anthropic"),
    ({"ANALYST_API_KEY": "gsk_xyz"}, "groq"),
    ({"ANALYST_API_KEY": "AIzaXyz"}, "gemini"),
    ({"ANALYST_API_KEY": "sk-xyz"}, "openai"),
    ({"ANALYST_PROVIDER": "ollama"}, "ollama"),
    ({"OPENAI_API_KEY": "k", "ANTHROPIC_API_KEY": "k"}, "anthropic"),      # documented order
    ({"OPENAI_API_KEY": "k", "ANALYST_PROVIDER": "openai", "ANTHROPIC_API_KEY": "k"}, "openai"),
    ({}, "anthropic"),                                                      # may use `ant auth login`
])
def test_detects_provider(env, provider):
    assert resolve(env=env).name == provider


def test_resolved_details():
    r = resolve(env={"GEMINI_API_KEY": "abc"})
    assert (r.api_key, r.model) == ("abc", "gemini-3.5-flash-lite")
    assert r.judge_model == "" and not r.model_explicit
    assert r.base_url.endswith("/v1beta/openai/")
    r = resolve(env={"ANTHROPIC_API_KEY": "abc"}, model="claude-sonnet-5-5")
    assert r.model == "claude-sonnet-5-5" and r.judge_model == "claude-haiku-5-5"
    r = resolve(env={"OPENAI_API_KEY": "abc", "ANALYST_MODEL": "gpt-x", "ANALYST_JUDGE_MODEL": "gpt-y"})
    assert (r.model, r.judge_model, r.model_explicit) == ("gpt-x", "gpt-y", True)


def test_local_and_custom_endpoints_need_no_key():
    r = resolve(env={"ANALYST_PROVIDER": "ollama"})
    assert r.base_url == "http://localhost:11434/v1" and r.api_key == "not-needed"
    r = resolve(env={"ANALYST_BASE_URL": "http://x:8000/v1", "ANALYST_MODEL": "m"})
    assert r.name == "custom" and r.base_url == "http://x:8000/v1" and r.model == "m"
    r = resolve(env={"OPENAI_BASE_URL": "http://y/v1", "OPENAI_API_KEY": "k", "ANALYST_MODEL": "m"})
    assert r.name == "openai" or r.name == "custom"  # a key wins detection; base_url below
    assert resolve(provider="custom", env={"OPENAI_BASE_URL": "http://y/v1", "ANALYST_MODEL": "m"}).base_url == "http://y/v1"


@pytest.mark.parametrize("kwargs,env", [
    (dict(provider="nope"), {}),
    (dict(provider="openai"), {}),                                     # key required, none given
    (dict(provider="custom"), {"ANALYST_MODEL": "m"}),                 # no base url
    (dict(provider="custom"), {"ANALYST_BASE_URL": "http://x/v1"}),    # no model
    (dict(), {"ANALYST_API_KEY": "unknown-prefix"}),
])
def test_bad_configuration_is_a_clear_error(kwargs, env):
    with pytest.raises(ProviderError):
        resolve(env=env, **kwargs)


def test_simplify_schema_for_strict_servers():
    pydantic_style = {
        "title": "make_chartArguments", "type": "object",
        "properties": {
            "sql": {"title": "Sql", "type": "string"},
            "title": {"title": "Title", "type": "string"},          # a property NAMED title survives
            "color": {"anyOf": [{"type": "string"}, {"type": "null"}], "default": None, "title": "Color"},
        },
        "required": ["sql", "title"],
    }
    out = simplify_schema(pydantic_style)
    assert "title" not in out
    assert out["properties"]["title"] == {"type": "string"}
    assert out["properties"]["color"] == {"type": "string"}
    assert out["required"] == ["sql", "title"]


def test_mcp_server_subprocess_never_receives_api_keys(monkeypatch):
    from analyst.agent import _server_env
    for k in ("ANTHROPIC_API_KEY", "OPENAI_API_KEY", "GEMINI_API_KEY", "ANALYST_API_KEY"):
        monkeypatch.setenv(k, "secret")
    monkeypatch.setenv("ANALYST_DB", "x.duckdb")
    env = _server_env()
    assert not any("KEY" in k or "TOKEN" in k for k in env)
    assert env["ANALYST_DB"] == "x.duckdb"


def test_simplify_schema_drops_dialect_keys_strict_servers_reject():
    out = simplify_schema({"$schema": "http://json-schema.org/draft-07/schema#", "type": "object",
                           "additionalProperties": False, "properties": {"a": {"type": "string"}}})
    assert out == {"type": "object", "properties": {"a": {"type": "string"}}}


def test_console_survives_characters_the_codepage_cannot_encode(monkeypatch):
    import io
    import sys

    from analyst.console import make_console_safe

    raw = io.BytesIO()
    fake = io.TextIOWrapper(raw, encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", fake)
    with pytest.raises(UnicodeEncodeError):
        print("revenue ₹ 100", file=fake, flush=True)   # the original crash
    fake = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    monkeypatch.setattr(sys, "stdout", fake)
    make_console_safe()
    print("revenue ₹ 100", flush=True)  # now replaced, not raised
