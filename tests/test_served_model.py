"""A run stops when the provider answers with a model nobody asked for."""

from types import SimpleNamespace

import pytest

from src.models.anthropic import wrapper as anthropic_wrapper
from src.models.google import wrapper as google_wrapper
from src.models.openai import wrapper as openai_wrapper
from src.models.served_model import ModelMismatchError, confirm_served_model
from src.results.io import read_jsonl
from src.tasks import engine
from src.tasks.config import canonical_run_paths


@pytest.mark.parametrize("requested, served", [
    ("gemini-2.5-flash", "gemini-2.5-flash"),
    ("gemini-2.5-flash", "gemini-2.5-flash-001"),
    ("gpt-5", "gpt-5-2025-08-07"),
    ("claude-haiku-4-5", "claude-haiku-4-5-20251001"),
    ("grok-4", "grok-4-0709"),
])
def test_the_requested_model_and_its_dated_versions_are_accepted(requested, served):
    assert confirm_served_model(requested, served) == served


@pytest.mark.parametrize("requested, served", [
    ("gemini-2.5-flash", "gemini-3.1-flash-lite"),
    ("gemini-2.5-flash", "gemini-2.5-flash-lite"),
    ("gemini-2.5-flash", "gemini-2.5-flash-preview-09-2025"),
    ("claude-opus-4", "claude-opus-4-7"),
    ("gpt-5", "gpt-5.2"),
    ("gpt-5-2025-08-07", "gpt-5"),
    ("gpt-5", ""),
    ("gpt-5", None),
])
def test_any_other_model_is_rejected(requested, served):
    with pytest.raises(ModelMismatchError):
        confirm_served_model(requested, served)


def interface_for(provider, served):
    """Return a live wrapper whose provider reports ``served``."""
    calls = []

    def reply(**fields):
        return lambda **kwargs: calls.append(kwargs) or SimpleNamespace(**fields)

    if provider == "google":
        interface = object.__new__(google_wrapper.LLMInterface)
        interface.model_id = "gemini-2.5-flash"
        interface.client = SimpleNamespace(models=SimpleNamespace(
            generate_content=reply(
                text="TRANSFER=0", usage_metadata=None, model_version=served
            )
        ))
    elif provider == "anthropic":
        interface = object.__new__(anthropic_wrapper.LLMInterface)
        interface.model_id = "claude-opus-4-7"
        interface.client = SimpleNamespace(messages=SimpleNamespace(create=reply(
            content=[SimpleNamespace(type="text", text="TRANSFER=0")],
            usage=None, model=served,
        )))
    else:
        interface = object.__new__(openai_wrapper.LLMInterface)
        interface._api_mode = provider
        interface.model_id = "gpt-5.2"
        interface.client = SimpleNamespace(
            responses=SimpleNamespace(create=reply(
                output_text="TRANSFER=0", usage=None, model=served
            )),
            chat=SimpleNamespace(completions=SimpleNamespace(create=reply(
                choices=[SimpleNamespace(
                    message=SimpleNamespace(content="TRANSFER=0"), logprobs=None
                )],
                usage=None, model=served,
            ))),
        )
    return interface, calls


@pytest.mark.parametrize("provider", ["google", "anthropic", "chat", "responses"])
def test_a_live_run_records_the_model_and_stops_on_another(tmp_path, provider):
    def run(run_id, served):
        interface, calls = interface_for(provider, served or "another-model")
        if served is None:
            with pytest.raises(engine.ProviderOutageError, match="another-model"):
                engine.run_experiment(
                    "gpt-5.2", "dictator", run_id=run_id, interface=interface,
                    release_root=tmp_path,
                )
        else:
            engine.run_experiment(
                "gpt-5.2", "dictator", run_id=run_id, interface=interface,
                release_root=tmp_path,
            )
        paths = canonical_run_paths("gpt-5.2", "dictator", run_id, release_root=tmp_path)
        return [record["trial"] for record in read_jsonl(paths.raw)], calls

    requested = interface_for(provider, "")[0].model_id
    served = f"{requested}-20260101"
    trials, _ = run("expected", served)
    assert {trial["response"]["served_model"] for trial in trials} == {served}

    [trial], calls = run("rerouted", None)
    assert len(calls) == 1, "a mismatch is not retried"
    assert trial["validity"]["status"] == "provider_error"
    assert trial["error"]["code"] == "ModelMismatchError"
    assert trial["response"]["raw_text"] is None
