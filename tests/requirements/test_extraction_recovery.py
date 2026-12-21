"""Exercise the actual provider/parser boundary with scripted model responses."""

from pathlib import Path

import pytest

from agents.requirements.providers.openai_compat import OpenAICompatRequirementsLLM
from agents.requirements.requirements_agent import RequirementsAgent
from agents.requirements.storage import load_state, read_history


class _ScriptedClient:
    def __init__(self, *responses: str | Exception) -> None:
        self.responses = iter(responses)
        self.prompts: list[str] = []

    def complete(self, prompt: str) -> str:
        self.prompts.append(prompt)
        response = next(self.responses)
        if isinstance(response, Exception):
            raise response
        return response


def _agent(client: _ScriptedClient, path: Path) -> RequirementsAgent:
    return RequirementsAgent(llm=OpenAICompatRequirementsLLM(client=client),
                             runs_dir=str(path), run_id="retry")


def test_invalid_json_retried_with_format_correction(tmp_path: Path) -> None:
    client = _ScriptedClient('{"extracted_fields":', '{"extracted_fields": {"pue": 1.2}}')
    result = _agent(client, tmp_path).process("Use PUE 1.2.")
    assert len(client.prompts) == 2
    assert client.prompts[1].startswith(client.prompts[0])
    assert "FORMAT CORRECTION" in client.prompts[1]
    assert result.state.spec.pue == 1.2
    assert result.state.revision_number == 1
    assert result.state.field_sources == {"pue": "user_turn_1"}


def test_failed_retry_preserves_prior_values_and_resumes(tmp_path: Path) -> None:
    client = _ScriptedClient(
        '{"extracted_fields": {"pue": 1.25}}',
        '{"extracted_fields": {"pue": 1.5', '{"extracted_fields": []}',
        '{"extracted_fields": {"pue": 1.3}}',
    )
    agent = _agent(client, tmp_path)
    original = agent.process("PUE 1.25.")
    result = agent.process("Make a change to PUE.")
    assert len(client.prompts) == 3
    assert result.status == "needs_clarification"
    assert result.spec is None
    assert any("restate" in question for question in result.questions)
    assert result.state.spec == original.state.spec
    assert result.state.field_sources == original.state.field_sources
    assert result.state.revision_number == original.state.revision_number + 1
    assert load_state(tmp_path, "retry") == result.state
    history = read_history(tmp_path, "retry")
    assert history[-1]["event"] == "CLARIFICATION_REQUESTED"
    assert not any(event["event"] == "COMMUNICATOR_REVIEW" for event in history)

    resumed = _agent(client, tmp_path).process("Use PUE 1.3 instead.")
    assert resumed.state.spec.pue == 1.3
    assert resumed.state.field_sources == {"pue": "user_turn_3"}


@pytest.mark.parametrize("bad_replies", [
    [TimeoutError("timeout")],
    [ValueError("API response missing choices")],
    ["bad JSON", ConnectionError("connection lost on retry")],
])
def test_transport_and_api_errors_are_not_format_errors(
    tmp_path: Path, bad_replies: list[str | Exception]
) -> None:
    client = _ScriptedClient(*bad_replies)
    with pytest.raises(type(bad_replies[-1]), match=str(bad_replies[-1])):
        _agent(client, tmp_path).process("PUE 1.2.")
    assert len(client.prompts) == len(bad_replies)
