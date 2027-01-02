"""Check the actual JSON sent by the SDK without calling a provider."""

import json

import httpx
import openai
import pytest
import yaml

from src import runner


def client_for(tmp_path, protocol="cot", **options):
    path = tmp_path / "experiment.yaml"
    llm = dict(model_name="demo", api_url="https://example.invalid/v1", api_key="test", **options)
    path.write_text(yaml.safe_dump(dict(llm=llm, protocol=protocol)), encoding="utf-8")
    return runner.create_content_client(runner.load_experiment_config(str(path))["llm_config"])


@pytest.mark.parametrize("options", [{}, {"reasoning_effort": None},
                                     {"reasoning_effort": "high"}, {"reasoning_effort": "xhigh"}])
def test_prediction_request_body(tmp_path, options):
    sent = []

    def respond(request):
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={
            "id": "demo", "model": "demo", "object": "chat.completion", "created": 1,
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "A"},
                         "finish_reason": "stop"}],
        })

    client = client_for(tmp_path, **options)
    with httpx.Client(transport=httpx.MockTransport(respond)) as http:
        client._client = openai.OpenAI(api_key="test", base_url=client.api_url, http_client=http)
        assert client.generate("question", max_retry=1).content == "A"
    body, = sent
    if options.get("reasoning_effort"):
        assert body["reasoning_effort"] == options["reasoning_effort"]
    else:
        assert "reasoning_effort" not in body
    assert (body["temperature"], body["top_p"], body["max_tokens"]) == (0.6, 0.95, 32768)


@pytest.mark.parametrize("effort", [True, 1, "", "  ", "${UNSET_REASONING_EFFORT}"])
def test_invalid_effort(tmp_path, effort):
    with pytest.raises(ValueError, match="reasoning_effort"):
        client_for(tmp_path, reasoning_effort=effort)


def test_direct_does_not_silently_enable_thinking(tmp_path):
    with pytest.raises(ValueError, match="enable_thinking"):
        client_for(tmp_path, protocol="direct", reasoning_effort="high")


@pytest.mark.parametrize("effort", ["none", "NONE", " none "])
def test_direct_accepts_none_case_insensitively(tmp_path, effort):
    client = client_for(tmp_path, protocol="direct", reasoning_effort=effort)
    assert client.reasoning_effort == effort.strip()


def test_direct_init_supports_optional_reasoning_effort():
    from src.llm.content_client import ContentClient

    default_client = ContentClient(
        model_name="demo", api_key="test", api_url="https://example.invalid/v1"
    )
    assert default_client.reasoning_effort is None

    explicit_client = ContentClient(
        model_name="demo",
        api_key="test",
        api_url="https://example.invalid/v1",
        enable_thinking=True,
        reasoning_effort="xhigh",
    )
    assert explicit_client.reasoning_effort == "xhigh"

    with pytest.raises(ValueError, match="enable_thinking"):
        ContentClient(
            model_name="demo",
            api_key="test",
            api_url="https://example.invalid/v1",
            enable_thinking=False,
            reasoning_effort="high",
        )
