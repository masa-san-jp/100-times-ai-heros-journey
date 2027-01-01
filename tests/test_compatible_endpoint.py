"""OpenAI 互換サーバーの HTTP 境界。実モデルやネット接続は不要。"""

from unittest.mock import Mock

import pytest

from src.llm_factory import create_provider_client
from src.provider_clients import ProviderClientError


@pytest.fixture
def post(monkeypatch):
    monkeypatch.setenv("OPENAI_API_KEY", "official-only")
    monkeypatch.setenv("OPENAI_BASE_URL", "http://localhost:8000/path/v1/")
    monkeypatch.delenv("OPENAI_COMPATIBLE_API_KEY", raising=False)
    monkeypatch.delenv("OPENAI_COMPATIBLE_THINK", raising=False)
    request = Mock()
    monkeypatch.setattr("requests.post", request)
    request.return_value.status_code = 200
    request.return_value.json.return_value = {
        "choices": [{"message": {"content": '<think>メモ</think>\n{"title":"春"}'}}]
    }
    return request


def test_vllm_json(post):
    client, model = create_provider_client("openai-compatible", "org/Qwen3-8B", 41)
    assert client.chat_json("物語", num_predict=1536) == {"title": "春"}
    post.assert_called_once()
    assert post.call_args.args == ("http://localhost:8000/path/v1/chat/completions",)
    args = post.call_args.kwargs
    assert "Authorization" not in args["headers"]
    assert not args["allow_redirects"]
    assert args["timeout"] == 41
    body = args["json"]
    assert body["model"] == model == "org/Qwen3-8B"
    assert body["response_format"] == {"type": "json_object"}
    assert body["max_tokens"] == 1536
    assert body["chat_template_kwargs"] == {"enable_thinking": False}
    assert not {"num_ctx", "think", "keep_alive", "reasoning_effort", "format"} & body.keys()


def test_custom_model_and_key(post, monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_API_KEY", "local-only")
    client, _ = create_provider_client("openai-compatible", "custom", num_predict=2048)
    prompt = "  雪・봄 🌸 été\n" * 120
    assert client.chat(prompt) == '{"title":"春"}'
    args = post.call_args.kwargs
    assert args["headers"]["Authorization"] == "Bearer local-only"
    assert args["json"]["messages"] == [{"role": "user", "content": prompt}]
    assert args["json"]["max_tokens"] == 2048
    assert "chat_template_kwargs" not in args["json"]


def test_explicit_thinking_and_unfinished_block(post, monkeypatch):
    monkeypatch.setenv("OPENAI_COMPATIBLE_THINK", "true")
    client, _ = create_provider_client("openai-compatible", "custom")
    post.return_value.json.return_value["choices"][0]["message"]["content"] = "<think>途中"
    with pytest.raises(ProviderClientError):
        client.chat("続き")
    assert post.call_args.kwargs["json"]["chat_template_kwargs"] == {"enable_thinking": True}
    assert post.call_count == 1


def test_no_implicit_destination(post, monkeypatch):
    with pytest.raises(ValueError):
        create_provider_client("openai-compatible")
    monkeypatch.delenv("OPENAI_BASE_URL")
    with pytest.raises(ValueError):
        create_provider_client("openai-compatible", "a")
    post.assert_not_called()


def test_official_client_ignores_custom_endpoint(post):
    client, _ = create_provider_client("openai")
    client.chat("例")
    assert post.call_args.args == ("https://api.openai.com/v1/chat/completions",)
    assert post.call_args.kwargs["headers"]["Authorization"] == "Bearer official-only"
    assert post.call_args.kwargs["json"]["reasoning_effort"] == "medium"


@pytest.mark.parametrize("url", ["", "file:///tmp/chat", "https://example.org/v1?query=true"])
def test_invalid_root(post, monkeypatch, url):
    monkeypatch.setenv("OPENAI_BASE_URL", url)
    with pytest.raises(ValueError):
        create_provider_client("openai-compatible", "a")
    post.assert_not_called()


def test_no_redirect(post):
    post.return_value.status_code = 307
    client, _ = create_provider_client("openai-compatible", "a")
    with pytest.raises(ProviderClientError, match="redirect"):
        client.chat("続き")
    post.assert_called_once()
    assert not post.call_args.kwargs["allow_redirects"]
