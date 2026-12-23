import pytest

from recpipe.callcache import LLMRequest
from recpipe.providers import OpenAICompatible, ProviderError


def test_the_provider_needs_its_key_in_the_environment(monkeypatch):
    monkeypatch.delenv("NO_SUCH_KEY", raising=False)
    with pytest.raises(ProviderError, match="NO_SUCH_KEY"):
        OpenAICompatible("http://127.0.0.1:9", "NO_SUCH_KEY").complete(LLMRequest("m", ({"role": "user", "content": "x"},)))
