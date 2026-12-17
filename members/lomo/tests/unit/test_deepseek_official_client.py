from __future__ import annotations

import pytest

from reverseie.generation.deepseek_official_client import build_chat_payload,first_token_logprobs,parse_chat_response


def response():
    return {"id":"r","model":"deepseek-v4-pro","choices":[{"message":{"content":"A"},"logprobs":{"content":[{"token":"A","logprob":-0.1,"bytes":[65],"top_logprobs":[{"token":"A","logprob":-0.1,"bytes":[65]},{"token":" B","logprob":-2.0,"bytes":[32,66]}]}]}}],"usage":{"prompt_tokens":10,"completion_tokens":1,"total_tokens":11}}


def test_official_request_schema():
    p=build_chat_payload("deepseek-v4-pro",[{"role":"user","content":"x"}],4,True,20)
    assert p["model"]=="deepseek-v4-pro" and p["logprobs"] is True and p["top_logprobs"]==20 and p["stream"] is False
    assert p["thinking"]=={"type":"disabled"}
    assert "api_key" not in p and "authorization" not in p


def test_official_response_and_logprob_parser():
    c=parse_chat_response(response()); first=first_token_logprobs(response())
    assert c.content=="A" and c.usage["total_tokens"]==11
    assert first["token"]=="A" and len(first["top_logprobs"])==2


def test_missing_logprobs_is_none(): assert first_token_logprobs({"choices":[{"logprobs":None}]}) is None


def test_malformed_response_raises():
    with pytest.raises((KeyError,IndexError,TypeError)): parse_chat_response({})
