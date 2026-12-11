import pytest
from pydantic import ValidationError

from src.models import (
    ChatCompletionRequest,
    ChatMessage,
    ReindexRepoRequest,
    ReindexRequest,
    RetrievedChunk,
)


def test_reindex_request_defaults():
    request = ReindexRequest()
    assert request.clear_collection is True
    assert request.local_repos is None
    assert request.github_repos is None


def test_reindex_repo_request_defaults():
    request = ReindexRepoRequest()
    assert request.source == 'local'
    assert request.github_url is None
    assert request.ref is None
    assert request.clear_existing_repo_points is True


def test_reindex_repo_request_accepts_github_source():
    request = ReindexRepoRequest(source='github', github_url='https://github.com/acme/my-service', ref='dev')
    assert request.source == 'github'
    assert request.ref == 'dev'


def test_reindex_repo_request_rejects_unknown_source():
    with pytest.raises(ValidationError):
        ReindexRepoRequest(source='gitlab')


def test_chat_message_rejects_unknown_role():
    with pytest.raises(ValidationError):
        ChatMessage(role='tool', content='x')


def test_chat_completion_request_defaults():
    request = ChatCompletionRequest(messages=[{'role': 'user', 'content': 'hi'}])
    assert request.model is None
    assert request.temperature == 0.1
    assert request.max_tokens == 1200
    assert request.stream is False
    assert request.messages[0].content == 'hi'


def test_retrieved_chunk_payload_defaults_are_independent():
    first = RetrievedChunk(text='a', score=0.5)
    second = RetrievedChunk(text='b', score=0.4)
    first.payload['repo'] = 'my-service'
    assert second.payload == {}
