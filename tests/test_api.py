"""FastAPI routes with the indexer, the retriever and Ollama replaced by fakes."""

from unittest.mock import MagicMock

import httpx
import pytest
from fastapi.testclient import TestClient

from src.models import RetrievedChunk
from src.retriever import CodeRetriever


@pytest.fixture
def client(main_module):
    with TestClient(main_module.app) as test_client:
        yield test_client


@pytest.fixture
def fake_indexer(main_module, monkeypatch):
    fake = MagicMock()
    monkeypatch.setattr(main_module, 'indexer', fake)
    return fake


class FakeRetriever:
    def __init__(self, chunks):
        self.chunks = chunks
        self.queries = []

    def search(self, query, top_k=None):
        self.queries.append(query)
        return self.chunks

    build_context = staticmethod(CodeRetriever.build_context)


class FakeChatOllama:
    instances: list['FakeChatOllama'] = []
    answer = 'InvoiceCalculator sums the items.'
    error: Exception | None = None

    def __init__(self, **kwargs):
        self.kwargs = kwargs
        self.messages = None
        FakeChatOllama.instances.append(self)

    def invoke(self, messages):
        self.messages = messages
        if FakeChatOllama.error is not None:
            raise FakeChatOllama.error
        return type('AIMessage', (), {'content': FakeChatOllama.answer})()


CHUNK = RetrievedChunk(
    text='class InvoiceCalculator:\n    def total(self, items): ...',
    score=0.87,
    payload={'repo': 'my-service', 'path': 'src/billing.py', 'start_line': 1, 'end_line': 2, 'language': 'python'},
)


@pytest.fixture
def chat_fakes(main_module, monkeypatch):
    retriever = FakeRetriever([CHUNK])
    FakeChatOllama.instances = []
    FakeChatOllama.error = None
    monkeypatch.setattr(main_module, 'retriever', retriever)
    monkeypatch.setattr(main_module, 'ChatOllama', FakeChatOllama)
    return retriever


# --- /health and /v1/models -------------------------------------------------


def test_health(client, main_module):
    response = client.get('/health')
    assert response.status_code == 200
    assert response.json() == {'ok': True, 'collection_name': main_module.settings.collection_name}


def test_list_models(client, main_module):
    response = client.get('/v1/models')
    assert response.status_code == 200
    assert response.json() == {
        'object': 'list',
        'data': [{'id': main_module.settings.chat_model, 'object': 'model', 'owned_by': 'local'}],
    }


# --- /admin/reindex ---------------------------------------------------------


def test_reindex_all_without_body_uses_defaults(client, fake_indexer):
    fake_indexer.reindex_all.return_value = {'total_repos': 0}
    response = client.post('/admin/reindex')
    assert response.status_code == 200
    assert response.json() == {'total_repos': 0}
    fake_indexer.reindex_all.assert_called_once_with(clear_collection=True, local_repos=None, github_repos=None)


def test_reindex_all_with_body(client, fake_indexer):
    fake_indexer.reindex_all.return_value = {'total_repos': 2}
    body = {
        'clear_collection': False,
        'local_repos': ['my-service'],
        'github_repos': ['https://github.com/acme/my-library'],
    }
    response = client.post('/admin/reindex', json=body)
    assert response.status_code == 200
    fake_indexer.reindex_all.assert_called_once_with(
        clear_collection=False,
        local_repos=['my-service'],
        github_repos=['https://github.com/acme/my-library'],
    )


def test_reindex_all_errors_become_500(client, fake_indexer):
    fake_indexer.reindex_all.side_effect = RuntimeError('qdrant is down')
    response = client.post('/admin/reindex')
    assert response.status_code == 500
    assert response.json() == {'detail': 'qdrant is down'}


def test_reindex_all_rejects_invalid_body(client, fake_indexer):
    response = client.post('/admin/reindex', json={'local_repos': 'not-a-list'})
    assert response.status_code == 422
    fake_indexer.reindex_all.assert_not_called()


# --- /admin/reindex/{repo_name} --------------------------------------------


def test_reindex_local_repo_by_default(client, fake_indexer):
    fake_indexer.reindex_local_repo.return_value = {'repo': 'my-service', 'source': 'local', 'points_indexed': 3}
    response = client.post('/admin/reindex/my-service')
    assert response.status_code == 200
    assert response.json()['points_indexed'] == 3
    fake_indexer.reindex_local_repo.assert_called_once_with(repo_name='my-service', clear_existing_repo_points=True)
    fake_indexer.reindex_github_repo.assert_not_called()


def test_reindex_local_repo_keep_existing_points(client, fake_indexer):
    fake_indexer.reindex_local_repo.return_value = {}
    client.post('/admin/reindex/my-service', json={'clear_existing_repo_points': False})
    fake_indexer.reindex_local_repo.assert_called_once_with(repo_name='my-service', clear_existing_repo_points=False)


def test_reindex_missing_local_repo_returns_404(client, fake_indexer):
    fake_indexer.reindex_local_repo.side_effect = FileNotFoundError('missing repo')
    response = client.post('/admin/reindex/unknown')
    assert response.status_code == 404
    assert response.json() == {'detail': 'missing repo'}


def test_reindex_github_repo(client, fake_indexer):
    fake_indexer.reindex_github_repo.return_value = {'repo': 'acme/my-service', 'source': 'github'}
    body = {'source': 'github', 'github_url': 'https://github.com/acme/my-service', 'ref': 'develop'}
    response = client.post('/admin/reindex/my-service', json=body)
    assert response.status_code == 200
    fake_indexer.reindex_github_repo.assert_called_once_with(
        github_url='https://github.com/acme/my-service', ref='develop', clear_existing_repo_points=True
    )
    fake_indexer.reindex_local_repo.assert_not_called()


def test_reindex_github_repo_falls_back_to_path_parameter(client, fake_indexer):
    fake_indexer.reindex_github_repo.return_value = {}
    client.post('/admin/reindex/my-service', json={'source': 'github'})
    fake_indexer.reindex_github_repo.assert_called_once_with(
        github_url='my-service', ref=None, clear_existing_repo_points=True
    )


def test_reindex_repo_errors_become_500(client, fake_indexer):
    fake_indexer.reindex_github_repo.side_effect = ValueError('GitHub URL inválida: my-service')
    response = client.post('/admin/reindex/my-service', json={'source': 'github'})
    assert response.status_code == 500
    assert 'GitHub URL' in response.json()['detail']


def test_reindex_repo_rejects_unknown_source(client, fake_indexer):
    response = client.post('/admin/reindex/my-service', json={'source': 'gitlab'})
    assert response.status_code == 422


# --- /v1/chat/completions ---------------------------------------------------


def test_chat_completion_happy_path(client, main_module, chat_fakes):
    body = {
        'model': 'anything-the-client-sends',
        'messages': [
            {'role': 'system', 'content': 'You are helpful.'},
            {'role': 'user', 'content': 'What does InvoiceCalculator do?'},
            {'role': 'assistant', 'content': 'Previous answer.'},
            {'role': 'user', 'content': 'Show the file.'},
        ],
    }
    response = client.post('/v1/chat/completions', json=body)

    assert response.status_code == 200
    data = response.json()
    assert data['object'] == 'chat.completion'
    assert data['model'] == 'rag-codebase'
    assert data['id'].startswith('chatcmpl-')
    assert isinstance(data['created'], int)
    assert data['choices'] == [
        {'index': 0, 'message': {'role': 'assistant', 'content': FakeChatOllama.answer}, 'finish_reason': 'stop'}
    ]
    usage = data['usage']
    assert usage['completion_tokens'] == len(FakeChatOllama.answer) // 4
    assert usage['prompt_tokens'] > 0
    assert usage['total_tokens'] >= usage['prompt_tokens']

    # Only user messages are used, joined with a newline, as the retrieval query.
    question = 'What does InvoiceCalculator do?\nShow the file.'
    assert chat_fakes.queries == [question]

    (llm,) = FakeChatOllama.instances
    # The configured model is always used, regardless of the requested one.
    assert llm.kwargs == {
        'model': main_module.settings.chat_model,
        'base_url': main_module.settings.ollama_base_url,
        'temperature': 0.1,
        'num_predict': 512,
    }
    system_message, human_message = llm.messages
    assert system_message.content == main_module.SYSTEM_PROMPT
    assert question in human_message.content
    assert 'repo=my-service path=src/billing.py lines=1-2' in human_message.content


def test_chat_completion_passes_sampling_parameters(client, chat_fakes):
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'temperature': 0.7, 'max_tokens': 64}
    assert client.post('/v1/chat/completions', json=body).status_code == 200
    (llm,) = FakeChatOllama.instances
    assert (llm.kwargs['temperature'], llm.kwargs['num_predict']) == (0.7, 64)


def test_chat_completion_with_stream_flag_still_returns_json(client, chat_fakes):
    body = {'messages': [{'role': 'user', 'content': 'hi'}], 'stream': True}
    response = client.post('/v1/chat/completions', json=body)
    assert response.status_code == 200
    assert response.headers['content-type'].startswith('application/json')
    assert response.json()['object'] == 'chat.completion'


def test_chat_completion_without_context(client, chat_fakes):
    chat_fakes.chunks = []
    response = client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hi'}]})
    assert response.status_code == 200
    (llm,) = FakeChatOllama.instances
    assert 'Sin contexto' in llm.messages[1].content


def test_chat_completion_invalid_json(client, chat_fakes):
    response = client.post('/v1/chat/completions', content='{not json', headers={'content-type': 'application/json'})
    assert response.status_code == 400
    assert response.json() == {'detail': 'Invalid JSON body'}


def test_chat_completion_without_messages(client, chat_fakes):
    response = client.post('/v1/chat/completions', json={'messages': []})
    assert response.status_code == 400
    assert response.json() == {'detail': 'No messages provided'}


@pytest.mark.parametrize(
    'messages',
    [
        [{'role': 'system', 'content': 'only system'}],
        [{'role': 'user', 'content': '   '}],
        [{'role': 'user', 'content': [{'type': 'text', 'text': 'list content is ignored'}]}],
    ],
)
def test_chat_completion_without_usable_user_text(client, chat_fakes, messages):
    response = client.post('/v1/chat/completions', json={'messages': messages})
    assert response.status_code == 400
    assert response.json() == {'detail': 'No user message content provided'}
    assert FakeChatOllama.instances == []


def test_chat_completion_ollama_timeout_returns_504(client, chat_fakes):
    FakeChatOllama.error = httpx.ReadTimeout('timed out')
    response = client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hi'}]})
    assert response.status_code == 504
    assert 'Ollama' in response.json()['detail']


def test_chat_completion_other_errors_return_500(client, chat_fakes):
    FakeChatOllama.error = RuntimeError('model "qwen2.5:3b" not found')
    response = client.post('/v1/chat/completions', json={'messages': [{'role': 'user', 'content': 'hi'}]})
    assert response.status_code == 500
    assert response.json() == {'detail': 'model "qwen2.5:3b" not found'}


# --- helpers ----------------------------------------------------------------


def test_summarize_messages_truncates_previews(main_module):
    summary = main_module.summarize_messages(
        [{'role': 'user', 'content': 'x' * 500}, {'role': 'user', 'content': [{'type': 'text'}]}]
    )
    assert summary[0] == {'index': 0, 'role': 'user', 'content_preview': 'x' * 200, 'content_length': 500}
    assert summary[1]['index'] == 1
    assert summary[1]['content_preview'] == str([{'type': 'text'}])


def test_chat_graph_runs_retrieve_then_answer(main_module, chat_fakes):
    result = main_module.chat_graph.invoke(
        {
            'question': 'What is InvoiceCalculator?',
            'chunks': [],
            'context': '',
            'answer': '',
            'model': 'test-model',
            'temperature': 0.0,
            'max_tokens': 10,
        }
    )
    assert result['chunks'] == [CHUNK]
    assert result['context'].startswith('[1] repo=my-service path=src/billing.py')
    assert result['answer'] == FakeChatOllama.answer
