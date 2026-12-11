"""Indexer and retriever against Qdrant's in-memory mode and a fake embedder."""

import pytest

from src.indexer import RepoIndexer
from src.models import RetrievedChunk
from src.retriever import CodeRetriever

COLLECTION = 'test_chunks'


def _write(root, relative: str, content: str) -> None:
    path = root / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding='utf-8')


@pytest.fixture
def repos_root(tmp_path):
    service = tmp_path / 'my-service'
    _write(
        service, 'src/billing.py', 'class InvoiceCalculator:\n    def total(self, items):\n        return sum(items)\n'
    )
    _write(service, 'src/auth.py', 'def login(username, password):\n    return check_password(username, password)\n')
    _write(service, 'README.md', '# my-service\n\nHandles invoices and login.\n')
    _write(service, 'src/empty.py', '\n\n')
    _write(service, 'node_modules/dep/index.js', 'function ignored() {}\n')
    _write(service, 'assets/logo.png', 'not really an image')
    other = tmp_path / 'other-service'
    _write(other, 'main.go', 'package main\n\nfunc main() {}\n')
    (tmp_path / 'not-a-repo.txt').write_text('files in the root are ignored', encoding='utf-8')
    return tmp_path


@pytest.fixture
def settings(make_settings, repos_root):
    return make_settings(repos_root=str(repos_root), collection_name=COLLECTION, chunk_size=200, chunk_overlap=0)


@pytest.fixture
def indexer(settings, memory_qdrant):
    return RepoIndexer(settings)


def _payloads(client, repo=None):
    points, _ = client.scroll(COLLECTION, limit=1000, with_payload=True)
    return [p.payload for p in points if repo is None or p.payload['repo'] == repo]


def test_constructor_creates_collection_with_embedding_size(indexer, memory_qdrant):
    info = memory_qdrant.get_collection(COLLECTION)
    assert info.config.params.vectors.size == 64
    assert info.config.params.vectors.distance.value == 'Cosine'


def test_constructor_keeps_existing_collection(indexer, settings, memory_qdrant):
    indexer.reindex_local_repo('my-service')
    RepoIndexer(settings)
    assert memory_qdrant.count(COLLECTION).count > 0


def test_reindex_local_repo_indexes_only_matching_files(indexer, memory_qdrant):
    result = indexer.reindex_local_repo('my-service')

    assert result == {'repo': 'my-service', 'source': 'local', 'points_indexed': 3}
    payloads = _payloads(memory_qdrant)
    assert sorted(p['path'] for p in payloads) == ['README.md', 'src/auth.py', 'src/billing.py']

    billing = next(p for p in payloads if p['path'] == 'src/billing.py')
    assert billing['repo'] == 'my-service'
    assert billing['language'] == 'python'
    assert billing['symbol'] == 'InvoiceCalculator'
    assert (billing['start_line'], billing['end_line']) == (1, 3)
    assert billing['chunk_index'] == 0
    assert billing['source_type'] == 'local'
    assert billing['sha'] is None and billing['ref'] is None
    assert 'class InvoiceCalculator' in billing['content']


def test_reindexing_is_idempotent(indexer, memory_qdrant):
    indexer.reindex_local_repo('my-service')
    indexer.reindex_local_repo('my-service', clear_existing_repo_points=False)
    # Point ids are derived from repo/path/chunk/lines, so upserts overwrite.
    assert memory_qdrant.count(COLLECTION).count == 3


def test_reindex_removes_points_of_deleted_files(indexer, memory_qdrant, repos_root):
    indexer.reindex_local_repo('my-service')
    (repos_root / 'my-service' / 'src' / 'auth.py').unlink()
    indexer.reindex_local_repo('my-service')
    assert 'src/auth.py' not in {p['path'] for p in _payloads(memory_qdrant)}


def test_reindex_local_repo_missing_directory(indexer):
    with pytest.raises(FileNotFoundError):
        indexer.reindex_local_repo('does-not-exist')


def test_delete_repo_points_only_affects_that_repo(indexer, memory_qdrant):
    indexer.reindex_local_repo('my-service')
    indexer.reindex_local_repo('other-service')
    indexer.delete_repo_points('my-service')
    assert {p['repo'] for p in _payloads(memory_qdrant)} == {'other-service'}


def test_reindex_all_discovers_every_directory(indexer, memory_qdrant):
    result = indexer.reindex_all()

    assert result['collection_name'] == COLLECTION
    assert result['clear_collection'] is True
    assert sorted(r['repo'] for r in result['results']) == ['my-service', 'other-service']
    assert result['total_repos'] == 2
    assert result['total_points_indexed'] == 4
    assert memory_qdrant.count(COLLECTION).count == 4


def test_reindex_all_with_explicit_list(indexer):
    result = indexer.reindex_all(local_repos=['other-service'])
    assert [r['repo'] for r in result['results']] == ['other-service']


def test_reindex_all_clear_collection_drops_other_repos(indexer, memory_qdrant):
    indexer.reindex_local_repo('my-service')
    indexer.reindex_all(clear_collection=True, local_repos=['other-service'])
    assert {p['repo'] for p in _payloads(memory_qdrant)} == {'other-service'}


def test_reindex_all_without_clearing_keeps_other_repos(indexer, memory_qdrant):
    indexer.reindex_local_repo('my-service')
    indexer.reindex_all(clear_collection=False, local_repos=['other-service'])
    assert {p['repo'] for p in _payloads(memory_qdrant)} == {'my-service', 'other-service'}


def test_reindex_github_repo_uses_loader_documents(indexer, memory_qdrant, monkeypatch):
    def fake_load_repository(repo_url, ref=None):
        return {
            'repo': 'acme/my-service',
            'ref': ref or 'main',
            'source_type': 'github',
            'github_url': repo_url,
            'documents': [
                {
                    'repo': 'acme/my-service',
                    'path': 'pkg/server.go',
                    'content': 'package pkg\n\ntype Server struct {}\n',
                    'ref': ref or 'main',
                    'sha': 'abc123',
                    'source_type': 'github',
                    'github_url': repo_url,
                }
            ],
        }

    monkeypatch.setattr(indexer.github_loader, 'load_repository', fake_load_repository)
    result = indexer.reindex_github_repo('https://github.com/acme/my-service', ref='dev')

    assert result == {
        'repo': 'acme/my-service',
        'source': 'github',
        'points_indexed': 1,
        'ref': 'dev',
        'github_url': 'https://github.com/acme/my-service',
    }
    (payload,) = _payloads(memory_qdrant)
    assert payload['language'] == 'go'
    assert payload['symbol'] == 'Server'
    assert payload['sha'] == 'abc123'
    assert payload['source_type'] == 'github'


def test_retriever_returns_most_similar_chunks(indexer, settings):
    indexer.reindex_local_repo('my-service')
    retriever = CodeRetriever(settings)

    chunks = retriever.search('InvoiceCalculator total items')

    assert len(chunks) == 3  # every point, since TOP_K (8) > points
    assert chunks[0].payload['path'] == 'src/billing.py'
    assert chunks[0].text == chunks[0].payload['content']
    assert [c.score for c in chunks] == sorted((c.score for c in chunks), reverse=True)


def test_retriever_top_k_override(indexer, settings):
    indexer.reindex_local_repo('my-service')
    assert len(CodeRetriever(settings).search('login', top_k=1)) == 1


def test_build_context_formats_headers_and_limits_chunks():
    chunks = [
        RetrievedChunk(
            text='def login(): ...',
            score=0.91234,
            payload={'repo': 'my-service', 'path': 'src/auth.py', 'start_line': 1, 'end_line': 2, 'language': 'python'},
        ),
        RetrievedChunk(
            text='# my-service',
            score=0.5,
            payload={'repo': 'my-service', 'path': 'README.md', 'start_line': 1, 'end_line': 1, 'language': 'markdown'},
        ),
        RetrievedChunk(text='dropped', score=0.1, payload={}),
    ]

    context = CodeRetriever.build_context(chunks, max_chunks=2)

    assert context == (
        '[1] repo=my-service path=src/auth.py lines=1-2 language=python score=0.9123\n'
        'def login(): ...\n\n'
        '[2] repo=my-service path=README.md lines=1-1 language=markdown score=0.5000\n'
        '# my-service'
    )


def test_build_context_handles_missing_payload_and_empty_input():
    chunk = RetrievedChunk(text='x', score=1.0)
    assert CodeRetriever.build_context([chunk], 5).startswith('[1] repo=None path=None lines=None-None')
    assert CodeRetriever.build_context([], 5) == ''
