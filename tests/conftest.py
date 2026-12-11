"""Shared test fixtures.

The application talks to three external systems: a sentence-transformers
embedding model (which pulls in PyTorch and downloads weights), Qdrant and
Ollama. None of them is needed to run the test suite:

* ``sentence_transformers`` is replaced in ``sys.modules`` by a tiny
  deterministic hashing embedder before any application module is imported.
* Qdrant is replaced by qdrant-client's own in-memory local mode.
* Ollama (``ChatOllama``) is monkeypatched per test where the chat flow runs.
"""

from __future__ import annotations

import hashlib
import importlib
import re
import sys
import types

import numpy as np
import pytest
from qdrant_client import QdrantClient

EMBEDDING_DIM = 64
_TOKEN_RE = re.compile(r'[A-Za-z0-9_]+')


class FakeSentenceTransformer:
    """Bag-of-words hashing embedder with the subset of the real API the app uses."""

    def __init__(self, model_name_or_path: str, *args, **kwargs):
        self.model_name = model_name_or_path

    def get_sentence_embedding_dimension(self) -> int:
        return EMBEDDING_DIM

    @staticmethod
    def _embed(text: str, normalize: bool) -> np.ndarray:
        vector = np.zeros(EMBEDDING_DIM, dtype=np.float32)
        for token in _TOKEN_RE.findall(text.lower()):
            bucket = int(hashlib.sha1(token.encode('utf-8')).hexdigest(), 16) % EMBEDDING_DIM
            vector[bucket] += 1.0
        if not vector.any():
            vector[0] = 1.0
        if normalize:
            vector /= np.linalg.norm(vector)
        return vector

    def encode(self, sentences, batch_size: int = 32, normalize_embeddings: bool = False, **kwargs):
        if isinstance(sentences, str):
            return self._embed(sentences, normalize_embeddings)
        return np.stack([self._embed(item, normalize_embeddings) for item in sentences])


_fake_st = types.ModuleType('sentence_transformers')
_fake_st.SentenceTransformer = FakeSentenceTransformer
sys.modules['sentence_transformers'] = _fake_st


SETTINGS_ENV_VARS = [
    'LOG_LEVEL',
    'QDRANT_URL',
    'OLLAMA_BASE_URL',
    'REPOS_ROOT',
    'COLLECTION_NAME',
    'EMBEDDING_MODEL',
    'CHAT_MODEL',
    'TOP_K',
    'MAX_CONTEXT_CHUNKS',
    'CHUNK_SIZE',
    'CHUNK_OVERLAP',
    'INCLUDE_EXTENSIONS',
    'EXCLUDE_DIRS',
    'GITHUB_TOKEN',
    'GITHUB_API_URL',
    'DEFAULT_GITHUB_BRANCH',
]


@pytest.fixture
def clean_env(monkeypatch):
    """Remove every variable Settings reads so tests only see explicit values."""
    for name in SETTINGS_ENV_VARS:
        monkeypatch.delenv(name, raising=False)
    from src.settings import get_settings

    get_settings.cache_clear()
    yield
    get_settings.cache_clear()


@pytest.fixture
def make_settings(clean_env):
    """Build a Settings instance that ignores any local .env file."""
    from src.settings import Settings

    def _factory(**overrides):
        return Settings(_env_file=None, **overrides)

    return _factory


@pytest.fixture
def memory_qdrant(monkeypatch):
    """One in-memory Qdrant shared by every client the app creates during a test."""
    client = QdrantClient(location=':memory:')

    def _factory(*args, **kwargs):
        return client

    import src.indexer
    import src.retriever

    monkeypatch.setattr(src.indexer, 'QdrantClient', _factory)
    monkeypatch.setattr(src.retriever, 'QdrantClient', _factory)
    yield client
    client.close()


@pytest.fixture(scope='session')
def main_module():
    """Import src.main with Qdrant swapped for the in-memory client.

    src.main builds the indexer and the retriever at import time, and the
    indexer lists/creates the collection in its constructor, so Qdrant has to
    be replaced before the import.
    """
    import src.indexer
    import src.retriever

    client = QdrantClient(location=':memory:')
    patcher = pytest.MonkeyPatch()
    patcher.setattr(src.indexer, 'QdrantClient', lambda *args, **kwargs: client)
    patcher.setattr(src.retriever, 'QdrantClient', lambda *args, **kwargs: client)
    try:
        sys.modules.pop('src.main', None)
        module = importlib.import_module('src.main')
    finally:
        patcher.undo()
    yield module
    client.close()
