import base64

import httpx
import pytest

from src.github_loader import GitHubRepoLoader


def _b64(text: str) -> str:
    return base64.b64encode(text.encode('utf-8')).decode('ascii')


BLOBS = {
    'sha-app': {'encoding': 'base64', 'content': _b64('def main():\n    return 1\n')},
    'sha-readme': {'encoding': 'base64', 'content': _b64('# my-service\n')},
    'sha-empty': {'encoding': 'base64', 'content': _b64('   \n')},
    'sha-raw': {'encoding': 'utf-8', 'content': 'not base64'},
}

TREE = [
    {'type': 'tree', 'path': 'src', 'sha': 'sha-dir'},
    {'type': 'blob', 'path': 'src/app.py', 'sha': 'sha-app'},
    {'type': 'blob', 'path': 'README.md', 'sha': 'sha-readme'},
    {'type': 'blob', 'path': 'src/empty.py', 'sha': 'sha-empty'},
    {'type': 'blob', 'path': 'src/raw.py', 'sha': 'sha-raw'},
    {'type': 'blob', 'path': 'node_modules/lib/index.js', 'sha': 'sha-excluded'},
    {'type': 'blob', 'path': 'assets/logo.png', 'sha': 'sha-binary'},
]


class FakeGitHub:
    def __init__(self, default_branch='main'):
        self.default_branch = default_branch
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        path = request.url.path
        if path == '/repos/acme/my-service':
            return httpx.Response(200, json={'default_branch': self.default_branch})
        if path.startswith('/repos/acme/my-service/git/trees/'):
            return httpx.Response(200, json={'tree': TREE})
        if path.startswith('/repos/acme/my-service/git/blobs/'):
            sha = path.rsplit('/', 1)[-1]
            if sha not in BLOBS:
                return httpx.Response(404, json={'message': 'Not Found'})
            return httpx.Response(200, json=BLOBS[sha])
        return httpx.Response(404, json={'message': 'Not Found'})

    @property
    def tree_refs(self) -> list[str]:
        return [r.url.path.split('/git/trees/', 1)[1] for r in self.requests if '/git/trees/' in r.url.path]


@pytest.fixture
def make_loader(make_settings, monkeypatch):
    def _factory(github: FakeGitHub, **overrides):
        loader = GitHubRepoLoader(make_settings(**overrides))

        def _client():
            return httpx.Client(
                base_url=loader.settings.github_api_url,
                headers=loader.headers,
                transport=httpx.MockTransport(github.handler),
            )

        monkeypatch.setattr(loader, '_client', _client)
        return loader

    return _factory


def test_headers_without_token(make_settings):
    loader = GitHubRepoLoader(make_settings())
    assert loader.headers['Accept'] == 'application/vnd.github+json'
    assert 'Authorization' not in loader.headers


def test_headers_with_token(make_settings):
    loader = GitHubRepoLoader(make_settings(github_token='test-token'))
    assert loader.headers['Authorization'] == 'Bearer test-token'


def test_loads_only_indexable_text_files(make_loader):
    github = FakeGitHub()
    result = make_loader(github, default_github_branch='').load_repository('https://github.com/acme/my-service')

    assert result['repo'] == 'acme/my-service'
    assert result['source_type'] == 'github'
    paths = [doc['path'] for doc in result['documents']]
    # Directories, excluded folders, other extensions, empty files and
    # non-base64 blobs are skipped.
    assert paths == ['src/app.py', 'README.md']

    app_doc = result['documents'][0]
    assert app_doc['content'] == 'def main():\n    return 1\n'
    assert app_doc['sha'] == 'sha-app'
    assert app_doc['repo'] == 'acme/my-service'
    assert app_doc['github_url'] == 'https://github.com/acme/my-service'


def test_excluded_files_are_never_downloaded(make_loader):
    github = FakeGitHub()
    make_loader(github, default_github_branch='').load_repository('https://github.com/acme/my-service')
    blob_shas = {r.url.path.rsplit('/', 1)[-1] for r in github.requests if '/git/blobs/' in r.url.path}
    assert blob_shas == {'sha-app', 'sha-readme', 'sha-empty', 'sha-raw'}


def test_tree_is_requested_recursively(make_loader):
    github = FakeGitHub()
    make_loader(github, default_github_branch='').load_repository('https://github.com/acme/my-service')
    tree_request = next(r for r in github.requests if '/git/trees/' in r.url.path)
    assert tree_request.url.params['recursive'] == '1'


@pytest.mark.parametrize(
    ('explicit_ref', 'configured_branch', 'repo_default', 'expected'),
    [
        ('feature/x', 'develop', 'main', 'feature/x'),  # explicit ref wins
        (None, 'develop', 'main', 'develop'),  # then DEFAULT_GITHUB_BRANCH
        (None, '', 'trunk', 'trunk'),  # then the repository default branch
        (None, '', None, 'main'),  # finally "main"
    ],
)
def test_ref_resolution_order(make_loader, explicit_ref, configured_branch, repo_default, expected):
    github = FakeGitHub(default_branch=repo_default)
    loader = make_loader(github, default_github_branch=configured_branch)
    result = loader.load_repository('https://github.com/acme/my-service', ref=explicit_ref)
    assert result['ref'] == expected
    assert github.tree_refs == [expected]
    assert all(doc['ref'] == expected for doc in result['documents'])


def test_settings_default_branch_is_master(make_loader):
    github = FakeGitHub(default_branch='main')
    result = make_loader(github).load_repository('https://github.com/acme/my-service')
    assert result['ref'] == 'master'


def test_http_errors_are_raised(make_loader):
    github = FakeGitHub()
    loader = make_loader(github)
    with pytest.raises(httpx.HTTPStatusError):
        loader.load_repository('https://github.com/acme/other-repo')
