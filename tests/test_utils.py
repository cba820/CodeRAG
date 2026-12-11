import base64

import pytest

from src.utils import (
    chunk_text,
    decode_github_blob_content,
    detect_language,
    estimate_token_count,
    extract_symbol_hint,
    parse_github_repo_url,
    sha1_as_int,
    should_skip_path,
)

INCLUDE = ['.py', '.ts', '.md']
EXCLUDE = ['.git', 'node_modules', '__pycache__']


class TestSha1AsInt:
    def test_is_deterministic(self):
        assert sha1_as_int('repo::path::0') == sha1_as_int('repo::path::0')

    def test_different_inputs_give_different_ids(self):
        assert sha1_as_int('repo::a.py::0') != sha1_as_int('repo::a.py::1')

    def test_fits_in_unsigned_64_bits(self):
        # Qdrant point ids must be unsigned 64-bit integers (or UUIDs).
        for value in ('', 'a', 'repo::path::0::1::10', 'x' * 1000):
            assert 0 <= sha1_as_int(value) < 2**64


class TestDetectLanguage:
    @pytest.mark.parametrize(
        ('path', 'expected'),
        [
            ('src/app.py', 'python'),
            ('web/App.TSX', 'typescript'),
            ('lib/index.js', 'javascript'),
            ('Services/UserService.cs', 'csharp'),
            ('cmd/main.go', 'go'),
            ('Main.java', 'java'),
            ('Main.kt', 'kotlin'),
            ('README.md', 'markdown'),
            ('ci.yml', 'yaml'),
            ('schema.sql', 'sql'),
        ],
    )
    def test_known_extensions(self, path, expected):
        assert detect_language(path) == expected

    @pytest.mark.parametrize('path', ['Views/Index.cshtml', 'index.html', 'Makefile', 'notes.txt'])
    def test_unknown_extensions_fall_back_to_text(self, path):
        assert detect_language(path) == 'text'


class TestShouldSkipPath:
    def test_keeps_included_extension(self):
        assert should_skip_path('src/app.py', INCLUDE, EXCLUDE) is False

    def test_skips_other_extensions(self):
        assert should_skip_path('assets/logo.png', INCLUDE, EXCLUDE) is True

    def test_extension_match_is_case_insensitive(self):
        assert should_skip_path('docs/README.MD', INCLUDE, EXCLUDE) is False

    def test_skips_files_without_extension(self):
        assert should_skip_path('Dockerfile', INCLUDE, EXCLUDE) is True

    @pytest.mark.parametrize('path', ['node_modules/lib/index.ts', 'pkg/node_modules/a.py', '.git/hooks/x.py'])
    def test_skips_any_excluded_directory_segment(self, path):
        assert should_skip_path(path, INCLUDE, EXCLUDE) is True

    def test_normalizes_windows_separators(self):
        assert should_skip_path('pkg\\node_modules\\a.py', INCLUDE, EXCLUDE) is True
        assert should_skip_path('pkg\\src\\a.py', INCLUDE, EXCLUDE) is False

    def test_directory_names_must_match_exactly(self):
        assert should_skip_path('my_node_modules_docs/a.md', INCLUDE, EXCLUDE) is False

    def test_empty_include_list_keeps_every_extension(self):
        assert should_skip_path('assets/logo.png', [], EXCLUDE) is False
        assert should_skip_path('node_modules/logo.png', [], EXCLUDE) is True


class TestExtractSymbolHint:
    @pytest.mark.parametrize(
        ('language', 'text', 'expected'),
        [
            ('python', 'import os\n\nclass UserService:\n    pass', 'UserService'),
            ('python', '    def get_user(self, user_id):\n        return 1', 'get_user'),
            ('javascript', 'const handler = (req, res) => {}', 'handler'),
            ('javascript', 'function render() {}', 'render'),
            ('typescript', 'export class OrdersController {}', 'OrdersController'),
            ('csharp', 'public class InvoiceService\n{', 'InvoiceService'),
            ('csharp', 'public async Task<int> CountAsync(int id)', 'CountAsync'),
            ('go', 'type Server struct {', 'Server'),
            ('go', 'func NewServer() *Server {', 'NewServer'),
            ('java', 'public String getName() {', 'getName'),
            ('kotlin', 'fun main() {', 'main'),
        ],
    )
    def test_finds_first_symbol(self, language, text, expected):
        assert extract_symbol_hint(text, language) == expected

    def test_returns_first_match_in_chunk_order(self):
        text = 'def first():\n    pass\n\nclass Second:\n    pass'
        assert extract_symbol_hint(text, 'python') == 'first'

    def test_returns_none_without_match(self):
        assert extract_symbol_hint('x = 1\ny = 2', 'python') is None

    def test_returns_none_for_languages_without_patterns(self):
        assert extract_symbol_hint('class Foo:', 'markdown') is None


def _numbered_lines(count: int, width: int = 20) -> str:
    return '\n'.join(f'line {i:03d} '.ljust(width, 'x') for i in range(1, count + 1))


class TestChunkText:
    def test_empty_text_returns_no_chunks(self):
        assert chunk_text('', 100, 10, 'text') == []

    def test_whitespace_only_text_returns_no_chunks(self):
        assert chunk_text('   \n\n  ', 100, 10, 'text') == []

    def test_small_text_is_a_single_chunk(self):
        chunks = chunk_text('a = 1\nb = 2\nc = 3', 1000, 100, 'python')
        assert len(chunks) == 1
        assert chunks[0].text == 'a = 1\nb = 2\nc = 3'
        assert (chunks[0].start_line, chunks[0].end_line) == (1, 3)

    def test_chunks_respect_size_budget(self):
        text = _numbered_lines(100)  # 100 lines of 20 chars (+1 newline each)
        chunks = chunk_text(text, chunk_size=210, chunk_overlap=0, language='text')
        assert len(chunks) == 10
        assert all(len(chunk.text) <= 210 for chunk in chunks)

    def test_without_overlap_chunks_are_contiguous_and_cover_all_lines(self):
        text = _numbered_lines(50)
        chunks = chunk_text(text, chunk_size=150, chunk_overlap=0, language='text')
        assert chunks[0].start_line == 1
        assert chunks[-1].end_line == 50
        for previous, current in zip(chunks, chunks[1:], strict=False):
            assert current.start_line == previous.end_line + 1

    def test_line_numbers_match_text(self):
        text = _numbered_lines(30)
        lines = text.splitlines()
        for chunk in chunk_text(text, chunk_size=100, chunk_overlap=30, language='text'):
            assert chunk.text == '\n'.join(lines[chunk.start_line - 1 : chunk.end_line])

    def test_overlap_repeats_trailing_lines(self):
        text = _numbered_lines(40)
        chunks = chunk_text(text, chunk_size=210, chunk_overlap=42, language='text')
        for previous, current in zip(chunks, chunks[1:], strict=False):
            # 42 chars of overlap == two 21-char lines carried into the next chunk.
            assert current.start_line == previous.end_line - 1
            assert previous.text.splitlines()[-2:] == current.text.splitlines()[:2]

    def test_long_line_is_never_split(self):
        long_line = 'a' * 500
        chunks = chunk_text(f'short\n{long_line}\nend', chunk_size=100, chunk_overlap=0, language='text')
        assert [chunk.text for chunk in chunks] == ['short', long_line, 'end']

    def test_symbol_hint_is_attached(self):
        text = 'class Repo:\n    pass\n' + _numbered_lines(20) + '\ndef helper():\n    return 1'
        chunks = chunk_text(text, chunk_size=200, chunk_overlap=0, language='python')
        assert chunks[0].symbol == 'Repo'
        assert chunks[-1].symbol == 'helper'


class TestDecodeGithubBlobContent:
    def test_decodes_base64(self):
        encoded = base64.b64encode('print("canción")\n'.encode()).decode()
        assert decode_github_blob_content(encoded) == 'print("canción")\n'

    def test_accepts_line_wrapped_base64_like_the_github_api(self):
        encoded = base64.b64encode(b'x' * 200).decode()
        wrapped = '\n'.join(encoded[i : i + 60] for i in range(0, len(encoded), 60))
        assert decode_github_blob_content(wrapped) == 'x' * 200

    def test_ignores_invalid_utf8(self):
        encoded = base64.b64encode(b'ok\xff').decode()
        assert decode_github_blob_content(encoded) == 'ok'


class TestParseGithubRepoUrl:
    @pytest.mark.parametrize(
        'url',
        [
            'https://github.com/acme/my-service',
            'https://github.com/acme/my-service/',
            'https://github.com/acme/my-service.git',
            '  https://github.com/acme/my-service  ',
            'https://github.com/acme/my-service/tree/main/src',
            'git@github.com:acme/my-service.git',
        ],
    )
    def test_extracts_owner_and_repo(self, url):
        assert parse_github_repo_url(url) == ('acme', 'my-service')

    @pytest.mark.parametrize('url', ['https://github.com/acme', 'my-service', ''])
    def test_rejects_urls_without_owner_and_repo(self, url):
        with pytest.raises(ValueError):
            parse_github_repo_url(url)


class TestEstimateTokenCount:
    @pytest.mark.parametrize(('text', 'expected'), [('', 1), ('abc', 1), ('a' * 8, 2), ('a' * 401, 100)])
    def test_uses_four_chars_per_token_with_minimum_of_one(self, text, expected):
        assert estimate_token_count(text) == expected
