from pathlib import Path

import pytest
from pydantic_settings import SettingsError

from src.settings import Settings, get_settings

ENV_EXAMPLE = Path(__file__).resolve().parents[1] / '.env.example'


def test_defaults(make_settings):
    settings = make_settings()
    assert settings.log_level == 'INFO'
    assert settings.qdrant_url == 'http://localhost:6333'
    assert settings.ollama_base_url == 'http://localhost:11434'
    assert settings.repos_root == '/workspace/repos'
    assert settings.collection_name == 'code_chunks'
    assert settings.embedding_model == 'BAAI/bge-small-en-v1.5'
    assert settings.chat_model == 'qwen2.5:3b'
    assert (settings.top_k, settings.max_context_chunks) == (8, 6)
    assert (settings.chunk_size, settings.chunk_overlap) == (1400, 200)
    assert '.py' in settings.include_extensions
    assert '.cshtml' in settings.include_extensions
    assert 'node_modules' in settings.exclude_dirs
    assert settings.github_token == ''
    assert settings.github_api_url == 'https://api.github.com'
    assert settings.default_github_branch == 'master'


def test_environment_variables_override_defaults(make_settings, monkeypatch):
    monkeypatch.setenv('CHAT_MODEL', 'llama3.1:8b')
    monkeypatch.setenv('TOP_K', '12')
    monkeypatch.setenv('chunk_size', '800')  # names are case-insensitive
    settings = make_settings()
    assert settings.chat_model == 'llama3.1:8b'
    assert settings.top_k == 12
    assert settings.chunk_size == 800


def test_list_variables_are_read_as_json_arrays(make_settings, monkeypatch):
    monkeypatch.setenv('INCLUDE_EXTENSIONS', '[".py", ".go"]')
    monkeypatch.setenv('EXCLUDE_DIRS', '["vendor"]')
    settings = make_settings()
    assert settings.include_extensions == ['.py', '.go']
    assert settings.exclude_dirs == ['vendor']


def test_comma_separated_list_in_environment_is_rejected(make_settings, monkeypatch):
    # pydantic-settings decodes list fields from the environment as JSON before
    # field validators run, so the CSV validator never sees env values.
    monkeypatch.setenv('INCLUDE_EXTENSIONS', '.py,.go')
    with pytest.raises(SettingsError):
        make_settings()


def test_comma_separated_list_is_accepted_when_passed_directly(make_settings):
    settings = make_settings(include_extensions=' .py, .go ,, ', exclude_dirs='vendor,dist')
    assert settings.include_extensions == ['.py', '.go']
    assert settings.exclude_dirs == ['vendor', 'dist']


def test_env_example_is_valid_and_matches_defaults(clean_env):
    from_example = Settings(_env_file=ENV_EXAMPLE).model_dump()
    defaults = Settings(_env_file=None).model_dump()
    assert from_example.keys() == defaults.keys()
    differences = {key for key in defaults if from_example[key] != defaults[key]}
    # The example intentionally leaves DEFAULT_GITHUB_BRANCH empty so the
    # repository's own default branch is used.
    assert differences == {'default_github_branch'}
    assert from_example['default_github_branch'] == ''


def test_env_example_documents_every_setting():
    names = {
        line.split('=', 1)[0].strip().lower()
        for line in ENV_EXAMPLE.read_text(encoding='utf-8').splitlines()
        if line.strip() and not line.lstrip().startswith('#')
    }
    assert names == set(Settings.model_fields)


def test_get_settings_is_cached(clean_env):
    assert get_settings() is get_settings()
