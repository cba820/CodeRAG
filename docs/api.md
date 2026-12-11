# API reference

The RAG API is a FastAPI application (`app/src/main.py`) listening on port
`8000`. All responses are JSON. FastAPI's interactive documentation is
available at `http://localhost:8000/docs` and the OpenAPI schema at
`http://localhost:8000/openapi.json`.

> None of the endpoints is authenticated. Do not expose the API outside a
> trusted network: `POST /admin/reindex` can drop the whole collection.

| Method | Path | Purpose |
| --- | --- | --- |
| `GET` | [`/health`](#get-health) | Liveness check. |
| `POST` | [`/admin/reindex`](#post-adminreindex) | Reindex every local repository and/or a list of GitHub repositories. |
| `POST` | [`/admin/reindex/{repo_name}`](#post-adminreindexrepo_name) | Reindex a single local or GitHub repository. |
| `GET` | [`/v1/models`](#get-v1models) | OpenAI-style model list (used by Open WebUI). |
| `POST` | [`/v1/chat/completions`](#post-v1chatcompletions) | OpenAI-style chat completion answered with retrieved code context. |

Errors raised by the application use FastAPI's default shape:

```json
{ "detail": "human readable message" }
```

Request bodies that fail validation (for example a wrong type) return `422`
with FastAPI's standard validation error list.

---

## `GET /health`

Returns a static payload; it does not check Qdrant or Ollama.

```bash
curl http://localhost:8000/health
```

```json
{ "ok": true, "collection_name": "code_chunks" }
```

---

## `POST /admin/reindex`

Indexes several repositories in one request. The body is optional.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `clear_collection` | bool | `true` | Drop and recreate the whole collection before indexing. When `false`, each listed repository's existing points are deleted and re-created instead. |
| `local_repos` | list of strings \| null | `null` | Directory names under `REPOS_ROOT`. `null` means every directory found there. |
| `github_repos` | list of strings \| null | `null` | GitHub repository URLs (`https://github.com/owner/repo`, optionally with `.git`, or `git@github.com:owner/repo.git`). Indexed at the default ref (see `DEFAULT_GITHUB_BRANCH`). |

With no body, the collection is recreated and every directory under
`REPOS_ROOT` is indexed. GitHub repositories are only indexed when listed.

```bash
# Rebuild the collection from every folder in ./repos
curl -X POST http://localhost:8000/admin/reindex

# Add a GitHub repository without touching the rest of the collection
curl -X POST http://localhost:8000/admin/reindex \
  -H "Content-Type: application/json" \
  -d '{
        "clear_collection": false,
        "local_repos": [],
        "github_repos": ["https://github.com/your-org/my-library"]
      }'
```

Response (values are illustrative):

```json
{
  "collection_name": "code_chunks",
  "clear_collection": false,
  "results": [
    {
      "repo": "your-org/my-library",
      "source": "github",
      "points_indexed": 57,
      "ref": "main",
      "github_url": "https://github.com/your-org/my-library"
    }
  ],
  "total_repos": 1,
  "total_points_indexed": 57
}
```

Each entry in `results` has the shape returned by the single-repository
endpoint below.

| Status | When |
| --- | --- |
| `200` | Indexing finished. |
| `422` | Invalid body. |
| `500` | Any error (missing local repository, GitHub HTTP error, Qdrant error...). `detail` holds the exception message. |

---

## `POST /admin/reindex/{repo_name}`

Indexes one repository. The body is optional.

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `source` | `"local"` \| `"github"` | `"local"` | Where to read the repository from. |
| `github_url` | string \| null | `null` | Repository URL when `source` is `"github"`. If omitted, `repo_name` is used as the URL, but a single path segment cannot hold an `owner/repo` URL (the request then fails with `500`), so always send it. |
| `ref` | string \| null | `null` | Branch, tag or commit SHA for GitHub sources. Falls back to `DEFAULT_GITHUB_BRANCH`, then to the repository's default branch, then to `main`. |
| `clear_existing_repo_points` | bool | `true` | Delete the repository's existing points before upserting. Keeps the index free of chunks from deleted or moved code. |

For local sources `repo_name` is the directory name under `REPOS_ROOT` and is
stored as the `repo` payload field. For GitHub sources the stored `repo` is
`owner/repo`, taken from the URL, and `repo_name` is only used in logs.

```bash
# Local repository at ./repos/my-service
curl -X POST http://localhost:8000/admin/reindex/my-service
```

```json
{ "repo": "my-service", "source": "local", "points_indexed": 128 }
```

```bash
# GitHub repository at a specific branch
curl -X POST http://localhost:8000/admin/reindex/my-library \
  -H "Content-Type: application/json" \
  -d '{
        "source": "github",
        "github_url": "https://github.com/your-org/my-library",
        "ref": "develop"
      }'
```

```json
{
  "repo": "your-org/my-library",
  "source": "github",
  "points_indexed": 57,
  "ref": "develop",
  "github_url": "https://github.com/your-org/my-library"
}
```

| Status | When |
| --- | --- |
| `200` | Indexing finished. |
| `404` | Local source and the directory does not exist under `REPOS_ROOT`. |
| `422` | Invalid body (for example an unknown `source`). |
| `500` | Any other error (invalid GitHub URL, GitHub HTTP error, Qdrant error...). |

---

## `GET /v1/models`

Lists a single model whose id is the configured `CHAT_MODEL`. Open WebUI uses
this to populate its model picker.

```bash
curl http://localhost:8000/v1/models
```

```json
{
  "object": "list",
  "data": [{ "id": "qwen2.5:3b", "object": "model", "owned_by": "local" }]
}
```

---

## `POST /v1/chat/completions`

Answers a question using code retrieved from Qdrant. The body follows the
OpenAI chat completions format, but only these fields are read:

| Field | Default | Behaviour |
| --- | --- | --- |
| `messages` | required | The `content` of every message with `role: "user"` and string content is joined with newlines and used as the question. `system` and `assistant` messages, and non-string (multi-part) content, are ignored. |
| `temperature` | `0.1` | Passed to Ollama. |
| `max_tokens` | `512` | Passed to Ollama as `num_predict`. |
| `model` | `CHAT_MODEL` | Logged only. The configured `CHAT_MODEL` is always used. |
| `stream` | `false` | Logged only. Responses are never streamed. |

```bash
curl http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
        "model": "qwen2.5:3b",
        "messages": [
          {"role": "user", "content": "How does my-service validate a login request?"}
        ]
      }'
```

Response (content abbreviated):

```json
{
  "id": "chatcmpl-3f0c6d5e-8a59-4a43-9d5e-0b1f2a7c9e41",
  "object": "chat.completion",
  "created": 1765450000,
  "model": "rag-codebase",
  "choices": [
    {
      "index": 0,
      "message": { "role": "assistant", "content": "..." },
      "finish_reason": "stop"
    }
  ],
  "usage": { "prompt_tokens": 1630, "completion_tokens": 210, "total_tokens": 1840 }
}
```

`usage` is an estimate (`characters / 4`, minimum 1) of the question plus the
retrieved context, the answer, and their sum; it is not the model's real token
count.

The answer is generated with a fixed system prompt that tells the model to use
only the retrieved context, to say so when it is not enough and to mention
repository, path and lines. The prompt is written in Spanish and asks for the
answer in Spanish, with a "Fuentes" (sources) section when context was found.

| Status | When |
| --- | --- |
| `200` | Answer generated. |
| `400` | Body is not valid JSON (`Invalid JSON body`), `messages` is missing or empty (`No messages provided`), or no user message has text (`No user message content provided`). |
| `500` | Retrieval or generation failed (for example Qdrant unreachable or the model is not pulled in Ollama). `detail` holds the exception message. |
| `504` | The call to Ollama raised a read timeout. |
