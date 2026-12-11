# CodeRAG

**Self-hosted retrieval-augmented generation (RAG) over your code repositories: ask questions about a codebase in a chat UI and get answers grounded in the indexed source, with repository, file and line references.**

[![CI](https://github.com/cba820/CodeRAG/actions/workflows/ci.yml/badge.svg)](https://github.com/cba820/CodeRAG/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
[![Python 3.11](https://img.shields.io/badge/python-3.11-blue.svg)](https://www.python.org/)

CodeRAG indexes local folders or GitHub repositories into a Qdrant vector
database and serves an OpenAI-compatible chat endpoint that retrieves the most
relevant code chunks and lets a local LLM (via Ollama) answer from them. Open
WebUI provides the chat interface. Everything runs on your machine with Docker
Compose, and your code is never sent to a hosted model.

## Contents

- [Motivation](#motivation)
- [Features](#features)
- [Architecture](#architecture)
- [Tech stack](#tech-stack)
- [Project structure](#project-structure)
- [Quick start](#quick-start)
- [Configuration](#configuration)
- [API](#api)
- [How it works](#how-it-works)
- [Development: tests and lint](#development-tests-and-lint)
- [Troubleshooting](#troubleshooting)
- [Known limitations](#known-limitations)
- [Roadmap](#roadmap)
- [License](#license)

## Motivation

Questions like "where is this validated?", "which service writes this table?"
or "how does this flow work end to end?" usually mean grepping through several
repositories. General-purpose chat assistants cannot see private code, and
sending it to a hosted model is often not an option. CodeRAG keeps the whole
pipeline local: the code is embedded on your machine, stored in your own
Qdrant instance and answered by a model running in Ollama.

It is also a compact, readable reference implementation of a RAG pipeline:
ingestion, chunking, embeddings, vector search, prompt assembly and an
orchestrated LLM call, each in a small module.

## Features

- **Index local repositories** placed under `./repos` (mounted into the API container).
- **Index GitHub repositories** through the GitHub REST API, public or private (with a token), at any branch, tag or commit.
- **Configurable file filtering** by extension and excluded directories.
- **Line-aware chunking** with overlap; every chunk keeps its repository, path, language, line range and a detected class/function name.
- **Local embeddings** with `sentence-transformers` (`BAAI/bge-small-en-v1.5` by default, CPU only).
- **Vector search** in Qdrant (cosine similarity) with idempotent, per-repository reindexing.
- **LangGraph workflow** (`retrieve -> answer`) calling a local model through Ollama.
- **OpenAI-compatible API** (`/v1/models`, `/v1/chat/completions`), so Open WebUI or any OpenAI client can use it.
- **Structured JSON logs** for every step, with timings.
- **Tested and linted in CI**: unit and API tests run without Qdrant, Ollama or model downloads.

## Architecture

```mermaid
flowchart LR
    subgraph Ingestion
        direction LR
        A["POST /admin/reindex"] --> B["RepoIndexer"]
        B --> C{"source"}
        C -- "local" --> D["folder in ./repos"]
        C -- "github" --> E["GitHub REST API"]
        D --> F["filter by extension<br/>and excluded dirs"]
        E --> F
        F --> G["line-based chunking"]
        G --> H["sentence-transformers<br/>embeddings"]
        H --> I[("Qdrant<br/>code_chunks")]
    end

    subgraph Query
        direction LR
        U["Open WebUI"] --> V["POST /v1/chat/completions"]
        V --> W["LangGraph: retrieve"]
        W -- "embed question,<br/>top-k search" --> I
        W --> X["LangGraph: answer"]
        X -- "prompt + context" --> Y["Ollama<br/>chat model"]
        Y --> V
    end
```

| Service | Image / build | Port (host) | Role |
| --- | --- | --- | --- |
| `rag-api` | built from `app/` | `8000` | FastAPI app: indexing, retrieval, LangGraph workflow, OpenAI-compatible API |
| `qdrant` | `qdrant/qdrant:latest` | `6333` (HTTP), `6334` (gRPC) | Vector database |
| `ollama` | `ollama/ollama:latest` | `11434` | Local LLM inference |
| `open-webui` | `ghcr.io/open-webui/open-webui:main` | `3000` | Chat UI, connected only to `rag-api` |

A detailed description of the components, data flow and design trade-offs is
in [docs/architecture.md](docs/architecture.md).

## Tech stack

| Area | Technology |
| --- | --- |
| Language | Python 3.11 |
| API | FastAPI 0.116, Uvicorn, Pydantic 2, pydantic-settings, orjson |
| Orchestration | LangGraph 0.6, LangChain (`langchain-core`, `langchain-ollama`) |
| Embeddings | sentence-transformers 5.1 (PyTorch CPU), `BAAI/bge-small-en-v1.5` |
| Vector database | Qdrant (`qdrant-client` 1.15) |
| LLM runtime | Ollama (default model `qwen2.5:3b`) |
| Chat UI | Open WebUI |
| GitHub access | GitHub REST API via `httpx` |
| Packaging | Docker, Docker Compose |
| Quality | pytest, Ruff, GitHub Actions |

## Project structure

```text
.
├── .github/workflows/ci.yml   # Lint, tests and docker compose validation
├── app/
│   ├── Dockerfile             # python:3.11-slim + PyTorch CPU + requirements
│   ├── requirements.txt       # Runtime dependencies
│   └── src/
│       ├── main.py            # FastAPI app, LangGraph workflow, endpoints
│       ├── indexer.py         # RepoIndexer: read, chunk, embed, upsert
│       ├── github_loader.py   # GitHubRepoLoader: REST API tree/blob download
│       ├── retriever.py       # CodeRetriever: vector search + context building
│       ├── models.py          # Pydantic request/response models
│       ├── settings.py        # Environment-based configuration
│       └── utils.py           # Filtering, chunking, language/symbol detection
├── docs/
│   ├── architecture.md        # Components, data flow, design decisions
│   └── api.md                 # Full HTTP API reference
├── tests/                     # pytest suite (no external services needed)
├── docker-compose.yml         # qdrant, ollama, rag-api, open-webui
├── .env.example               # Every setting with its default
├── pyproject.toml             # pytest and Ruff configuration
├── requirements-dev.txt       # Test and lint dependencies
└── LICENSE
```

Repositories to index go in `./repos/` (git-ignored), one directory per
repository.

## Quick start

**Requirements:** Docker with Docker Compose v2, and enough RAM for the chat
model you pick (the default `qwen2.5:3b` is a small model). The first build
downloads PyTorch (CPU) and the first start downloads the embedding model from
Hugging Face, so both need internet access.

1. **Clone and configure**

   ```bash
   git clone https://github.com/cba820/CodeRAG.git
   cd CodeRAG
   cp .env.example .env
   ```

   `docker-compose.yml` loads `.env` into the API container, so the file must
   exist. The defaults work as they are; see [Configuration](#configuration).

2. **Add a repository to index**

   ```bash
   mkdir -p repos
   git clone https://github.com/your-org/my-service.git repos/my-service
   ```

   Any folder works; it does not need to be a git checkout.

3. **Start the stack**

   ```bash
   docker compose up -d --build
   ```

4. **Pull the chat model into Ollama** (it must match `CHAT_MODEL`)

   ```bash
   docker exec -it ollama ollama pull qwen2.5:3b
   ```

   Embeddings do not use Ollama; only the chat model has to be pulled.

5. **Check the API and index the repository**

   ```bash
   curl http://localhost:8000/health
   # {"ok":true,"collection_name":"code_chunks"}

   curl -X POST http://localhost:8000/admin/reindex/my-service
   # {"repo":"my-service","source":"local","points_indexed":...}
   ```

   To index a GitHub repository instead (set `GITHUB_TOKEN` in `.env` for
   private repositories):

   ```bash
   curl -X POST http://localhost:8000/admin/reindex/my-library \
     -H "Content-Type: application/json" \
     -d '{"source": "github", "github_url": "https://github.com/your-org/my-library"}'
   ```

6. **Chat**

   Open <http://localhost:3000>, create the local Open WebUI admin account on
   the first visit, select the model (it is listed with the `CHAT_MODEL` id)
   and ask, for example, *"How does my-service validate a login request?"*.

   Or call the API directly:

   ```bash
   curl http://localhost:8000/v1/chat/completions \
     -H "Content-Type: application/json" \
     -d '{"messages": [{"role": "user", "content": "Where is the database connection configured in my-service?"}]}'
   ```

> `./app/src` is bind-mounted into the `rag-api` container, so code changes
> only need `docker compose restart rag-api` (Uvicorn runs without `--reload`).

## Configuration

Settings are read by `app/src/settings.py` from environment variables
(case-insensitive) and from a `.env` file in the working directory.
[.env.example](.env.example) lists all of them.

| Variable | Default | Description |
| --- | --- | --- |
| `LOG_LEVEL` | `INFO` | Python logging level for the API. |
| `QDRANT_URL` | `http://localhost:6333` | Qdrant HTTP endpoint. **Set to `http://qdrant:6333` by `docker-compose.yml`.** |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama endpoint. **Set to `http://ollama:11434` by `docker-compose.yml`.** |
| `REPOS_ROOT` | `/workspace/repos` | Directory that holds local repositories (one sub-directory each). **Set to `/workspace/repos` by `docker-compose.yml`**, where `./repos` is mounted. |
| `COLLECTION_NAME` | `code_chunks` | Qdrant collection used for all repositories. |
| `EMBEDDING_MODEL` | `BAAI/bge-small-en-v1.5` | sentence-transformers model name or path. Changing it to a model with a different vector size requires recreating the collection (`POST /admin/reindex`). |
| `CHAT_MODEL` | `qwen2.5:3b` | Ollama model used for every answer (the model sent by clients is ignored). Must be pulled in Ollama. |
| `TOP_K` | `8` | Number of chunks retrieved from Qdrant per question. |
| `MAX_CONTEXT_CHUNKS` | `6` | How many of the retrieved chunks are put in the prompt. |
| `CHUNK_SIZE` | `1400` | Maximum chunk size in characters (lines are never split). |
| `CHUNK_OVERLAP` | `200` | Characters of trailing lines repeated at the start of the next chunk. Must be smaller than `CHUNK_SIZE`. |
| `INCLUDE_EXTENSIONS` | `[".py", ".ts", ".tsx", ".js", ".jsx", ".cs", ".go", ".java", ".kt", ".md", ".yaml", ".yml", ".json", ".sql", ".cshtml", ".html"]` | File extensions to index (case-insensitive). An empty list indexes every extension. |
| `EXCLUDE_DIRS` | `[".git", "node_modules", "dist", "build", ".next", ".venv", "venv", "bin", "obj", "target", "__pycache__"]` | Directory names skipped at any depth. |
| `GITHUB_TOKEN` | *(empty)* | GitHub token sent as `Authorization: Bearer`. Needed for private repositories and to avoid the low unauthenticated rate limit. |
| `GITHUB_API_URL` | `https://api.github.com` | GitHub REST API base URL. |
| `DEFAULT_GITHUB_BRANCH` | `master` | Ref used for GitHub repositories when the request has no `ref`. If empty, the repository's default branch is used (`.env.example` leaves it empty). |

> **List values must be JSON arrays** in `.env` or the environment, e.g.
> `INCLUDE_EXTENSIONS=[".py", ".go"]`. pydantic-settings decodes list fields
> as JSON, so a comma-separated value fails at start-up with
> `SettingsError: error parsing value for field "include_extensions"`.

## API

| Method | Path | Description |
| --- | --- | --- |
| `GET` | `/health` | Liveness check: `{"ok": true, "collection_name": "code_chunks"}`. |
| `POST` | `/admin/reindex` | Reindex every directory in `REPOS_ROOT` (or `local_repos`) plus any `github_repos`. By default **drops and recreates the collection**. |
| `POST` | `/admin/reindex/{repo_name}` | Reindex one repository: local by default, or `{"source": "github", "github_url": "...", "ref": "..."}`. |
| `GET` | `/v1/models` | OpenAI-style list with one model, `CHAT_MODEL`. |
| `POST` | `/v1/chat/completions` | OpenAI-style chat completion answered from retrieved code. |

Examples:

```bash
# Rebuild the whole collection from ./repos
curl -X POST http://localhost:8000/admin/reindex

# Reindex one repository (only its own points are replaced)
curl -X POST http://localhost:8000/admin/reindex/my-service

# List models
curl http://localhost:8000/v1/models
# {"object":"list","data":[{"id":"qwen2.5:3b","object":"model","owned_by":"local"}]}
```

A chat completion returns the usual OpenAI shape, with `"model": "rag-codebase"`
and an estimated `usage`:

```json
{
  "id": "chatcmpl-…",
  "object": "chat.completion",
  "created": 1765450000,
  "model": "rag-codebase",
  "choices": [{ "index": 0, "message": { "role": "assistant", "content": "…" }, "finish_reason": "stop" }],
  "usage": { "prompt_tokens": 1630, "completion_tokens": 210, "total_tokens": 1840 }
}
```

Request fields, defaults, every response shape and the error codes of each
endpoint are documented in [docs/api.md](docs/api.md). FastAPI's interactive
docs are served at <http://localhost:8000/docs>.

> The API has no authentication. Run it on a trusted machine or network.

## How it works

**Indexing.** For a local repository the indexer walks
`REPOS_ROOT/<repo_name>` recursively; for a GitHub repository it fetches the
recursive git tree of the selected ref and downloads each matching blob. A
file is skipped if any path segment is in `EXCLUDE_DIRS`, its extension is not
in `INCLUDE_EXTENSIONS`, or it is empty. By default the repository's previous
points are deleted first, so removed files disappear from the index.

**Chunking.** Files are split on line boundaries: lines are added to a chunk
until the next one would exceed `CHUNK_SIZE` characters, and the last lines of
each chunk (at least `CHUNK_OVERLAP` characters) are repeated at the start of
the next one. Each chunk records its start and end line, the language inferred
from the extension and, for Python, JavaScript, TypeScript, C#, Go, Java and
Kotlin, the first class or function name found by a simple regex.

**Storage.** Chunks are embedded with normalised vectors and upserted into a
single Qdrant collection (cosine distance). The payload stores the chunk text
and its metadata (`repo`, `path`, `language`, `symbol`, `start_line`,
`end_line`, `chunk_index`, `sha`, `ref`, `source_type`, `github_url`). Point
ids are a hash of repo, path, chunk index and line range, so reindexing the
same content overwrites the same points.

**Retrieval and answer.** The text of all user messages in the request is the
question. The `retrieve` node embeds it, fetches the `TOP_K` nearest chunks
and formats the best `MAX_CONTEXT_CHUNKS` as numbered blocks
(`[1] repo=... path=... lines=a-b language=... score=...`). The `answer` node
sends a system prompt plus the question and that context to the Ollama model.
The prompt tells the model to use only the retrieved context, say when it is
insufficient, cite repository, path and lines, and not invent APIs.

See [docs/architecture.md](docs/architecture.md) for sequence diagrams and the
reasoning behind these choices.

## Development: tests and lint

The test suite does not need Docker, Qdrant, Ollama, a GPU or any model
download: the embedding model is replaced by a small deterministic fake,
Qdrant runs in `qdrant-client`'s in-memory mode and the Ollama client is
stubbed. `requirements-dev.txt` therefore skips PyTorch and
sentence-transformers.

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
python -m pip install -r requirements-dev.txt

python -m pytest                     # unit and API tests
ruff check .                         # lint (pycodestyle, pyflakes, isort, bugbear, pyupgrade)
ruff format --check .                # formatting
```

The suite covers file filtering, chunking, symbol detection, GitHub URL
parsing, settings parsing (including `.env.example`), the Pydantic models, the
GitHub loader against a mocked HTTP transport, indexing and retrieval against
in-memory Qdrant, and every FastAPI route through `TestClient`.

[CI](.github/workflows/ci.yml) runs the same lint and test steps on every push
and pull request to `main`, and validates `docker-compose.yml` with
`docker compose config`. The API image is not built in CI because installing
PyTorch makes the build slow.

## Troubleshooting

**Follow the API logs.** Every request logs JSON events
(`chat_request_received`, `retrieve_start`, `retrieve_end`, `answer_start`,
`answer_prompt_ready`, `answer_end`, `chat_request_completed`, `reindex_*`)
with timings and previews:

```bash
docker logs -f rag-api
```

**`rag-api` keeps restarting right after `docker compose up`.** The API
connects to Qdrant while it starts; if Qdrant is not ready yet the process
exits and Docker restarts it (`restart: unless-stopped`). The first start also
downloads the embedding model, which takes a while. Check `docker logs rag-api`
until Uvicorn reports it is running.

**`SettingsError: error parsing value for field "include_extensions"`.**
`INCLUDE_EXTENSIONS` or `EXCLUDE_DIRS` is comma-separated. Use JSON arrays as
in `.env.example`.

**Chat returns `500` mentioning the model.** The model in `CHAT_MODEL` is not
available in Ollama. Pull it with `docker exec -it ollama ollama pull <model>`
and check with `docker exec -it ollama ollama list`.

**Chat returns `504`.** Ollama did not answer in time. Use a smaller model,
lower `max_tokens`, or give the Ollama container more resources.

**Answers say there is no context.** Nothing relevant is indexed. Check the
collection and its point count:

```bash
curl http://localhost:6333/collections/code_chunks
```

If it is empty, reindex and check that your files' extensions are in
`INCLUDE_EXTENSIONS` and their folders are not in `EXCLUDE_DIRS`.

**Upserts fail after changing `EMBEDDING_MODEL`.** The collection keeps the
vector size of the model it was created with. Recreate it with
`POST /admin/reindex` (which drops and rebuilds the collection by default).

**`404` when reindexing a local repository.** The directory does not exist
under `REPOS_ROOT`. On the host it must be `./repos/<repo_name>`.

**GitHub reindex fails with `500`.** The `detail` field has the GitHub HTTP
error: `401`/`404` usually mean a missing or insufficient `GITHUB_TOKEN` for a
private repository, `403` usually means the API rate limit was hit (the loader
makes one request per file).

**Open WebUI does not list the model.** Check `curl http://localhost:8000/v1/models`.
Open WebUI keeps its connection settings in its own data volume after the first
start; if you changed the OpenAI connection variables later, update the
connection in Open WebUI's admin settings or recreate the `open_webui_data`
volume.

## Known limitations

- No authentication on any endpoint.
- Answers are in Spanish: the system prompt and instructions in `app/src/main.py` are written in Spanish.
- No streaming: `stream: true` is accepted but the response is a single JSON document.
- Only `user` messages are used; previous assistant answers are not part of the prompt.
- Dense vector search only: no reranking, no hybrid (keyword + vector) search, no filtering by repository at query time.
- Line-based chunking can split functions and classes.
- Reindexing re-reads and re-embeds the whole repository; there is no incremental indexing.
- The GitHub loader makes one HTTP request per file and does not handle truncated trees of very large repositories.
- Long LLM calls block the API's event loop, so concurrent chat requests are served one at a time.

## Roadmap

Planned next steps, by phase. Phase 1 (everything described above) is implemented.

- **Phase 2 — retrieval quality:** code-aware chunking with Tree-sitter, cross-encoder reranking, hybrid search (dense + sparse), repository-aware filtering.
- **Phase 3 — operations:** observability with Langfuse, streaming responses, multi-repository reasoning, incremental indexing.
- **Phase 4 — agents:** LangGraph agents, code execution tools, CI/CD integration.
- **Cross-cutting:** authentication for the API, caching, latency improvements.

## License

[MIT](LICENSE) © 2026 Sebastian Orellana
