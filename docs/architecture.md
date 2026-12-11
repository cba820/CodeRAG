# Architecture

This document describes how CodeRAG is put together, how data moves through it
and the design decisions (and their trade-offs) that are visible in the code.
For the HTTP contract see [api.md](api.md); for setup see the
[README](../README.md).

## Components

| Component | Where | Responsibility |
| --- | --- | --- |
| **Open WebUI** | `open-webui` service (`ghcr.io/open-webui/open-webui:main`) | Chat UI. Configured to talk only to the RAG API through its OpenAI-compatible connection (`OPENAI_API_BASE_URL=http://rag-api:8000/v1`); its direct Ollama connection is disabled. |
| **RAG API** | `rag-api` service, `app/src/main.py` | FastAPI application. Exposes the admin reindex endpoints and an OpenAI-style `/v1/chat/completions` endpoint backed by a LangGraph workflow. |
| **Indexer** | `app/src/indexer.py` (`RepoIndexer`) | Reads repositories (local folders or GitHub), filters files, chunks them, embeds the chunks and upserts them into Qdrant. |
| **GitHub loader** | `app/src/github_loader.py` (`GitHubRepoLoader`) | Downloads a repository through the GitHub REST API (repository metadata, recursive tree, one blob per file). |
| **Retriever** | `app/src/retriever.py` (`CodeRetriever`) | Embeds the question, runs a vector search in Qdrant and formats the hits as a numbered context block. |
| **Utilities** | `app/src/utils.py` | Pure helpers: file filtering, language detection, line-based chunking, symbol hints, GitHub URL parsing, point ids, token estimate. |
| **Settings** | `app/src/settings.py` | `pydantic-settings` model read from environment variables and `.env`. |
| **Embedding model** | in-process, `sentence-transformers` | `BAAI/bge-small-en-v1.5` by default, downloaded from Hugging Face on first start and run on CPU (the image installs the CPU build of PyTorch). |
| **Qdrant** | `qdrant` service | Vector database. A single collection (`code_chunks` by default) with cosine distance. |
| **Ollama** | `ollama` service | Serves the chat model (`qwen2.5:3b` by default) used to write the answer. |

```mermaid
flowchart LR
    user(["User"]) --> webui["Open WebUI :3000"]
    webui -- "OpenAI API (/v1)" --> api["RAG API :8000<br/>FastAPI + LangGraph"]
    admin(["Admin / curl"]) -- "POST /admin/reindex" --> api
    api -- "vectors + payload" --> qdrant[("Qdrant :6333")]
    api -- "chat completion" --> ollama["Ollama :11434"]
    api -- "REST API" --> github["GitHub"]
    api -- "reads" --> repos["./repos (bind mount)"]
```

## Data flow

### Ingestion

```mermaid
sequenceDiagram
    autonumber
    participant C as Client
    participant API as RAG API
    participant IDX as RepoIndexer
    participant SRC as Local FS / GitHub API
    participant EMB as SentenceTransformer
    participant Q as Qdrant

    C->>API: POST /admin/reindex[/{repo_name}]
    API->>IDX: reindex_all / reindex_local_repo / reindex_github_repo
    alt clear_collection (reindex_all)
        IDX->>Q: recreate collection
    else clear_existing_repo_points (single repo)
        IDX->>Q: delete points where payload.repo == repo
    end
    IDX->>SRC: list files (rglob or recursive git tree)
    Note over IDX: should_skip_path: drop EXCLUDE_DIRS and<br/>extensions not in INCLUDE_EXTENSIONS
    IDX->>SRC: read file / download blob
    Note over IDX: chunk_text: line-based chunks<br/>(CHUNK_SIZE chars, CHUNK_OVERLAP chars)
    IDX->>EMB: encode(chunks, normalize_embeddings=True)
    IDX->>Q: upsert points (deterministic ids)
    API-->>C: { repo, points_indexed, ... }
```

1. **Source selection.** Local repositories are directories under
   `REPOS_ROOT` (`./repos` on the host, mounted at `/workspace/repos`). GitHub
   repositories are fetched with `GET /repos/{owner}/{repo}`,
   `GET /repos/{owner}/{repo}/git/trees/{ref}?recursive=1` and one
   `GET /repos/{owner}/{repo}/git/blobs/{sha}` per file that passes the filter.
2. **Filtering** (`should_skip_path`). A file is skipped if any path segment
   is in `EXCLUDE_DIRS`, or if its lower-cased extension is not in
   `INCLUDE_EXTENSIONS` (an empty list disables the extension filter). Empty or
   whitespace-only files are skipped. Local files are read as UTF-8 with
   undecodable bytes ignored; GitHub blobs that are not base64-encoded are
   skipped.
3. **Chunking** (`chunk_text`). See [Chunking](#chunking) below.
4. **Embedding.** All chunks of a request are encoded in one call
   (`batch_size=32`) with L2 normalisation.
5. **Storage.** Each chunk becomes one Qdrant point whose payload is:

   | Field | Meaning |
   | --- | --- |
   | `repo` | Directory name for local repos, `owner/repo` for GitHub repos. |
   | `path` | POSIX path relative to the repository root. |
   | `language` | From the file extension (`python`, `typescript`, `csharp`, ... or `text`). |
   | `symbol` | First class/function name found in the chunk by a per-language regex, or `null`. |
   | `chunk_index` | Position of the chunk inside the file. |
   | `start_line`, `end_line` | 1-based line range of the chunk. |
   | `sha`, `ref` | Blob SHA and branch/ref for GitHub sources, `null` for local ones. |
   | `source_type` | `local` or `github`. |
   | `github_url` | URL given in the request (GitHub sources only). |
   | `content` | The chunk text itself. |

   The point id is the first 64 bits of
   `sha1("{repo}::{path}::{chunk_index}::{start_line}::{end_line}")`.

### Query

```mermaid
sequenceDiagram
    autonumber
    participant UI as Open WebUI / client
    participant API as /v1/chat/completions
    participant G as LangGraph
    participant R as CodeRetriever
    participant Q as Qdrant
    participant LLM as Ollama

    UI->>API: { messages, temperature?, max_tokens? }
    Note over API: question = all "user" messages<br/>with string content, joined by "\n"
    API->>G: invoke(state)
    G->>R: retrieve node: search(question)
    R->>Q: query_points(vector, limit=TOP_K)
    Q-->>R: scored points + payload
    Note over R: build_context: first MAX_CONTEXT_CHUNKS hits<br/>as "[n] repo=... path=... lines=a-b ..." blocks
    G->>LLM: answer node: system prompt + question + context
    LLM-->>G: answer
    G-->>API: final state
    API-->>UI: chat.completion JSON
```

The LangGraph workflow is a linear two-node graph: `retrieve -> answer -> END`.
The `answer` node builds a `ChatOllama` client per request with the configured
`CHAT_MODEL`, the request's `temperature` (default `0.1`) and `max_tokens`
(default `512`, passed to Ollama as `num_predict`).

## Chunking

`chunk_text` is language-agnostic and works on whole lines:

- Lines are accumulated until adding the next one would exceed `CHUNK_SIZE`
  characters (each line counts its length plus one for the newline); then the
  chunk is emitted with its exact `start_line`/`end_line`.
- For overlap, whole trailing lines of the previous chunk are carried over
  until at least `CHUNK_OVERLAP` characters are repeated.
- A line is never split, so a single line longer than `CHUNK_SIZE` becomes a
  chunk on its own.
- `CHUNK_OVERLAP` must be smaller than `CHUNK_SIZE`. With an overlap equal to
  or larger than the chunk size the carried-over lines never shrink and every
  following line produces a new, ever-growing chunk.
- After chunking, `extract_symbol_hint` scans the chunk line by line and keeps
  the first match of simple regular expressions for Python, JavaScript,
  TypeScript, C#, Go, Java and Kotlin (class, function, method or struct
  names). Other languages get no symbol.

## Design decisions and trade-offs

**OpenAI-compatible facade.** Exposing `/v1/models` and `/v1/chat/completions`
lets Open WebUI (or any OpenAI client) use the RAG pipeline without custom
integration code. The request's `model` field is ignored and the configured
`CHAT_MODEL` is always used; `/v1/models` advertises `CHAT_MODEL` as the only
model while completions report `"model": "rag-codebase"`. Only the subset of
the protocol the UI needs is implemented: `stream` is accepted but the response
is always a single JSON document, and prior `assistant`/`system` messages are
not used.

**Whole conversation as the query.** Every `user` message is concatenated into
one question. This keeps follow-up questions on topic without a query-rewriting
step, at the cost of noisier retrieval as conversations get longer.

**In-process embeddings.** Embeddings are computed with `sentence-transformers`
inside the API instead of through Ollama. A small English model runs fine on
CPU and keeps embedding independent of the chat model, but it makes the image
heavy (PyTorch) and the model is downloaded at start-up. `RepoIndexer` and
`CodeRetriever` each load their own `SentenceTransformer` instance, so the
model is held in memory twice.

**Line-based chunking instead of AST parsing.** It works for any text file and
keeps exact line ranges, which the prompt asks the model to cite. The downside
is that chunks can cut through functions or classes; Tree-sitter based
chunking is on the roadmap.

**Deterministic point ids and replace-per-repo.** Ids derived from
repo/path/chunk/line range make upserts idempotent. Because ids change when
line ranges move, single-repo reindexing deletes the repository's points first
(by default) so stale chunks and deleted files disappear. Every reindex
re-reads and re-embeds the whole repository; there is no incremental indexing.

**Chunk text stored in the payload.** Retrieval needs a single Qdrant query and
no second store, at the cost of duplicating source text in the vector database.

**One collection for every repository.** Repositories share
`COLLECTION_NAME` and are distinguished by the `repo` payload field, which is
used for deletes. Queries do not filter by repository yet.

**GitHub through the REST API rather than `git clone`.** No git binary or SSH
setup is needed for remote repositories, and only matching files are
downloaded. The cost is one request per file, which runs into GitHub rate
limits without a token, and the `truncated` flag of very large trees is not
handled.

**Synchronous work inside request handlers.** Reindexing runs inside the HTTP
request (FastAPI executes the sync handler in its thread pool), so large
repositories mean long requests. `/v1/chat/completions` is an `async` handler
that calls the LangGraph workflow synchronously, which blocks the event loop
while the model generates; concurrent requests are effectively served one at a
time.

**Start-up coupling.** The indexer and retriever are created when `src.main` is
imported, and the indexer lists (and if needed creates) the Qdrant collection
right away. If Qdrant is not reachable the API fails to start and Docker's
`restart: unless-stopped` policy retries it. The collection's vector size is
taken from the embedding model only when the collection is created.

**Structured logging.** Each step logs a JSON event (`chat_request_received`,
`retrieve_start`/`retrieve_end`, `answer_start`, `answer_prompt_ready`,
`answer_end`, `chat_request_completed`, `reindex_*`) with timings and
previews. The previews include parts of questions, prompts and answers, which
is useful for debugging but means logs contain source code and user input.

**Prompt language.** The system prompt and the instruction block are written
in Spanish and ask for answers in Spanish, with a "Fuentes" (sources) section
when context was found.

**No authentication.** None of the endpoints is authenticated, including the
admin endpoints that can drop the collection. The stack is meant to run on a
trusted machine or network.
