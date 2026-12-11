from typing import Any, Literal

from pydantic import BaseModel, Field


class ReindexRequest(BaseModel):
    clear_collection: bool = True
    local_repos: list[str] | None = None
    github_repos: list[str] | None = None


class ReindexRepoRequest(BaseModel):
    source: Literal['local', 'github'] = 'local'
    github_url: str | None = None
    ref: str | None = None
    clear_existing_repo_points: bool = True


class ChatMessage(BaseModel):
    role: Literal['system', 'user', 'assistant']
    content: str


class ChatCompletionRequest(BaseModel):
    model: str | None = None
    messages: list[ChatMessage]
    temperature: float | None = 0.1
    max_tokens: int | None = 1200
    stream: bool | None = False
    metadata: dict[str, Any] | None = None


class ChoiceMessage(BaseModel):
    role: str = 'assistant'
    content: str


class ChatCompletionChoice(BaseModel):
    index: int
    message: ChoiceMessage
    finish_reason: str = 'stop'


class ChatCompletionUsage(BaseModel):
    prompt_tokens: int
    completion_tokens: int
    total_tokens: int


class ChatCompletionResponse(BaseModel):
    id: str
    object: str = 'chat.completion'
    created: int
    model: str
    choices: list[ChatCompletionChoice]
    usage: ChatCompletionUsage


class RetrievedChunk(BaseModel):
    text: str
    score: float
    payload: dict[str, Any] = Field(default_factory=dict)
