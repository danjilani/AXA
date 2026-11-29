"""Plan the next paper search from the thread-writing task and draft."""

import json
import os
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, ConfigDict, Field

BASE = Path(__file__).resolve().parents[1]
DEFAULT_THREAD_TASK = (
    'Write an accurate, accessible X thread explaining this paper to scientifically '
    'literate readers. Cover its question, methods, key results, uncertainty, and '
    'limitations. Support factual claims with evidence from the paper or supplements.'
)


class NextQuery(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True, extra='forbid')
    query_text: str = Field(min_length=1, max_length=500,
                            description='One self-contained search query for the indexed paper.')
    reason: str = Field(min_length=1, max_length=500,
                        description='Briefly identify the missing evidence this search seeks.')


def create_query_model(model_name=None):
    """Build a bounded chat client; construction does not make an API call."""
    model_name = model_name or os.getenv('OPENAI_CHAT_MODEL')
    if not model_name or not model_name.strip():
        raise ValueError('Set OPENAI_CHAT_MODEL in .env or pass --model for query planning.')
    timeout = float(os.getenv('LLM_TIMEOUT_SECONDS', '60'))
    if timeout <= 0:
        raise ValueError('LLM_TIMEOUT_SECONDS must be positive.')
    return ChatOpenAI(model=model_name.strip(), timeout=timeout, max_retries=1)


def critic_client(writer, timeout=1200):
    """Give an OpenAI-compatible critic its own transport timeout and client.

    Injected non-OpenAI models keep their own transport configuration.
    Reconstructing from public configuration avoids mutating the writer's client.
    """
    if timeout <= 0:
        raise ValueError('Critic timeout must be positive.')
    if not isinstance(writer, ChatOpenAI):
        return writer
    return ChatOpenAI(**{**writer.model_dump(), 'request_timeout': timeout,
                         'callbacks': writer.callbacks, 'tags': writer.tags,
                         'metadata': writer.metadata, 'http_client': writer.http_client,
                         'http_async_client': writer.http_async_client})


def make_query_node(model):
    """Create a LangGraph node. Inject a model to test without hosted API calls."""
    planner = model.with_structured_output(NextQuery, method='json_schema')

    async def plan_next_query(state):
        task = state['task_prompt']
        draft = state['current_thread']
        if not isinstance(task, str) or not task.strip():
            raise ValueError('task_prompt must be a non-empty string.')
        if not isinstance(draft, str):
            raise TypeError('current_thread must be a string; use an empty string to start.')
        messages = [
            SystemMessage(content=(BASE / 'prompts' / 'query_planner.txt').read_text(encoding='utf-8')),
            HumanMessage(content=json.dumps(
                {'task': task, 'current_draft_thread': draft,
                 'previous_queries': state.get('query_history', []),
                 'retrieved_evidence': [
                     {'chunk_id': chunk['chunk_id'], 'chunk_text': chunk['chunk_text']}
                     for chunk in state.get('evidence', [])
                 ],
                 'remaining_evidence_gap': state.get('draft_reason', ''),
                 'critic_feedback': state.get('critic_feedback'),
                 'thread_length': state.get('thread_length')}, ensure_ascii=False
            )),
        ]
        response = NextQuery.model_validate(await planner.ainvoke(messages))
        return {'search_text': response.query_text, 'query_reason': response.reason}

    return plan_next_query
