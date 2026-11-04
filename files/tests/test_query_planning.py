"""Query planning checks using a stub model and the actual MCP retrieval server."""

import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from retrieval_client import retrieve
from utils.query_utils import NextQuery, create_query_model, make_query_node


class RecordingModel:
    def __init__(self, response):
        self.response = response
        self.messages = []

    def with_structured_output(self, schema, *, method):
        assert schema is NextQuery and method == 'json_schema'

        async def respond(messages):
            self.messages.append(messages)
            return self.response

        return RunnableLambda(respond)


@pytest.mark.parametrize('draft', ['', '1/ We describe the study design.\n2/ Treatment groups were randomized.'])
def test_planner_receives_task_and_draft_and_only_updates_query(draft):
    model = RecordingModel({'query_text': '  primary outcome mortality  ',
                            'reason': 'Find the primary endpoint and effect estimate.'})
    state = {'task_prompt': 'Explain the paper accurately in an X thread.',
             'current_thread': draft}
    update = asyncio.run(make_query_node(model)(state))
    assert update == {'search_text': 'primary outcome mortality',
                      'query_reason': 'Find the primary endpoint and effect estimate.'}
    prompt = json.loads(model.messages[0][1].content)
    assert prompt['current_draft_thread'] == draft
    assert prompt['task'] == state['task_prompt']
    assert state['current_thread'] == draft


def test_blank_model_query_is_rejected():
    model = RecordingModel({'query_text': '   ', 'reason': 'Find results.'})
    with pytest.raises(ValidationError):
        asyncio.run(make_query_node(model)({'task_prompt': 'Explain the paper.', 'current_thread': ''}))


def test_missing_model_configuration_is_actionable(monkeypatch):
    monkeypatch.delenv('OPENAI_CHAT_MODEL', raising=False)
    with pytest.raises(ValueError, match='OPENAI_CHAT_MODEL'):
        create_query_model()


def test_planned_query_flows_through_graph_and_mcp():
    model = RecordingModel({'query_text': 'mortality', 'reason': 'The draft needs the main result.'})
    documents = [
        dict(fp='paper.txt', document_name='paper', source_relevance='Main',
             chunk_id=f'M{i}', chunk_text=text)
        for i, text in enumerate(['mortality improved', 'tumor reduced', 'blood pressure measured'])
    ]
    with TemporaryDirectory(prefix='.query-tests-', dir=Path(__file__).parent) as directory:
        snapshot = Path(directory) / 'chunks.json'
        snapshot.write_text(json.dumps(documents), encoding='utf-8')
        result = asyncio.run(asyncio.wait_for(retrieve(
            chunks_path=snapshot, keyword_only=True, k=1, query_model=model,
            current_thread='1/ This trial compared two approaches.',
        ), timeout=30))
    assert result['search_text'] == 'mortality'
    assert result['query_reason'] == 'The draft needs the main result.'
    assert result['evidence'][0]['chunk_id'] == 'M0'
    assert len(model.messages) == 1
