"""Exercise the bounded drafting loop without hosted model calls."""

import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest
from langchain_core.runnables import RunnableLambda

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from AXA import run_axa


class ScriptedLLM:
    def __init__(self, *, finish_after=2, citation='M0'):
        self.query_calls = []
        self.draft_calls = []
        self.finish_after = finish_after
        self.citation = citation

    def with_structured_output(self, schema, *, method):
        async def answer(messages):
            data = json.loads(messages[1].content)
            if schema.__name__ == 'NextQuery':
                self.query_calls.append(data)
                return {'query_text': 'mortality' if len(self.query_calls) == 1 else 'limitations',
                        'reason': 'Find the next missing evidence.'}
            self.draft_calls.append(data)
            return {'posts': [{'text': 'The study measured mortality.', 'chunk_ids': [self.citation]}],
                    'complete': len(self.draft_calls) >= self.finish_after,
                    'reason': 'Need study limitations.'}

        return RunnableLambda(answer)


@pytest.fixture
def initial_state():
    with TemporaryDirectory(prefix='.axa-tests-', dir=Path(__file__).parent) as folder:
        paper = Path(folder) / 'paper'
        paper.mkdir()
        paths = []
        for name, text in [('main.txt', 'The study measured mortality.'),
                           ('extra.txt', 'Limitations include short follow-up.')]:
            path = paper / name
            path.write_text(text, encoding='utf-8')
            paths.append(path)
        yield dict(fps=paths, chunks=[], retrieved_chunks=[], chunk_size=1000, overlap=200,
                   startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0},
                   task_prompt='Explain the study and limitations.', current_thread='', max_iterations=3)


def search_tool():
    calls = []

    async def search(arguments):
        calls.append(arguments)
        ids = ['M0'] if len(calls) == 1 else ['M0', 'M1']
        return [{'type': 'text', 'text': json.dumps({'chunk_id': chunk_id})} for chunk_id in ids]

    return RunnableLambda(search), calls


def test_drafting_loop_accumulates_evidence_and_stops(initial_state):
    model = ScriptedLLM()
    tool, calls = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool))
    assert result['complete'] and result['stop_reason'] == 'complete'
    assert result['iteration'] == 2 and len(calls) == 2
    assert result['query_history'] == ['mortality', 'limitations']
    assert [c['chunk_id'] for c in result['retrieved_chunks']] == ['M0', 'M1']
    assert model.query_calls[1]['current_draft_thread'] == 'The study measured mortality.'
    assert model.query_calls[1]['remaining_evidence_gap'] == 'Need study limitations.'
    assert model.query_calls[1]['previous_queries'] == ['mortality']
    assert model.draft_calls[1]['evidence'][1]['chunk_id'] == 'M1'
    assert result['thread_posts'][0]['chunk_ids'] == ['M0']


def test_iteration_limit_keeps_incomplete_status(initial_state):
    initial_state['max_iterations'] = 1
    tool, calls = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=ScriptedLLM(finish_after=99), search_tool=tool))
    assert not result['complete']
    assert result['stop_reason'] == 'iteration_limit'
    assert result['iteration'] == 1 and len(calls) == 1


def test_unknown_citation_fails_instead_of_returning_draft(initial_state):
    tool, _ = search_tool()
    with pytest.raises(ValueError, match='not retrieved'):
        asyncio.run(run_axa(initial_state, llm=ScriptedLLM(citation='fake'), search_tool=tool))


def test_no_evidence_stops_without_drafting(initial_state):
    model = ScriptedLLM()
    tool = RunnableLambda(lambda arguments: [])
    result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool))
    assert result['stop_reason'] == 'no_evidence' and not result['complete']
    assert not model.draft_calls


def test_full_graph_uses_real_mcp_server_and_cleans_up(initial_state):
    before = set(BASE.glob('.axa-run-*'))
    result = asyncio.run(asyncio.wait_for(run_axa(
        initial_state, llm=ScriptedLLM(finish_after=1), keyword_only=True, k=2,
    ), timeout=30))
    assert result['complete'] and 'M0' in {c['chunk_id'] for c in result['retrieved_chunks']}
    assert set(BASE.glob('.axa-run-*')) == before
