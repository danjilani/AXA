"""Exercise the bounded drafting loop without hosted model calls."""

import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest
pytestmark = pytest.mark.usefixtures('scripted_critic_audit')
from langchain_core.runnables import RunnableLambda

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from AXA import run_axa
from revision_test_helpers import revision_response


class ScriptedLLM:
    def __init__(self, *, finish_after=2, citation='M0'):
        self.query_calls = []
        self.draft_calls = []
        self.finish_after = finish_after
        self.citation = citation

    def with_structured_output(self, schema, *, method):
        async def answer(messages):
            data = json.loads(messages[1].content)
            extra = revision_response(schema, data)
            if extra is not None:
                return extra
            if schema.__name__ == 'ThreadCritique':
                return {**{name: {'score': 7, 'reason': 'Offline test assessment.', 'chunk_ids': []}
                           for name in ('results_relevance', 'paper_methodology', 'thread_organization', 'clarity', 'engagement')},
                        'opening_effective': True, 'opening_feedback': 'Clear test opening.',
                        'closing_effective': True, 'closing_feedback': 'Clear test takeaway.',
                        'voice_effective': True, 'voice_feedback': 'Conversational test voice.',
                        'suggested_revisions': [], 'critical_issues': [],
                        'evidence_limitations': 'Synthetic evidence only.'}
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
def initial_state(monkeypatch):
    with TemporaryDirectory(prefix='.axa-tests-', dir=Path(__file__).parent) as folder:
        monkeypatch.setattr('AXA.DEFAULT_CHECKPOINT_PATH', Path(folder) / 'checkpoints.db')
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
                   task_prompt='Explain the study and limitations.', current_thread='', max_iterations=3,
                   min_posts=1, target_posts=1, max_critic_iterations=0)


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


class RevisionLLM(ScriptedLLM):
    def __init__(self, *, invalid_revision=False, finish_after=1):
        super().__init__(finish_after=finish_after)
        self.invalid_revision = invalid_revision

    def with_structured_output(self, schema, *, method):
        original = super().with_structured_output(schema, method=method)

        async def answer(messages):
            result = await original.ainvoke(messages)
            data = json.loads(messages[1].content)
            if schema.__name__ == 'ThreadDraft' and data.get('human_feedback'):
                result['posts'][0]['text'] = 'Mortality was an outcome assessed by the study.'
                if self.invalid_revision:
                    result['posts'][0]['chunk_ids'] = ['unknown']
            return result
        return RunnableLambda(answer)


def test_feedback_invokes_revision_tool_and_returns_to_review(initial_state, monkeypatch):
    from run_local_trial import TrialTrace

    replies = iter(['n', 'Use simpler wording.', 'y'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    trace_path = initial_state['fps'][0].parent / 'trace.jsonl'
    model = RevisionLLM()
    tool, calls = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool, review=True,
                                 callbacks=[TrialTrace(trace_path)], thread_id='verified-human-revision'))
    assert result['human_approved'] is True
    assert result['stop_reason'] == 'human_approved'
    assert result['revision_count'] == 1 and len(calls) == 1
    assert result['human_revision_status'] == 'verified'
    assert result['human_revision_plan']['requirements']
    assert result['human_revision_verification']['passed']
    assert len(result['human_revision_history']) == 1
    async def saved_verification():
        import AXA
        from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
        async with AsyncSqliteSaver.from_conn_string(str(AXA.DEFAULT_CHECKPOINT_PATH)) as saver:
            saved = await saver.aget_tuple({'configurable': {'thread_id': 'verified-human-revision'}})
            return saved.checkpoint['channel_values']
    saved = asyncio.run(saved_verification())
    assert saved['human_revision_plan'] == result['human_revision_plan']
    assert saved['human_revision_history'] == result['human_revision_history']
    assert result['current_thread'] == 'Mortality was an outcome assessed by the study.'
    assert model.draft_calls[1]['human_feedback'] == 'Use simpler wording.'
    assert model.draft_calls[1]['current_draft_thread'] == 'The study measured mortality.'
    events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
    starts = [event for event in events if event['event'] == 'tool_start']
    assert len(starts) == 1 and starts[0]['name'] == 'revise_thread'
    assert starts[0]['arguments'] == {'feedback': 'Use simpler wording.'}
    assert any(e['event'] == 'tool_end' and 'current_thread' in e['result'] for e in events)


def test_async_browser_review_uses_verified_revision_graph(initial_state, monkeypatch):
    monkeypatch.setattr('builtins.input', lambda *args: pytest.fail('Browser graph attempted terminal input'))
    seen = []
    async def review(state):
        seen.append(state['current_thread'])
        if len(seen) == 1:
            return {'review_decision': 'revise', 'human_feedback': 'Use simpler wording.'}
        return {'human_approved': True, 'review_decision': 'approve', 'stop_reason': 'human_approved'}
    tool, calls = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=RevisionLLM(), search_tool=tool, review=True,
                                 review_handler=review, memory_enabled=False))
    assert result['human_approved'] is True
    assert result['human_revision_status'] == 'verified'
    assert result['human_revision_verification']['passed'] is True
    assert seen == ['The study measured mortality.', 'Mortality was an outcome assessed by the study.']
    assert result['revision_count'] == 1 and len(calls) == 1


def test_review_acceptance_preserves_incomplete_evidence_status(initial_state, monkeypatch):
    initial_state['max_iterations'] = 1
    monkeypatch.setattr('builtins.input', lambda _: 'y')
    tool, _ = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=RevisionLLM(finish_after=99),
                                 search_tool=tool, review=True))
    assert result['human_approved'] is True and result['complete'] is False


def test_revision_limit_stops_repeated_requests(initial_state, monkeypatch):
    initial_state['max_revisions'] = 1
    replies = iter(['n', 'Simplify.', 'n'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    tool, _ = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=RevisionLLM(), search_tool=tool, review=True))
    assert result['stop_reason'] == 'revision_limit'
    assert result['revision_count'] == 1 and result['human_approved'] is False


def test_invalid_revision_preserves_original_and_traces_error(initial_state, monkeypatch):
    from run_local_trial import TrialTrace

    replies = iter(['n', 'Simplify.', 'c'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    trace_path = initial_state['fps'][0].parent / 'trace.jsonl'
    tool, _ = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=RevisionLLM(invalid_revision=True),
                                 search_tool=tool, review=True, callbacks=[TrialTrace(trace_path)]))
    assert result['stop_reason'] == 'human_cancelled'
    assert result['human_revision_status'] == 'failed'
    assert len(result['human_revision_history']) == 4
    assert 'not retrieved' in result['revision_error']
    assert result['current_thread'] == 'The study measured mortality.'
    assert result['human_approved'] is False
    events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
    assert sum(e['event'] == 'tool_error' for e in events) == 4
    assert sum(e['event'] == 'tool_start' for e in events) == 4
    assert result['revision_tool_attempts'] == 4
    assert result['revision_count'] == 1


@pytest.mark.parametrize('failures', [1, 2, 3])
def test_revision_tool_recovers_within_retry_budget(initial_state, monkeypatch, failures):
    from run_local_trial import TrialTrace

    class FlakyRevisionLLM(RevisionLLM):
        attempts = 0

        def __init__(self):
            super().__init__()
            self.retry_inputs = []

        def with_structured_output(self, schema, *, method):
            original = super().with_structured_output(schema, method=method)

            async def answer(messages):
                data = json.loads(messages[1].content)
                if schema.__name__ == 'ThreadDraft' and data.get('human_feedback'):
                    self.retry_inputs.append(data)
                    self.attempts += 1
                    if self.attempts <= failures:
                        raise RuntimeError('Temporary model failure')
                return await original.ainvoke(messages)
            return RunnableLambda(answer)

    replies = iter(['n', 'Simplify.', 'y'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    trace_path = initial_state['fps'][0].parent / 'trace.jsonl'
    model = FlakyRevisionLLM()
    tool, calls = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool, review=True,
                                 callbacks=[TrialTrace(trace_path)]))
    assert result['human_approved'] is True
    assert result['revision_tool_attempts'] == failures + 1 == model.attempts
    assert result['revision_error'] == '' and result['revision_count'] == 1
    assert result['current_thread'] == 'Mortality was an outcome assessed by the study.'
    assert len(calls) == 1
    assert all(data['revision_correction'] is None for data in model.retry_inputs)
    events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
    assert sum(e['event'] == 'tool_error' for e in events) == failures
    assert sum(e['event'] == 'tool_end' for e in events) == 1


@pytest.mark.parametrize('defect', ['citation', 'length', 'missing_field', 'parser', 'parsed_validation'])
def test_revision_corrects_output_using_error_feedback(initial_state, monkeypatch, defect):
    from AXA import ThreadDraft
    from langchain_core.exceptions import OutputParserException
    from run_local_trial import TrialTrace

    class CorrectingLLM(RevisionLLM):
        def __init__(self):
            super().__init__()
            self.revision_inputs = []

        def with_structured_output(self, schema, *, method):
            original = super().with_structured_output(schema, method=method)

            async def answer(messages):
                data = json.loads(messages[1].content)
                result = await original.ainvoke(messages)
                if schema.__name__ == 'ThreadDraft' and data.get('human_feedback'):
                    self.revision_inputs.append(data)
                    if data['revision_correction'] is None:
                        if defect == 'citation':
                            result['posts'][0]['chunk_ids'] = ['invented']
                        elif defect in ('length', 'parsed_validation'):
                            result['posts'][0]['text'] = 'x' * 281
                            if defect == 'parsed_validation':
                                ThreadDraft.model_validate(result)
                        elif defect == 'missing_field':
                            del result['posts']
                        else:
                            raise OutputParserException('Invalid JSON', llm_output='{bad json')
                return result
            return RunnableLambda(answer)

    replies = iter(['n', 'Simplify.', 'y'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    trace_path = initial_state['fps'][0].parent / 'trace.jsonl'
    model = CorrectingLLM()
    tool, calls = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=model, search_tool=tool, review=True,
                                 callbacks=[TrialTrace(trace_path)]))
    assert result['human_approved'] is True and result['revision_tool_attempts'] == 2
    assert result['current_thread'] == 'Mortality was an outcome assessed by the study.'
    assert len(calls) == 1
    retry = model.revision_inputs[1]
    correction = retry['revision_correction']
    assert retry['human_feedback'] == 'Simplify.'
    assert retry['current_draft_thread'] == 'The study measured mortality.'
    assert correction['allowed_chunk_ids'] == ['M0']
    assert correction['required_schema']['properties']['posts']
    issue = correction['issues'][0]
    if defect == 'citation':
        assert issue['invalid_ids'] == ['invented']
        assert correction['previous_output']['posts'][0]['chunk_ids'] == ['invented']
    elif defect in ('length', 'parsed_validation'):
        assert issue['field'] == 'posts.0.text' and '280' in issue['problem']
    elif defect == 'missing_field':
        assert issue['field'] == 'posts' and issue['type'] == 'missing'
    else:
        assert correction['previous_output'] == '{bad json'
    events = [json.loads(line) for line in trace_path.read_text(encoding='utf-8').splitlines()]
    starts = [event for event in events if event['event'] == 'tool_start']
    assert starts[1]['arguments']['correction'] == correction


def test_review_handles_bad_input_blank_feedback_and_cancel(initial_state, monkeypatch):
    replies = iter(['invalid', 'n', '', 'c'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    tool, _ = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=RevisionLLM(), search_tool=tool, review=True))
    assert result['stop_reason'] == 'human_cancelled' and result['revision_count'] == 0


def test_review_eof_cancels(initial_state, monkeypatch):
    def closed_input(_):
        raise EOFError
    monkeypatch.setattr('builtins.input', closed_input)
    tool, _ = search_tool()
    result = asyncio.run(run_axa(initial_state, llm=RevisionLLM(), search_tool=tool, review=True))
    assert result['stop_reason'] == 'human_cancelled'
