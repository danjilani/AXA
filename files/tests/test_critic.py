"""Validate the critic rubric, graph integration, and SQLite recovery offline."""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.errors import NodeCancelledError
from pydantic import ValidationError
import pytest
pytestmark = pytest.mark.usefixtures('scripted_critic_audit')

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import AXA
from utils.critic_utils import CRITERIA, ThreadCritique, assess_thread, critic_evidence, format_critique
from revision_test_helpers import revision_response


def assessment():
    return {**{name: {'score': index + 5, 'reason': f'Assessment of {name}.', 'chunk_ids': ['M0']}
               for index, name in enumerate(CRITERIA)},
            'opening_effective': True, 'opening_feedback': 'Clear test opening.',
            'closing_effective': True, 'closing_feedback': 'Clear test takeaway.',
            'voice_effective': True, 'voice_feedback': 'Conversational test voice.',
            'suggested_revisions': ['Explain the primary outcome in post 1.'],
            'critical_issues': [], 'evidence_limitations': 'Only supplied excerpts were assessed.'}


class CriticModel:
    def __init__(self, response=None, error=None):
        self.response = response if response is not None else assessment()
        self.error = error
        self.inputs = []

    def with_structured_output(self, schema, *, method):
        if schema.__name__ in ('RevisionChecklist', 'RevisionVerification'):
            return RunnableLambda(lambda messages: revision_response(schema, json.loads(messages[1].content)))
        assert issubclass(schema, ThreadCritique)

        async def respond(messages):
            self.inputs.append(json.loads(messages[1].content))
            if self.error:
                raise self.error
            return self.response
        return RunnableLambda(respond)


class WriterModel:
    def __init__(self):
        self.drafts = 0

    def with_structured_output(self, schema, *, method):
        async def respond(messages):
            extra = revision_response(schema, json.loads(messages[1].content))
            if extra is not None:
                return extra
            if schema.__name__ == 'NextQuery':
                return {'query_text': 'mortality', 'reason': 'Find primary results.'}
            assert schema.__name__ == 'ThreadDraft', 'The critic must use its separate client.'
            self.drafts += 1
            return {'posts': [{'text': f'The study measured mortality. Draft {self.drafts}.', 'chunk_ids': ['M0']}],
                    'complete': True, 'reason': 'Covered.'}
        return RunnableLambda(respond)


@pytest.fixture
def workspace(monkeypatch):
    with TemporaryDirectory(prefix='.critic-tests-', dir=Path(__file__).parent) as directory:
        folder = Path(directory)
        paper = folder / 'paper'
        paper.mkdir()
        path = paper / 'main.txt'
        path.write_text('Results\nThe study measured mortality.', encoding='utf-8')
        monkeypatch.setattr(AXA, 'DEFAULT_CHECKPOINT_PATH', folder / 'checkpoints.db')
        yield folder, dict(fps=[path], chunks=[], retrieved_chunks=[], chunk_size=1000, overlap=200,
                           startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0}, max_iterations=1,
                           min_posts=1, target_posts=1, max_critic_iterations=0)


def search():
    return RunnableLambda(lambda _: [{'type': 'text', 'text': '{"chunk_id": "M0"}'}])


def sample_state():
    main = {'fp': Path('paper.txt'), 'document_name': 'paper', 'source_relevance': 'Main',
            'chunk_id': 'M0', 'chunk_text': 'Results\nMortality was measured.'}
    return {'task_prompt': 'Explain the paper.', 'current_thread': 'Mortality was measured.',
            'thread_posts': [{'text': 'Mortality was measured.', 'chunk_ids': ['M0']}],
            'chunks': [main], 'retrieved_chunks': [main]}


@pytest.mark.parametrize('score', [0, 11, 7.5, True, '8'])
def test_scores_require_integers_from_one_to_ten(score):
    invalid = assessment()
    invalid['clarity']['score'] = score
    with pytest.raises(ValidationError):
        ThreadCritique.model_validate(invalid)


def test_all_five_scores_required_and_endpoints_accepted():
    valid = assessment()
    valid['clarity']['score'] = 1
    valid['engagement']['score'] = 10
    assert ThreadCritique.model_validate(valid).engagement.score == 10
    del valid['paper_methodology']
    with pytest.raises(ValidationError):
        ThreadCritique.model_validate(valid)


def test_assessment_computes_mean_and_checks_sources():
    state = sample_state()
    critic = CriticModel()
    report = asyncio.run(assess_thread(state, critic, 'separate-critic'))
    assert report['average_score'] == 7
    assert report['model'] == 'separate-critic'
    assert report['thread_sha256'] == hashlib.sha256(state['current_thread'].encode()).hexdigest()
    assert critic.inputs[0]['thread'] == state['current_thread']
    assert critic.inputs[0]['main_paper_context'][0]['chunk_id'] == 'M0'
    invalid = assessment()
    invalid['clarity']['chunk_ids'] = ['unknown']
    with pytest.raises(ValueError, match='outside'):
        asyncio.run(assess_thread(state, CriticModel(response=invalid)))


@pytest.mark.parametrize('kind', ['post_number', 'source', 'schema', 'parser'])
def test_critic_repairs_invalid_output_with_specific_feedback(kind):
    from langchain_core.exceptions import OutputParserException
    class RepairingCritic(CriticModel):
        def with_structured_output(self, schema, *, method):
            async def respond(messages):
                data = json.loads(messages[1].content)
                self.inputs.append(data)
                if len(self.inputs) == 1:
                    invalid = assessment()
                    if kind == 'post_number':
                        invalid['incomplete_posts'] = [2]
                    elif kind == 'source':
                        invalid['clarity']['chunk_ids'] = ['missing']
                    elif kind == 'schema':
                        invalid['clarity']['score'] = 11
                    else:
                        raise OutputParserException('Invalid JSON.', llm_output='broken response')
                    return invalid
                assert data['posts'][0]['post_number'] == 1
                assert data['post_count'] == 1
                correction = data['validation_correction']
                assert correction['error']
                assert correction['previous_output']
                assert correction['valid_post_numbers'] == [1]
                assert correction['allowed_chunk_ids'] == ['M0']
                return {**assessment(), 'incomplete_posts': [1]}
            return RunnableLambda(respond)
    state = sample_state()
    before = deepcopy(state)
    critic = RepairingCritic()
    report = asyncio.run(assess_thread(state, critic))
    assert len(critic.inputs) == 2
    assert report['assessment_attempts'] == 2
    assert len(report['validation_errors']) == 1
    assert report['incomplete_posts'] == [1]
    assert state == before


def test_invalid_critic_post_numbers_stop_after_three_retries():
    critic = CriticModel(response={**assessment(), 'incomplete_posts': [9]})
    with pytest.raises(ValueError, match=r'4 attempts \(3 retries\).*Valid post numbers are \[1\]'):
        asyncio.run(assess_thread(sample_state(), critic))
    assert len(critic.inputs) == 4
    assert critic.inputs[0]['validation_correction'] is None
    assert all(data['validation_correction']['previous_output']['incomplete_posts'] == [9]
               for data in critic.inputs[1:])


def test_provider_failure_is_not_retried_as_output_correction():
    critic = CriticModel(error=RuntimeError('offline'))
    with pytest.raises(RuntimeError, match='offline'):
        asyncio.run(assess_thread(sample_state(), critic))
    assert len(critic.inputs) == 1


def test_exhausted_critic_corrections_preserve_graph_draft(workspace):
    _, initial = workspace
    critic = CriticModel(response={**assessment(), 'incomplete_posts': [9]})
    result = asyncio.run(AXA.run_axa(initial, llm=WriterModel(), critic_llm=critic,
                                   search_tool=search()))
    assert len(critic.inputs) == 4
    assert result['current_thread'] and result['complete']
    assert result['critic_review'] is None
    assert result['critic_loop_status'] == 'critic_error'
    assert '3 retries' in result['critic_error']


def test_evidence_is_bounded_and_includes_unretrieved_main_results():
    state = sample_state()
    template = state['chunks'][0]
    state['chunks'] = [{**template, 'chunk_id': f'M{i}'} for i in range(20)]
    state['retrieved_chunks'] = [{**template, 'chunk_id': f'S{i}', 'source_relevance': 'Supplementary'} for i in range(30)]
    before = deepcopy(state)
    context = critic_evidence(state)
    assert len(context['retrieved_evidence']) == 12
    assert len(context['main_paper_context']) == 8
    assert context['main_paper_context'][0]['chunk_id'] == 'M0'
    assert state == before


def test_graph_scores_terminal_draft_and_persists_assessment(workspace):
    folder, initial = workspace
    critic = CriticModel()
    result = asyncio.run(AXA.run_axa(initial, llm=WriterModel(), critic_llm=critic,
                                      search_tool=search(), thread_id='critic-test'))
    assert result['critic_status'] == 'scored' and len(critic.inputs) == 1
    assert result['critic_review']['clarity']['score'] == 8
    assert result['complete'] and result['human_approved'] is None
    assert result['stop_reason'] == 'complete'

    async def saved():
        async with AsyncSqliteSaver.from_conn_string(str(folder / 'checkpoints.db')) as saver:
            graph = AXA.axa_graph.compile(checkpointer=saver)
            return await graph.aget_state({'configurable': {'thread_id': 'critic-test'}})
    assert asyncio.run(saved()).values['critic_review'] == result['critic_review']


def test_revised_thread_is_scored_again_before_human_approval(workspace, monkeypatch):
    _, initial = workspace
    replies = iter(['n', 'Clarify the result.', 'y'])
    monkeypatch.setattr('builtins.input', lambda _: next(replies))
    critic = CriticModel()
    result = asyncio.run(AXA.run_axa(initial, llm=WriterModel(), critic_llm=critic,
                                      search_tool=search(), review=True))
    assert len(critic.inputs) == 2
    assert critic.inputs[0]['thread'] != critic.inputs[1]['thread']
    assert critic.inputs[1]['thread'] == result['current_thread']
    assert result['human_approved'] is True
    assert 'Average: 7.0/10' in format_critique(result)


def test_critic_failure_preserves_draft_without_fabricating_scores(workspace):
    _, initial = workspace
    result = asyncio.run(AXA.run_axa(initial, llm=WriterModel(),
                                      critic_llm=CriticModel(error=RuntimeError('critic unavailable')),
                                      search_tool=search()))
    assert result['current_thread'] and result['complete']
    assert result['critic_review'] is None and result['critic_status'] == 'error'
    assert 'critic unavailable' in result['critic_error']
    assert result['human_approved'] is None


def test_disabled_critic_makes_no_assessment_call(workspace):
    _, initial = workspace
    critic = CriticModel()
    result = asyncio.run(AXA.run_axa(initial, llm=WriterModel(), critic_llm=critic,
                                      critic_enabled=False, search_tool=search()))
    assert result['critic_status'] == 'disabled' and not critic.inputs


def test_no_evidence_has_no_critic_score(workspace):
    _, initial = workspace
    critic = CriticModel()
    result = asyncio.run(AXA.run_axa(initial, llm=WriterModel(), critic_llm=critic,
                                      search_tool=RunnableLambda(lambda _: [])))
    assert result['critic_status'] == 'no_draft' and not critic.inputs


def test_interrupted_critic_resumes_without_regenerating_thread(workspace):
    _, initial = workspace
    first_writer = WriterModel()
    with pytest.raises(NodeCancelledError, match='critique_thread'):
        asyncio.run(AXA.run_axa(initial, llm=first_writer,
                                 critic_llm=CriticModel(error=asyncio.CancelledError()),
                                 search_tool=search(), thread_id='critic-resume'))
    second_writer = WriterModel()
    critic = CriticModel()
    result = asyncio.run(AXA.run_axa(None, llm=second_writer, critic_llm=critic,
                                      search_tool=search(), thread_id='critic-resume'))
    assert first_writer.drafts == 1 and second_writer.drafts == 0
    assert result['critic_status'] == 'scored' and len(critic.inputs) == 1
