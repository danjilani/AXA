"""Exercise bounded critic-driven rewriting, retrieval, length, and recovery."""

import asyncio
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from langchain_core.runnables import RunnableLambda
from langgraph.errors import NodeCancelledError
import pytest
pytestmark = pytest.mark.usefixtures('scripted_critic_audit')

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
import AXA
from utils.critic_utils import CRITERIA


class Writer:
    def __init__(self, *, first_posts=8, error_after_first=None):
        self.first_posts = first_posts
        self.error_after_first = error_after_first
        self.drafts = []
        self.queries = []

    def with_structured_output(self, schema, *, method):
        async def respond(messages):
            data = json.loads(messages[1].content)
            if schema.__name__ == 'NextQuery':
                self.queries.append(data)
                queries = (data.get('critic_feedback') or {}).get('evidence_queries', [])
                return {'query_text': queries[0] if queries else 'study population',
                        'reason': 'Find missing evidence.'}
            assert schema.__name__ == 'ThreadDraft'
            self.drafts.append(data)
            if len(self.drafts) > 1 and self.error_after_first:
                raise self.error_after_first
            count = self.first_posts if len(self.drafts) == 1 else 8
            return {'posts': [{'text': f'Draft {len(self.drafts)}, point {i}: evidence-supported test finding.',
                               'chunk_ids': ['M0']} for i in range(count)],
                    'complete': True, 'reason': 'Covered the synthetic study.'}
        return RunnableLambda(respond)


class Critic:
    def __init__(self, scores, *, needs_evidence_first=False, critical_first=False, catastrophic_first=False,
                 presentation_first=None):
        self.scores = scores
        self.needs_evidence_first = needs_evidence_first
        self.critical_first = critical_first
        self.catastrophic_first = catastrophic_first
        self.presentation_first = presentation_first
        self.inputs = []

    def with_structured_output(self, schema, *, method):
        assert schema.__name__ == 'ThreadCritique'

        async def respond(messages):
            self.inputs.append(json.loads(messages[1].content))
            index = len(self.inputs) - 1
            score = self.scores[min(index, len(self.scores) - 1)]
            needs = index == 0 and self.needs_evidence_first
            return {**{name: {'score': score, 'reason': 'Improve the supported result explanation.', 'chunk_ids': ['M0']}
                       for name in CRITERIA},
                    **{f'{area}_effective': not (index == 0 and self.presentation_first == area)
                       for area in ('opening', 'closing', 'voice')},
                    **{f'{area}_feedback': f'Improve the {area} with a specific discussion point.'
                       for area in ('opening', 'closing', 'voice')},
                    'suggested_revisions': ['Explain the primary effect and uncertainty.'],
                    'critical_issues': ['The primary endpoint needs correction.'] if index == 0 and self.critical_first else [],
                    'evidence_limitations': 'Only selected passages were available.',
                    'needs_more_evidence': needs,
                    'evidence_queries': ['observed primary outcome effect confidence interval'] if needs else [],
                    'catastrophic_failure': index == 0 and self.catastrophic_first,
                    'catastrophic_reasons': ['The draft identifies the wrong primary endpoint.']
                                            if index == 0 and self.catastrophic_first else []}
        return RunnableLambda(respond)


@pytest.fixture
def workspace(monkeypatch):
    with TemporaryDirectory(prefix='.critic-loop-tests-', dir=Path(__file__).parent) as directory:
        folder = Path(directory)
        paper = folder / 'paper'
        paper.mkdir()
        paths = []
        for index, text in enumerate(('Methods\nPopulation comparison.', 'Results\nObserved primary effect.')):
            path = paper / f'{index}.txt'
            path.write_text(text, encoding='utf-8')
            paths.append(path)
        monkeypatch.setattr(AXA, 'DEFAULT_CHECKPOINT_PATH', folder / 'checkpoints.db')
        yield folder, dict(fps=paths, chunks=[], retrieved_chunks=[], chunk_size=1000, overlap=200,
                           startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0}, max_iterations=1)


def search(calls):
    async def respond(arguments):
        calls.append(arguments)
        ids = ['M0'] if len(calls) == 1 else ['M0', 'M1']
        return [{'type': 'text', 'text': json.dumps({'chunk_id': value})} for value in ids]
    return RunnableLambda(respond)


def test_critic_feedback_drives_revision_until_average_reaches_nine(workspace):
    _, state = workspace
    writer, critic, calls = Writer(), Critic([8, 9]), []
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search(calls)))
    assert result['critic_iteration'] == 1 and result['critic_loop_status'] == 'target_met'
    assert result['critic_review']['average_score'] == 9
    assert len(writer.drafts) == len(critic.inputs) == len(result['critic_history']) == 2
    assert writer.drafts[1]['critic_feedback']['suggested_revisions'] == ['Explain the primary effect and uncertainty.']
    assert writer.drafts[1]['human_feedback'] is None
    assert writer.drafts[1]['revision_request'] and result['revision_count'] == 0
    assert writer.drafts[1]['thread_length'] == {'minimum': 5, 'target': 8, 'maximum': 10,
                                               'minimum_required_for_this_output': True}
    assert len(result['thread_posts']) == 8 and len(calls) == 1


def test_default_five_corrections_stop_below_target_without_infinite_loop(workspace):
    _, state = workspace
    writer, critic = Writer(), Critic([8])
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search([])))
    assert result['max_critic_iterations'] == result['critic_iteration'] == 5
    assert len(writer.drafts) == len(critic.inputs) == len(result['critic_history']) == 6
    assert result['critic_loop_status'] == 'iteration_limit'
    assert result['critic_review']['average_score'] == 8 and result['human_approved'] is None


def test_missing_evidence_routes_back_to_rag_with_critic_query(workspace):
    _, state = workspace
    writer, critic, calls = Writer(), Critic([8, 9], needs_evidence_first=True), []
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search(calls)))
    assert len(calls) == 2 and result['iteration'] == 2  # One initial + one critic-directed search.
    assert result['max_iterations'] == 1 and result['critic_iteration'] == 1
    assert calls[1]['query_text'] == 'observed primary outcome effect confidence interval'
    assert writer.queries[1]['critic_feedback']['needs_more_evidence'] is True
    assert {chunk['chunk_id'] for chunk in writer.drafts[1]['evidence']} == {'M0', 'M1'}
    assert result['critic_loop_status'] == 'target_met'


def test_undersized_thread_is_expanded_even_when_critic_score_is_high(workspace):
    _, state = workspace
    writer, critic = Writer(first_posts=2), Critic([9])
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search([])))
    assert result['critic_iteration'] == 1 and len(result['thread_posts']) == 8
    assert len(writer.drafts) == 2
    assert result['critic_loop_status'] == 'target_met'


def test_critical_issue_is_not_hidden_by_high_average(workspace):
    _, state = workspace
    result = asyncio.run(AXA.run_axa(state, llm=Writer(), critic_llm=Critic([9, 10], critical_first=True),
                                      search_tool=search([])))
    assert result['critic_iteration'] == 1 and result['critic_loop_status'] == 'target_met'
    assert result['critic_history'][0]['review']['critical_issues']
    assert not result['critic_review']['critical_issues']


def test_automatic_revision_failure_preserves_previous_draft_and_stops(workspace):
    _, state = workspace
    writer, critic = Writer(error_after_first=RuntimeError('writer unavailable')), Critic([8])
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search([])))
    assert result['critic_loop_status'] == 'revision_error' and result['critic_iteration'] == 1
    assert result['revision_tool_attempts'] == 4 and result['revision_count'] == 0
    assert len(writer.drafts) == 5 and len(critic.inputs) == 1
    assert 'Draft 1' in result['current_thread'] and 'writer unavailable' in result['revision_error']


def test_custom_critic_target_can_accept_without_correction(workspace):
    _, state = workspace
    state.update(critic_target_score=7, max_critic_iterations=2)
    result = asyncio.run(AXA.run_axa(state, llm=Writer(), critic_llm=Critic([7]), search_tool=search([])))
    assert result['critic_loop_status'] == 'target_met' and result['critic_iteration'] == 0


def test_zero_corrections_keeps_score_only_mode(workspace):
    _, state = workspace
    state['max_critic_iterations'] = 0
    writer, critic = Writer(), Critic([8])
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search([])))
    assert len(writer.drafts) == len(critic.inputs) == 1
    assert result['critic_iteration'] == 0 and result['critic_loop_status'] == 'iteration_limit'


def test_repeated_evidence_requests_still_respect_five_round_budget(workspace):
    class EvidenceCritic(Critic):
        def with_structured_output(self, schema, *, method):
            original = super().with_structured_output(schema, method=method)

            async def respond(messages):
                result = await original.ainvoke(messages)
                result.update(needs_more_evidence=True, evidence_queries=['primary outcome effect'])
                return result
            return RunnableLambda(respond)

    _, state = workspace
    writer, critic, calls = Writer(), EvidenceCritic([8]), []
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search(calls)))
    assert result['critic_iteration'] == 5 and result['critic_loop_status'] == 'iteration_limit'
    assert result['iteration'] == len(calls) == 6
    assert len(writer.drafts) == len(critic.inputs) == 6


@pytest.mark.parametrize('settings', [{'max_critic_iterations': -1}, {'max_critic_iterations': 21},
                                    {'critic_target_score': 11}, {'critic_target_score': float('nan')},
                                    {'min_posts': 9, 'target_posts': 8}, {'max_posts': 11}])
def test_invalid_loop_settings_are_rejected(workspace, settings):
    _, state = workspace
    state.update(settings)
    with pytest.raises(ValueError):
        asyncio.run(AXA.run_axa(state, llm=Writer(), critic_llm=Critic([9]), search_tool=search([])))


def test_interrupted_automatic_revision_resumes_without_recounting_round(workspace):
    _, state = workspace
    writer = Writer(error_after_first=asyncio.CancelledError())
    calls = []
    with pytest.raises(NodeCancelledError, match='auto_revise_thread'):
        asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([8]),
                                 search_tool=search(calls), thread_id='auto-resume'))
    resumed_writer = Writer()
    result = asyncio.run(AXA.run_axa(None, llm=resumed_writer, critic_llm=Critic([9]),
                                      search_tool=search(calls), thread_id='auto-resume'))
    assert result['critic_iteration'] == 1 and len(result['critic_history']) == 2
    assert result['critic_loop_status'] == 'target_met'
    assert len(calls) == 1 and not resumed_writer.queries and len(resumed_writer.drafts) == 1


class RegenerationWriter(Writer):
    def __init__(self, *, invalid_plan=False, **kwargs):
        super().__init__(**kwargs)
        self.outlines = []
        self.invalid_plan = invalid_plan

    def with_structured_output(self, schema, *, method):
        if schema.__name__ != 'RegenerationPlan':
            return super().with_structured_output(schema, method=method)

        async def respond(messages):
            self.outlines.append(json.loads(messages[1].content))
            return {'outline': [{'focus': f'New evidence-supported focus {index}',
                                 'chunk_ids': ['unknown'] if self.invalid_plan else ['M0']}
                                for index in range(8)], 'missing_evidence': []}
        return RunnableLambda(respond)


def test_low_score_regenerates_without_old_draft_and_preserves_history(workspace):
    from run_local_trial import TrialTrace

    folder, state = workspace
    writer, critic, calls = RegenerationWriter(), Critic([4, 9]), []
    trace = folder / 'trace.jsonl'
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic,
                                      search_tool=search(calls), callbacks=[TrialTrace(trace)]))
    assert result['critic_iteration'] == result['regeneration_count'] == 1
    assert result['critic_action'] == 'regenerate' and result['critic_loop_status'] == 'target_met'
    assert len(writer.outlines) == 1 and len(writer.drafts) == 2
    assert 'current_draft_thread' not in writer.outlines[0]
    assert writer.outlines[0]['critic_diagnosis']['average_score'] == 4
    assert writer.drafts[1]['current_draft_thread'] == ''
    assert writer.drafts[1]['generation_mode'] == 'regenerate'
    assert len(writer.drafts[1]['fresh_outline']['outline']) == 8
    assert 'Draft 1, point 0' not in json.dumps(writer.outlines[0])
    assert 'Draft 1, point 0' not in json.dumps(writer.drafts[1])
    assert 'Draft 1, point 0' in result['critic_history'][0]['thread']
    assert result['critic_history'][0]['posts']
    assert len(calls) == 1 and result['revision_count'] == 0
    events = [json.loads(line) for line in trace.read_text().splitlines()]
    assert [event['name'] for event in events if event['event'] == 'tool_start'] == ['regenerate_thread']


def test_score_of_exactly_five_uses_revision_not_regeneration(workspace):
    _, state = workspace
    writer = RegenerationWriter()
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([5, 9]), search_tool=search([])))
    assert result['critic_action'] == 'revise' and result['regeneration_count'] == 0
    assert not writer.outlines and writer.drafts[1]['current_draft_thread']
    assert writer.drafts[1]['generation_mode'] == 'revise'


def test_lowered_acceptance_target_does_not_bypass_regeneration_floor(workspace):
    _, state = workspace
    state['critic_target_score'] = 4
    result = asyncio.run(AXA.run_axa(state, llm=RegenerationWriter(),
                                      critic_llm=Critic([4, 9]), search_tool=search([])))
    assert result['regeneration_count'] == 1 and result['critic_loop_status'] == 'target_met'


def test_catastrophic_factual_failure_regenerates_despite_high_average(workspace):
    _, state = workspace
    writer = RegenerationWriter()
    result = asyncio.run(AXA.run_axa(state, llm=writer,
                                      critic_llm=Critic([9, 9], catastrophic_first=True), search_tool=search([])))
    assert result['critic_history'][0]['review']['average_score'] == 9
    assert result['critic_history'][0]['review']['catastrophic_failure'] is True
    assert result['regeneration_count'] == 1 and len(writer.outlines) == 1
    assert result['critic_loop_status'] == 'target_met'


def test_regeneration_retrieves_missing_evidence_before_replanning(workspace):
    _, state = workspace
    writer, calls = RegenerationWriter(), []
    result = asyncio.run(AXA.run_axa(state, llm=writer,
                                      critic_llm=Critic([4, 9], needs_evidence_first=True), search_tool=search(calls)))
    assert len(calls) == 2 and result['iteration'] == 2
    assert writer.queries[1]['current_draft_thread'] == ''
    assert {chunk['chunk_id'] for chunk in writer.outlines[0]['evidence']} == {'M0', 'M1'}
    assert result['critic_iteration'] == result['regeneration_count'] == 1


def test_regeneration_respects_shared_five_round_budget(workspace):
    _, state = workspace
    writer, critic = RegenerationWriter(), Critic([4])
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search([])))
    assert result['critic_iteration'] == result['regeneration_count'] == 5
    assert len(writer.outlines) == 5 and len(writer.drafts) == len(critic.inputs) == 6
    assert result['critic_loop_status'] == 'iteration_limit'


def test_failed_regeneration_preserves_rejected_draft_and_stops(workspace):
    _, state = workspace
    writer = RegenerationWriter(error_after_first=RuntimeError('regeneration unavailable'))
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([4]), search_tool=search([])))
    assert result['critic_loop_status'] == 'regeneration_error'
    assert result['regeneration_count'] == result['critic_iteration'] == 1
    assert result['revision_tool_attempts'] == 4 and len(writer.outlines) == 1
    assert 'Draft 1' in result['current_thread'] and result['regeneration_error']


def test_invalid_fresh_outline_does_not_replace_draft(workspace):
    _, state = workspace
    writer = RegenerationWriter(invalid_plan=True)
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([4]), search_tool=search([])))
    assert result['critic_loop_status'] == 'regeneration_error' and result['regeneration_plan'] is None
    assert len(writer.outlines) == 4 and len(writer.drafts) == 1
    assert 'outside the retrieved evidence' in result['regeneration_error']
    assert writer.outlines[1]['plan_correction']['allowed_chunk_ids'] == ['M0', 'M1']


def test_interrupted_regeneration_resumes_saved_outline_without_replanning(workspace):
    _, state = workspace
    writer, calls = RegenerationWriter(error_after_first=asyncio.CancelledError()), []
    with pytest.raises(NodeCancelledError, match='auto_regenerate_thread'):
        asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([4]),
                                 search_tool=search(calls), thread_id='regenerate-resume'))
    replacement = RegenerationWriter()
    result = asyncio.run(AXA.run_axa(None, llm=replacement, critic_llm=Critic([9]),
                                      search_tool=search(calls), thread_id='regenerate-resume'))
    assert len(writer.outlines) == 1 and not replacement.outlines
    assert not replacement.queries and len(calls) == 1
    assert replacement.drafts[0]['fresh_outline'] and replacement.drafts[0]['current_draft_thread'] == ''
    assert result['regeneration_count'] == result['critic_iteration'] == 1
    assert result['critic_loop_status'] == 'target_met'


@pytest.mark.parametrize('area', ['opening', 'closing', 'voice'])
def test_weak_presentation_triggers_revision_even_with_nine_average(workspace, area):
    _, state = workspace
    writer, critic = Writer(), Critic([9], presentation_first=area)
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=critic, search_tool=search([])))
    assert result['critic_history'][0]['review']['average_score'] == 9
    assert result['critic_history'][0]['review'][f'{area}_effective'] is False
    assert result['critic_iteration'] == 1 and result['critic_action'] == 'revise'
    assert writer.drafts[1]['critic_feedback'][f'{area}_feedback'] == f'Improve the {area} with a specific discussion point.'
    assert result['critic_loop_status'] == 'target_met'
    assert result['critic_review'][f'{area}_effective'] is True


@pytest.mark.parametrize('always_short', [False, True])
def test_correction_cannot_overwrite_eight_posts_with_two(workspace, always_short):
    class ShortRevisionWriter(Writer):
        def with_structured_output(self, schema, *, method):
            original = super().with_structured_output(schema, method=method)

            async def respond(messages):
                result = await original.ainvoke(messages)
                if schema.__name__ == 'ThreadDraft' and (len(self.drafts) == 2 or always_short and len(self.drafts) > 1):
                    result['posts'] = result['posts'][:2]
                    result['complete'] = False
                return result
            return RunnableLambda(respond)

    _, state = workspace
    writer = ShortRevisionWriter()
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([8, 9]), search_tool=search([])))
    assert len(result['thread_posts']) == 8
    assert result['critic_iteration'] == 1
    correction = writer.drafts[2]['revision_correction']
    assert correction['required_schema']['properties']['posts']['minItems'] == 5
    assert any(issue['field'] == 'posts' and '5' in issue['problem'] for issue in correction['issues'])
    if always_short:
        assert result['critic_loop_status'] == 'revision_error'
        assert 'Draft 1' in result['current_thread']
        assert len(writer.drafts) == 5
    else:
        assert result['critic_loop_status'] == 'target_met' and len(writer.drafts) == 3


def test_critic_main_paper_context_is_supplied_to_correcting_writer(workspace):
    class SourceUsingWriter(Writer):
        def with_structured_output(self, schema, *, method):
            original = super().with_structured_output(schema, method=method)

            async def respond(messages):
                result = await original.ainvoke(messages)
                if schema.__name__ == 'ThreadDraft' and len(self.drafts) > 1:
                    result['posts'][0]['chunk_ids'] = ['M1']
                return result
            return RunnableLambda(respond)

    _, state = workspace
    writer = SourceUsingWriter()
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([8, 9]), search_tool=search([])))
    assert result['critic_loop_status'] == 'target_met'
    assert result['critic_source_ids'] == ['M1']
    assert {chunk['chunk_id'] for chunk in writer.drafts[1]['evidence']} == {'M0', 'M1'}
    assert result['thread_posts'][0]['chunk_ids'] == ['M1']


@pytest.mark.parametrize('defect', ['unfinished', 'overlong'])
def test_initial_generation_repairs_fragments_or_length_without_slicing(workspace, defect):
    class RepairWriter(Writer):
        def with_structured_output(self, schema, *, method):
            if schema.__name__ == 'PostLengthRepair':
                def reject(_):
                    raise ValueError('Synthetic targeted repair failed; exercise bounded full-draft fallback.')
                return RunnableLambda(reject)
            original = super().with_structured_output(schema, method=method)

            async def respond(messages):
                result = await original.ainvoke(messages)
                if schema.__name__ == 'ThreadDraft' and len(self.drafts) == 1:
                    result['posts'][0]['text'] = 'The effect did not reach the significance' if defect == 'unfinished' else 'x' * 281
                return result
            return RunnableLambda(respond)

    _, state = workspace
    writer = RepairWriter()
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([9]), search_tool=search([])))
    assert result['draft_repair_attempts'] == 1 and len(writer.drafts) == 2
    assert result['critic_iteration'] == 0
    assert writer.drafts[1]['revision_correction']['writing_limits']['maximum_characters_per_post'] == 280
    assert result['thread_posts'][0]['text'] == 'Draft 2, point 0: evidence-supported test finding.'


def test_fragmented_revision_cannot_replace_readable_thread(workspace):
    class FragmentWriter(Writer):
        def with_structured_output(self, schema, *, method):
            original = super().with_structured_output(schema, method=method)

            async def respond(messages):
                result = await original.ainvoke(messages)
                if schema.__name__ == 'ThreadDraft' and len(self.drafts) > 1:
                    result['posts'][0]['text'] = 'The result was uncertain between P'
                return result
            return RunnableLambda(respond)

    _, state = workspace
    writer = FragmentWriter()
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=Critic([8]), search_tool=search([])))
    assert result['critic_loop_status'] == 'revision_error' and result['revision_tool_attempts'] == 4
    assert result['current_thread'].startswith('Draft 1, point 0:')
    assert 'terminal punctuation' in result['revision_error']
    assert writer.drafts[2]['revision_correction']['previous_output']['posts'][0]['text'].endswith('between P')


def test_critic_reported_fragment_blocks_high_average_acceptance(workspace):
    class SentenceCritic(Critic):
        def with_structured_output(self, schema, *, method):
            original = super().with_structured_output(schema, method=method)

            async def respond(messages):
                result = await original.ainvoke(messages)
                result['incomplete_posts'] = [2] if len(self.inputs) == 1 else []
                return result
            return RunnableLambda(respond)

    _, state = workspace
    writer = Writer()
    result = asyncio.run(AXA.run_axa(state, llm=writer, critic_llm=SentenceCritic([9]), search_tool=search([])))
    assert result['critic_iteration'] == 1 and len(writer.drafts) == 2
    assert writer.drafts[1]['critic_feedback']['incomplete_posts'] == [2]
    assert result['critic_loop_status'] == 'target_met'
