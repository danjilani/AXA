"""Preference memory requires explicit consent and survives independent runs."""

import asyncio
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from langchain_core.runnables import RunnableLambda
import pytest
pytestmark = pytest.mark.usefixtures('scripted_critic_audit')

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import AXA
from utils.preference_utils import (list_preferences, save_preference, change_preference,
    clear_preferences, infer_preferences, confirm_preferences, apply_preference_choices)
from revision_test_helpers import revision_response


@pytest.fixture
def memory_path():
    return AXA.DEFAULT_MEMORY_PATH


def proposal(**updates):
    return {'proposal_id': 'p1', 'category': 'tone', 'preference': 'Use simpler language.',
            'feedback_quote': 'Use simpler wording.', 'rationale': 'The human requested accessible wording.', **updates}


class Model:
    def __init__(self, inference=None):
        self.inference = inference
        self.inputs = []

    def with_structured_output(self, schema, *, method):
        async def respond(messages):
            data = json.loads(messages[1].content)
            self.inputs.append((schema.__name__, data))
            if schema.__name__ == 'PreferenceInference':
                return self.inference if self.inference is not None else {
                    'preferences': [{k: v for k, v in proposal().items() if k != 'proposal_id'}]}
            extra = revision_response(schema, data)
            if extra is not None:
                return extra
            if schema.__name__ == 'NextQuery':
                return {'query_text': 'mortality', 'reason': 'Find primary evidence.'}
            assert schema.__name__ == 'ThreadDraft'
            return {'posts': [{'text': 'The study measured mortality.' if not data.get('human_feedback') else
                                        'The study counted deaths.', 'chunk_ids': ['M0']}],
                    'complete': True, 'reason': 'Covered the synthetic evidence.'}
        return RunnableLambda(respond)


def input_answers(monkeypatch, answers):
    replies = iter(answers)
    monkeypatch.setattr('builtins.input', lambda _: next(replies))


def test_inference_never_writes_and_receives_only_feedback_and_approved_defaults(memory_path):
    model = Model()
    proposals = asyncio.run(infer_preferences('Use simpler wording.', [], model))
    assert proposals[0]['preference'] == 'Use simpler language.'
    assert proposals[0]['proposal_id']
    assert set(model.inputs[0][1]) == {'human_feedback', 'existing_preferences'}
    assert not memory_path.exists()


@pytest.mark.parametrize('answer', ['n', ''])
def test_skip_and_enter_do_not_save(memory_path, monkeypatch, answer):
    input_answers(monkeypatch, [answer])
    assert confirm_preferences([proposal()], memory_path)[0]['decision'] == 'declined'
    assert not memory_path.exists()


@pytest.mark.parametrize('error', [EOFError, KeyboardInterrupt])
def test_interruption_is_never_approval(memory_path, monkeypatch, error):
    def interrupted(_):
        raise error()
    monkeypatch.setattr('builtins.input', interrupted)
    assert confirm_preferences([proposal()], memory_path)[0]['decision'] == 'declined'
    assert not memory_path.exists()


def test_edit_still_requires_explicit_save(memory_path, monkeypatch):
    original = proposal()
    input_answers(monkeypatch, ['e', 'Use concise language.', 'n'])
    confirm_preferences([original], memory_path)
    assert not memory_path.exists()
    assert original == proposal()
    input_answers(monkeypatch, ['e', 'Use concise language.', 'y'])
    confirm_preferences([original], memory_path)
    assert list_preferences(memory_path)[0]['preference'] == 'Use concise language.'


def test_approved_save_is_idempotent_on_resume_and_deduplicates(memory_path, monkeypatch):
    input_answers(monkeypatch, ['y'])
    confirm_preferences([proposal()], memory_path)
    def unexpected(_):
        raise AssertionError('Completed preference save must not request consent again.')
    monkeypatch.setattr('builtins.input', unexpected)
    assert confirm_preferences([proposal()], memory_path)[0]['decision'] == 'already_saved'
    duplicate = proposal(proposal_id='p2', preference='  USE simpler language.  ')
    assert confirm_preferences([duplicate], memory_path)[0]['id'] == 'p1'
    assert len(list_preferences(memory_path)) == 1


def test_browser_choices_require_explicit_save_and_keep_trusted_metadata(memory_path):
    proposals = [proposal(), proposal(proposal_id='p2', category='structure', preference='End with a takeaway.')]
    assert all(d['decision'] == 'declined' for d in apply_preference_choices(proposals, [], memory_path))
    assert not memory_path.exists()
    choices = [{'proposal_id': 'p1', 'action': 'save', 'preference': 'Explain jargon in plain language.'}]
    decisions = apply_preference_choices(proposals, choices, memory_path)
    assert [d['decision'] for d in decisions] == ['saved', 'declined']
    saved = list_preferences(memory_path)
    assert len(saved) == 1 and saved[0]['preference'] == 'Explain jargon in plain language.'
    assert saved[0]['feedback_quote'] == proposal()['feedback_quote']
    assert apply_preference_choices(proposals, choices, memory_path)[0]['decision'] == 'already_saved'
    assert len(list_preferences(memory_path)) == 1


@pytest.mark.parametrize('bad', [
    {'proposal_id': 'invented', 'action': 'save'},
    {'proposal_id': 'p2', 'action': 'save', 'category': 'tone'},
    {'proposal_id': 'p2', 'action': 'yes'},
    {'proposal_id': 'p2', 'action': 'save', 'preference': ' '},
    {'proposal_id': 'p2', 'action': 'save', 'preference': 'x' * 301},
    {'proposal_id': 'p1', 'action': 'save'},
])
def test_browser_validates_all_choices_before_any_write(memory_path, bad):
    proposals = [proposal(), proposal(proposal_id='p2')]
    with pytest.raises(ValueError):
        apply_preference_choices(proposals, [{'proposal_id': 'p1', 'action': 'save'}, bad], memory_path)
    assert not memory_path.exists()


def test_async_browser_memory_consent_is_used_in_real_graph(memory_path, monkeypatch):
    initial = initial_state(memory_path, monkeypatch)
    monkeypatch.setattr('builtins.input', lambda *args: pytest.fail('Browser memory attempted terminal consent'))
    reviews = []
    async def review(state):
        reviews.append(state)
        if len(reviews) == 1:
            return {'review_decision': 'revise', 'human_feedback': 'Use simpler wording.'}
        return {'review_decision': 'approve', 'human_approved': True, 'stop_reason': 'human_approved'}
    async def approve(state):
        assert state['human_revision_status'] == 'verified' and state['human_approved']
        assert not memory_path.exists()  # Inference never saves automatically.
        choices = [{'proposal_id': state['preference_proposals'][0]['proposal_id'], 'action': 'save',
                    'preference': 'Use accessible language.'}]
        return {'preference_decisions': apply_preference_choices(state['preference_proposals'], choices, memory_path),
                'preference_memory_status': 'saved'}
    result = asyncio.run(AXA.run_axa(initial, llm=Model(), search_tool=search(), review=True,
                        critic_enabled=False, review_handler=review, preference_handler=approve))
    assert result['preference_memory_status'] == 'saved'
    assert list_preferences(memory_path)[0]['preference'] == 'Use accessible language.'
    next_model = Model()
    next_run = asyncio.run(AXA.run_axa(deepcopy(initial), llm=next_model, search_tool=search(),
                          thread_id='browser-memory-next', critic_enabled=False))
    assert next_run['writing_preferences'][0]['preference'] == 'Use accessible language.'


def test_browser_memory_approval_resumes_without_inference_or_implicit_save(memory_path, monkeypatch):
    initial = initial_state(memory_path, monkeypatch)
    monkeypatch.setattr('builtins.input', lambda *args: pytest.fail('Browser resume attempted terminal input'))
    async def scenario():
        reached = asyncio.Event()
        proposed_ids = []
        async def review(state):
            return ({'review_decision': 'revise', 'human_feedback': 'Use simpler wording.'}
                    if not state.get('revision_count') else
                    {'review_decision': 'approve', 'human_approved': True})
        async def wait_for_consent(state):
            proposed_ids.extend(p['proposal_id'] for p in state['preference_proposals'])
            reached.set()
            await asyncio.Event().wait()
        task = asyncio.create_task(AXA.run_axa(initial, llm=Model(), search_tool=search(),
            review=True, critic_enabled=False, review_handler=review,
            preference_handler=wait_for_consent, thread_id='browser-pending-memory'))
        await asyncio.wait_for(reached.wait(), timeout=10)
        assert not memory_path.exists()
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
        async def decline(state):
            assert proposed_ids == [p['proposal_id'] for p in state['preference_proposals']]
            assert not memory_path.exists()
            return {'preference_decisions': apply_preference_choices(state['preference_proposals'], [], memory_path),
                    'preference_memory_status': 'declined'}
        resumed_model = Model()
        result = await AXA.run_axa(None, llm=resumed_model, critic_enabled=False,
            preference_handler=decline, thread_id='browser-pending-memory')
        assert result['human_approved'] and result['preference_memory_status'] == 'declined'
        assert not resumed_model.inputs and not memory_path.exists()
    asyncio.run(scenario())


def test_correction_deletion_and_clear_affect_future_reads(memory_path):
    save_preference(memory_path, proposal())
    change_preference(memory_path, 'p1', 'Explain technical terms.')
    assert list_preferences(memory_path)[0]['preference'] == 'Explain technical terms.'
    change_preference(memory_path, 'p1')
    assert list_preferences(memory_path) == []
    save_preference(memory_path, proposal())
    clear_preferences(memory_path)
    assert list_preferences(memory_path) == []


def test_invalid_inferred_quote_is_rejected_without_memory_write(memory_path):
    invalid = {k: v for k, v in proposal(feedback_quote='Something the human never said.').items() if k != 'proposal_id'}
    with pytest.raises(ValueError, match='actual human feedback'):
        asyncio.run(infer_preferences('Use simpler wording.', [], Model({'preferences': [invalid]})))
    assert not memory_path.exists()


def test_case_specific_feedback_can_produce_no_preferences(memory_path):
    assert asyncio.run(infer_preferences('Correct the primary endpoint.', [], Model({'preferences': []}))) == []
    assert not memory_path.exists()


def test_existing_preferences_are_not_proposed_again(memory_path):
    save_preference(memory_path, proposal())
    assert asyncio.run(infer_preferences('Use simpler wording.', list_preferences(memory_path), Model())) == []


def test_post_specific_suggestion_is_repaired_before_consent(memory_path):
    class RepairingModel(Model):
        def with_structured_output(self, schema, *, method):
            async def respond(messages):
                data = json.loads(messages[1].content)
                self.inputs.append((schema.__name__, data))
                item = {k: v for k, v in proposal().items() if k != 'proposal_id'}
                item['feedback_quote'] = 'Expand post 5.'
                if len(self.inputs) == 1:
                    item['preference'] = 'Expand post 5 in future threads.'
                else:
                    assert 'particular post number' in data['validation_correction']['error']
                    item['preference'] = 'Explain important findings in more depth.'
                return {'preferences': [item]}
            return RunnableLambda(respond)
    model = RepairingModel()
    result = asyncio.run(infer_preferences('Expand post 5.', [], model))
    assert len(model.inputs) == 2
    assert result[0]['preference'] == 'Explain important findings in more depth.'
    assert not memory_path.exists()


def test_repeated_case_specific_suggestions_are_rejected_after_three_retries(memory_path):
    item = {k: v for k, v in proposal(preference='Expand post 5.', feedback_quote='Expand post 5.').items()
            if k != 'proposal_id'}
    model = Model({'preferences': [item]})
    with pytest.raises(ValueError, match='after 4 attempts'):
        asyncio.run(infer_preferences('Expand post 5.', [], model))
    assert len(model.inputs) == 4
    assert not memory_path.exists()


def initial_state(memory_path, monkeypatch):
    monkeypatch.setattr(AXA, 'DEFAULT_CHECKPOINT_PATH', memory_path.parent / 'checkpoints.db')
    path = memory_path.parent / 'paper' / 'main.txt'
    path.parent.mkdir(exist_ok=True)
    path.write_text('The study measured mortality, counting deaths.', encoding='utf-8')
    return dict(fps=[path], chunks=[], retrieved_chunks=[], chunk_size=1000, overlap=200,
                startidx={'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0}, max_iterations=1,
                min_posts=1, target_posts=1, max_critic_iterations=0)


def search():
    return RunnableLambda(lambda _: [{'type': 'text', 'text': '{"chunk_id":"M0"}'}])


def test_approved_preferences_are_used_on_a_separate_new_run(memory_path, monkeypatch):
    initial = initial_state(memory_path, monkeypatch)
    input_answers(monkeypatch, ['n', 'Use simpler wording.', 'y', 'y'])
    first_model = Model()
    first = asyncio.run(AXA.run_axa(deepcopy(initial), llm=first_model, search_tool=search(),
                       review=True, critic_enabled=False, thread_id='memory-first'))
    assert first['preference_memory_status'] == 'saved' and first['human_approved']
    assert len(list_preferences(memory_path)) == 1
    second_model = Model()
    second = asyncio.run(AXA.run_axa(deepcopy(initial), llm=second_model, search_tool=search(),
                        critic_enabled=False, thread_id='memory-second'))
    writer_input = next(data for name, data in second_model.inputs if name == 'ThreadDraft')
    assert writer_input['approved_writing_preferences'] == [
        {'category': 'tone', 'preference': 'Use simpler language.'}]
    assert second['writing_preferences'][0]['preference'] == 'Use simpler language.'
    assert not any(name == 'PreferenceInference' for name, _ in second_model.inputs)
    # A completed checkpoint returns without repeating inference, input, or writes.
    resumed_model = Model()
    asyncio.run(AXA.run_axa(None, llm=resumed_model, critic_enabled=False, thread_id='memory-first'))
    assert not resumed_model.inputs and len(list_preferences(memory_path)) == 1
    preference_id = list_preferences(memory_path)[0]['id']
    change_preference(memory_path, preference_id, 'Explain technical terms.')
    corrected = asyncio.run(AXA.run_axa(deepcopy(initial), llm=Model(), search_tool=search(),
                            critic_enabled=False, thread_id='memory-corrected'))
    assert corrected['writing_preferences'][0]['preference'] == 'Explain technical terms.'
    clear_preferences(memory_path)
    cleared = asyncio.run(AXA.run_axa(deepcopy(initial), llm=Model(), search_tool=search(),
                          critic_enabled=False, thread_id='memory-cleared'))
    assert not cleared['writing_preferences']


def test_declined_preferences_do_not_change_approved_thread(memory_path, monkeypatch):
    initial = initial_state(memory_path, monkeypatch)
    input_answers(monkeypatch, ['n', 'Use simpler wording.', 'y', 'n'])
    result = asyncio.run(AXA.run_axa(initial, llm=Model(), search_tool=search(), review=True, critic_enabled=False))
    assert result['preference_memory_status'] == 'declined'
    assert result['current_thread'] == 'The study counted deaths.'
    assert result['human_approved'] and not memory_path.exists()


def test_no_memory_disables_loading_inference_and_saving(memory_path, monkeypatch):
    save_preference(memory_path, proposal())
    initial = initial_state(memory_path, monkeypatch)
    input_answers(monkeypatch, ['n', 'Use simpler wording.', 'y'])
    model = Model()
    result = asyncio.run(AXA.run_axa(initial, llm=model, search_tool=search(), review=True,
                         critic_enabled=False, memory_enabled=False))
    assert result['preference_memory_status'] == 'disabled'
    assert not result['writing_preferences']
    assert not any(name == 'PreferenceInference' for name, _ in model.inputs)
    assert all(not data['approved_writing_preferences'] for name, data in model.inputs if name == 'ThreadDraft')
    assert len(list_preferences(memory_path)) == 1


@pytest.mark.parametrize('verified', [False, True])
def test_no_inference_from_failed_or_unaccepted_revisions(memory_path, verified):
    model = Model()
    state = {'human_approved': not verified, 'human_revision_status': 'verified' if verified else 'failed',
             'human_feedback': 'Use simpler wording.', 'current_thread': 'Draft.',
             'human_revision_verification': {'thread_sha256': hashlib.sha256(b'Draft.').hexdigest()}}
    result = asyncio.run(AXA.propose_preference_memory(state,
                        SimpleNamespace(context=AXA.AXAContext(llm=model)), {}))
    assert result['preference_memory_status'] == 'not_eligible'
    assert not model.inputs and not memory_path.exists()


def test_corrupt_memory_does_not_destroy_generation(memory_path, monkeypatch):
    memory_path.write_text('Not a sqlite database.', encoding='utf-8')
    initial = initial_state(memory_path, monkeypatch)
    result = asyncio.run(AXA.run_axa(initial, llm=Model(), search_tool=search(), critic_enabled=False))
    assert result['current_thread']
    assert result['preference_memory_error']
    assert not result['writing_preferences']


def test_invalid_inference_preserves_approved_thread_without_prompting_to_save(memory_path, monkeypatch):
    initial = initial_state(memory_path, monkeypatch)
    input_answers(monkeypatch, ['n', 'Use simpler wording.', 'y'])
    invalid = {k: v for k, v in proposal(feedback_quote='Never said.').items() if k != 'proposal_id'}
    result = asyncio.run(AXA.run_axa(initial, llm=Model({'preferences': [invalid]}),
                         search_tool=search(), review=True, critic_enabled=False))
    assert result['human_approved']
    assert result['preference_memory_status'] == 'error'
    assert result['current_thread'] == 'The study counted deaths.'
    assert not memory_path.exists()


def test_storage_failure_does_not_undo_thread_approval(memory_path, monkeypatch):
    import utils.preference_utils as memory
    def unavailable(*args):
        raise PermissionError('Memory store unavailable')
    monkeypatch.setattr(memory, 'save_preference', unavailable)
    initial = initial_state(memory_path, monkeypatch)
    input_answers(monkeypatch, ['n', 'Use simpler wording.', 'y', 'y'])
    result = asyncio.run(AXA.run_axa(initial, llm=Model(), search_tool=search(), review=True, critic_enabled=False))
    assert result['human_approved'] and result['preference_memory_status'] == 'error'
    assert result['current_thread'] == 'The study counted deaths.'
    assert not memory_path.exists()
