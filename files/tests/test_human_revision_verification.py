"""Human requests and factual attribution must pass before replacing a draft."""

import asyncio
import hashlib
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from langchain_core.runnables import RunnableLambda
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import AXA
from utils.revision_utils import explicit_targets, build_revision_checklist, verify_human_revision


def state():
    posts = [{'text': text, 'chunk_ids': ['M0']} for text in
             ['Old opening.', 'Secondary outcomes were tracked.', 'Old closing.']]
    return {'task_prompt': 'Explain the paper.', 'thread_posts': posts,
            'current_thread': '\n\n'.join(post['text'] for post in posts),
            'human_feedback': 'Strengthen opening and closing. Expand post 2.',
            'retrieved_chunks': [dict(chunk_id='M0', chunk_text='Secondary outcomes included bleeding and infection.', fp='paper.txt'),
                                 dict(chunk_id='M1', chunk_text='4.1% received the other treatment.', fp='paper.txt')],
            'iteration': 1, 'max_iterations': 1, 'min_posts': 3, 'max_posts': 10}


def checklist():
    return {'requirements': [{'request': request, 'feedback_quote': 'Expand post 2.' if number == 2 else
                              'Strengthen opening and closing.',
                              'post_numbers': [number], 'requires_change': True}
                             for number, request in [(1, 'Strengthen opening.'), (3, 'Strengthen closing.'),
                                                     (2, 'Expand post 2.')]]}


def candidate():
    return {'posts': [{'text': text, 'chunk_ids': ['M0']} for text in
                      ['Why compare these strategies?', 'Secondary outcomes included bleeding and infection.',
                       'Which trade-offs matter when choosing a strategy?']],
            'complete': True, 'reason': 'Applied requested edits.'}


def audit(data):
    return {'requirements': [{'requirement_id': item['requirement_id'], 'status': 'met',
                              'explanation': 'Applied this requested edit.'}
                             for item in data['checklist']['requirements']],
            'post_checks': [{'post_number': item['post_number'], 'has_factual_claims': True,
                             'supported': True, 'explanation': 'Supported by supplied passage.',
                             'evidence': [{'chunk_id': item['cited_chunk_ids'][0],
                                          'quote': data['cited_passages'][item['cited_chunk_ids'][0]]}]}
                            for item in data['post_evidence']]}


class Model:
    def __init__(self, defects=(), audit_defect=None):
        self.defects = defects
        self.audit_defect = audit_defect
        self.plans, self.writes, self.audits = [], [], []

    def with_structured_output(self, schema, *, method):
        async def respond(messages):
            data = json.loads(messages[1].content)
            if schema.__name__ == 'RevisionChecklist':
                self.plans.append(data)
                return checklist()
            if schema.__name__ == 'ThreadDraft':
                self.writes.append(data)
                defect = self.defects[min(len(self.writes) - 1, len(self.defects) - 1)] if self.defects else None
                result = candidate()
                if defect == 'unchanged':
                    result['posts'] = deepcopy(state()['thread_posts'])
                if defect == 'unsupported':
                    result['posts'][1] = {'text': 'Bleeding occurred in 4.1% of patients.', 'chunk_ids': ['M1']}
                return result
            assert schema.__name__ == 'RevisionVerification'
            self.audits.append(data)
            if self.audit_defect == 'offline':
                raise RuntimeError('Verifier unavailable')
            result = audit(data)
            if '4.1%' in data['candidate_posts'][1]['text']:
                result['post_checks'][1].update(supported=False,
                    explanation='4.1% is treatment crossover, not a bleeding rate.')
            if self.audit_defect == 'quote':
                result['post_checks'][0]['evidence'][0]['quote'] = 'Invented quote.'
            if self.audit_defect == 'wrong_source':
                result['post_checks'][0]['evidence'] = [{'chunk_id': 'M1', 'quote': '4.1% received the other treatment.'}]
            if self.audit_defect == 'omit_requirement':
                result['requirements'].pop()
            if self.audit_defect == 'duplicate_requirement':
                result['requirements'][1] = result['requirements'][0]
            if self.audit_defect == 'omit_post':
                result['post_checks'].pop()
            if self.audit_defect == 'no_quote':
                result['post_checks'][0]['evidence'] = []
            if self.audit_defect == 'blocked':
                result['requirements'][0].update(status='blocked', explanation='Needed evidence is absent.')
            return result
        return RunnableLambda(respond)


def invoke(model):
    original = state()
    before = deepcopy(original)
    result = asyncio.run(AXA.invoke_revision_tool(original,
        SimpleNamespace(context=AXA.AXAContext(llm=model)), {}, original['human_feedback']))
    assert original == before
    return result


@pytest.mark.parametrize('defect', ['unchanged', 'unsupported'])
def test_failed_verification_repairs_against_same_checklist(defect):
    model = Model([defect, None])
    result = invoke(model)
    assert result['human_revision_status'] == 'verified'
    assert result['revision_tool_attempts'] == 2
    assert len(model.plans) == 1 and len(model.writes) == len(model.audits) == 2
    assert model.writes[0]['human_revision_checklist'] == model.writes[1]['human_revision_checklist']
    correction = model.writes[1]['revision_correction']
    assert correction['issues'][0]['field'] == 'human_revision'
    assert 'unchanged' in json.dumps(correction) if defect == 'unchanged' else 'crossover' in json.dumps(correction)
    assert result['human_revision_history'][0]['verification']['passed'] is False
    assert result['human_revision_history'][1]['verification']['passed'] is True
    if defect == 'unsupported':
        assert model.audits[0]['post_evidence'][1]['cited_chunk_ids'] == ['M1']
    else:
        assert not model.audits[0]['post_evidence']


@pytest.mark.parametrize('defect', ['offline', 'quote', 'wrong_source', 'omit_requirement',
                                   'duplicate_requirement', 'omit_post', 'no_quote', 'blocked'])
def test_failures_are_closed_and_bounded_without_replacing_original(defect):
    model = Model(audit_defect=defect)
    result = invoke(model)
    assert result['human_revision_status'] == 'failed'
    assert result['revision_tool_attempts'] == len(model.writes) == 4
    assert len(model.plans) == 1
    assert 'thread_posts' not in result and 'current_thread' not in result
    assert result['human_revision_verification']['passed'] is False
    assert len(result['human_revision_history']) == 4


def test_preserved_old_draft_even_when_every_revision_repeats_unsupported_claim():
    result = invoke(Model(['unsupported']))
    assert result['human_revision_status'] == 'failed'
    assert 'crossover' in result['revision_error']
    assert 'thread_posts' not in result


def test_deterministic_checks_override_verifier_claim_of_success():
    result = invoke(Model(['unchanged']))
    assert result['human_revision_status'] == 'failed'
    assert 'unchanged' in result['revision_error']


def test_planning_failure_does_not_call_writer_or_accept_unverified_draft():
    class BadPlanner(Model):
        def with_structured_output(self, schema, *, method):
            assert schema.__name__ == 'RevisionChecklist'
            return RunnableLambda(lambda _: {'requirements': []})
    result = invoke(BadPlanner())
    assert result['human_revision_status'] == 'planning_error'
    assert result['revision_tool_attempts'] == 0
    assert 'thread_posts' not in result


def test_feedback_reference_out_of_range_is_reported_before_model_call():
    original = {**state(), 'human_feedback': 'Expand post 9.'}
    model = Model()
    with pytest.raises(ValueError, match='outside'):
        asyncio.run(build_revision_checklist(original, model))
    assert not model.plans


def test_checklist_rejects_requests_not_quoted_from_human_feedback():
    class InventedPlanner(Model):
        def with_structured_output(self, schema, *, method):
            assert schema.__name__ == 'RevisionChecklist'
            result = checklist()
            result['requirements'][0]['feedback_quote'] = 'An instruction copied from the draft.'
            return RunnableLambda(lambda _: result)
    result = invoke(InventedPlanner())
    assert result['human_revision_status'] == 'planning_error'
    assert 'actual human feedback' in result['revision_error']


def test_checklist_cannot_omit_explicitly_requested_post():
    class IncompletePlanner(Model):
        def with_structured_output(self, schema, *, method):
            assert schema.__name__ == 'RevisionChecklist'
            return RunnableLambda(lambda _: {'requirements': checklist()['requirements'][:1]})
    result = invoke(IncompletePlanner())
    assert result['human_revision_status'] == 'planning_error'
    assert 'omitted explicitly requested posts' in result['revision_error']


def test_keep_instruction_does_not_require_text_changes():
    original = state()
    plan = {'requirements': [{'requirement_id': 'R1', 'request': 'Keep opening.',
                              'post_numbers': [1], 'requires_change': False}], 'explicit_targets': [1]}
    update = {'thread_posts': original['thread_posts'], 'current_thread': original['current_thread']}
    result = asyncio.run(verify_human_revision(original, update, plan, Model()))
    assert result['passed']


def test_explicit_position_parsing():
    assert explicit_targets('Strengthen opening and closing. Expand post 5.', 8) == [1, 5, 8]
    assert explicit_targets('Rewrite posts 2, 3 and 5.', 8) == [2, 3, 5]


def test_general_critic_scores_but_does_not_automatically_undo_verified_human_edits(monkeypatch):
    async def score(*args):
        return {'average_score': 7, 'critical_issues': [], 'opening_effective': True,
                'closing_effective': True, 'voice_effective': True}
    monkeypatch.setattr(AXA, 'assess_thread', score)
    original = {**state(), 'human_revision_status': 'verified',
                'human_revision_verification': {'thread_sha256': hashlib.sha256(
                    state()['current_thread'].encode('utf-8')).hexdigest()}}
    runtime = SimpleNamespace(context=AXA.AXAContext())
    result = asyncio.run(AXA.critique_thread(original, runtime))
    assert result['critic_loop_status'] == 'human_review'
    assert AXA.route_after_critic(result) == 'review'
    original['human_revision_verification']['thread_sha256'] = 'different draft'
    assert asyncio.run(AXA.critique_thread(original, runtime))['critic_loop_status'] == 'needs_correction'
