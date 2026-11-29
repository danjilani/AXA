"""Regressions for numeric misattribution, anchored auditing and targeted repair."""
import asyncio
from copy import deepcopy
import json

from langchain_core.runnables import RunnableLambda
import pytest

import AXA
from utils.critic_utils import critic_schema_for_evidence
from utils.factuality_utils import audit_thread, validate_audit, apply_factuality_caps
from utils.length_repair_utils import repair_overlong_posts
from utils.comparison_utils import grade_thread, score_average, CRITERIA


def check(claim, quote, verdict='contradicted', severity='major', ids=None):
    return {'claim': claim, 'source_quote': quote, 'chunk_ids': ids or ['P1'],
            'verdict': verdict, 'severity': severity, 'affected_criterion': 'results_relevance',
            'explanation': 'The source result differs from the post.'}


def audit(claims):
    return {'posts': [{'post_number': 1, 'claims': claims, 'no_factual_claims_reason': ''}]}


@pytest.mark.parametrize('claim,quote', [
    ('Hypoxemia occurred in 99% vs. 97%.', 'Hypoxemia occurred in 9.1% vs. 18.5%.'),
    ('The trial enrolled 175 patients.', 'After enrollment of 175 patients an interim analysis occurred; 401 patients enrolled overall.'),
    ('No adverse effects were reported.', 'Musculoskeletal adverse events occurred in 18.5% vs. 11.5%.'),
])
def test_contradicted_numeric_or_harm_claims_cap_science_scores(claim, quote):
    verified = validate_audit(audit([check(claim, quote)]), [{'text': claim}],
                             [{'chunk_id': 'P1', 'chunk_text': quote}])
    raw = {name: {'score': 8, 'reason': 'Fluent writing.', 'chunk_ids': []} for name in CRITERIA}
    raw['evidence_limitations'] = 'Excerpts only.'
    capped, changes = apply_factuality_caps(raw, verified)
    assert capped['results_relevance']['score'] == capped['paper_methodology']['score'] == 2
    assert capped['clarity']['score'] == 8
    assert score_average(capped) == 5.6
    assert verified['major_contradictions'] == 1 and len(changes) == 2
    assert raw['results_relevance']['score'] == 8


@pytest.mark.parametrize('problem', ['invented_quote', 'invented_id', 'missing_numeric_claim', 'invented_claim'])
def test_audit_cannot_pass_with_unanchored_or_missing_checks(problem):
    claim = 'Mortality was 10%.'
    quote = 'Mortality was 10%.'
    report = audit([check(claim, quote, verdict='supported')])
    if problem == 'invented_quote':
        report['posts'][0]['claims'][0]['source_quote'] = 'An invented quotation.'
    elif problem == 'invented_id':
        report['posts'][0]['claims'][0]['chunk_ids'] = ['P999']
    elif problem == 'missing_numeric_claim':
        report['posts'][0]['claims'] = []
        report['posts'][0]['no_factual_claims_reason'] = 'No claims.'
    else:
        report['posts'][0]['claims'][0]['claim'] = 'Mortality was 20%.'
    with pytest.raises(ValueError):
        validate_audit(report, [{'text': claim}], [{'chunk_id': 'P1', 'chunk_text': quote}])


def test_unsupported_number_cannot_be_marked_supported():
    result = validate_audit(audit([check('Risk was 99%.', 'Risk was 9.1%.', verdict='supported')]),
        [{'text': 'Risk was 99%.'}], [{'chunk_id': 'P1', 'chunk_text': 'Risk was 9.1%.'}])
    assert result['unsupported_claims'] == 1


def test_batched_audit_covers_long_reference_without_resetting_post_numbers():
    seen = []
    class Model:
        def with_structured_output(self, *args, **kwargs):
            async def respond(messages):
                data = json.loads(messages[1].content)
                seen.append([p['post_number'] for p in data['posts']])
                return {'posts': [{'post_number': p['post_number'], 'claims': [],
                                   'no_factual_claims_reason': 'Rhetorical question.'} for p in data['posts']]}
            return RunnableLambda(respond)
    result = asyncio.run(audit_thread([{'text': 'Why does it matter?'}] * 8, [], Model()))
    assert seen == [[1, 2, 3], [4, 5, 6], [7, 8]]
    assert len(result['posts']) == 8


def test_critic_schema_restricts_citations_and_post_positions():
    schema = critic_schema_for_evidence({'M12', 'S8'}, [1, 2]).model_json_schema()
    criterion = schema['$defs']['CriterionScore']
    assert criterion['properties']['chunk_ids']['items']['enum'] == ['M12', 'S8']
    assert schema['properties']['incomplete_posts']['items']['enum'] == [1, 2]


def test_targeted_length_repair_preserves_other_posts_numbers_and_citations():
    original = {'posts': [{'text': 'The trial measured mortality.', 'chunk_ids': ['M0']},
                         {'text': ('Important context. ' * 17) + 'Mortality was 10%.', 'chunk_ids': ['M0']}],
                'complete': True, 'reason': 'Covered.'}
    before = deepcopy(original)
    calls = []
    class Model:
        def with_structured_output(self, schema, **kwargs):
            assert schema.__name__ == 'PostLengthRepair'
            async def respond(messages):
                calls.append(json.loads(messages[1].content))
                return {'text': 'Mortality was 10% in this trial.'}
            return RunnableLambda(respond)
    repaired = asyncio.run(repair_overlong_posts(original, [], Model()))
    assert len(calls) == 1 and calls[0]['post_number'] == 2
    assert 'evidence' not in calls[0]  # No new paper summary during copy editing.
    assert calls[0]['protected_numeric_values'] == ['10']
    assert calls[0]['target_body_characters'] <= 200
    assert repaired['posts'][0] == before['posts'][0]
    assert repaired['posts'][1]['chunk_ids'] == ['M0']
    assert original == before


def test_length_repair_cannot_change_numbers():
    class Model:
        def with_structured_output(self, *args, **kwargs):
            return RunnableLambda(lambda _: {'text': 'Mortality was 20%.'})
    with pytest.raises(ValueError, match='numeric claims'):
        asyncio.run(repair_overlong_posts({'posts': [{'text': 'Context. ' * 35 + 'Mortality was 10%.',
                                                       'chunk_ids': ['M0']}]}, [], Model()))


def test_real_generate_draft_repairs_numbering_overflow_without_regenerating_thread():
    calls = []
    class Model:
        def with_structured_output(self, schema, **kwargs):
            async def respond(messages):
                calls.append(schema.__name__)
                if schema.__name__ == 'PostLengthRepair':
                    return {'text': 'The primary outcome was mortality.'}
                # Simulate provider-side structured parsing, not just a raw dict.
                return schema.model_validate({'posts': [{'text': 'The study measured mortality. ' * 10 + 'Complete.',
                                                         'chunk_ids': ['M0']}],
                                              'complete': True, 'reason': 'Covered.'})
            return RunnableLambda(respond)
    state = {'retrieved_chunks': [{'chunk_id': 'M0', 'chunk_text': 'The study measured mortality.', 'fp': 'paper.txt'}],
             'task_prompt': 'Explain.', 'current_thread': '', 'thread_posts': [], 'human_feedback': None,
             'min_posts': 1, 'max_posts': 10, 'iteration': 1, 'max_iterations': 1}
    result = asyncio.run(AXA.generate_draft(state, Model()))
    assert calls == ['ThreadDraft', 'PostLengthRepair']
    assert result['complete'] and result['thread_posts'][0]['text'] == 'The primary outcome was mortality.'


def test_grading_uses_fact_audit_before_scoring_and_retains_uncapped_ratings(monkeypatch):
    # This test isolates the existing sentence audit and grading contract.
    # Typed extraction and its grading caps have real integration tests separately.
    import utils.comparison_utils as comparison_utils
    async def sentence_only(posts, passages, model):
        return await audit_thread(posts, passages, model, verify_results=False)
    monkeypatch.setattr(comparison_utils, 'audit_thread', sentence_only)
    claim = 'Hypoxemia occurred in 99% vs. 97%.'
    quote = 'Hypoxemia occurred in 9.1% vs. 18.5%.'
    calls = []
    class Judge:
        def with_structured_output(self, schema, **kwargs):
            async def respond(messages):
                calls.append(schema.__name__)
                if schema.__name__ == 'FactualityAudit':
                    item = check(claim, quote)
                    del item['source_quote'], item['chunk_ids'], item['claim']
                    item['sentence_ids'] = [json.loads(messages[1].content)['source_sentences'][0]['sentence_id']]
                    return audit([item])
                assert json.loads(messages[1].content)['claim_verification']['major_contradictions'] == 1
                return {**{name: {'score': 8, 'reason': 'Synthetic rating.', 'chunk_ids': ['P1']}
                           for name in CRITERIA}, 'evidence_limitations': 'Excerpts only.'}
            return RunnableLambda(respond)
    result = asyncio.run(grade_thread([{'text': claim}],
        {'passages': [{'chunk_id': 'P1', 'chunk_text': quote}]}, Judge()))
    assert calls == ['FactualityAudit', 'ThreadScore']
    assert result['results_relevance']['score'] == 2
    assert result['uncapped_scores']['results_relevance']['score'] == 8
    assert score_average(result) == 5.6
