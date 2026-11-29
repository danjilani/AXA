"""Real verification code plus a real graph loop; all model answers are scripted."""
import asyncio
from copy import deepcopy
import json

import pytest
from langchain_core.runnables import RunnableLambda

import AXA
from utils.critic_utils import CRITERIA
from utils.factuality_utils import (audit_thread, source_sentences, resolve_audit,
                                    selection_schema, validate_audit, suggested_sentences)


def response(claim, sentence_ids, verdict='supported'):
    return {'posts': [{'post_number': 1, 'no_factual_claims_reason': '', 'claims': [{
        'sentence_ids': sentence_ids, 'verdict': verdict, 'severity': 'major',
        'affected_criterion': 'results_relevance', 'explanation': 'Compare the actual primary rates.'}]}]}


def test_sentence_selection_recovers_original_pdf_text_without_requoting():
    text = ('RESULTS\nHypoxemia occurred in 9.1% vs. 18.5% (95% confidence inter-\nval).\n'
            'The sample was 1301 patients.')
    passages = [{'chunk_id': 'P1', 'chunk_text': text}]
    catalog = source_sentences(passages)
    assert len(catalog) == 2  # vs. is not treated as a sentence boundary.
    for sentence in catalog:
        assert sentence['text'] == text[sentence['start']:sentence['end']]
    claim = 'Hypoxemia occurred in 9.1% vs. 18.5%.'
    resolved = resolve_audit(response(claim, [catalog[0]['sentence_id']]),
                             [{'text': claim}], passages, catalog)
    check = resolved['posts'][0]['claims'][0]
    assert check['source_quote'] == catalog[0]['text']
    assert 'inter-\nval' in check['source_quote']
    assert check['chunk_ids'] == ['P1']
    assert resolved['verification_version'] == '3-post-and-sentence-selection'


def test_multiple_source_selections_preserve_separate_exact_offsets():
    passages = [{'chunk_id': 'M8', 'chunk_text': 'Enrollment was 1301 patients. Hypoxemia was 9.1%.'}]
    catalog = source_sentences(passages)
    claim = 'Enrollment was 1301 patients; hypoxemia was 9.1%.'
    result = resolve_audit(response(claim, [s['sentence_id'] for s in catalog]),
                           [{'text': claim}], passages, catalog)
    item = result['posts'][0]['claims'][0]
    assert len(item['source_quotes']) == 2 and '\n[...]\n' in item['source_quote']
    assert item['verdict'] == 'supported'
    bad = deepcopy(result)
    bad['posts'][0]['claims'][0]['source_quotes'][0]['text'] = 'An invented quotation.'
    with pytest.raises(ValueError, match='original sentence'):
        validate_audit({'posts': bad['posts']}, [{'text': claim}], passages)


def test_output_schema_does_not_ask_model_for_quotes_or_chunk_ids():
    catalog = source_sentences([{'chunk_id': 'M0', 'chunk_text': 'Results were measured.'}])
    schema = selection_schema(catalog, [1]).model_json_schema()
    claim = schema['$defs']['SentenceClaimCheck']['properties']
    assert 'source_quote' not in claim and 'chunk_ids' not in claim and 'claim' not in claim
    assert claim['sentence_ids']['items']['const'] == 'M0.S1'
    with pytest.raises(ValueError, match='unavailable sentence'):
        resolve_audit(response('A claim.', ['M999.S1']), [{'text': 'A claim.'}], [], catalog)


def test_results_reading_hint_does_not_stop_at_endpoint_definition():
    sentences = source_sentences([{'chunk_id': 'M0', 'chunk_text':
        'The primary outcome was hypoxemia during intubation with oxygen saturation below 85%. '
        'Hypoxemia occurred in 9.1% of one group versus 18.5% in the other group.'}])
    ranked = suggested_sentences('The primary outcome was hypoxemia during intubation: 99% versus 97%.', sentences)
    assert ranked[0] == sentences[1]['sentence_id']


def test_post_number_resolves_original_wording_without_auditor_copying_it():
    original = 'While the primary outcome was clear, the secondary outcomes need interpretation.'
    passages = [{'chunk_id': 'P1', 'chunk_text': 'The primary outcome was prespecified.'}]
    selected = response('This argument is no longer sent to the model.', ['P1.S1'], 'insufficient_evidence')
    result = resolve_audit(selected, [{'text': original}], passages, source_sentences(passages))
    assert result['posts'][0]['claims'][0]['claim'] == original
    assert 'claim' not in selected['posts'][0]['claims'][0]


@pytest.mark.parametrize('numbers', [[2], [1, 1], []])
def test_invalid_duplicate_or_missing_post_numbers_are_rejected(numbers):
    selected = response('', [], 'insufficient_evidence')
    selected['posts'] = [{**selected['posts'][0], 'post_number': n} for n in numbers]
    with pytest.raises(ValueError, match='each actual post exactly once'):
        resolve_audit(selected, [{'text': 'A post.'}], [], [])


def test_unknown_sentence_selection_gets_specific_bounded_correction():
    calls = []
    class Model:
        def with_structured_output(self, *args, **kwargs):
            async def respond(messages):
                data = json.loads(messages[1].content)
                calls.append(data)
                sid = 'missing' if len(calls) == 1 else data['source_sentences'][0]['sentence_id']
                return response('Mortality was 10%.', [sid])
            return RunnableLambda(respond)
    result = asyncio.run(audit_thread([{'text': 'Mortality was 10%.'}],
                                      [{'chunk_id': 'M0', 'chunk_text': 'Mortality was 10%.'}], Model(),
                                      verify_results=False))  # Isolate legacy sentence-ID repair here.
    assert len(calls) == 2 and 'unavailable sentence' in calls[1]['validation_correction']
    assert result['major_contradictions'] == result['unsupported_claims'] == 0


class CorrectingModel:
    def __init__(self, fail_audit=False):
        self.fail_audit = fail_audit
        self.writer_inputs = []
        self.audit_calls = 0

    def with_structured_output(self, schema, **kwargs):
        from result_table_helpers import schema_name
        name = schema_name(schema)
        async def respond(messages):
            data = json.loads(messages[1].content)
            if name == 'NextQuery':
                return {'query_text': 'primary hypoxemia rates', 'reason': 'Find actual results.'}
            if name == 'ResultExtraction':
                from result_table_helpers import row, source_row, context
                result = {'kind': 'event_rate', 'groups': [
                    {'group': 'first reported group', 'percent': 9.1, 'counts': None},
                    {'group': 'second reported group', 'percent': 18.5, 'counts': None}]}
                sid = next(s['sentence_id'] for s in data['source_sentences'] if '9.1%' in s['text'])
                ctx = context(outcome_category='not_established', population='not reported',
                              timing={'status': 'not_reported', 'reason': 'Period not provided'})
                return {'rows': [source_row(row(result, ctx=ctx), [sid])], 'unresolved': []}
            if name == 'SourceTableReview':
                from result_table_helpers import supported_review
                return supported_review(data['table'])
            if name == 'ThreadResultClaims':
                from result_table_helpers import model_claims, binding
                wrong = '99%' in data['posts'][0]['text']
                result = {'kind': 'event_rate', 'groups': [
                    {'group': 'first reported group', 'percent': 99.0 if wrong else 9.1, 'counts': None},
                    {'group': 'second reported group', 'percent': 97.0 if wrong else 18.5, 'counts': None}]}
                return model_claims(binding(result))
            if name == 'ClaimMatches':
                from result_table_helpers import match_claims
                return match_claims(data)
            if name == 'FactualityAudit':
                self.audit_calls += 1
                if self.fail_audit:
                    raise RuntimeError('Verifier unavailable')
                claim = data['posts'][0]['text']
                sid = next(s['sentence_id'] for s in data['source_sentences'] if '9.1%' in s['text'])
                return response(claim, [sid], 'contradicted' if '99%' in claim else 'supported')
            if name == 'ThreadCritique':
                # Even an overgenerous editorial critic cannot dismiss the audit.
                return {**{name: {'score': 9, 'reason': 'Synthetic fluent prose.', 'chunk_ids': ['M0']}
                           for name in CRITERIA},
                        **{name + '_effective': True for name in ('opening', 'closing', 'voice')},
                        **{name + '_feedback': 'Effective.' for name in ('opening', 'closing', 'voice')},
                        'critical_issues': [], 'suggested_revisions': [], 'evidence_limitations': 'Test source.',
                        'catastrophic_failure': False, 'catastrophic_reasons': [], 'needs_more_evidence': False}
            if name == 'RegenerationPlan':
                assert data['critic_diagnosis']['factual_corrections']
                return {'outline': [{'focus': 'Report the correct primary rates.', 'chunk_ids': ['M0']}],
                        'missing_evidence': []}
            assert name == 'ThreadDraft'
            self.writer_inputs.append(data)
            if data.get('critic_feedback'):
                correction = data['critic_feedback']['factual_corrections'][0]
                sentences = {s['sentence_id']: s for s in data['critic_feedback']['verified_source_sentences']}
                assert '9.1%' in sentences[correction['sentence_ids'][0]]['text']
                assert correction['chunk_ids'] == ['M0']
                assert 'factuality_audit' not in data['critic_feedback']
                text = 'Hypoxemia occurred in 9.1% vs. 18.5%.'
            else:
                text = 'Hypoxemia occurred in 99% vs. 97%.'
            return {'posts': [{'text': text, 'chunk_ids': ['M0']}], 'complete': True, 'reason': 'Covered.'}
        return RunnableLambda(respond)


@pytest.mark.parametrize('fail_audit', [False, True])
def test_actual_graph_feeds_fact_audit_into_correction_and_rechecks(tmp_path, fail_audit):
    paper_dir = tmp_path / 'paper'
    paper_dir.mkdir()
    paper = paper_dir / 'main.txt'
    paper.write_text('Results\nHypoxemia occurred in 9.1% vs. 18.5%.', encoding='utf-8')
    state = {'fps': [paper], 'chunks': [], 'retrieved_chunks': [], 'chunk_size': 1000, 'overlap': 200,
             'startidx': {'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0}, 'max_iterations': 1,
             'min_posts': 1, 'target_posts': 1, 'max_critic_iterations': 2}
    model = CorrectingModel(fail_audit)
    tool = RunnableLambda(lambda _: [{'type': 'text', 'text': '{"chunk_id": "M0"}'}])
    result = asyncio.run(AXA.run_axa(state, llm=model, critic_llm=model, search_tool=tool,
                                    checkpoint_path=tmp_path / 'checkpoint.db', memory_enabled=False))
    if fail_audit:
        assert result['critic_loop_status'] == 'critic_error'
        assert 'Verifier unavailable' in result['critic_error']
        assert result['complete'] and '99%' in result['current_thread']
        assert len(model.writer_inputs) == 1
    else:
        assert result['critic_loop_status'] == 'target_met'
        assert result['critic_iteration'] == result['regeneration_count'] == 1
        assert len(model.writer_inputs) == model.audit_calls == 2
        assert '9.1%' in result['current_thread'] and '99%' not in result['current_thread']
        first = result['critic_history'][0]['review']
        assert first['results_relevance']['score'] == 2 and first['catastrophic_failure']
        assert result['critic_review']['factuality_audit']['major_contradictions'] == 0
