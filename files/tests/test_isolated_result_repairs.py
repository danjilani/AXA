"""Regression cases for comparison-fact-check3; no model accuracy claims."""
import asyncio
from copy import deepcopy
import json

import pytest
from langchain_core.runnables import RunnableLambda

import AXA_compare
from utils import result_table_utils as rt
from utils import result_table_builder as builder
from utils import factuality_utils as facts
from result_table_helpers import (context, event, continuous, row, source_row,
                                  supported_review, binding, claims)


SOURCE = ('The primary outcome in critically ill adults was hypoxemia during induction through 2 minutes after intubation. '
          'Hypoxemia occurred in 9.1% with NIV versus 18.5% with oxygen mask. '
          'The secondary outcome was median lowest oxygen saturation: 99% with NIV versus 97% with oxygen mask.')


def catalog():
    return facts.source_sentences([{'chunk_id': 'P1', 'chunk_text': SOURCE}])


def primary(ids=None):
    ctx = context(timing={'status': 'reported', 'description': 'induction through 2 minutes after intubation'})
    return source_row(row(event(), ctx=ctx), ids or ['P1.S1', 'P1.S2'])


def wrong_median():
    return source_row(row(event(99., 97.), ctx=context(outcome='lowest oxygen saturation',
        outcome_category='secondary', timing={'status': 'not_reported', 'reason': 'Not supplied for this result'})),
        ['P1.S3'])


class Model:
    def __init__(self, candidates, patch=None, review=None):
        self.candidates, self.patch, self.review = candidates, patch, review
        self.calls = []

    def with_structured_output(self, schema, **kwargs):
        async def respond(messages):
            payload = json.loads(messages[1].content)
            self.calls.append((schema, payload))
            assert 'posts' not in payload and 'thread' not in payload
            if payload['stage'] == 'extract_source_results':
                return {'rows': deepcopy(self.candidates), 'unresolved': []}
            if payload['stage'] == 'review_source_results':
                return self.review(payload) if self.review else supported_review(payload['table'])
            assert payload['stage'] == 'repair_source_row'
            return self.patch(payload) if self.patch else {'sentence_ids': ['not-a-source']}
        return RunnableLambda(respond)


def build(model):
    return asyncio.run(rt.build_result_table(catalog(), model, use_cache=False))


def test_bad_median_repair_preserves_primary_and_cannot_edit_context():
    def patch(payload):
        assert payload['allowed_fields'] == ['result', 'sentence_ids']
        assert payload['rejected_row'] == wrong_median()
        return {'result': continuous(), 'sentence_ids': ['P1.S3']}
    model = Model([primary(), wrong_median()], patch)
    table = build(model)
    assert table['status'] == 'complete' and len(table['rows']) == 2
    assert table['rows'][0]['result'] == primary()['result']
    assert table['rows'][1]['result'] == continuous()
    assert [p['table']['rows'][0]['result_id'] for _, p in model.calls
            if p['stage'] == 'review_source_results'] == ['R1', 'R2']
    repairs = [(s, p) for s, p in model.calls if p['stage'] == 'repair_source_row']
    assert len(repairs) == 1
    assert set(repairs[0][0]['properties']) == {'result', 'sentence_ids'}
    assert 'MedianResultRepair' in repairs[0][0]['$defs']
    assert all(row['source_review']['verdict'] == 'supported' for row in table['rows'])


def test_missing_timing_citation_repairs_ids_only_without_rewriting_the_value():
    candidate = primary(['P1.S2'])
    def patch(payload):
        assert payload['allowed_fields'] == ['sentence_ids']
        assert "number '2'" in payload['validation_error']
        return {'sentence_ids': ['P1.S1', 'P1.S2']}
    model = Model([candidate], patch)
    table = build(model)
    assert table['status'] == 'complete'
    assert table['rows'][0]['context'] == candidate['context']
    assert table['rows'][0]['result'] == candidate['result']
    assert {s['sentence_id'] for s in table['rows'][0]['source_quotes']} == {'P1.S1', 'P1.S2'}
    schema = next(s for s, p in model.calls if p['stage'] == 'repair_source_row')
    assert set(schema['properties']) == {'sentence_ids'} and not schema.get('additionalProperties', True)


@pytest.mark.parametrize('injected', ['result', 'context', 'context.timing', 'extra'])
def test_citation_repair_rejects_value_changes_and_keeps_other_rows(injected):
    def patch(payload):
        return {'sentence_ids': ['P1.S1', 'P1.S2'], injected: {'value': 123}}
    model = Model([primary(), primary(['P1.S2'])], patch)
    table = build(model)
    assert table['status'] == 'partial'
    assert len(table['rows']) == 1 and table['rows'][0]['result'] == event()
    assert table['rows'][0]['source_review']['verdict'] == 'supported'
    assert table['unresolved'] and table['extraction_errors']
    assert sum(p['stage'] == 'repair_source_row' for _, p in model.calls) == 3
    assert sum(p['stage'] == 'extract_source_results' for _, p in model.calls) == 1
    assert sum(p['stage'] == 'review_source_results' for _, p in model.calls) == 1
    assert any(e.get('rejected_output', {}).get(injected) == {'value': 123}
               for e in table['extraction_errors'] if isinstance(e.get('rejected_output'), dict))


@pytest.mark.parametrize('bad', [None, 12, [], {'invented': 'preserve me'},
                               {'context': {}, 'result': {}, 'sentence_ids': []}])
def test_malformed_child_never_discards_valid_sibling(bad):
    table = build(Model([primary(), bad]))
    assert table['status'] == 'partial' and len(table['rows']) == 1
    assert table['rows'][0]['source_review']['verdict'] == 'supported'
    assert table['extraction_errors'][0]['previous_output'] == bad


def test_reviewer_failure_is_isolated_and_not_retried_via_source_regeneration():
    def review(payload):
        return supported_review(payload['table']) if payload['table']['rows'][0]['result_id'] == 'R1' else {'rows': [], 'omitted_results': []}
    model = Model([primary(), primary()], review=review)
    table = build(model)
    assert table['rows'][0]['source_review']['verdict'] == 'supported'
    assert table['rows'][1]['source_review']['verdict'] == 'insufficient_evidence'
    assert sum(p['stage'] == 'review_source_results' for _, p in model.calls) == 5
    assert not any(p['stage'] == 'repair_source_row' for _, p in model.calls)


def test_partial_reviewed_tables_are_cached_with_their_gaps_and_copied():
    model = Model([primary(), {'bad': True}])
    async def exercise():
        first = await rt.build_result_table(catalog(), model)
        count = len(model.calls)
        first['unresolved'].clear()
        first['rows'].clear()
        second = await rt.build_result_table(catalog(), model)
        assert len(model.calls) == count
        assert second['rows'] and second['unresolved'] and second['status'] == 'partial'
    asyncio.run(exercise())


def test_wrong_numeric_value_cannot_be_repaired_by_editing_it_or_broadening_citations():
    bad = primary()
    bad['result']['groups'][0]['percent'] = 9.2
    model = Model([primary(), bad], patch=lambda payload: {'sentence_ids': ['P1.S1', 'P1.S2', 'P1.S3']})
    table = build(model)
    assert len(table['rows']) == 1 and table['status'] == 'partial'
    repairs = [p for _, p in model.calls if p['stage'] == 'repair_source_row']
    assert len(repairs) == 3
    assert all(p['allowed_fields'] == ['result.groups.0.percent', 'sentence_ids'] for p in repairs)
    assert all(p['rejected_row']['result']['groups'][0]['percent'] == 9.2 for p in repairs)
    assert table['rows'][0]['result']['groups'][0]['percent'] == 9.1


def test_number_absent_from_all_evidence_can_only_be_fixed_at_its_own_leaf():
    bad = primary()
    bad['result']['groups'][0]['percent'] = 9.2
    def patch(payload):
        assert payload['allowed_fields'] == ['result.groups.0.percent', 'sentence_ids']
        return {'result.groups.0.percent': 9.1, 'sentence_ids': ['P1.S1', 'P1.S2']}
    model = Model([bad], patch=patch)
    table = build(model)
    assert table['status'] == 'complete'
    assert table['rows'][0]['result'] == primary()['result']
    assert table['rows'][0]['context'] == bad['context']
    assert sum(p['stage'] == 'review_source_results' for _, p in model.calls) == 1


def test_leaf_repair_cannot_change_a_neighboring_group_value():
    bad = primary()
    bad['result']['groups'][0]['percent'] = 9.2
    model = Model([primary(), bad], patch=lambda payload: {
        'result.groups.0.percent': 9.1, 'result.groups.1.percent': 99.,
        'sentence_ids': ['P1.S1', 'P1.S2']})
    table = build(model)
    assert table['status'] == 'partial' and len(table['rows']) == 1
    assert table['rows'][0]['result'] == primary()['result']


def test_repaired_row_still_requires_source_approval():
    def review(payload):
        answer = supported_review(payload['table'])
        if answer['rows'][0]['result_id'] == 'R2':
            answer['rows'][0].update(verdict='insufficient_evidence', issues=['Cannot establish group identity'])
        return answer
    model = Model([primary(), wrong_median()],
        patch=lambda payload: {'result': continuous(), 'sentence_ids': ['P1.S3']}, review=review)
    table = build(model)
    assert table['rows'][0]['source_review']['verdict'] == 'supported'
    assert table['rows'][1]['source_review']['verdict'] == 'insufficient_evidence'
    extracted = claims(binding(continuous(), result_id='R2', anchor='median lowest oxygen saturation',
                               asserted_outcome='lowest oxygen saturation'))
    finding = rt.compare_claims(extracted, [{'text': 'The median lowest oxygen saturation was 99% versus 97%.'}], table)['findings'][0]
    assert finding['verdict'] == 'insufficient_evidence' and not finding['source_quotes']


def test_failed_envelope_does_not_discard_later_batches(monkeypatch):
    monkeypatch.setattr(rt, 'extraction_batches', lambda source: [source, source])
    class EnvelopeModel(Model):
        def with_structured_output(self, schema, **kwargs):
            underlying = super().with_structured_output(schema, **kwargs)
            async def respond(messages):
                answer = await underlying.ainvoke(messages)
                extracts = sum(p['stage'] == 'extract_source_results' for _, p in self.calls)
                return {'rows': 'malformed', 'unresolved': []} if extracts <= 4 else answer
            return RunnableLambda(respond)
    model = EnvelopeModel([primary()])
    table = build(model)
    assert table['status'] == 'partial' and len(table['rows']) == 1
    assert table['rows'][0]['source_review']['verdict'] == 'supported'
    assert sum(p['stage'] == 'extract_source_results' for _, p in model.calls) == 5
    assert table['extraction_errors'][0]['validation_details']['history']


def test_all_failed_rows_produce_gaps_never_supported_claims_or_cache_entries():
    model = Model([wrong_median()])
    table = build(model)
    assert not table['rows'] and table['status'] == 'partial'
    result = rt.compare_claims(claims(binding(result_id=None)), [{'text': 'Hypoxemia was 9.1% versus 18.5%.'}], table)
    assert result['findings'][0]['verdict'] == 'insufficient_evidence'
    assert not any(key[0] == id(model) for key in rt._TABLE_CACHE)


@pytest.mark.parametrize('error,expected', [
    (ValueError('Correct the outcome category'), {'context.outcome_category', 'sentence_ids'}),
    (ValueError('Population is wrong'), {'context.population', 'sentence_ids'}),
    (ValueError('Reported timing differs'), {'context.timing', 'sentence_ids'}),
    (ValueError('Group/value association is wrong'), {'result', 'sentence_ids'})])
def test_repair_scope_is_limited_to_the_failed_field(error, expected):
    assert builder.repair_fields(error) == expected


def test_smaller_batches_retain_context_and_cover_every_source_id():
    sentences = [{'sentence_id': f'P.S{i}', 'chunk_id': 'P', 'start': i, 'end': i + 1,
                  'text': ('The primary outcome was hypoxemia. ' if i == 0 else 'Background ') + 'a ' * 300}
                 for i in range(12)]
    batches = rt.extraction_batches(sentences)
    assert len(batches) >= 3
    assert {s['sentence_id'] for batch in batches for s in batch} == {s['sentence_id'] for s in sentences}
    assert all(sum(len(s['text']) for s in batch) <= 4200 for batch in batches)
    assert all('P.S0' in {s['sentence_id'] for s in batch} for batch in batches)
    assert all(builder.source_schema(batch)[2] <= 4 for batch in batches)


def test_failed_claim_extraction_keeps_audit_and_science_score_caps(monkeypatch):
    async def good_batch(posts, passages, model, offset):
        return {'posts': [{'post_number': offset + i, 'claims': [], 'no_factual_claims_reason': 'Test fixture.'}
                          for i in range(1, len(posts) + 1)]}
    async def empty_table(*args, **kwargs):
        return {'rows': [], 'source_hash': rt.digest(catalog())}
    async def bad_claims(*args, **kwargs):
        raise rt.ResultVerificationError('Invalid result output', {'error': 'wrong type', 'previous_output': {'raw': 'kept'}})
    monkeypatch.setattr(facts, '_audit_batch', good_batch)
    monkeypatch.setattr(rt, 'build_result_table', empty_table)
    monkeypatch.setattr(rt, 'verify_result_claims', bad_claims)
    audit = asyncio.run(facts.audit_thread([{'text': 'Hypoxemia was 99%.'}],
        [{'chunk_id': 'P1', 'chunk_text': SOURCE}], object()))
    assert audit['posts'][0]['claims'][0]['verdict'] == 'insufficient_evidence'
    assert audit['result_checks'][0]['verification_error']['rejected_output'] == {'raw': 'kept'}
    score = {key: {'score': 10, 'reason': 'Fluent'} for key in ('results_relevance', 'paper_methodology')}
    capped, caps = facts.apply_factuality_caps(score, audit)
    assert capped['results_relevance']['score'] == 5 and caps
    assert facts.factual_corrections(audit)


def test_comparison_records_wrapped_rejected_output_and_retry_history(tmp_path, monkeypatch):
    failure = rt.ResultVerificationError('Bad table', {'error': 'invalid median',
        'previous_output': {'result': {'kind': 'event_rate'}}, 'history': [{'attempt': 1}, {'attempt': 2}]})
    async def fail(*args):
        raise failure
    monkeypatch.setattr(AXA_compare, 'grade_thread', fail)
    path = tmp_path / 'score.json'
    assert asyncio.run(AXA_compare.cached_grade(path, [], [], object(), {})) is None
    record = json.loads(path.read_text())
    assert record['status'] == 'judge_error'
    assert record['rejected_output']['result']['kind'] == 'event_rate'
    assert record['validation_errors'] == 'invalid median'
    assert record['validation_details']['history'] == [{'attempt': 1}, {'attempt': 2}]


def test_real_graph_continues_after_structured_claim_error_and_rechecks_revision(tmp_path, monkeypatch):
    import AXA
    from test_sentence_verification import CorrectingModel
    original = rt.verify_result_claims
    attempts = []
    async def fail_once(*args, **kwargs):
        attempts.append(True)
        if len(attempts) == 1:
            raise rt.ResultVerificationError('Cannot parse first draft claims',
                {'error': 'Invalid statistic', 'previous_output': {'kind': 'bad'}})
        return await original(*args, **kwargs)
    monkeypatch.setattr(rt, 'verify_result_claims', fail_once)
    paper_dir = tmp_path / 'paper'
    paper_dir.mkdir()
    paper = paper_dir / 'main.txt'
    paper.write_text('Results\nHypoxemia occurred in 9.1% vs. 18.5%.', encoding='utf-8')
    state = {'fps': [paper], 'chunks': [], 'retrieved_chunks': [], 'chunk_size': 1000, 'overlap': 200,
             'startidx': {'main_idx': 0, 'supp_idx': 0, 'misc_idx': 0}, 'max_iterations': 1,
             'min_posts': 1, 'target_posts': 1, 'max_critic_iterations': 2}
    model = CorrectingModel(False)
    tool = RunnableLambda(lambda _: [{'type': 'text', 'text': '{"chunk_id":"M0"}'}])
    result = asyncio.run(AXA.run_axa(state, llm=model, critic_llm=model, search_tool=tool,
        checkpoint_path=tmp_path / 'checkpoint.db', memory_enabled=False))
    assert result['critic_loop_status'] == 'target_met' and len(attempts) == 2
    first = result['critic_history'][0]['review']['factuality_audit']
    assert first['result_checks'][0]['verification_error']['rejected_output'] == {'kind': 'bad'}
    assert any(c['verdict'] == 'insufficient_evidence' for c in first['posts'][0]['claims'])
    assert '9.1%' in result['current_thread'] and '99%' not in result['current_thread']
