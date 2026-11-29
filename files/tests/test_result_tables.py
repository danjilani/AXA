"""Golden extraction, adversarial comparisons, boundaries and actual audit wiring.

Scripted model responses below test the production validators and flow. They do
not measure LLM extraction accuracy; the separately runnable live probe does.
"""
import asyncio
from copy import deepcopy
import json

import pytest
from langchain_core.runnables import RunnableLambda
from pydantic import ValidationError

from utils import result_table_utils as rt
from utils.factuality_utils import audit_thread, source_sentences, apply_factuality_caps, factual_corrections
from result_table_helpers import context, event, continuous, effect, row, binding, claims, supported_review, schema_name, source_row, model_claims, match_claims


SOURCE = ('The primary outcome was hypoxemia (oxygen saturation <85%) during intubation in critically ill adults. '
          'Hypoxemia, the primary outcome in critically ill adults during intubation, occurred in 9.1% with NIV versus 18.5% with oxygen mask. '
          'The secondary outcome, median lowest oxygen saturation, was 99% with NIV versus 97% with oxygen mask. '
          'The absolute risk difference was -9.4 percentage points (95% CI -13.2 to -5.6; P<0.001).')


def catalog(text=SOURCE):
    return source_sentences([{'chunk_id': 'P1', 'chunk_text': text}])


def validated_table(result=None, text=SOURCE, ctx=None):
    sentences = catalog(text)
    extraction = {'rows': [row(result, sid=sentences[1]['sentence_id'], ctx=ctx)], 'unresolved': []}
    # Bind each field to all source sentences here; field-specific anchoring is
    # tested separately below. Real extraction selects relevant IDs per field.
    extraction['rows'][0]['evidence'] = [
        {'fields': [path], 'sentence_ids': [s['sentence_id'] for s in sentences]}
        for path in rt.evidence_paths(extraction['rows'][0])]
    table = rt.validate_extraction(extraction, sentences)
    table['rows'][0]['source_review'] = supported_review(table)['rows'][0]
    return table


def check(text, claim, table=None):
    return rt.compare_claims(claims(claim), [{'text': text}], table or validated_table())['findings'][0]


@pytest.mark.parametrize('result', [event(), continuous(), effect(),
    {'kind': 'test_only', 'target': 'interaction', 'comparison': 'Treatment by BMI',
     'p_value': {'operator': '=', 'value': 0.03}, 'test_name': None},
    {'kind': 'qualitative', 'statement': 'No serious adverse events were reported.', 'scope': 'serious events'},
    {'kind': 'count', 'measure': 'enrolled', 'value': 1301, 'group': None}])
def test_supported_types_have_explicit_required_fields(result):
    parsed = rt.ResultRow.model_validate(row(result))
    assert parsed.result.kind == result['kind']
    # Even nullable annotations have to be present; omission is not "unknown".
    for key in result:
        bad = row(deepcopy(result))
        del bad['result'][key]
        with pytest.raises(ValidationError):
            rt.ResultRow.model_validate(bad)


@pytest.mark.parametrize('key', list(context()))
def test_every_context_field_is_required(key):
    value = row()
    del value['context'][key]
    with pytest.raises(ValidationError):
        rt.ResultRow.model_validate(value)


@pytest.mark.parametrize('location', ['root', 'context', 'result', 'group'])
def test_unknown_fields_are_not_accepted(location):
    value = row()
    target = {'root': value, 'context': value['context'], 'result': value['result'],
              'group': value['result']['groups'][0]}[location]
    target['invented'] = 'unexpected'
    with pytest.raises(ValidationError):
        rt.ResultRow.model_validate(value)


@pytest.mark.parametrize('timing', [
    {'status': 'reported', 'description': '28 days'},
    {'status': 'not_reported', 'reason': 'Period absent from supplied source'},
    {'status': 'not_applicable', 'reason': 'No assessment period applies to this result'}])
def test_explicit_timing_states(timing):
    assert rt.ResultContext.model_validate(context(timing=timing)).timing.status == timing['status']


@pytest.mark.parametrize('timing', [{}, {'status': 'reported'}, {'status': 'not_reported'},
    {'status': 'reported', 'description': ' '},
    {'status': 'not_applicable', 'reason': 'No period', 'description': '28 days'}])
def test_invalid_timing_is_rejected(timing):
    with pytest.raises(ValidationError):
        rt.ResultContext.model_validate(context(timing=timing))


@pytest.mark.parametrize('change', [
    {'analysis_scope': 'subgroup'}, {'subgroup': 'BMI >=30'},
    {'outcome_category': 'probably primary'}, {'population': ''}])
def test_invalid_context_combinations(change):
    with pytest.raises(ValidationError):
        rt.ResultContext.model_validate(context(**change))


@pytest.mark.parametrize('bad', [
    {'group': 'NIV', 'percent': None, 'counts': None},
    {'group': 'NIV', 'percent': 100.1, 'counts': None},
    {'group': 'NIV', 'percent': -0.1, 'counts': None},
    {'group': 'NIV', 'percent': '9.1', 'counts': None},
    {'group': 'NIV', 'percent': True, 'counts': None},
    {'group': 'NIV', 'percent': float('nan'), 'counts': None},
    {'group': 'NIV', 'percent': None, 'counts': {'events': 8, 'total': 7}},
    {'group': 'NIV', 'percent': None, 'counts': {'events': 0, 'total': 0}},
    {'group': 'NIV', 'percent': None, 'counts': {'events': 1.0, 'total': 10}}])
def test_invalid_event_measurements(bad):
    with pytest.raises(ValidationError):
        rt.EventGroup.model_validate(bad)


@pytest.mark.parametrize('percent', [0.0, 9.1, 100.0, None])
def test_counts_or_reported_percentages_without_inventing_conversions(percent):
    parsed = rt.EventGroup.model_validate({'group': 'NIV', 'percent': percent,
                                         'counts': {'events': 57, 'total': 624}})
    assert parsed.percent == percent


@pytest.mark.parametrize('value', [
    {'kind': 'sd', 'values': [-1.0]}, {'kind': 'sd', 'values': [1.0, 2.0]},
    {'kind': 'iqr', 'values': [3.0]}, {'kind': 'range', 'values': [8.0, 1.0]},
    {'kind': 'confidence_interval', 'values': [1.0, 2.0]}])
def test_dispersion_is_typed_and_ordered(value):
    with pytest.raises(ValidationError):
        rt.Dispersion.model_validate(value)


@pytest.mark.parametrize('change', [
    {'measure': 'hazard_ratio', 'unit': '%', 'value': 0.8},
    {'measure': 'risk_ratio', 'unit': 'ratio', 'value': -1.0},
    {'unit': '%'}, {'reference': 'NIV'}, {'adjustment': 'adjusted'},
    {'confidence_interval': {'level': 95.0, 'lower': 5.0, 'upper': 2.0}},
    {'confidence_interval': {'level': 100.0, 'lower': 1.0, 'upper': 2.0}},
    {'value': float('inf')}, {'value': True}])
def test_effect_constraints(change):
    with pytest.raises(ValidationError):
        rt.EffectResult.model_validate(effect(**change))


@pytest.mark.parametrize('operator,value', [('=', -0.1), ('=', 1.1), ('~', 0.05), ('<', 0.0), ('>', 1.0)])
def test_invalid_p_values(operator, value):
    with pytest.raises(ValidationError):
        rt.PValue(operator=operator, value=value)


@pytest.mark.parametrize('source,claim,expected', [
    (('<', .001), ('=', .001), False), (('<', .001), ('<', .05), True),
    (('=', .03), ('<', .05), True), (('=', .03), ('>', .05), False),
    (('<=', .05), ('<', .05), False), (('<', .05), ('<=', .05), True),
    (('>', .05), ('>=', .05), True), (('>=', .05), ('>', .05), False),
    (('=', .05), ('=', .05), True), (('=', .05), ('<', .05), False),
    (('<', .001), ('<', .0001), False), (('=', 0.0), ('<=', 0.0), True)])
def test_p_value_bound_logic(source, claim, expected):
    assert rt.p_entails(dict(zip(('operator', 'value'), source)),
                        dict(zip(('operator', 'value'), claim))) is expected


def test_group_identity_and_sample_associations_are_not_positional():
    table = validated_table()
    swapped_order = event()
    swapped_order['groups'].reverse()
    assert check('Hypoxemia was 9.1% with NIV and 18.5% with oxygen mask.', binding(swapped_order), table)['verdict'] == 'supported'
    assert check('Hypoxemia was 18.5% with NIV and 9.1% with oxygen mask.', binding(event(18.5, 9.1)), table)['verdict'] == 'contradicted'


@pytest.mark.parametrize('claim', [binding(event(9.1, 18.5)), binding(event(9.10, 18.50))])
def test_correct_event_claims_are_verified(claim):
    finding = check('Hypoxemia was 9.1% with NIV and 18.5% with oxygen mask.', claim)
    assert finding['verdict'] == 'supported'


def test_median_success_rate_failure_even_when_extractor_silently_repairs_type():
    table = validated_table(continuous())
    text = 'Success rates were 99% with NIV versus 97% with oxygen mask.'
    # Both an honest extraction and a model silently copying the source's type
    # must be rejected for the original, actually written success-rate claim.
    for result in (event(99.0, 97.0), continuous()):
        finding = check(text, binding(result, anchor='Success rates', asserted_outcome='Success rates'), table)
        assert finding['verdict'] == 'contradicted'
        assert any('success rate' in issue or 'kind' in issue for issue in finding['conflicts'])


def test_claim_extractor_cannot_silently_rewrite_mean_as_median():
    with pytest.raises(ValueError, match='written mean/median'):
        check('Mean lowest oxygen saturation was 99% versus 97%.',
              binding(continuous(), anchor='Mean lowest oxygen saturation',
                      asserted_outcome='lowest oxygen saturation'), validated_table(continuous()))


def test_dynamic_claim_schema_disallows_copying_source_category_into_unasserted_post():
    captured = []
    class Model:
        def with_structured_output(self, schema, **kwargs):
            captured.append(schema)
            async def respond(messages):
                if schema['title'] == 'ClaimMatches':
                    return match_claims(json.loads(messages[1].content))
                return model_claims()
            return RunnableLambda(respond)
    asyncio.run(rt.verify_result_claims([{'text': 'Hypoxemia was 9.1% versus 18.5%.'}], catalog(),
                                        Model(), table=validated_table()))
    binding_schema = captured[0]['$defs']['ClaimBinding1']
    assert binding_schema['properties']['asserted_category']['type'] == 'null'
    assert captured[0]['$defs']['ContinuousGroup1']['properties']['dispersion']['type'] == 'null'
    assert captured[0]['$defs']['EventGroup1']['properties']['counts']['type'] == 'null'
    assert captured[0]['$defs']['EffectResult1']['properties']['p_value']['type'] == 'null'
    assert captured[0]['$defs']['EffectResult1']['properties']['confidence_interval']['type'] == 'null'


def test_python_computes_unparsed_values_without_asking_model_to_format_tokens():
    captured = []
    class Model:
        def with_structured_output(self, schema, **kwargs):
            captured.append(schema)
            async def respond(messages):
                if schema['title'] == 'ClaimMatches':
                    return match_claims(json.loads(messages[1].content))
                return model_claims()
            return RunnableLambda(respond)
    result = asyncio.run(rt.verify_result_claims(
        [{'text': 'Hypoxemia was 9.1% versus 18.5% in 401 people.'}], catalog(), Model(), table=validated_table()))
    assert 'unparsed_numeric_tokens' not in captured[0]['$defs']['PostResultClaims1']['properties']
    assert result['extraction']['posts'][0]['unparsed_numeric_tokens'] == ['401']
    assert result['findings'][-1]['verdict'] == 'insufficient_evidence'


def test_independent_extraction_cannot_see_source_and_matching_cannot_edit_results():
    payloads = []
    class Model:
        def with_structured_output(self, schema, **kwargs):
            async def respond(messages):
                data = json.loads(messages[1].content)
                payloads.append((schema, data))
                if schema['title'] == 'ThreadResultClaims':
                    assert 'result_table' not in data and 'source_sentences' not in data
                    return model_claims(binding(event(18.5, 9.1)))
                answer = match_claims(data)
                answer['matches'][0]['result'] = event()  # Attempt to "repair" the evidence conflict.
                return answer
            return RunnableLambda(respond)
    with pytest.raises(rt.ResultVerificationError, match='Extra inputs'):
        asyncio.run(rt.verify_result_claims([{'text': 'Hypoxemia was 18.5% with NIV versus 9.1% with oxygen mask.'}],
                                            catalog(), Model(), table=validated_table()))
    assert len(payloads) == 5  # One independent extraction and four bounded matching attempts.


def test_matching_keeps_swapped_group_values_immutable_and_uses_safe_aliases():
    class Model:
        def with_structured_output(self, schema, **kwargs):
            async def respond(messages):
                data = json.loads(messages[1].content)
                return model_claims(binding(event(18.5, 9.1))) if schema['title'] == 'ThreadResultClaims' else match_claims(data)
            return RunnableLambda(respond)
    result = asyncio.run(rt.verify_result_claims([{'text': 'Hypoxemia was 18.5% with NIV versus 9.1% with oxygen mask.'}],
                                                 catalog(), Model(), table=validated_table()))
    assert result['findings'][0]['verdict'] == 'contradicted'
    assert [g['percent'] for g in result['independent_assertions']['posts'][0]['claims'][0]['result']['groups']] == [18.5, 9.1]
    assert [g['percent'] for g in result['extraction']['posts'][0]['claims'][0]['result']['groups']] == [18.5, 9.1]


@pytest.mark.parametrize('label,expected', [
    ('NIV', 'noninvasive-ventilation group'), ('non invasive ventilation', 'noninvasive-ventilation group'),
    ('oxygen mask', 'oxygen-mask group'), ('control', 'control'),
    ('oxygen mask and NIV', 'oxygen mask and NIV')])
def test_group_aliases_never_use_numeric_values_or_guess_control_assignment(label, expected):
    assert rt.mapped_group(label, ['noninvasive-ventilation group', 'oxygen-mask group']) == expected


def test_ambiguous_short_group_alias_does_not_map_a_combination_to_monotherapy():
    groups = ['vitamin C plus thiamine plus hydrocortisone', 'hydrocortisone']
    assert rt.mapped_group('hydrocortisone', groups) == 'hydrocortisone'
    assert rt.mapped_group('vitamin C alone', groups) == 'vitamin C alone'
    assert rt.mapped_group('treatment', groups) == 'treatment'


def test_optional_unasserted_context_is_not_a_factual_gap():
    result = check('Hypoxemia was 9.1% versus 18.5%.',
                   binding(population_alignment='uncertain', timing_alignment='uncertain'))
    assert result['verdict'] == 'supported'


def test_phrase_case_and_whitespace_resolve_to_actual_original_post_text():
    body = 'Success rates were 99% and 97%.'
    assert rt.original_phrase('success   rates', body) == 'Success rates'
    with pytest.raises(ValueError):
        rt.original_phrase('While success rates', body)


@pytest.mark.parametrize('change,needle', [
    ({'summary': 'mean'}, 'summary'), ({'unit': 'mm Hg'}, 'unit')])
def test_wrong_summary_and_units(change, needle):
    text = 'Hypoxemia measurements were 99 and 97.'
    finding = check(text, binding(continuous(**change)), validated_table(continuous()))
    assert finding['verdict'] == 'contradicted'
    assert any(needle in issue for issue in finding['conflicts'])


@pytest.mark.parametrize('change', [
    {'asserted_category': 'secondary'}, {'asserted_analysis_scope': 'subgroup', 'asserted_subgroup': 'Hypoxemia'},
    {'outcome_alignment': 'different'}, {'population_alignment': 'different'}, {'timing_alignment': 'different'}])
def test_context_conflicts(change):
    if 'population_alignment' in change:
        change = {**change, 'asserted_population': 'children'}
    if 'timing_alignment' in change:
        change = {**change, 'asserted_timing': 'after hospitalization'}
    assert check('Secondary outcome: Hypoxemia was 9.1% versus 18.5% in children after hospitalization.', binding(**change))['verdict'] == 'contradicted'


@pytest.mark.parametrize('change', [
    {'outcome_alignment': 'uncertain'}, {'population_alignment': 'uncertain'},
    {'timing_alignment': 'uncertain'}, {'result_id': None}])
def test_missing_context_is_insufficient_not_contradiction(change):
    if 'population_alignment' in change:
        change = {**change, 'asserted_population': 'children'}
    if 'timing_alignment' in change:
        change = {**change, 'asserted_timing': 'after hospitalization'}
    assert check('Hypoxemia was 9.1% versus 18.5% in children after hospitalization.', binding(**change))['verdict'] == 'insufficient_evidence'


def test_unknown_source_category_cannot_verify_primary_label():
    table = validated_table(ctx=context(outcome_category='not_established'))
    assert check('Primary outcome: Hypoxemia was 9.1% versus 18.5%.', binding(asserted_category='primary'), table)['verdict'] == 'insufficient_evidence'


def test_threshold_and_timing_mismatches_survive_an_incorrect_model_alignment():
    table = validated_table(text=SOURCE.replace('during intubation', 'at 28 days'),
        ctx=context(outcome='Hypoxemia (oxygen saturation <85%)',
        timing={'status': 'reported', 'description': '28 days'}))
    finding = check('Hypoxemia (oxygen saturation <80%) was 9.1% versus 18.5% at 90 days.',
        binding(asserted_outcome='Hypoxemia (oxygen saturation <80%)', asserted_timing='90 days',
                timing_alignment='same'), table)
    assert finding['verdict'] == 'contradicted'
    assert any('threshold' in issue for issue in finding['conflicts'])
    assert any('time' in issue for issue in finding['conflicts'])


def test_context_json_schema_structurally_prevents_overall_subgroup_identity():
    schema = rt.ResultRow.model_json_schema()
    assert schema['$defs']['NonSubgroupContext']['properties']['subgroup']['type'] == 'null'
    assert schema['$defs']['SubgroupContext']['properties']['subgroup']['type'] == 'string'


def test_source_category_cannot_ignore_an_unambiguous_secondary_label():
    value = row(continuous(), sid='P1.S3', ctx=context(outcome_category='primary'))
    with pytest.raises(ValueError, match='category conflicts'):
        rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog())


@pytest.mark.parametrize('change,field', [
    ({'outcome': 'Hypoxemia <80%'}, 'context.outcome'),
    ({'population': '1000 critically ill adults'}, 'context.population'),
    ({'timing': {'status': 'reported', 'description': '90 days'}}, 'context.timing.description')])
def test_numbers_inside_source_text_fields_are_also_evidence_checked(change, field):
    value = row(ctx=context(**change), sid='P1.S2')
    with pytest.raises(ValueError, match=field):
        rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog())


@pytest.mark.parametrize('text,levels', [
    ('95% CI 0.43 to 0.94', (95.0,)), ('90 percent confidence interval', (90.0,)),
    ('Confidence intervals were 99%', (99.0,)),
    ('95% confidence inter-\nval, -13.2 to -5.6', (95.0,)), ('N95 masks and 95% oxygen', ())])
def test_confidence_levels_are_percentages_read_from_explicit_ci_markers(text, levels):
    assert rt.confidence_levels(text) == levels


@pytest.mark.parametrize('reported', [False, True])
def test_hazard_ratio_cannot_borrow_survival_probability_timepoint(reported):
    text = ('The hazard ratio for death was 0.63 for exercise versus education (95% CI 0.43 to 0.94). '
            'At 8 years, overall survival was 90.3% with exercise versus 83.2% with education.')
    timing = ({'status': 'reported', 'description': '8 years'} if reported else
              {'status': 'not_reported', 'reason': 'HR assessment period not supplied'})
    result = effect(measure='hazard_ratio', value=.63, unit='ratio', intervention='exercise',
                    reference='education', adjustment='not_reported', p_value=None,
                    confidence_interval={'level': 95.0, 'lower': .43, 'upper': .94})
    ctx = context(outcome='death', population='not reported in supplied source',
                  outcome_category='not_established', timing=timing)
    value = row(result, ctx=ctx)
    value['evidence'] = [{'fields': ['*'], 'sentence_ids': [s['sentence_id'] for s in catalog(text)]}]
    if reported:
        with pytest.raises(ValueError, match='timing cannot be borrowed'):
            rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog(text))
    else:
        assert rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog(text))['rows']


@pytest.mark.parametrize('source_unit,claim_unit,conflict', [
    ('mg', 'Mg', True), ('mm Hg', 'mm Hg', False), ('%', 'percent', False)])
def test_unit_comparison_respects_case_sensitive_si_prefixes(source_unit, claim_unit, conflict):
    conflicts, gaps = rt.compare_result(continuous(unit=source_unit), continuous(unit=claim_unit))
    assert bool(conflicts) == conflict
    assert not gaps


def test_empty_claim_batch_never_calls_the_model():
    assert asyncio.run(rt.verify_result_claims([], [], object())) == {'extraction': {'posts': []}, 'findings': []}


def test_compact_shared_citations_still_cover_every_field_exactly_once():
    value = row(sid='P1.S2')
    value['evidence'] = [{'fields': list(rt.evidence_paths(value)), 'sentence_ids': ['P1.S2']}]
    assert rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog())['rows']
    value['evidence'][0]['fields'].append('result.groups.0.percent')
    with pytest.raises(ValueError, match='exactly once'):
        rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog())


def test_python_expands_shared_source_selection_and_still_checks_each_number():
    value = row(sid='P1.S2')
    value['evidence'] = [{'fields': ['*'], 'sentence_ids': ['P1.S2']}]
    result = rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog())
    assert set(result['rows'][0]['evidence'][0]['fields']) == set(rt.evidence_paths(value))
    assert '*' not in result['rows'][0]['evidence'][0]['fields']
    value['result']['groups'][0]['percent'] = 99.0
    with pytest.raises(ValueError, match='absent'):
        rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog())


def test_compatible_source_rows_merge_groups_without_mixing_populations_or_times():
    first = source_row(row(continuous(), ctx=context(outcome_category='secondary')), ['P1.S3'])
    first['result']['groups'] = first['result']['groups'][:1]
    second = deepcopy(first)
    second['result']['groups'] = [continuous()['groups'][1]]
    parsed = rt.resolve_source_extraction({'rows': [first, second], 'unresolved': []}, catalog())
    assert len(parsed['rows']) == 1 and len(parsed['rows'][0]['result']['groups']) == 2
    second['context']['population'] = 'A different population'
    parsed = rt.resolve_source_extraction({'rows': [first, second], 'unresolved': []}, catalog())
    assert len(parsed['rows']) == 2


def test_model_prompts_do_not_duplicate_field_manifests_or_review_history():
    table = validated_table()
    table['source_review_history'] = [{'large': 'artifact history'}]
    table['unresolved'] = [{'description': 'Previous rejected hypothesis, not source evidence'}]
    compact = rt.model_table(table)
    assert 'source_review_history' not in compact
    assert 'unresolved' not in compact
    assert 'evidence' not in compact['rows'][0]
    assert compact['rows'][0]['source_quotes']


@pytest.mark.parametrize('evidence', [
    [{'fields': ['*', 'context.outcome'], 'sentence_ids': ['P1.S2']}],
    [{'fields': ['*'], 'sentence_ids': ['P1.S2']}, {'fields': ['context.outcome'], 'sentence_ids': ['P1.S1']}]])
def test_shared_source_selection_cannot_be_mixed_with_duplicate_field_overrides(evidence):
    value = row()
    value['evidence'] = evidence
    with pytest.raises(ValueError, match='only evidence'):
        rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog())


def test_event_percent_and_count_only_records_do_not_invent_each_other():
    source, candidate = event(), event()
    candidate['groups'][0]['counts'] = {'events': 57, 'total': 624}
    conflicts, gaps = rt.compare_result(source, candidate)
    assert not conflicts and any('counts' in x for x in gaps)


@pytest.mark.parametrize('change,path', [
    ({'measure': 'hazard_ratio', 'unit': 'ratio', 'value': .8}, 'measure'),
    ({'value': 9.4}, 'value'), ({'unit': 'proportion'}, 'unit'),
    ({'intervention': 'oxygen mask', 'reference': 'NIV'}, 'intervention'),
    ({'confidence_interval': {'level': 90.0, 'lower': -13.2, 'upper': -5.6}}, 'level'),
    ({'confidence_interval': {'level': 95.0, 'lower': -12.0, 'upper': -5.6}}, 'lower'),
    ({'p_value': {'operator': '=', 'value': .001}}, 'p_value'),
    ({'adjustment': 'adjusted', 'adjustment_description': 'age'}, 'adjustment')])
def test_effect_comparisons_preserve_endpoint_measure_direction_uncertainty(change, path):
    conflicts, _ = rt.compare_result(effect(), effect(**change))
    assert any(path in issue for issue in conflicts)


def test_unasserted_annotations_do_not_count_as_conflicts():
    conflicts, gaps = rt.compare_result(effect(), effect(confidence_interval=None, p_value=None))
    assert conflicts == gaps == []
    conflicts, gaps = rt.compare_result(effect(p_value=None), effect())
    assert not conflicts and any('p_value' in x for x in gaps)


def test_test_only_cannot_be_used_as_an_effect_size_or_a_subgroup_test():
    source = {'kind': 'test_only', 'target': 'interaction', 'comparison': 'Treatment by BMI',
              'p_value': {'operator': '=', 'value': .03}, 'test_name': None}
    conflicts, _ = rt.compare_result(source, effect())
    assert conflicts
    candidate = {**source, 'target': 'between_groups'}
    assert any('target' in x for x in rt.compare_result(source, candidate)[0])


def test_qualitative_scope_and_paraphrases_are_not_automatically_verified():
    source = {'kind': 'qualitative', 'statement': 'No serious adverse events were reported.', 'scope': 'serious events'}
    assert rt.compare_result(source, source) == ([], [])
    _, gaps = rt.compare_result(source, {**source, 'statement': 'There were no adverse effects.', 'scope': 'all harms'})
    assert gaps


def test_interim_planned_and_final_enrollment_are_different_measures():
    source = {'kind': 'count', 'measure': 'enrolled', 'value': 401, 'group': None}
    for kind, count in [('interim_enrollment', 175), ('planned_sample', 400)]:
        conflicts, _ = rt.compare_result(source, {**source, 'measure': kind, 'value': count})
        assert any('measure' in x for x in conflicts) and any('value' in x for x in conflicts)


def test_source_denominator_cannot_be_relabelled_as_final_enrollment():
    source = 'Among the 1301 patients enrolled, hypoxemia occurred in 57 of 624 patients in one group.'
    value = row({'kind': 'count', 'measure': 'enrolled', 'value': 624, 'group': None}, sid='P1.S1')
    with pytest.raises(ValueError, match='Enrollment count'):
        rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog(source))


def test_source_field_evidence_has_to_be_complete_and_exact():
    sentences = catalog()
    good = row(sid=sentences[1]['sentence_id'])
    assert rt.validate_extraction({'rows': [good], 'unresolved': []}, sentences)['rows']
    for mutation in ('omit', 'duplicate', 'unknown_field', 'unknown_id', 'duplicate_id', 'wrong_numeric_sentence'):
        bad = deepcopy(good)
        if mutation == 'omit':
            bad['evidence'].pop()
        elif mutation == 'duplicate':
            bad['evidence'].append(deepcopy(bad['evidence'][0]))
        elif mutation == 'unknown_field':
            bad['evidence'][0]['fields'] = ['result.invented']
        elif mutation == 'unknown_id':
            bad['evidence'][0]['sentence_ids'] = ['missing']
        elif mutation == 'duplicate_id':
            bad['evidence'][0]['sentence_ids'] *= 2
        else:
            next(e for e in bad['evidence'] if e['fields'] == ['result.groups.0.percent'])['sentence_ids'] = [sentences[0]['sentence_id']]
        with pytest.raises(ValueError):
            rt.validate_extraction({'rows': [bad], 'unresolved': []}, sentences)


def test_real_pdf_source_offsets_are_attached_by_python_and_not_rewritten():
    text = SOURCE.replace('oxygen mask', 'oxygen\nmask')
    sentences = catalog(text)
    parsed = rt.validate_extraction({'rows': [row(sid=sentences[1]['sentence_id'])], 'unresolved': []}, sentences)
    quote = parsed['rows'][0]['source_quotes'][0]
    assert quote['text'] == text[quote['start']:quote['end']]
    assert 'oxygen\nmask' in quote['text']


def test_obvious_source_extraction_median_to_event_rate_error_is_rejected():
    sentences = catalog('Median lowest oxygen saturation was 99% with NIV versus 97% with oxygen mask.')
    with pytest.raises(ValueError, match='Median measurements'):
        rt.validate_extraction({'rows': [row(event(99.0, 97.0), sid='P1.S1')], 'unresolved': []}, sentences)


@pytest.mark.parametrize('result,ctx,message', [
    (continuous(), context(outcome='Median saturation during intubation and 2 minutes after intubation',
        timing={'status': 'not_applicable', 'reason': 'Not primary'}), 'assessment interval'),
    (continuous(), context(population='NIV', outcome_category='not_established'), None),
    ({'kind': 'continuous', 'summary': 'median', 'unit': '%', 'groups': [
        {'group': 'NIV', 'value': 2.0, 'dispersion': None}]}, context(), 'annotation'),
    ({'kind': 'continuous', 'summary': 'median', 'unit': '%', 'groups': [
        {'group': 'NIV', 'value': 99.0, 'dispersion': {'kind': 'iqr', 'values': [1.0, 3.0]}}]}, context(), 'IQR')])
def test_live_extraction_regressions_are_checked_against_source_roles(result, ctx, message):
    text = ('The median lowest oxygen saturation during induction through 2 minutes after intubation '
            'was 99% (interquartile range, 95 to 100) in NIV and 97% (interquartile range, 89 to 100) '
            'with oxygen mask (median difference, 2%; 95% CI, 1 to 3).')
    value = row(result, sid='P1.S1', ctx=ctx)
    if message:
        with pytest.raises(ValueError, match=message):
            rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog(text))
    else:
        assert rt.validate_extraction({'rows': [value], 'unresolved': []}, catalog(text))['rows']


@pytest.mark.parametrize('change', ['missing', 'duplicate', 'bad_id', 'no_issues', 'supported_with_issues'])
def test_source_reviewer_coverage_and_evidence_are_validated(change):
    table = validated_table()
    review = supported_review(table)
    if change == 'missing':
        review['rows'] = []
    elif change == 'duplicate':
        review['rows'] *= 2
    elif change == 'bad_id':
        review['rows'][0]['sentence_ids'] = ['missing']
    elif change == 'no_issues':
        review['rows'][0]['verdict'] = 'contradicted'
    else:
        review['rows'][0]['issues'] = ['Unresolved group mapping']
    with pytest.raises(ValueError):
        rt.validate_review(review, table, catalog())


def test_source_rejected_rows_cannot_be_used_to_verify_or_contradict_claims():
    table = validated_table(continuous())
    table['rows'][0]['source_review']['verdict'] = 'contradicted'
    finding = check('Success rates were 99% and 97%.',
                    binding(continuous(), anchor='Success rates', asserted_outcome='Success rates'), table)
    assert finding['verdict'] == 'insufficient_evidence'
    assert finding['source_quotes'] == finding['sentence_ids'] == []


def test_unreported_timing_is_an_evidence_gap_not_a_source_conflict():
    table = validated_table(ctx=context(timing={'status': 'not_reported', 'reason': 'Period absent'}))
    finding = check('Hypoxemia was 9.1% versus 18.5% at 28 days.',
                    binding(asserted_timing='28 days', timing_alignment='different'), table)
    assert finding['verdict'] == 'insufficient_evidence'


def test_multiple_claims_do_not_apply_success_rate_guard_to_unrelated_measurement():
    text = 'Success rates improved. Median lowest oxygen saturation was 99% versus 97%.'
    finding = check(text, binding(continuous(), anchor='Median lowest oxygen saturation',
                                  asserted_outcome='lowest oxygen saturation'), validated_table(continuous()))
    assert finding['verdict'] == 'supported'


@pytest.mark.parametrize('mutation', ['missing_post', 'duplicate_post', 'unknown_row', 'bad_anchor', 'changed_number', 'omitted_number', 'invented_unparsed', 'invented_context'])
def test_claim_extraction_cannot_drop_posts_numbers_or_repair_the_draft(mutation):
    table = validated_table()
    answer = claims()
    posts = [{'text': 'Hypoxemia was 9.1% versus 18.5%.'}]
    if mutation == 'missing_post':
        answer['posts'] = []
    elif mutation == 'duplicate_post':
        answer['posts'] *= 2
    elif mutation == 'unknown_row':
        answer['posts'][0]['claims'][0]['result_id'] = 'R999'
    elif mutation == 'bad_anchor':
        answer['posts'][0]['claims'][0]['anchor'] = 'Not in this post'
    elif mutation == 'changed_number':
        answer['posts'][0]['claims'][0]['result'] = event(99.0, 97.0)
    elif mutation == 'omitted_number':
        posts[0]['text'] += ' P=.03.'
    elif mutation == 'invented_unparsed':
        answer['posts'][0]['unparsed_numeric_tokens'] = ['14']
    else:
        answer['posts'][0]['claims'][0]['asserted_timing'] = '28 days'
    with pytest.raises(ValueError):
        rt.validate_claims(answer, posts, table)


def test_unparsed_numbers_remain_explicitly_unverified():
    result = rt.compare_claims(claims(unparsed_numeric_tokens=['401']),
                               [{'text': 'Hypoxemia was 9.1% versus 18.5% in 401 people.'}], validated_table())
    assert [r['verdict'] for r in result['findings']] == ['supported', 'insufficient_evidence']


def test_post_numbering_is_not_mistaken_for_study_data():
    result = check('[3/8] Hypoxemia was 9.1% versus 18.5%.', binding())
    assert result['verdict'] == 'supported'


@pytest.mark.parametrize('text,operator,value', [
    ('P<.001', '<', .001), ('p = 0.03', '=', .03), ('P ≤ 0.05', '<=', .05),
    ('p-value >= .2', '>=', .2), ('P>1e-3', '>', .001)])
def test_written_p_value_operators_and_notation(text, operator, value):
    assert rt.written_pvalues(text) == [{'operator': operator, 'value': value}]


def test_extractors_cannot_change_p_value_operator_even_when_number_exists():
    source = catalog('Hypoxemia risk difference was -9.4 percentage points, 95% CI -13.2 to -5.6, P<0.001.')
    bad = row(effect(p_value={'operator': '=', 'value': .001}), sid='P1.S1')
    with pytest.raises(ValueError, match='comparator'):
        rt.validate_extraction({'rows': [bad], 'unresolved': []}, source)
    post = 'Hypoxemia risk difference was -9.4 percentage points, 95% CI -13.2 to -5.6, P<0.001.'
    claim = binding(effect(p_value={'operator': '=', 'value': .001}))
    with pytest.raises(ValueError, match='comparator'):
        rt.validate_claims(claims(claim), [{'text': post}], validated_table(effect()))


def test_qualitative_escape_hatch_cannot_hide_quantitative_findings():
    result = {'kind': 'qualitative', 'statement': 'Median saturation was 99%.', 'scope': 'saturation'}
    with pytest.raises(ValueError, match='Quantitative statements'):
        rt.validate_extraction({'rows': [row(result, sid='P1.S1')], 'unresolved': []},
                               catalog('Median saturation was 99%.'))


@pytest.mark.parametrize('result,text', [
    (event(), SOURCE),
    (continuous(), SOURCE),
    (continuous(120.0, 125.0, summary='mean', unit='mm Hg'),
     'The primary outcome in critically ill adults during intubation was mean blood pressure: NIV 120 mm Hg versus oxygen mask 125 mm Hg.'),
    (effect(), SOURCE),
    (effect(measure='hazard_ratio', unit='ratio', value=.8,
            confidence_interval={'level': 95.0, 'lower': .6, 'upper': 1.07},
            p_value={'operator': '=', 'value': .13}),
     'In critically ill adults, the primary mortality hazard ratio for NIV versus oxygen mask was 0.8 (95% CI 0.6 to 1.07; P=.13).'),
    ({'kind': 'test_only', 'target': 'interaction', 'comparison': 'Treatment by BMI',
      'p_value': {'operator': '=', 'value': .03}, 'test_name': None},
     'The treatment by BMI interaction test yielded P=.03 in critically ill adults during intubation.'),
    ({'kind': 'qualitative', 'statement': 'No serious adverse events were reported.', 'scope': 'serious events'},
     'In critically ill adults during intubation, no serious adverse events were reported.'),
    ({'kind': 'count', 'measure': 'enrolled', 'value': 401, 'group': None},
     'There were 401 critically ill adults enrolled, compared with an interim enrollment of 175 and planned sample of 400.')])
def test_all_result_types_fill_source_table_through_extraction_and_review(result, text):
    sentences = catalog(text)
    ctx = context(outcome_category='not_established')
    if result['kind'] == 'event_rate' or (result['kind'] == 'effect' and result['measure'] == 'risk_difference'):
        ctx = context()
    elif result['kind'] == 'continuous':
        ctx = context(outcome='lowest oxygen saturation' if result['summary'] == 'median' else 'blood pressure',
                      outcome_category='secondary' if result['summary'] == 'median' else 'primary')
    elif result['kind'] == 'effect':
        ctx = context(outcome='mortality', outcome_category='primary',
                      timing={'status': 'not_reported', 'reason': 'Assessment period not reported'})
    elif result['kind'] == 'test_only':
        ctx['outcome'] = 'Treatment by BMI interaction'
    elif result['kind'] == 'qualitative':
        ctx['outcome'] = 'serious adverse events'
    else:
        ctx.update(outcome='enrollment', timing={'status': 'not_reported', 'reason': 'Enrollment period not provided'})
    golden = row(result, sid=sentences[0]['sentence_id'], ctx=ctx)
    golden['evidence'] = [{'fields': [path], 'sentence_ids': [s['sentence_id'] for s in sentences]}
                          for path in rt.evidence_paths(golden)]
    calls = []
    class Model:
        def with_structured_output(self, schema, **kwargs):
            async def respond(messages):
                payload = json.loads(messages[1].content)
                calls.append(schema_name(schema))
                assert 'posts' not in payload
                return ({'rows': [source_row(golden, [s['sentence_id'] for s in sentences])], 'unresolved': []} if schema_name(schema) == 'ResultExtraction'
                        else supported_review(payload['table']))
            return RunnableLambda(respond)
    table = asyncio.run(rt.build_result_table(sentences, Model(), use_cache=False))
    assert calls == ['ResultExtraction', 'SourceTableReview']
    assert table['rows'][0]['result'] == result
    assert table['rows'][0]['source_review']['verdict'] == 'supported'


class ScriptedSourceModel:
    def __init__(self, reject=False, corrupt_once=False, fail=False):
        self.calls = []
        self.reject, self.corrupt_once, self.fail = reject, corrupt_once, fail

    def with_structured_output(self, schema, **kwargs):
        async def respond(messages):
            payload = json.loads(messages[1].content)
            self.calls.append((schema_name(schema), payload))
            if self.fail:
                raise TimeoutError('Source extraction timed out')
            if schema_name(schema) == 'ResultExtraction':
                sid = next(s['sentence_id'] for s in payload['source_sentences'] if '9.1%' in s['text'])
                r = source_row(row(), [sid])
                if self.corrupt_once and sum(n == 'ResultExtraction' for n, _ in self.calls) == 1:
                    r['sentence_ids'] = ['invented']
                return {'rows': [r], 'unresolved': []}
            if schema_name(schema) == 'SourceTableReview':
                answer = supported_review(payload['table'])
                if self.reject:
                    answer['rows'][0].update(verdict='contradicted', issues=['Group/value association is wrong'])
                return answer
            if schema_name(schema) == 'SourceRowRepair':
                original = payload['rejected_row']
                sid = next(s['sentence_id'] for s in payload['source_sentences'] if '9.1%' in s['text'])
                return {path: ([sid] if path == 'sentence_ids' else
                               original['result'] if path == 'result' else
                               original['context'][path.split('.')[1]])
                        for path in payload['allowed_fields']}
            raise AssertionError(schema_name(schema))
        return RunnableLambda(respond)


def test_independent_source_extraction_review_caching_and_mutation_isolation():
    async def exercise():
        model = ScriptedSourceModel(corrupt_once=True)
        first = await rt.build_result_table(catalog(), model)
        assert [name for name, _ in model.calls] == ['ResultExtraction', 'SourceRowRepair', 'SourceTableReview']
        assert 'unavailable source' in model.calls[1][1]['validation_error']
        assert model.calls[1][1]['allowed_fields'] == ['sentence_ids']
        for _, payload in model.calls:
            assert 'posts' not in payload and 'thread' not in payload
        assert first['rows'][0]['source_review']['verdict'] == 'supported'
        first['rows'].clear()
        second = await rt.build_result_table(catalog(), model)
        assert len(second['rows']) == 1 and len(model.calls) == 3
        other = ScriptedSourceModel()
        await rt.build_result_table(catalog(), other)
        assert len(other.calls) == 2
        await rt.build_result_table(catalog(SOURCE + ' Additional context.'), model)
        assert len(model.calls) == 5
    asyncio.run(exercise())


def test_source_rejection_is_retained_not_silently_approved():
    table = asyncio.run(rt.build_result_table(catalog(), ScriptedSourceModel(reject=True)))
    assert table['rows'][0]['source_review']['verdict'] == 'contradicted'
    assert check('Hypoxemia was 9.1% versus 18.5%.', binding(), table)['verdict'] == 'insufficient_evidence'


def test_source_review_rejection_gets_bounded_source_only_correction():
    class Correctable(ScriptedSourceModel):
        def with_structured_output(self, schema, **kwargs):
            underlying = super().with_structured_output(schema, **kwargs)
            async def respond(messages):
                answer = await underlying.ainvoke(messages)
                payload = json.loads(messages[1].content)
                reviews = sum(name == 'SourceTableReview' for name, _ in self.calls)
                if schema_name(schema) == 'SourceTableReview' and reviews == 1:
                    answer['rows'][0].update(verdict='contradicted', issues=['Correct the outcome category'])
                if schema_name(schema) == 'SourceRowRepair' and reviews:
                    assert payload['source_review_feedback']['rejected_rows'][0]['issues']
                    assert 'posts' not in payload
                return answer
            return RunnableLambda(respond)
    model = Correctable()
    table = asyncio.run(rt.build_result_table(catalog(), model))
    assert len(model.calls) == 4
    assert len(table['source_review_history']) == 2
    assert table['rows'][0]['source_review']['verdict'] == 'supported'


def test_repeated_source_review_rejection_stops_after_three_corrections():
    model = ScriptedSourceModel(reject=True)
    table = asyncio.run(rt.build_result_table(catalog(), model))
    assert len(model.calls) == 8
    assert [r['correction_round'] for r in table['source_review_history']] == [0, 1, 2, 3]
    assert table['rows'][0]['source_review']['verdict'] == 'contradicted'


def test_provider_failures_are_not_cached_or_retried_as_schema_errors():
    model = ScriptedSourceModel(fail=True)
    for _ in range(2):
        with pytest.raises(TimeoutError):
            asyncio.run(rt.build_result_table(catalog(), model))
    assert len(model.calls) == 2


def test_result_table_from_another_source_cannot_be_reused():
    with pytest.raises(ValueError, match='different source'):
        asyncio.run(rt.verify_result_claims([{'text': 'Hypoxemia.'}], catalog(SOURCE + ' Other.'),
                                           ScriptedSourceModel(), table=validated_table()))


def test_empty_sources_are_explicit_and_do_not_call_a_model():
    model = ScriptedSourceModel(fail=True)
    result = asyncio.run(rt.build_result_table([], model))
    assert not result['rows'] and result['coverage'] == 'No source sentences supplied'
    assert model.calls == []


def test_source_only_context_is_carried_across_long_source_batches():
    sentences = catalog('The primary outcome was 28-day mortality. ' +
                         'Unrelated background ' * 600 + '. Mortality occurred in 9.1% versus 18.5%.')
    batches = rt.extraction_batches(sentences)
    assert len(batches) > 1
    definition = sentences[0]['sentence_id']
    assert all(definition in {s['sentence_id'] for s in batch} for batch in batches)
    assert all(len({s['sentence_id'] for s in batch}) == len(batch) for batch in batches)


def test_schema_retry_exhaustion_preserves_rejected_output_and_does_not_cache(caplog):
    calls = []
    class Model:
        def with_structured_output(self, schema, **kwargs):
            async def respond(messages):
                calls.append(json.loads(messages[1].content))
                return {'rows': {'invented': 'Rejected raw output'}, 'unresolved': []}
            return RunnableLambda(respond)
    model = Model()
    with caplog.at_level('WARNING', logger='AXA.validation'):
        table = asyncio.run(rt.build_result_table(catalog(), model))
    assert table['status'] == 'partial' and not table['rows']
    assert len(calls) == 4
    assert calls[0]['validation_correction'] is None
    assert calls[0]['rejected_output'] is None
    assert calls[1]['validation_correction']
    assert calls[1]['rejected_output']['rows']['invented'] == 'Rejected raw output'
    assert table['extraction_errors'][0]['rejected_output']['rows']['invented'] == 'Rejected raw output'
    assert len([r for r in caplog.records if hasattr(r, 'validation_details')]) == 4
    assert not any(key[0] == id(model) for key in rt._TABLE_CACHE)


def test_cache_bound_and_different_model_identity():
    async def exercise():
        for _ in range(18):
            await rt.build_result_table(catalog(), ScriptedSourceModel())
        assert len(rt._TABLE_CACHE) == 16
    asyncio.run(exercise())


@pytest.mark.parametrize('tokens', [['not numeric'], ['nan'], ['inf'], ['401 people']])
def test_unparsed_tokens_cannot_crash_decimal_comparisons(tokens):
    with pytest.raises(ValidationError):
        rt.ThreadResultClaims.model_validate(claims(unparsed_numeric_tokens=tokens))


def test_result_table_conflict_overrides_generous_legacy_audit_and_caps_scores():
    class Model(ScriptedSourceModel):
        def with_structured_output(self, schema, **kwargs):
            if schema_name(schema) not in ('ThreadResultClaims', 'FactualityAudit', 'ClaimMatches'):
                return super().with_structured_output(schema, **kwargs)
            async def respond(messages):
                if schema_name(schema) == 'ClaimMatches':
                    return match_claims(json.loads(messages[1].content))
                if schema_name(schema) == 'ThreadResultClaims':
                    return model_claims(binding(event(18.5, 9.1)))
                return {'posts': [{'post_number': 1, 'no_factual_claims_reason': '', 'claims': [{
                    'verdict': 'supported', 'severity': 'minor', 'affected_criterion': 'results_relevance',
                    'sentence_ids': ['P1.S2'], 'explanation': 'An overgenerous semantic auditor.'}]}]}
            return RunnableLambda(respond)
    audit = asyncio.run(audit_thread([{'text': 'Hypoxemia was 18.5% with NIV versus 9.1% with oxygen mask.'}],
                                     [{'chunk_id': 'P1', 'chunk_text': SOURCE}], Model()))
    assert audit['verification_version'] == '5-independent-result-claims'
    assert audit['major_contradictions'] == 1
    assert audit['result_table']['rows'][0]['source_review']['verdict'] == 'supported'
    assert audit['result_checks'][0]['findings'][0]['verdict'] == 'contradicted'
    corrections = factual_corrections(audit)
    assert corrections and 'Result table:' in corrections[0]['explanation']
    scores = {'results_relevance': {'score': 10, 'reason': 'Fluent'},
              'paper_methodology': {'score': 10, 'reason': 'Fluent'}}
    capped, _ = apply_factuality_caps(scores, audit)
    assert capped['results_relevance']['score'] == capped['paper_methodology']['score'] == 2
