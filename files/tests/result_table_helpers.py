"""Explicit golden records for result-table tests, not an extraction implementation."""
from utils.result_table_utils import evidence_paths


def schema_name(schema):
    name = schema['title'] if isinstance(schema, dict) else schema.__name__
    return 'ResultExtraction' if name == 'SourceResultExtraction' else name


def source_row(value, ids):
    return {'context': value['context'], 'result': value['result'], 'sentence_ids': ids}


def context(**changes):
    return {'outcome': 'hypoxemia', 'population': 'critically ill adults',
            'analysis_scope': 'overall', 'subgroup': None, 'outcome_category': 'primary',
            'timing': {'status': 'reported', 'description': 'during intubation'}, **changes}


def event(a=9.1, b=18.5):
    return {'kind': 'event_rate', 'groups': [
        {'group': 'NIV', 'percent': a, 'counts': None},
        {'group': 'oxygen mask', 'percent': b, 'counts': None}]}


def continuous(a=99.0, b=97.0, **changes):
    return {'kind': 'continuous', 'summary': 'median', 'unit': '%', 'groups': [
        {'group': 'NIV', 'value': a, 'dispersion': None},
        {'group': 'oxygen mask', 'value': b, 'dispersion': None}], **changes}


def effect(**changes):
    return {'kind': 'effect', 'measure': 'risk_difference', 'value': -9.4,
            'unit': 'percentage_points', 'intervention': 'NIV', 'reference': 'oxygen mask',
            'adjustment': 'unadjusted', 'adjustment_description': None,
            'confidence_interval': {'level': 95.0, 'lower': -13.2, 'upper': -5.6},
            'p_value': {'operator': '<', 'value': 0.001}, **changes}


def row(result=None, sid='S1', ctx=None):
    value = {'context': ctx or context(), 'result': result or event(), 'evidence': []}
    value['evidence'] = [{'fields': [path], 'sentence_ids': [sid]} for path in evidence_paths(value)]
    return value


def binding(result=None, **changes):
    return {'result_id': 'R1', 'outcome_alignment': 'same', 'population_alignment': 'unstated',
            'timing_alignment': 'unstated', 'explanation': 'Same source endpoint.',
            'asserted_category': None, 'asserted_analysis_scope': None,
            'asserted_subgroup': None, 'asserted_timing': None, 'asserted_population': None,
            'asserted_outcome': 'Hypoxemia', 'anchor': 'Hypoxemia',
            'result': result or event(), **changes}


def claims(binding_value=None, number=1, **changes):
    return {'posts': [{'post_number': number, 'claims': [binding_value or binding()],
                      'unparsed_numeric_tokens': [], 'unresolved_claims': [],
                      'reason': 'All written numeric values extracted.', **changes}]}


def model_claims(*args, **kwargs):
    value = claims(*args, **kwargs)
    for post in value['posts']:
        del post['unparsed_numeric_tokens']
        for claim in post['claims']:
            for key in ('result_id', 'outcome_alignment', 'population_alignment', 'timing_alignment', 'explanation'):
                del claim[key]
    return value


def match_claims(payload):
    matches = []
    for item in payload['assertions']:
        match = {'claim_id': item['claim_id'], 'result_id': 'R1',
                 'outcome_alignment': 'same', 'explanation': 'Same synthetic endpoint.'}
        for key in ('population', 'timing'):
            if item['assertion']['asserted_' + key] is not None:
                match[key + '_alignment'] = 'same'
        matches.append(match)
    return {'matches': matches}


def supported_review(table):
    return {'rows': [{'result_id': r['result_id'], 'verdict': 'supported', 'issues': [],
                      'sentence_ids': [q['sentence_id'] for q in r['source_quotes']]}
                     for r in table['rows']], 'omitted_results': []}
