"""Live fault injection: repair PREOXI's median-as-rate error, then compare values.

The initial faulty row and comparison assertions are curated, not model outputs.
Only the targeted repair and independent source review are live model calls.
"""
import argparse
import asyncio
from copy import deepcopy
from pathlib import Path
import time

from langchain_openai import ChatOpenAI

from validate_result_tables import Trace, probes, write
from utils.factuality_utils import source_sentences
from utils import result_table_builder as builder
from utils import result_table_utils as rt


async def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    passages = probes()['preoxi_median']['passages']
    catalog = source_sentences(passages)
    write(args.output / 'source.json', passages)
    model = ChatOpenAI(model=args.model, base_url=args.endpoint, api_key='ollama',
                       temperature=0, timeout=args.timeout, max_retries=0, max_tokens=2048,
                       callbacks=[Trace(args.output / 'model_calls.jsonl')])
    groups = ['noninvasive-ventilation group', 'oxygen-mask group']
    seeded = {'context': {'outcome': 'lowest oxygen saturation',
        'population': 'not reported in supplied source', 'analysis_scope': 'overall',
        'subgroup': None, 'outcome_category': 'secondary', 'timing': {'status': 'reported',
        'description': 'between induction of anesthesia and 2 minutes after tracheal intubation'}},
        'result': {'kind': 'event_rate', 'groups': [
            {'group': group, 'percent': value, 'counts': None}
            for group, value in zip(groups, (99., 97.))]},
        'sentence_ids': [catalog[0]['sentence_id']]}
    write(args.output / 'seeded_fault.json', seeded)
    schema = builder.source_schema(catalog)[1]
    history, errors = [], []
    started = time.perf_counter()
    row, gaps = await builder.process_row(seeded, catalog, model, schema, 'R1', 1, history, errors)
    report = {'model': args.model, 'mode': 'seeded fault; live repair/review; curated Python comparisons',
              'elapsed_seconds': time.perf_counter() - started, 'comparisons': [], 'unresolved': gaps}
    write(args.output / 'row.json', row)
    write(args.output / 'repair_history.json', {'reviews': history, 'errors': errors})
    approved = row is not None and row['source_review']['verdict'] == 'supported'
    if approved:
        def continuous(summary='median', values=(99., 97.)):
            return {'kind': 'continuous', 'summary': summary, 'unit': '%', 'groups': [
                {'group': group, 'value': value, 'dispersion': None}
                for group, value in zip(groups, values)]}
        assertions = [('correct median', continuous(), False),
                      ('median called success rate', seeded['result'], True),
                      ('median called mean', continuous('mean'), True),
                      ('swapped group values', continuous(values=(97., 99.)), True)]
        for name, assertion, should_conflict in assertions:
            # Aliases change names only, never values; expected values are hand
            # specified above and are not copied from the repaired answer table.
            assertion = rt.canonicalize_groups(deepcopy(assertion), row['result'])
            conflicts, missing = rt.compare_result(row['result'], assertion)
            report['comparisons'].append({'name': name, 'expected_conflict': should_conflict,
                'conflicts': conflicts, 'gaps': missing,
                'passed': bool(conflicts) == should_conflict and not missing})
    report['passed'] = approved and len(report['comparisons']) == 4 and all(
        result['passed'] for result in report['comparisons'])
    write(args.output / 'report.json', report)
    (args.output / 'report.md').write_text('\n'.join([
        '# Live targeted median repair', '',
        'Fault is seeded. Repair and source review use the real model. Claims are curated Python assertions, not LLM extractions.', '',
        f'Model: `{args.model}`; approved source row: {approved}; elapsed: {report["elapsed_seconds"]:.1f}s.', '',
        '| Comparison | Passed |', '|---|---|',
        *[f'| {item["name"]} | {item["passed"]} |' for item in report['comparisons']], '',
        f'Overall diagnostic passed: {report["passed"]}.', '']), encoding='utf-8')
    print(f'Targeted repair passed={report["passed"]}, {report["elapsed_seconds"]:.1f}s', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='axa-local')
    parser.add_argument('--endpoint', default='http://localhost:11434/v1')
    parser.add_argument('--timeout', type=float, default=1200)
    asyncio.run(run(parser.parse_args()))
