"""Reproducible live Ollama checks on exact local paper excerpts, not mocked output.

This is a small diagnostic benchmark, not proof of general extraction accuracy.
Every request, raw response, timing, table and comparison is saved for inspection.
"""
import argparse
import asyncio
import json
import os
from pathlib import Path
import time

from langchain_core.callbacks import BaseCallbackHandler
from langchain_openai import ChatOpenAI

from utils.factuality_utils import source_sentences
from utils.result_table_utils import (build_result_table, verify_result_claims, table_markdown,
                                    validate_extraction, validate_review, digest, VERSION)

BASE = Path(__file__).resolve().parent


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, default=str) + '\n', encoding='utf-8')


def excerpt(text, start, end, chunk_id):
    left = text.index(start)
    right = text.index(end, left)
    return {'chunk_id': chunk_id, 'offset': left, 'chunk_text': text[left:right]}


def probes():
    preoxi = (BASE / 'documents/PREOXI/paper/paper.txt').read_text(encoding='utf-8')
    challenge = (BASE / 'documents/CHALLENGE/paper/paper.txt').read_text(encoding='utf-8')
    return {
        'preoxi_median': {
            'passages': [excerpt(preoxi, 'The median lowest oxygen saturation',
                                 'The results of prespecified subgroup', 'P1')],
            'expected_kind': 'continuous', 'expected_numbers': [99.0, 97.0],
            'expected_summary': 'median', 'expected_category': 'secondary',
            'posts': [
                ('The median lowest oxygen saturation was 99% with noninvasive ventilation versus 97% with an oxygen mask.', 'supported'),
                ('Success rates were 99% with noninvasive ventilation versus 97% with an oxygen mask.', 'contradicted'),
                ('The mean lowest oxygen saturation was 99% with noninvasive ventilation versus 97% with an oxygen mask.', 'contradicted'),
                ('The median lowest oxygen saturation was 97% with noninvasive ventilation versus 99% with an oxygen mask.', 'contradicted')],
        },
        'preoxi_primary': {
            'passages': [excerpt(preoxi, 'The primary outcome was hy', 'Cardiac arrest occurred', 'P1')],
            'expected_kind': 'event_rate', 'expected_numbers': [9.1, 18.5],
            'expected_summary': None, 'expected_category': 'primary',
            'posts': [
                ('Hypoxemia occurred in 9.1% with noninvasive ventilation versus 18.5% with an oxygen mask.', 'supported'),
                ('Hypoxemia occurred in 18.5% with noninvasive ventilation versus 9.1% with an oxygen mask.', 'contradicted'),
                ('The absolute risk difference in hypoxemia was -9.4 percentage points for noninvasive ventilation versus oxygen mask (95% CI -13.2 to -5.6; P<0.001).', 'supported'),
                ('The absolute risk difference in hypoxemia was -9.4 percentage points for noninvasive ventilation versus oxygen mask (95% CI -13.2 to -5.6; P=0.001).', 'contradicted')],
        },
        'challenge_survival': {
            'passages': [excerpt(challenge, 'Results support longer overall survival', 'Musculo-', 'P1')],
            'expected_kind': 'effect', 'expected_numbers': [0.63],
            'expected_summary': 'hazard_ratio', 'expected_category': 'not_established',
            'posts': [
                ('The hazard ratio for death was 0.63 for exercise versus health education (95% CI 0.43 to 0.94).', 'supported'),
                ('The hazard ratio for death was 0.63 for exercise versus health education (95% CI 0.43 to 0.90).', 'contradicted'),
                ('Exercise reduced the absolute risk of death by 0.63 percentage points compared with health education.', 'contradicted')],
        },
    }


class Trace(BaseCallbackHandler):
    def __init__(self, path):
        self.path, self.started = path, {}

    def record(self, data):
        with self.path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(data, default=str, ensure_ascii=False) + '\n')

    def on_chat_model_start(self, serialized, messages, *, run_id, **kwargs):
        self.started[run_id] = time.perf_counter()
        self.record({'event': 'start', 'run_id': str(run_id),
                     'messages': [[m.content for m in batch] for batch in messages]})

    def on_llm_end(self, response, *, run_id, **kwargs):
        self.record({'event': 'end', 'run_id': str(run_id),
                     'elapsed_seconds': time.perf_counter() - self.started.pop(run_id, time.perf_counter()),
                     'outputs': [g.text for batch in response.generations for g in batch],
                     'usage': [g.message.usage_metadata for batch in response.generations for g in batch]})

    def on_llm_error(self, error, *, run_id, **kwargs):
        self.record({'event': 'error', 'run_id': str(run_id), 'error': repr(error)})


async def run(args):
    args.output.mkdir(parents=True, exist_ok=False)
    write(args.output / 'process.json', {'pid': os.getpid(), 'script': str(Path(__file__).resolve())})
    trace = Trace(args.output / 'model_calls.jsonl')
    model = ChatOpenAI(model=args.model, base_url=args.endpoint, api_key='ollama',
                       temperature=0, timeout=args.timeout, max_retries=0, callbacks=[trace],
                       max_tokens=args.max_output_tokens)
    results = []
    for name, probe in probes().items():
        if args.cases and name not in args.cases:
            continue
        print(f'Live source extraction: {name}', flush=True)
        folder = args.output / name
        folder.mkdir()
        write(folder / 'source.json', probe['passages'])
        started = time.perf_counter()
        report = {'case': name, 'model': args.model, 'mocked': False, 'claims': []}
        try:
            catalog = source_sentences(probe['passages'])
            cached = args.source_table_dir / name / 'result_table.json' if args.source_table_dir else None
            if cached is not None and cached.exists():
                table = json.loads(cached.read_text(encoding='utf-8'))
                if table['source_hash'] != digest(catalog) or table['version'] != VERSION:
                    raise ValueError('Saved table source/version does not match this diagnostic')
                validated = validate_extraction({'rows': [{k: row[k] for k in ('context', 'result', 'evidence')}
                    for row in table['rows']], 'unresolved': table['unresolved']}, catalog)
                review = validate_review(table['source_review'], validated, catalog)
                for row, rebuilt in zip(table['rows'], validated['rows']):
                    if row['result_id'] != rebuilt['result_id'] or row['source_quotes'] != rebuilt['source_quotes']:
                        raise ValueError('Saved table source identities or quotations changed')
                    if row['source_review'] != next(r for r in review['rows'] if r['result_id'] == row['result_id']):
                        raise ValueError('Saved row review differs from table review')
                report['source_table_origin'] = str(cached.resolve())
                report['source_table_revalidated'] = True
            else:
                table = await build_result_table(catalog, model, use_cache=False)
                report['source_table_origin'] = 'Fresh live extraction and source review'
            report['source_table_hash'] = digest(table)
            write(folder / 'result_table.json', table)
            (folder / 'result_table.md').write_text(table_markdown(table), encoding='utf-8')
            def expected(row):
                value = row['result']
                numbers = ([g.get('percent', g.get('value')) for g in value['groups']]
                           if 'groups' in value else [value.get('value')])
                return (value['kind'] == probe['expected_kind']
                        and sorted(numbers) == sorted(probe['expected_numbers'])
                        and (probe['expected_summary'] is None or
                             value.get('summary', value.get('measure')) == probe['expected_summary'])
                        and row['context']['outcome_category'] == probe['expected_category']
                        and row['source_review']['verdict'] == 'supported')
            report['extraction_passed'] = any(expected(row) for row in table['rows'])
            for offset in range(0, len(probe['posts']), 3):
                group = probe['posts'][offset:offset + 3]
                checked = await verify_result_claims([{'text': text} for text, _ in group], catalog,
                                                     model, offset=offset, table=table)
                write(folder / f'checks_{offset}.json', checked)
                for index, (text, desired) in enumerate(group, offset + 1):
                    findings = [f['verdict'] for f in checked['findings'] if f['post_number'] == index]
                    actual = ('contradicted' if 'contradicted' in findings else
                              'insufficient_evidence' if 'insufficient_evidence' in findings or not findings else 'supported')
                    report['claims'].append({'text': text, 'expected': desired, 'actual': actual,
                                             'passed': actual == desired})
            report['status'] = 'passed' if report['extraction_passed'] and all(c['passed'] for c in report['claims']) else 'failed'
        except Exception as error:
            report.update(status='error', error=f'{type(error).__name__}: {error}')
        report['elapsed_seconds'] = time.perf_counter() - started
        write(folder / 'report.json', report)
        results.append(report)
        write(args.output / 'report.json', results)
        print(f'{name}: {report["status"]}, {report["elapsed_seconds"]:.1f}s', flush=True)
    lines = ['# Live result-table verification', '',
             f'Model: `{args.model}`; real local calls, temperature 0. Exact source excerpts are saved.', '',
             'This small diagnostic is not an estimate of whole-paper or general clinical accuracy.', '',
             '| Case | Extraction | Correct claim verdicts | Status | Seconds |', '|---|---|---:|---|---:|']
    for report in results:
        lines.append(f'| {report["case"]} | {report.get("extraction_passed", "error")} | '
                     f'{sum(c["passed"] for c in report["claims"])}/{len(report["claims"])} | '
                     f'{report["status"]} | {report["elapsed_seconds"]:.1f} |')
    (args.output / 'report.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    return results


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--model', default='axa-local')
    parser.add_argument('--endpoint', default='http://localhost:11434/v1')
    parser.add_argument('--timeout', type=float, default=1200)
    parser.add_argument('--max-output-tokens', type=int, default=4096,
                        help='Bound each diagnostic response; truncation remains a visible failure')
    parser.add_argument('--source-table-dir', type=Path,
                        help='Reuse saved live source tables after source/schema/quote validation; provenance is recorded')
    parser.add_argument('--cases', nargs='+', choices=['preoxi_median', 'preoxi_primary', 'challenge_survival'])
    args = parser.parse_args()
    asyncio.run(run(args))
