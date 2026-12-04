"""Summarize recorded comparison costs without generation or judge calls."""
import argparse
import csv
import json
from pathlib import Path


TOKEN_FIELDS = ('input_tokens', 'output_tokens', 'total_tokens')
MEASURES = ('generation_seconds', 'authoring_seconds', 'evaluation_seconds', *TOKEN_FIELDS)


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8-sig')) if path.exists() else {}


def summarize_usage(path):
    """Missing metadata is unknown; never silently turn it into zero tokens."""
    calls = []
    if path.exists():
        for line in path.read_text(encoding='utf-8-sig').splitlines():
            if line.strip():
                calls.extend(json.loads(line).get('usage', []))
    totals = {}
    for field in TOKEN_FIELDS:
        values = [call[field] for call in calls if isinstance(call, dict)
                  and isinstance(call.get(field), (int, float))]
        totals[field] = sum(values) if values else None
        totals[field + '_calls'] = len(values)
    return {**totals, 'recorded_calls': len(calls)}


def aggregate(rows):
    result = {'trials': len(rows),
              'finished_trials': sum(row['generation_status'] == 'finished' for row in rows)}
    for field in MEASURES:
        values = [row[field] for row in rows if row[field] is not None]
        result[field] = {'total': sum(values) if values else None,
                         'mean': sum(values) / len(values) if values else None,
                         'observations': len(values)}
    return result


def create_report(root):
    root = Path(root)
    summary = read_json(root / 'summary.json')
    rows = []
    for attempt in summary['attempts']:
        folder = root / attempt['case'] / attempt['system'] / str(attempt['attempt'])
        generation = read_json(folder / 'generation.json')
        provenance = read_json(folder / 'provenance.json')
        score = read_json(folder / 'score.json')
        retained = read_json(folder / 'retained_score.json')
        rows.append({'paper': attempt['case'], 'system': attempt['system'],
                     'trial': attempt['attempt'],
                     'generation_status': generation.get('status', 'missing'),
                     'generation_seconds': generation.get('elapsed_seconds'),
                     'authoring_seconds': provenance.get('wall_clock_seconds'),
                     'evaluation_seconds': score.get('elapsed_seconds', retained.get('elapsed_seconds')),
                     **summarize_usage(folder / 'usage.jsonl')})
    systems = {name: aggregate([r for r in rows if r['system'] == name])
               for name in summary['systems']}
    papers = {paper: {name: aggregate([r for r in rows if r['paper'] == paper and r['system'] == name])
                      for name in systems}
              for paper in summary['reference']['case_scores']}
    references = {paper: read_json(root / paper / 'reference_score.json').get('elapsed_seconds')
                  for paper in papers}
    # Judge traces contain usage but no paper/trial association. Report the log
    # total separately instead of inventing per-trial attribution.
    judge_calls = []
    seen = set()
    trace = root / 'judge_model_calls.jsonl'
    if trace.exists():
        for index, line in enumerate(trace.read_text(encoding='utf-8-sig').splitlines()):
            if not line.strip():
                continue
            record = json.loads(line)
            key = record.get('run_id') or f'line-{index}'
            if key in seen:
                continue
            seen.add(key)
            judge_calls.extend((output.get('message') or {}).get('usage_metadata')
                               for output in record.get('outputs', []))
    judge_totals = {field: sum(values) if (values := [u[field] for u in judge_calls
                          if isinstance(u, dict) and isinstance(u.get(field), (int, float))]) else None
                    for field in TOKEN_FIELDS}
    report = {'source': str(root.resolve()), 'trials': rows, 'by_system': systems,
              'by_paper_and_system': papers, 'reference_evaluation_seconds': references,
              'judge_log_totals': {**judge_totals, 'recorded_calls': len(judge_calls)},
              'averaging': 'Arithmetic mean across trials with measurements, including failed trials; not paper-weighted.',
              'token_scope': 'Recorded generation model calls, including in-run planning/critic/repair calls; excludes post-hoc judging.',
              'judge_scope': 'Whole judge log, including references and any historical/repeated calls; not attributable to individual trials.'}
    (root / 'usage_summary.json').write_text(json.dumps(report, indent=2) + '\n', encoding='utf-8')
    with (root / 'usage_trials.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    def fmt(value):
        return 'N/A' if value is None else f'{value:,.2f}'

    def average_cells(data):
        return ' | '.join(fmt(data[field]['mean']) for field in MEASURES)

    lines = ['# Comparison time and token usage', '',
             'Times are seconds. Token counts are generation-side usage only; evaluation is separate.', '',
             '- Failed trials are included wherever measurements exist. N/A means unavailable, never zero.',
             '- Means give each measured trial equal weight. They exclude missing measurements.',
             '- Generation time includes workflow overhead; it is not inference-only time.',
             '- Fixed Codex baselines have authoring wall-clock time, which includes reading, reasoning and tools; '
             'it is separate from automated generation time. Their token counts are unavailable.',
             '- Token sums cover calls with reported metadata. Calls that fail before reporting usage may consume unrecorded tokens.',
             '- These totals describe saved artifacts, not necessarily all historical reruns or overall experiment wall-clock time.', '',
             '## Averages by architecture', '',
             '| System | Finished / trials | Generation s | Codex authoring s | Evaluation s | Input tokens | Output tokens | Total tokens |',
             '|---|---:|---:|---:|---:|---:|---:|---:|']
    for name, data in systems.items():
        lines.append(f'| {name} | {data["finished_trials"]}/{data["trials"]} | {average_cells(data)} |')
    lines += ['', '### Measurement coverage', '',
              '| System | Generation times | Authoring times | Evaluation times | Token-bearing trials | Calls with total-token metadata / recorded calls |',
              '|---|---:|---:|---:|---:|---:|']
    for name, data in systems.items():
        selected = [r for r in rows if r['system'] == name]
        coverage = [str(data[f]['observations']) for f in ('generation_seconds', 'authoring_seconds', 'evaluation_seconds', 'total_tokens')]
        lines.append(f'| {name} | ' + ' | '.join(coverage) +
                     f' | {sum(r["total_tokens_calls"] for r in selected)}/{sum(r["recorded_calls"] for r in selected)} |')
    lines += ['', '## Averages by paper and architecture', '',
              '| Paper | System | Trials | Generation s | Codex authoring s | Evaluation s | Input tokens | Output tokens | Total tokens |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for paper, groups in papers.items():
        for name, data in groups.items():
            lines.append(f'| {paper} | {name} | {data["trials"]} | {average_cells(data)} |')
    lines += ['', '## Individual trials', '',
              '| Paper | System | Trial | Generation status | Generation s | Codex authoring s | Evaluation s | Input tokens | Output tokens | Total tokens |',
              '|---|---|---:|---|---:|---:|---:|---:|---:|---:|']
    for row in rows:
        values = ' | '.join(fmt(row[field]) for field in MEASURES)
        lines.append(f'| {row["paper"]} | {row["system"]} | {row["trial"]} | {row["generation_status"]} | {values} |')
    lines += ['', '## Reference evaluation', '', '| Paper | Evaluation seconds |', '|---|---:|']
    lines.extend(f'| {paper} | {fmt(seconds)} |' for paper, seconds in references.items())
    lines += ['', '## Judge-log token totals', '', report['judge_scope'], '',
              f'Recorded calls: {len(judge_calls)}; input tokens: {fmt(judge_totals["input_tokens"])}; '
              f'output tokens: {fmt(judge_totals["output_tokens"])}; total tokens: {fmt(judge_totals["total_tokens"])}.', '',
              'Raw trial data: `usage_trials.csv`. Full aggregates and observation counts: `usage_summary.json`.', '']
    (root / 'usage_summary.md').write_text('\n'.join(lines), encoding='utf-8')
    return report


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=Path(__file__).resolve().parent /
                        'evaluation_results/comparison-full-manual-review')
    args = parser.parse_args()
    create_report(args.output)
    print(args.output / 'usage_summary.md')
