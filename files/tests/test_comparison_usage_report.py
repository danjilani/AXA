import json

from comparison_usage_report import aggregate, create_report, summarize_usage, MEASURES


def test_usage_preserves_missing_metadata_and_reports_coverage(tmp_path):
    path = tmp_path / 'usage.jsonl'
    assert summarize_usage(path)['total_tokens'] is None
    path.write_text(json.dumps({'usage': [None, {'input_tokens': 20, 'output_tokens': 5,
                                                'total_tokens': 25}]}) + '\n', encoding='utf-8')
    result = summarize_usage(path)
    assert result['total_tokens'] == 25
    assert result['recorded_calls'] == 2 and result['total_tokens_calls'] == 1


def test_averages_include_failures_but_exclude_missing_measurements():
    rows = [{**dict.fromkeys(MEASURES), 'generation_status': status,
             'generation_seconds': seconds, 'total_tokens': tokens}
            for status, seconds, tokens in [('finished', 10, 100), ('error', 30, 300),
                                            ('error', None, None)]]
    result = aggregate(rows)
    assert result['finished_trials'] == 1 and result['trials'] == 3
    assert result['generation_seconds'] == {'total': 40, 'mean': 20, 'observations': 2}
    assert result['total_tokens']['mean'] == 200
    assert result['authoring_seconds']['mean'] is None


def test_report_keeps_authoring_generation_and_judge_costs_separate(tmp_path):
    def save(relative, data):
        path = tmp_path / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data), encoding='utf-8')

    save('summary.json', {'attempts': [{'case': 'paper', 'system': 'codex_fullpaper', 'attempt': 1}],
                          'systems': {'codex_fullpaper': {}},
                          'reference': {'case_scores': {'paper': {}}}})
    save('paper/codex_fullpaper/1/generation.json', {'status': 'finished'})
    save('paper/codex_fullpaper/1/provenance.json', {'wall_clock_seconds': 70})
    save('paper/codex_fullpaper/1/score.json', {'elapsed_seconds': 20})
    save('paper/reference_score.json', {'elapsed_seconds': 30})
    call = {'run_id': 'same-call', 'outputs': [{'message': {'usage_metadata': {
        'input_tokens': 100, 'output_tokens': 10, 'total_tokens': 110}}}]}
    (tmp_path / 'judge_model_calls.jsonl').write_text((json.dumps(call) + '\n') * 2, encoding='utf-8')
    report = create_report(tmp_path)
    row = report['trials'][0]
    assert row['authoring_seconds'] == 70 and row['generation_seconds'] is None
    assert row['total_tokens'] is None and row['evaluation_seconds'] == 20
    assert report['reference_evaluation_seconds']['paper'] == 30
    assert report['judge_log_totals']['total_tokens'] == 110
    assert report['judge_log_totals']['recorded_calls'] == 1
    assert (tmp_path / 'usage_trials.csv').exists()
    assert 'N/A' in (tmp_path / 'usage_summary.md').read_text(encoding='utf-8')
