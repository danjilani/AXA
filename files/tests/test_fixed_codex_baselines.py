"""Fixed artifacts must remain source-bound and must not become fake repeated trials."""
import asyncio

import pytest

import AXA_compare as comparison
from utils.comparison_utils import CRITERIA, fingerprint


def fixture_baseline(tmp_path):
    paper = tmp_path / 'paper.txt'
    paper.write_text('A full scientific paper.', encoding='utf-8')
    case = {'id': 'example', 'sources': [str(paper)]}
    root = tmp_path / 'baselines'
    state = {'complete': True, 'thread_posts': [{'text': 'A complete finding.'}] * 8}
    provenance = {'paper_hash': fingerprint(paper.read_text(encoding='utf-8')),
                  'state_hash': fingerprint(state)}
    comparison.write_json(root / 'example/state.json', state)
    comparison.write_json(root / 'example/provenance.json', provenance)
    return root, case, state, provenance


def test_all_comparison_cases_have_valid_fixed_eight_post_baselines():
    cases = comparison.read_json(comparison.BASE / 'evaluation_cases.json')
    assert len(cases) == 6
    for case in cases:
        case['sources'] = [str(comparison.BASE / 'documents' / case['directory'] / 'paper/paper.txt')]
        state, provenance = comparison.load_fixed_codex(
            comparison.BASE / 'documents/codex_tweets/eight_post_threads', case)
        assert state['complete'] and len(state['thread_posts']) == 8
        assert provenance['paper_hash']
        if case['id'] == 'peptic':
            assert provenance['evaluation_role'] == 'development'
            assert provenance['prior_conversation_exposure']


def test_source_and_content_changes_are_rejected(tmp_path):
    root, case, state, provenance = fixture_baseline(tmp_path)
    loaded, _ = comparison.load_fixed_codex(root, case)
    assert loaded['thread_posts'][0]['text'].startswith('[1/8] ')
    assert len(loaded['thread_posts']) == 8
    state['thread_posts'][0]['text'] = 'An edited finding.'
    comparison.write_json(root / 'example/state.json', state)
    with pytest.raises(ValueError, match='content'):
        comparison.load_fixed_codex(root, case)
    provenance['state_hash'] = fingerprint(state)
    comparison.write_json(root / 'example/provenance.json', provenance)
    comparison.Path(case['sources'][0]).write_text('A different paper.', encoding='utf-8')
    with pytest.raises(ValueError, match='paper hash'):
        comparison.load_fixed_codex(root, case)


@pytest.mark.parametrize('posts', [[{'text': 'Short thread.'}] * 7,
                                  [{'text': 'x' * 275}] * 8])
def test_fixed_count_and_final_numbered_length(tmp_path, posts):
    root, case, state, provenance = fixture_baseline(tmp_path)
    state['thread_posts'] = posts
    provenance['state_hash'] = fingerprint(state)
    comparison.write_json(root / 'example/state.json', state)
    comparison.write_json(root / 'example/provenance.json', provenance)
    with pytest.raises(ValueError):
        comparison.load_fixed_codex(root, case)


def test_import_once_without_cli_then_score_once_with_k_one(tmp_path, monkeypatch):
    root, case, _, _ = fixture_baseline(tmp_path)
    output = tmp_path / 'results'
    args = comparison.build_parser().parse_args(['generate', '--output', str(output),
        '--systems', 'codex_fullpaper', '--codex-baseline-dir', str(root)])
    state, provenance = comparison.load_fixed_codex(root, case)
    case['fixed_baseline_hash'] = fingerprint({'state': state, 'provenance': provenance})
    reference = tmp_path / 'reference.json'
    comparison.write_json(reference, {'posts': [{'text': 'Reference.'}]})
    case['reference'] = str(reference)
    config = {**vars(args), 'cases': [case]}
    plan = {'config': config, 'identity': 'fixed-test'}

    def forbidden(*args, **kwargs):
        pytest.fail('Fixed baseline import must not call a generator')

    monkeypatch.setattr(comparison, 'generate_codex', forbidden)
    monkeypatch.setattr(comparison, 'bounded_process', forbidden)
    comparison.generate(args, plan)
    assert (output / 'example/codex_fullpaper/1/state.json').exists()
    assert not (output / 'example/codex_fullpaper/2').exists()
    assert comparison.attempt_count(config, 'codex_fullpaper') == 1
    assert comparison.attempt_count(config, 'axa_final') == 3
    assert comparison.metric_k({'k': 3}, 'codex_fullpaper') == 3  # Historical CLI plans.
    calls = []

    async def grade(path, posts, *unused):
        calls.append(path)
        n = 7 if path.name == 'reference_score.json' else 8
        score = {name: {'score': n, 'reason': 'Test assessment.', 'chunk_ids': ['P1']}
                 for name in CRITERIA}
        score['evidence_limitations'] = 'Synthetic assessment for control-flow testing.'
        comparison.write_json(path, {'status': 'scored', 'score': score})
        return score

    monkeypatch.setattr(comparison, 'cached_grade', grade)
    asyncio.run(comparison.evaluate(args, plan))
    summary = comparison.read_json(output / 'summary.json')['systems']['codex_fullpaper']
    assert len(calls) == 2  # Reference and fixed artifact, once each.
    assert summary['metric_k'] == 1 and summary['total_attempts'] == 1
    assert summary['pass@1'] == 1 and summary['pass^1'] == 1
    assert summary['pass@3'] is None and summary['pass^3'] is None
