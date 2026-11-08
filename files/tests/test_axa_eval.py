"""Deterministic scorer/metric checks; no model endpoint required."""

import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import pytest

BASE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BASE))
from AXA_eval import cosine_similarity, evaluate_paper, generate_trials, load_selected_post, pass_metrics, preflight_server, read_selections


@pytest.fixture
def workspace():
    with TemporaryDirectory(prefix='.eval-tests-', dir=Path(__file__).parent) as directory:
        yield Path(directory)


class FakeEmbeddings:
    def embed_documents(self, texts):
        return [[1.0, 0.0] if text == 'match' else [0.0, 1.0] for text in texts]


def result_folder(workspace, name, text='match', **state_updates):
    folder = workspace / name
    folder.mkdir()
    state = {'thread_posts': [{'text': text}, {'text': 'other'}], 'revision_count': 0}
    state.update(state_updates)
    (folder / 'state.json').write_text(json.dumps(state), encoding='utf-8')
    (folder / 'run.json').write_text(json.dumps({'article': 'peptic', 'status': 'finished'}), encoding='utf-8')
    return folder


@pytest.mark.parametrize('values,expected', [([False, False, False], (0, 0)),
                                           ([True, False, False], (1, 0)),
                                           ([True, True, True], (1, 1))])
def test_three_attempt_metrics(values, expected):
    metrics = pass_metrics(values)
    assert (metrics['pass@3'], metrics['pass^3']) == expected
    with pytest.raises(ValueError):
        pass_metrics([True])


def test_cosine_checks():
    assert cosine_similarity([1, 0], [1, 0]) == 1
    assert cosine_similarity([1, 0], [0, 1]) == 0
    assert cosine_similarity([1, 0], [-1, 0]) == -1
    for left, right in [([], []), ([1], [1, 2]), ([0], [1]), ([float('nan')], [1])]:
        with pytest.raises(ValueError):
            cosine_similarity(left, right)


def test_threshold_inclusive_and_fixed_post_selection(workspace):
    selections = [{'folder': result_folder(workspace, str(index)), 'post_index': 1} for index in range(3)]
    report = evaluate_paper('peptic', 'match', selections, FakeEmbeddings(), 1.0)
    assert report['pass@3'] == report['pass^3'] == 1
    selections[1]['post_index'] = 2
    report = evaluate_paper('peptic', 'match', selections, FakeEmbeddings(), 0.8)
    assert report['pass@3'] == 1 and report['pass^3'] == 0
    assert report['trials'][1]['similarity'] == 0
    assert report['trials'][1]['selected_post'] == 'other'


def test_duplicate_and_missing_trials_count_as_failures(workspace):
    folder = result_folder(workspace, 'one')
    report = evaluate_paper('peptic', 'match', [{'folder': folder}, {'folder': folder}, {}], FakeEmbeddings(), .8)
    assert report['successful_attempts'] == 1 and report['attempts'] == 3
    assert 'Duplicate' in report['trials'][1]['error']
    assert 'Missing' in report['trials'][2]['error']
    assert report['pass@3'] == 1 and report['pass^3'] == 0


def test_wrong_paper_revision_and_missing_post_rejected(workspace):
    folder = result_folder(workspace, 'one')
    with pytest.raises(ValueError, match='not vitamins'):
        load_selected_post(folder, 'vitamins')
    with pytest.raises(ValueError, match='missing'):
        load_selected_post(folder, 'peptic', 3)
    revised = result_folder(workspace, 'revised', revision_count=1)
    with pytest.raises(ValueError, match='Revised'):
        load_selected_post(revised, 'peptic')


def test_embedding_failure_remains_a_failed_attempt(workspace):
    class BrokenEmbeddings:
        def embed_documents(self, texts):
            raise RuntimeError('embedding service unavailable')
    selections = [{'folder': result_folder(workspace, str(index))} for index in range(3)]
    report = evaluate_paper('peptic', 'match', selections, BrokenEmbeddings(), .8)
    assert report['pass@3'] == report['pass^3'] == 0
    assert all('embedding service unavailable' in trial['error'] for trial in report['trials'])


def test_manifest_relative_paths_and_null_slots(workspace):
    path = workspace / 'selections.json'
    path.write_text(json.dumps({paper: ['one', {'folder': 'two', 'post_index': 2}, None]
                               for paper in ('peptic', 'vitamins', 'andromeda')}), encoding='utf-8')
    selected = read_selections(path, 1)
    assert Path(selected['peptic'][0]['folder']) == workspace / 'one'
    assert selected['peptic'][1]['post_index'] == 2
    assert not selected['peptic'][2].get('folder')


def test_generation_schedules_three_unrevised_runs_per_paper(workspace, monkeypatch):
    from types import SimpleNamespace
    calls = []

    def simulated_process(command, **kwargs):
        calls.append(command)
        assert '--review' not in command
        return SimpleNamespace(returncode=1 if len(calls) == 2 else 0)

    monkeypatch.setattr('AXA_eval.subprocess.run', simulated_process)
    args = SimpleNamespace(model='fake-model', embedding_model='fake-embeddings',
                           endpoint='http://localhost:11434/v1', iterations=3, k=5,
                           timeout=300, trial_timeout=1800, post_index=1)
    selected = generate_trials(args, workspace)
    assert len(calls) == 9
    assert all(len(selected[paper]) == 3 for paper in selected)
    assert [command[command.index('--article') + 1] for command in calls] == ['peptic'] * 3 + ['vitamins'] * 3 + ['andromeda'] * 3
    assert 'generation_error' in selected['peptic'][1]
    assert len({entry['folder'] for entries in selected.values() for entry in entries}) == 9


def test_preflight_checks_required_models_and_latest_aliases():
    from io import StringIO

    def inventory(request, timeout):
        assert request.full_url == 'http://localhost:11434/v1/models'
        return StringIO(json.dumps({'data': [{'id': 'axa-local:latest'}, {'id': 'axa-embed-cpu:latest'}]}))

    preflight_server('http://localhost:11434/v1/', 'axa-embed-cpu', 'axa-local', opener=inventory)
    preflight_server('http://localhost:11434/v1', 'axa-embed-cpu', opener=inventory)
    with pytest.raises(ValueError, match='Models unavailable: missing'):
        preflight_server('http://localhost:11434/v1', 'missing', opener=inventory)


def test_preflight_connection_error_explains_how_to_start_server():
    from urllib.error import URLError

    def unavailable(request, timeout):
        raise URLError('Connection refused')

    with pytest.raises(ValueError, match='ollama serve'):
        preflight_server('http://localhost:11434/v1', 'axa-embed-cpu', opener=unavailable)
